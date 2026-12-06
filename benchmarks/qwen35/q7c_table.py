#!/usr/bin/env python3
"""Q7c's A/B from one run directory: nano with the drafter, its layers as the
checkpoint was trained (speculative_layer_attention, server nano_q7c_dla) against every layer
attending to everything (nano_q7c_off), on Q7b's long reasoning (think) and Q6's spec workloads,
and the cycles of the long reasoning by output position (cycles_by_position.py).

  python q7c_table.py results/q7c-...-colab [--out results/q7c-...-colab/q7c_tables.md]
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from cycles_by_position import summarize as cycles
from q7_table import fmt, read
from summarize import speculation

ON, OFF = "nano_q7c_dla", "nano_q7c_off"
WORKLOADS = ["math_think_c1", "math_think_c16"] + [
    f"{dataset}_c{c}"
    for dataset, levels in (("alpaca", (1, 4, 16, 64)), ("humaneval", (1, 4, 16, 64)), ("gsm8k", (1, 16)),
                            ("long", (1, 16)), ("gsm8k_think", (1, 16)))
    for c in levels
]
BUCKETS = tuple(range(0, 16385, 2048))


def accept(run: Path, server: str, label: str):
    info = speculation(run, {"engine": server, "run": label})
    return info["accept_length"] if info else None


def ab(run: Path, on: str = ON, off: str = OFF, title: str = "dla (on) against dlaoff (off), same VM") -> list[str]:
    serve = run / "serve"
    out = [f"## {title}", "",
           "| workload | tok/s off | tok/s on | on / off | accept off | accept on | TTFT p50 off | TTFT p50 on | "
           "TPOT p50 off | TPOT p50 on | output tokens off / on |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    ratios = []
    for label in WORKLOADS:
        a, b = read(serve / f"{off}_{label}.json"), read(serve / f"{on}_{label}.json")
        if not a or not b:
            continue
        ratio = b["output_throughput"] / a["output_throughput"]
        ratios.append((label, ratio))
        out.append(
            f"| {label} | {fmt(a['output_throughput'])} | {fmt(b['output_throughput'])} | {ratio:.3f} | "
            f"{fmt(accept(run, off, label))} | {fmt(accept(run, on, label))} | {fmt(a.get('median_ttft_ms'))} | "
            f"{fmt(b.get('median_ttft_ms'))} | {fmt(a.get('median_tpot_ms'))} | {fmt(b.get('median_tpot_ms'))} | "
            f"{fmt(a.get('total_output_tokens'))} / {fmt(b.get('total_output_tokens'))} |"
        )
    if ratios:
        spec = [r for label, r in ratios if not label.startswith("math_think")]
        geo = 1.0
        for r in spec:
            geo *= r
        geo = geo ** (1 / len(spec)) if spec else None
        worst = min(ratios, key=lambda lr: lr[1])
        out += ["", f"spec workloads: tok/s on / off geometric mean {fmt(geo, 3)}; lowest of every row: {worst[0]} {worst[1]:.3f}", ""]
    return out


def by_position(run: Path, on: str = ON, off: str = OFF) -> list[str]:
    serve = run / "serve"
    out = ["## Long reasoning: tokens a cycle and ms a cycle by output position (cycles_by_position.py)", ""]
    for label in ("math_think_c1", "math_think_c16"):
        rows = {}
        for server in (off, on):
            try:
                with gzip.open(serve / f"{server}_{label}.itls.json.gz", "rt") as handle:
                    rows[server] = {b["from"]: b for b in cycles(json.load(handle), 0.5, 8.0, BUCKETS)["buckets"]}
            except (OSError, ValueError):
                continue
        if len(rows) < 2:
            continue
        out += [f"**{label}**", "", "| from | tokens a cycle off | on | ms a cycle off | on | ms a token off | on |",
                "|---|---|---|---|---|---|---|"]
        for start in BUCKETS[:-1]:
            a, b = rows[off].get(start), rows[on].get(start)
            if not a or not b:
                continue
            out.append(f"| {start} | {a['tokens_per_cycle']:.2f} | {b['tokens_per_cycle']:.2f} | {a['ms_per_cycle']:.2f} | "
                       f"{b['ms_per_cycle']:.2f} | {a['ms_per_token']:.3f} | {b['ms_per_token']:.3f} |")
        out.append("")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = "\n".join([f"# Q7c tables: {args.run.name}", ""] + ab(args.run) + by_position(args.run))
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
