#!/usr/bin/env python3
"""Q7h's tables from one run directory: nano with the drafter, speculative_block_launch on
(server nano_q7h_blk: the speculative step's block attention with the row tiles first and twice the
splits for the target, the drafter's block in one program) against off (nano_q7h_off), same VM, on the
long reasoning (think) and Q6's spec workloads: every metric per workload with on / off, the long
reasoning's steps rebuilt from the token times (steps_by_length.py) by running requests and verify
length as for Q7c, and the cycles by output position.

  python q7h_table.py results/q7h-...-colab [--out results/q7h-...-colab/q7h_tables.md]
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from pathlib import Path

from q7_table import METRICS, fmt, read
from q7c_table import WORKLOADS, accept, by_position
from steps_by_length import steps

ON, OFF = "nano_q7h_blk", "nano_q7h_off"
THINK = ("math_think_c1", "math_think_c16")
# Q7c's steps (layers as trained, one time for every cycle length), for reference.
Q7C_STEPS = {(16, "verify 16"): 45.3, (16, "at most 6"): 20.0, (8, "verify 16"): 27.7, (4, "verify 16"): 17.2,
             (1, "verify 16"): 9.07, (1, "at most 6"): 8.49}


def ab(run: Path) -> list[str]:
    """Every metric of each workload, off then on, with on / off (above 1 better for tok/s, below 1 for times)."""
    serve = run / "serve"
    header = " | ".join(f"{label} off | {label} on | on / off" for _, label, _ in METRICS)
    out = ["## speculative_block_launch on (blk) against off, same VM", "",
           f"| workload | {header} | accept off / on | output tokens off / on |",
           "|---|" + "---|" * (3 * len(METRICS) + 2)]
    ratios = {}
    for label in WORKLOADS:
        a, b = read(serve / f"{OFF}_{label}.json"), read(serve / f"{ON}_{label}.json")
        if not a or not b:
            continue
        cells = []
        for key, _, _ in METRICS:
            x, y = a.get(key), b.get(key)
            cells.append(f"{fmt(x)} | {fmt(y)} | {fmt(y / x, 3) if x and y else '—'}")
        ratios[label] = b["output_throughput"] / a["output_throughput"]
        out.append(f"| {label} | " + " | ".join(cells) + f" | {fmt(accept(run, OFF, label))} / "
                   f"{fmt(accept(run, ON, label))} | {fmt(a.get('total_output_tokens'))} / "
                   f"{fmt(b.get('total_output_tokens'))} |")
    spec = [r for label, r in ratios.items() if label not in THINK]
    if spec:
        geo = statistics.geometric_mean(spec)
        worst = min(ratios.items(), key=lambda kv: kv[1])
        out += ["", f"tok/s on / off: spec workloads' geometric mean {geo:.3f}; lowest row {worst[0]} {worst[1]:.3f}; "
                + ", ".join(f"{label} {ratios[label]:.3f}" for label in THINK if label in ratios)]
    return out + [""]


def step_table(run: Path) -> list[str]:
    """The long reasoning c16's steps by requests running and verify length."""
    out = ["## Long reasoning c16: steps rebuilt from the token times (every running request got tokens)", "",
           "| running | kind | off: steps | off: ms p50 | on: steps | on: ms p50 | on − off ms | Q7c ms p50 |",
           "|---|---|---|---|---|---|---|---|"]
    rebuilt = {}
    for server in (OFF, ON):
        try:
            with gzip.open(run / "serve" / f"{server}_math_think_c16.itls.json.gz", "rt") as handle:
                rebuilt[server] = steps(json.load(handle), 0.5e-3, 4e-3)
        except OSError:
            continue
    if len(rebuilt) < 2:
        return []
    kinds = (("verify 16", lambda s: s["most"] > 10), ("7-10 tokens", lambda s: 6 < s["most"] <= 10),
             ("at most 6", lambda s: s["most"] <= 6))
    for running in (16, 12, 8, 4, 1):
        for kind, test in kinds:
            cells = []
            for server in (OFF, ON):
                chosen = [s["ms"] for s in rebuilt[server]
                          if s["running"] == running and s["rows"] == running and test(s)]
                cells.append((len(chosen), statistics.median(chosen) if len(chosen) >= 5 else None))
            if not any(count >= 5 for count, _ in cells):
                continue
            (n_off, ms_off), (n_on, ms_on) = cells
            out.append(f"| {running} | {kind} | {n_off} | {fmt(ms_off)} | {n_on} | {fmt(ms_on)} | "
                       f"{fmt(ms_on - ms_off if ms_on and ms_off else None)} | "
                       f"{fmt(Q7C_STEPS.get((running, kind)))} |")
    out += ["", "| server | steps with 12+ running | verify 16 | ms p50 | ms p99 | tokens a row |", "|---|---|---|---|---|---|"]
    for server in (OFF, ON):
        full = [s for s in rebuilt[server] if s["running"] >= 12 and s["rows"] == s["running"]]
        if not full:
            continue
        ms = sorted(s["ms"] for s in full)
        out.append(f"| {server} | {len(full)} | {sum(1 for s in full if s['most'] > 10) / len(full):.0%} | "
                   f"{statistics.median(ms):.2f} | {ms[int(0.99 * (len(ms) - 1))]:.1f} | "
                   f"{sum(s['tokens'] for s in full) / sum(s['rows'] for s in full):.2f} |")
    return out + [""]


def ncu_section(run: Path) -> list[str]:
    path = run / "ncu" / "block_attention.md"
    if not path.exists():
        return ["## ncu", "", "No ncu/block_attention.md in this run.", ""]
    return [path.read_text().rstrip(), ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7h tables: {args.run.name}", ""]
    lines += ab(args.run) + step_table(args.run) + by_position(args.run, ON, OFF) + ncu_section(args.run)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
