#!/usr/bin/env python3
"""Q7d's tables from one run directory: nano with the drafter, the policy timing each
verify length apart (speculative_cost_per_length, server nano_q7d_cpl) against one time for every
cycle length (nano_q7d_off), on Q7b's long reasoning (think) and Q6's spec workloads; their steps
rebuilt from the token times (steps_by_length.py); and the long reasoning against vLLM DFlash 7 and
MTP 2 on the same VM, every metric, with nano's losses.

  python q7d_table.py results/q7d-...-colab [--out results/q7d-...-colab/q7d_tables.md]
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from pathlib import Path

from q7_table import METRICS, fmt, read, worse
from q7c_table import ab, accept, by_position
from steps_by_length import steps

ON, OFF = "nano_q7d_cpl", "nano_q7d_off"
OPPONENTS = ("vllm_q7d_df7", "vllm_q7d_mtp2")
LEVELS = ("math_think_c1", "math_think_c16")


def step_table(run: Path) -> list[str]:
    out = ["## Long reasoning c16: the steps with 12 or more requests running, rebuilt from the token times", "",
           "| server | steps | verify 16 | ms p50 | ms mean | tokens a row | step ms p99 |", "|---|---|---|---|---|---|---|"]
    for server in (OFF, ON):
        try:
            with gzip.open(run / "serve" / f"{server}_math_think_c16.itls.json.gz", "rt") as handle:
                data = json.load(handle)
        except OSError:
            continue
        rebuilt = steps(data, 0.5e-3, 4e-3)
        full = [s for s in rebuilt if s["running"] >= 12 and s["rows"] == s["running"]]
        if not full:
            continue
        ms = sorted(s["ms"] for s in full)
        sixteen = sum(1 for s in full if s["most"] > 10)
        out.append(f"| {server} | {len(full)} | {sixteen / len(full):.0%} | {statistics.median(ms):.2f} | "
                   f"{statistics.mean(ms):.2f} | {sum(s['tokens'] for s in full) / sum(s['rows'] for s in full):.2f} | "
                   f"{ms[int(0.99 * (len(ms) - 1))]:.1f} |")
    return out + [""]


def against_vllm(run: Path) -> list[str]:
    serve = run / "serve"
    header = " | ".join(label for _, label, _ in METRICS)
    out = ["## Long reasoning against vLLM, same VM", "",
           f"| level | server | {header} | accept length | output tokens |",
           "|---|---|" + "---|" * len(METRICS) + "---|---|"]
    losses = []
    for level in LEVELS:
        results = {server: read(serve / f"{server}_{level}.json") for server in (ON, OFF, *OPPONENTS)}
        for server, result in results.items():
            if not result:
                continue
            cells = " | ".join(fmt(result.get(key)) for key, _, _ in METRICS)
            out.append(f"| {level} | {server} | {cells} | {fmt(accept(run, server, level))} | "
                       f"{fmt(result.get('total_output_tokens'))} |")
        for nano in (ON, OFF):
            mine = results.get(nano)
            if not mine:
                continue
            for key, label, higher in METRICS:
                others = [(server, results[server].get(key)) for server in OPPONENTS if results.get(server)]
                others = [(server, value) for server, value in others if value is not None]
                if not others:
                    continue
                best_server, best = (max if higher else min)(others, key=lambda sv: sv[1])
                gap = worse(mine.get(key), best, higher)
                if gap:
                    losses.append(f"- {level} {nano} {label}: {fmt(mine.get(key))} against {best_server} {fmt(best)} "
                                  f"({gap:.1%} worse)")
    out += ["", "nano's losses (against the best vLLM server on each metric):", ""] + (losses or ["- none"]) + [""]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7d tables: {args.run.name}", ""]
    lines += ab(args.run, ON, OFF, "cpl (each verify length timed apart) against cploff, same VM")
    lines += step_table(args.run)
    lines += against_vllm(args.run)
    lines += by_position(args.run, ON, OFF)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
