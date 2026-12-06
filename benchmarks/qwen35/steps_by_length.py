#!/usr/bin/env python3
"""nano's engine steps rebuilt from the token times of a closed-loop run (Q7d).

nano streams a token a chunk, and a cycle's tokens leave the server together (cycles_by_position.py).
Across requests, one step's cycles start within a few ms of each other and the next step's a step
later: cycle starts less than --gap-ms apart are one step. A step's tokens leave when it ends, so
its time is from the step before's first cycle start to its own. Counted are the steps in which every running request got tokens
(rows = running), by the most tokens a row got: more than 10 means the step verified 16, at most 6
mostly 6 or less (a step of 16 where no row got more than 6 lands there too, rarely with many rows).

  python steps_by_length.py results/q7c-.../serve/nano_q7c_dla_math_think_c16.itls.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from pathlib import Path


def cycles(data: dict, threshold: float) -> list[tuple[float, int, int]]:
    """(start time, request, tokens) of every cycle, in time order."""
    events = []
    for request, (start, ttft, itls, n) in enumerate(
        zip(data["start_times"], data["ttfts"], data["itls"], data["output_lens"])
    ):
        if len(itls) == n:  # nano's last chunk carries only the finish reason
            itls = itls[:-1]
        now = cycle_start = start + ttft
        tokens = 1
        for gap in itls:
            now += gap
            if gap >= threshold:
                events.append((cycle_start, request, tokens))
                cycle_start, tokens = now, 1
            else:
                tokens += 1
        events.append((cycle_start, request, tokens))
    return sorted(events)


def steps(data: dict, threshold: float, gap: float) -> list[dict]:
    events = cycles(data, threshold)
    spans = [(start, start + latency) for start, latency in zip(data["start_times"], data["latencies"])]
    groups, current = [], []
    for event in events:
        if current and event[0] - current[-1][0] > gap:
            groups.append(current)
            current = []
        current.append(event)
    if current:
        groups.append(current)
    out = []
    for before, group in zip(groups, groups[1:]):
        start = group[0][0]  # a step's tokens leave when it ends: it ran since the step before's
        out.append({
            "ms": (start - before[0][0]) * 1e3,
            "rows": len(group),
            "running": sum(1 for begin, end in spans if begin <= start <= end),
            "most": max(tokens for _, _, tokens in group),
            "tokens": sum(tokens for _, _, tokens in group),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("itls", type=Path, nargs="+", help="<server>_<workload>.itls.json.gz")
    parser.add_argument("--threshold-ms", type=float, default=0.5, help="a gap this long within a request starts a cycle")
    parser.add_argument("--gap-ms", type=float, default=4.0, help="cycle starts this far apart are different steps")
    args = parser.parse_args()
    kinds = (("verify 16", lambda s: s["most"] > 10), ("7-10 tokens", lambda s: 6 < s["most"] <= 10),
             ("at most 6", lambda s: s["most"] <= 6))
    for path in args.itls:
        with gzip.open(path, "rt") as handle:
            data = json.load(handle)
        rebuilt = steps(data, args.threshold_ms / 1e3, args.gap_ms / 1e3)
        print(f"**{path.name.removesuffix('.itls.json.gz')}**: {len(rebuilt)} steps rebuilt", "",
              "| running | kind | steps | ms p50 | ms mean | tokens a row |", "|---|---|---|---|---|---|", sep="\n")
        for running in sorted({s["running"] for s in rebuilt}, reverse=True):
            full = [s for s in rebuilt if s["running"] == running and s["rows"] == running]
            for kind, test in kinds:
                chosen = [s for s in full if test(s)]
                if len(chosen) >= 5:
                    ms = [s["ms"] for s in chosen]
                    print(f"| {running} | {kind} | {len(chosen)} | {statistics.median(ms):.2f} | "
                          f"{statistics.mean(ms):.2f} | {sum(s['tokens'] for s in chosen) / sum(s['rows'] for s in chosen):.2f} |")
        print()


if __name__ == "__main__":
    main()
