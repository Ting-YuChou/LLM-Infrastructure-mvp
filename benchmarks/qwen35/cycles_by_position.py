#!/usr/bin/env python3
"""Speculative cycles by output position, from nano's per-token latencies (Q7b).

nano streams a token a chunk, and the tokens one cycle accepts leave the server together: within
a cycle the gaps between tokens are tiny, and the gap before a cycle's first token is the cycle's
time. Counting the gaps above --threshold-ms splits each request's output into cycles, so for each
bucket of output positions this gives the tokens a cycle (the accept length: accepted drafts + 1)
and the ms a cycle (what a cycle cost), which ms a token (long_positions.py) mixes. A gap much
longer than the request's usual cycle (--stall, times its median) is counted apart as a stall: a
preemption's recompute, or prompt steps of other requests.

A server that sends a step's tokens in one chunk (vLLM, SGLang) has one chunk a cycle already;
this needs one token a chunk, so it reads nano's results only.

  python cycles_by_position.py results/q7b-.../serve/nano_q7ts_math_think_c16.itls.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from bisect import bisect_right
from pathlib import Path

DEFAULT_BUCKETS = (0, 2048, 4096, 8192, 16384, 32768)


def split(itls: list[float], threshold: float) -> list[tuple[int, float]]:
    """(the output position a cycle starts at, its time in s) for one request; token 0 came with the
    TTFT, token k (k >= 1) after itls[k - 1]."""
    cycles = []
    for k, gap in enumerate(itls, start=1):
        if gap >= threshold:
            cycles.append((k, gap))
    return cycles


def summarize(result: dict, threshold_ms: float, stall: float, buckets=DEFAULT_BUCKETS) -> dict:
    edges = list(buckets)
    stats = [{"from": lo, "to": hi, "tokens": 0, "cycles": 0, "seconds": 0.0, "stalls": 0, "stall_s": 0.0}
             for lo, hi in zip(edges, edges[1:])]
    small = []
    for output_len, itls in zip(result.get("output_lens", []), result.get("itls", [])):
        if len(itls) == output_len:  # nano's last chunk carries no token, only the finish reason
            itls = itls[:-1]
        if len(itls) != output_len - 1:
            raise SystemExit(f"a request has {len(itls)} gaps for {output_len} tokens: not a token a chunk")
        cycles = split(itls, threshold_ms / 1e3)
        if not cycles:
            continue
        usual = statistics.median(gap for _, gap in cycles)
        small += [gap for gap in itls if gap < threshold_ms / 1e3]
        starts = [start for start, _ in cycles] + [output_len]
        for (start, gap), end in zip(cycles, starts[1:]):
            index = bisect_right(edges, start) - 1
            if not 0 <= index < len(stats):
                continue
            bucket = stats[index]
            if gap > stall * usual:
                bucket["stalls"] += 1
                bucket["stall_s"] += gap
                continue  # its tokens and time stay out of the cycle averages
            bucket["tokens"] += end - start
            bucket["cycles"] += 1
            bucket["seconds"] += gap
    table = []
    for b in stats:
        if not b["cycles"]:
            continue
        table.append({
            "from": b["from"], "to": b["to"], "cycles": b["cycles"], "tokens": b["tokens"],
            "tokens_per_cycle": round(b["tokens"] / b["cycles"], 3),
            "ms_per_cycle": round(b["seconds"] / b["cycles"] * 1e3, 3),
            "ms_per_token": round(b["seconds"] / b["tokens"] * 1e3, 3),
            "stalls": b["stalls"], "stall_s": round(b["stall_s"], 3),
        })
    return {
        "threshold_ms": threshold_ms,
        "stall": stall,
        "gaps_below_threshold_p99_ms": round(sorted(small)[int(0.99 * (len(small) - 1))] * 1e3, 3) if small else None,
        "buckets": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("itls", type=Path, nargs="+", help="<label>.itls.json.gz (long_positions.py)")
    parser.add_argument("--threshold-ms", type=float, default=0.5, help="a gap at least this long starts a cycle")
    parser.add_argument("--stall", type=float, default=8.0, help="a gap this many times the request's median cycle is a stall")
    parser.add_argument("--buckets", default=",".join(map(str, DEFAULT_BUCKETS)))
    parser.add_argument("--histogram", action="store_true", help="the gaps' distribution, to choose --threshold-ms")
    args = parser.parse_args()
    buckets = tuple(int(b) for b in args.buckets.split(","))
    for path in args.itls:
        with gzip.open(path, "rt") as handle:
            result = json.load(handle)
        label = path.name.removesuffix(".itls.json.gz")
        if args.histogram:
            gaps = sorted(g * 1e3 for itls in result.get("itls", []) for g in itls)
            marks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 1000]
            counts = [sum(1 for g in gaps if g < m) for m in marks]
            print(label, "gaps below (ms):", {m: c for m, c in zip(marks, counts)}, "of", len(gaps))
        summary = {"label": label, **summarize(result, args.threshold_ms, args.stall, buckets)}
        print("Q35_CYCLES " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
