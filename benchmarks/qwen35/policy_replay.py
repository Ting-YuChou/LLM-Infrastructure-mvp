#!/usr/bin/env python3
"""Replay of a closed-loop run against spec.SpecPolicy, without a GPU (Q7d).

Ground truth, from a Q7c run directory (nano with the drafter, results/q7c-...):
- a step's table time: the startup table the dla server logged (TABLE below, ms per number of
  sequences and verify length);
- its time over that table, as Q7c's token times show it (16 rows: +3.9 ms at a verify length of
  6, +12.9 at 16; 8 rows +8.5 at 16; 4 rows +4.0; 1 row +1.2 at 16, +0.9 at 6):
  ``0.6 + context * rows / 16 * (3.3 + 0.9 * (Q - 6))`` for a cycle, ``0.4 + context * rows / 16 *
  2.5`` for a plain step (context 1: long reasoning; 0.05: short prompts), times lognormal noise;
- a row's tokens: ``min(n, Q)``, n drawn from c1's 16-token cycles (the dla server's
  math_think_c1, every cycle verifying 16) in the row's 2k bucket of output positions; ``boost``
  adds a token to n with that probability, again and again (the c16 problems accept more than c1's);
- the closed loop: the c16 run's 32 output lengths (or a fixed length), so many at a time.

The policy chooses each step's verify length and learns from its tokens and time exactly as in
the engine (choose, update, record). No prompt steps: the replay measures tokens per second and
the gaps between tokens, not TTFT.

  python policy_replay.py results/q7c-20261129-181935-colab [--seeds 10]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import statistics
import sys
from bisect import bisect_right
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from serving.nano_vllm.spec import SpecPolicy  # noqa: E402

SIZES = [1, 2, 4, 8, 16, 24, 32, 48, 64]
LENS = [1, 2, 3, 4, 6, 10, 16]
TABLE = """\
5.43 7.06 7.15 7.29 7.55 7.68 7.83
5.49 7.17 7.30 7.46 7.71 9.62 9.96
5.56 7.47 7.68 7.81 9.36 11.58 13.17
5.78 7.88 9.39 9.69 11.23 15.64 19.27
6.29 9.86 11.33 12.92 16.14 25.70 32.42
7.77 11.55 15.36 16.39 22.31 32.11 46.13
8.36 13.36 16.25 19.67 27.32 41.01 60.97
10.19 16.75 22.94 27.83 39.92 60.99 90.79
12.34 20.66 28.07 33.78 47.57 79.71 122.98"""
TIMES = {(s, q): float(v) for s, row in zip(SIZES, TABLE.splitlines()) for q, v in zip(LENS, row.split())}
EDGES = list(range(0, 16385, 2048))
# label, context, concurrency, boost, output length (None: the c16 run's)
CASES = (
    ("c1 long", 1.0, 1, 0.0, None),
    ("c4 long", 1.0, 4, 0.0, None),
    ("c16 long", 1.0, 16, 0.0, None),
    ("c16 long, accept +", 1.0, 16, 0.7, None),
    ("c16 short", 0.05, 16, 0.0, 256),
    ("c64 short", 0.05, 64, 0.0, 256),
)


def cycles_by_bucket(serve: Path) -> list[list[int]]:
    """Tokens of each 16-token cycle of the dla server's c1 run, by 2k bucket of positions."""
    with gzip.open(serve / "nano_q7c_dla_math_think_c1.itls.json.gz", "rt") as handle:
        data = json.load(handle)
    by = [[] for _ in EDGES[:-1]]
    for itls, n in zip(data["itls"], data["output_lens"]):
        if len(itls) == n:  # nano's last chunk carries only the finish reason
            itls = itls[:-1]
        starts = [0] + [k for k, gap in enumerate(itls, start=1) if gap >= 0.5e-3]
        for start, end in zip(starts[1:], starts[2:] + [n]):
            by[min(bisect_right(EDGES, start) - 1, len(by) - 1)].append(end - start)
    return by


def c16_lengths(serve: Path) -> list[int]:
    with gzip.open(serve / "nano_q7c_dla_math_think_c16.itls.json.gz", "rt") as handle:
        return json.load(handle)["output_lens"]


def bucket(rows: int) -> int:
    return next(size for size in SIZES if size >= rows)


def step_ms(rows: int, length: int, context: float, rng: random.Random, noise: float) -> float:
    if length > 1:
        extra = 0.6 + context * rows / 16 * (3.3 + 0.9 * (length - 6))
    else:
        extra = 0.4 + context * rows / 16 * 2.5
    return (TIMES[(bucket(rows), length)] + extra) * math.exp(rng.gauss(0, noise))


def replay(cost_per_length, seed, accept, outputs, concurrency, context, boost, noise=0.05) -> dict:
    rng = random.Random(seed)
    policy = SpecPolicy(tuple(LENS), dict(TIMES), cost_per_length=cost_per_length)
    queue = list(range(len(outputs)))
    running = {queue.pop(0): 0 for _ in range(min(concurrency, len(queue)))}
    now, tokens, gaps, full = 0.0, 0, [], []
    while running:
        rows = len(running)
        length = policy.choose(rows)
        ms = step_ms(rows, length, context, rng, noise)
        now += ms
        accepted, done = [], []
        for request, position in running.items():
            n = rng.choice(accept[min(bisect_right(EDGES, position) - 1, len(accept) - 1)])
            while n < 16 and rng.random() < boost:
                n += 1
            got = min(n, length, outputs[request] - position)
            accepted.append(got - 1)
            running[request] = position + got
            tokens += got
            gaps += [ms] + [0.0] * (got - 1)
            if running[request] >= outputs[request]:
                done.append(request)
        if length > 1:
            policy.update(length - 1, accepted)
        policy.record(bucket(rows), length, ms)
        if rows >= 12:
            full.append(ms)
        for request in done:
            del running[request]
            if queue:
                running[queue.pop(0)] = 0
    gaps.sort()
    return {"tok/s": tokens / now * 1e3, "itl_p99": gaps[int(0.99 * (len(gaps) - 1))],
            "step_ms_12+": statistics.mean(full) if full else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a Q7c run directory")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    serve = args.run / "serve"
    accept, lengths = cycles_by_bucket(serve), c16_lengths(serve)
    print("| case | tok/s off | tok/s on | on / off (lowest, highest seed) | ITL p99 off / on | step at 12+ rows off / on |")
    print("|---|---|---|---|---|---|")
    for label, context, concurrency, boost, output in CASES:
        outputs = lengths if output is None else [output] * 128
        runs = {
            on: [replay(on, seed, accept, outputs, concurrency, context, boost) for seed in range(args.seeds)]
            for on in (False, True)
        }
        mean = lambda on, key: statistics.mean(r[key] for r in runs[on])  # noqa: E731
        ratios = [b["tok/s"] / a["tok/s"] for a, b in zip(runs[False], runs[True])]
        print(f"| {label} | {mean(False, 'tok/s'):,.0f} | {mean(True, 'tok/s'):,.0f} | {statistics.mean(ratios):.3f} "
              f"({min(ratios):.3f}, {max(ratios):.3f}) | {mean(False, 'itl_p99'):.1f} / {mean(True, 'itl_p99'):.1f} | "
              f"{mean(False, 'step_ms_12+'):.1f} / {mean(True, 'step_ms_12+'):.1f} |")


if __name__ == "__main__":
    main()
