#!/usr/bin/env python3
"""Q7k's tables from one run directory: the target's verify block attention with Q7j's tile, now
Qwen3.5's default (kbench "tuned": 32 context tokens a tile, 16 rows a program up to 3 sequences and 32 from 4),
against the launch it replaced (the tier's 16 rows and 64 tokens, the same splits) and other tiles, on the A100.

  python q7k_table.py results/q7k-...-colab [--out results/q7k-...-colab/q7k_tables.md]

From kbench/block.json (kbench_qwen35.py block: the target's 8 layers as one CUDA graph in the rows order, every
launch timed three times, in order, reversed and rotated by half): within each pass each launch's time over the
replaced launch's, and the median of the passes (as q7j_table.py), then the checks. The GPU tests'
counts are in the run's summary.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from q7j_table import deltas, fmt, median, passes, pct, ratios, shape

NEW = "tuned/rows"
# The launch the tile replaced (verify_block_launch before Q7k): the tier's 16 rows and 64 context tokens a
# tile, the splits halved once below 64 sequences and not from 64.
OLD = {True: "16:64:4:1+e/rows", False: "16:64:4:0+e/rows"}
WIDE = 64
# The checks: contexts from LONG tokens are long; a median within NOISE of the replaced launch is a tie; the
# other tile is noted for a block of 6 when it beats the default by more than ALT at each such shape.
LONG, NOISE, ALT = 2048, 0.02, 0.03


def old(row: dict) -> str:
    return OLD[row["sequences"] < WIDE]


def same_tile(row: dict) -> str:
    """The named launch the default equals at this batch (a noise reference): below 4 sequences 16:32:4, then
    32:32:4 (from 64 its split count has no name in the run)."""
    n = row["sequences"]
    return "16:32:4:1+e/rows" if n < 4 else "32:32:4:1+e/rows" if n < WIDE else ""


def main_table(rows: list[dict]) -> list[str]:
    out = ["## The default against the launch it replaced", "",
           "8 layers a step. Splits, rows a program and programs of each; each pass's and the median's change "
           "of the default over the replaced launch; the largest difference of the replaced launch's output "
           "from the default's, and the default's against the reference.", "",
           "| sequences x block @ context | replaced | ms (median) | default | each pass | median | max diff | "
           "ref err |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            out.append(f"| {shape(r)} | error: {r['error'][:100]} |" + " |" * 6)
            continue
        grid = r.get("grid", {})
        g_old, g_new = grid.get(old(r), {}), grid.get(NEW, {})
        rs = ratios(r, NEW, old(r))
        out.append(
            f"| {shape(r)} | {old(r).split('/')[0]}: {g_old.get('splits', '-')}, {g_old.get('block_r', '-')}, "
            f"{g_old.get('programs', '-')} | {fmt(median(passes(r, old(r))))} | {g_new.get('splits', '-')}, "
            f"{g_new.get('block_r', '-')}, {g_new.get('programs', '-')} | {' / '.join(pct(x) for x in rs) or '-'} "
            f"| {pct(median(rs))} ({fmt(median(deltas(r, NEW, old(r))))} ms) | "
            f"{fmt(r.get('max_diff', {}).get(old(r)), 4)} | {fmt(r.get('ref_err'), 4)} |"
        )
    return out + [""]


def others_table(rows: list[dict]) -> list[str]:
    names = [n for n in dict.fromkeys(n for r in rows for n in r.get("ms_passes", {})) if n != NEW]
    out = ["## Every launch against the replaced one", "",
           "The median of the passes' changes (each pass in brackets); a launch with the default's settings at "
           "that batch is marked =.", "",
           "| sequences x block @ context | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for r in rows:
        if "error" in r:
            continue
        cells = []
        for name in names:
            if name == old(r):
                cells.append("replaced")
                continue
            rs = ratios(r, name, old(r))
            mark = " =" if name == same_tile(r) else ""
            cells.append(f"{pct(median(rs))}{mark} ({' / '.join(pct(x) for x in rs)})" if rs else "-")
        out.append(f"| {shape(r)} | " + " | ".join(cells) + " |")
    return out + [""]


def checks(rows: list[dict]) -> list[str]:
    """Whether to keep the tile below WIDE sequences and from WIDE, and blocks of 6."""
    good = [r for r in rows if "error" not in r and ratios(r, NEW, old(r))]
    below, wide = [r for r in good if r["sequences"] < WIDE], [r for r in good if r["sequences"] >= WIDE]
    out = ["## checks", ""]
    worst = max(below, key=lambda r: median(ratios(r, NEW, old(r))), default=None)
    ties = worst is not None and median(ratios(worst, NEW, old(worst))) <= 1 + NOISE
    long_rows = [r for r in below if r["context"] >= LONG]
    long_ok = bool(long_rows) and all(max(ratios(r, NEW, old(r))) < 1 for r in long_rows)
    out.append(
        f"- below {WIDE} sequences: the default's worst median is {pct(median(ratios(worst, NEW, old(worst)))) if worst else '-'}"
        f" ({shape(worst) if worst else '-'}; at most +{100 * NOISE:.0f}%: {'yes' if ties else 'no'}); faster in "
        f"every pass at all {len(long_rows)} shapes with {LONG:,} tokens or more: {'yes' if long_ok else 'no'} "
        f"-> {'keep the tile' if ties and long_ok else 'look again'}"
    )
    if wide:
        every = all(max(ratios(r, NEW, old(r))) < 1 for r in wide)
        alt = "16:32:4:0+e/rows"
        alt_every = all(ratios(r, alt, old(r)) and max(ratios(r, alt, old(r))) < 1 for r in wide)
        out.append(
            f"- from {WIDE} sequences: the 32-row tile faster in every pass at all {len(wide)} shapes: "
            f"{'yes' if every else 'no'}; 16:32:4 with the same splits: {'yes' if alt_every else 'no'} -> "
            + ("keep the tile from 64" if every else
               "16 rows from 64 (a code change)" if alt_every else "the tier's tile from 64 again")
        )
    six = [r for r in below if r["block"] == 6 and r["sequences"] >= 4]
    if six:
        gains = {shape(r): median(ratios(r, "16:32:4:1+e/rows", NEW)) for r in six if ratios(r, "16:32:4:1+e/rows", NEW)}
        better = bool(gains) and all(g is not None and g < 1 - ALT for g in gains.values())
        out.append(
            "- blocks of 6 from 4 sequences, 16 rows a program against the default's 32: "
            + ", ".join(f"{k} {pct(v)}" for k, v in gains.items())
            + f" -> {'note it (a tile by block length)' if better else 'no change'}"
        )
    same = [abs(median(ratios(r, same_tile(r), NEW)) - 1) for r in good if same_tile(r) and ratios(r, same_tile(r), NEW)]
    if same:
        same.sort()
        out.append(
            f"- noise: the named launch with the default's settings against the default, {len(same)} shapes: "
            f"{100 * same[len(same) // 2]:.1f}% at the median, {100 * same[-1]:.1f}% at most"
        )
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7k tables: {args.run.name}", ""]
    block = args.run / "kbench" / "block.json"
    if block.exists():
        rows = [r for r in json.loads(block.read_text()) if r["part"] == "target"]
        lines += checks(rows) + main_table(rows) + others_table(rows)
    else:
        lines += ["No kbench/block.json in this run.", ""]
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
