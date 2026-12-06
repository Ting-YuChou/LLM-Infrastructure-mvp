#!/usr/bin/env python3
"""Q7i's tables from one run directory: the speculative step's block attention on the A100 with
the splits past a short context skipped (block_attention's skip_empty, now in speculative_block_launch).

  python q7i_table.py results/q7i-...-colab [--out results/q7i-...-colab/q7i_tables.md]

From kbench/block.json (kbench_qwen35.py block, every launch timed twice in both orders, the smaller time):
per part (the target's 8 verify layers, the drafter's 6) and shape, the share of splits past the
contexts' ends, the step's milliseconds with the launch before Q7h (model/batch: the kernel's tiers),
Q7h's default (tuned-e/rows: rows first, twice the target's splits, the drafter's block in one program)
and today's (tuned/rows: the same with skip_empty), what skip_empty saves on Q7h's default and on the
tiers, and whether the launches that differ only in rows_first and skip_empty gave the same bits. Then
target and drafter together per step shape, against the step Q7h's server timed at startup (its graphs
on an empty context).

skip_empty is also compared within each pass (both launches timed in that pass): in Q7i a few launches
read 20-30% slow in one pass, and today's launch, the last in the list, is timed last in the first pass
and first in the second, so both its readings can fall in one slow stretch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

OLD, Q7H, NOW = "model/batch", "tuned-e/rows", "tuned/rows"
TIERS, TIERS_SKIP = "model/batch", "model+e/batch"
# kbench_qwen35.py's BLOCK_PARTS: each layer's (causal, window); and every Q7i launch's block_n.
MASKS = {"target": ((True, 0),) * 8, "drafter": ((True, 4096),) * 5 + ((False, 0),)}
BLOCK_N = 64
# Q7h's server (nano_q7h_blk) at startup: ms of a speculative step on an empty context, by sequences and
# verify length (6 and 16), its graphs replayed (logs/nano_q7h_blk_server.log).
STARTUP = {
    (1, 6): 7.56, (1, 16): 7.85, (4, 6): 9.41, (4, 16): 13.30, (8, 6): 11.29, (8, 16): 19.42,
    (16, 6): 16.17, (16, 16): 32.62, (32, 6): 27.66, (32, 16): 62.05, (64, 6): 47.78, (64, 16): 123.95,
}


def fmt(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def pct(new, old) -> str:
    return "-" if new is None or not old else f"{100 * (new / old - 1):+.1f}%"


def timed(row: dict) -> dict[str, float]:
    return {name: ms for name, ms in row.get("ms_step", {}).items() if isinstance(ms, float)}


def shape(row: dict) -> str:
    return f"{row['sequences']} x {row['block']} @ {row['context']:,}{' spread' if row['spread'] else ''}"


def contexts(row: dict) -> list[int]:
    """The contexts kbench's block_inputs gives the shape's sequences."""
    n, q, context = row["sequences"], row["block"], row["context"]
    spread = row["spread"] and n > 1
    return [max(round(context * (0.5 + i / (n - 1))) if spread else context, q) for i in range(n)]


def empty_share(row: dict, splits) -> str:
    """The share of (layer, sequence, split) programs whose split starts past the context's end, by
    block_attention's split rule (at least two tiles a split, from the window's first tile)."""
    if not isinstance(splits, int):
        return "-"
    empty = total = 0
    for _, window in MASKS[row["part"]]:
        for context in contexts(row):
            low = max(context - row["block"] - window + 1, 0) // BLOCK_N * BLOCK_N if window else 0
            length = max(-(-(context - low) // splits), 2 * BLOCK_N)
            length = -(-length // BLOCK_N) * BLOCK_N
            empty += sum(low + split * length >= context for split in range(splits))
            total += splits
    return f"{100 * empty / total:.0f}%"


def by_pass(row: dict, new: str, old: str) -> str:
    """new against old in each pass that timed both."""
    passes = row.get("ms_passes", {})
    pairs = list(zip(passes.get(new, []), passes.get(old, [])))
    return " / ".join(pct(a, b) for a, b in pairs) if pairs else "-"


def part_table(rows: list[dict], part: str) -> list[str]:
    mine = [r for r in rows if r["part"] == part]
    if not mine:
        return []
    out = [f"## The {part}'s {mine[0]['layers']} layers, one step (ms)", "",
           "| sequences x block @ context | splits (tiers / tuned) | empty splits (tiers / tuned) | before Q7h | "
           "Q7h | today | today vs Q7h | the same, pass 1 / 2 | today vs before | skip_empty on the tiers, "
           "pass 1 / 2 | same bits |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in mine:
        if "error" in r:
            out.append(f"| {shape(r)} | error: {r['error'][:100]} |" + " |" * 9)
            continue
        ms = timed(r)
        old, q7h, now = ms.get(OLD), ms.get(Q7H), ms.get(NOW)
        grid = r.get("grid", {})
        tier_splits, tuned_splits = grid.get(OLD, {}).get("splits", "-"), grid.get(NOW, {}).get("splits", "-")
        same = r.get("same_bits", {})
        bits = "yes" if same and all(same.values()) else ("no: " + ", ".join(k for k, v in same.items() if not v)
                                                           if same else "-")
        out.append(
            f"| {shape(r)} | {tier_splits} / {tuned_splits} | {empty_share(r, tier_splits)} / "
            f"{empty_share(r, tuned_splits)} | {fmt(old)} | {fmt(q7h)} | {fmt(now)} | "
            f"{fmt(now - q7h if now and q7h else None)} ({pct(now, q7h)}) | {by_pass(r, NOW, Q7H)} | "
            f"{fmt(now - old if now and old else None)} ({pct(now, old)}) | {by_pass(r, TIERS_SKIP, TIERS)} | "
            f"{bits} |"
        )
    names = list(dict.fromkeys(name for r in mine for name in r.get("ms_step", {})))
    out += ["", "Every launch (ms, the smaller of two passes; config/order):", "",
            "| sequences x block @ context | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for r in mine:
        ms = r.get("ms_step", {})
        out.append(f"| {shape(r)} | " + " | ".join(
            fmt(ms.get(name)) if isinstance(ms.get(name), float) else ("failed" if name in ms else "-") for name in names
        ) + " |")
    spread = [max(p) / min(p) - 1 for r in mine for p in r.get("ms_passes", {}).values() if len(p) == 2 and min(p) > 0]
    if spread:
        spread.sort()
        out += ["", f"The two passes of a launch differ by {100 * spread[len(spread) // 2]:.1f}% at the median, "
                f"{100 * spread[-1]:.1f}% at most, by more than 10% in {sum(s > 0.1 for s in spread)} of "
                f"{len(spread)} launches."]
    return out + [""]


def steps_table(rows: list[dict]) -> list[str]:
    by = {(r["part"], r["sequences"], r["block"], r["context"], r["spread"]): r for r in rows if "error" not in r}
    out = ["## A step: target and drafter together", "",
           "| sequences x block @ context | before Q7h | Q7h | today | today vs Q7h | the same, pass 1 / 2 | "
           "of the step at startup |",
           "|---|---|---|---|---|---|---|"]
    for key, target in by.items():
        if key[0] != "target" or ("drafter", *key[1:]) not in by:
            continue
        drafter = by[("drafter", *key[1:])]
        t, d = timed(target), timed(drafter)
        if not all(name in t and name in d for name in (OLD, Q7H, NOW)):
            continue
        old, q7h, now = (t[name] + d[name] for name in (OLD, Q7H, NOW))
        passes = [
            sum(row["ms_passes"][NOW][i] - row["ms_passes"][Q7H][i] for row in (target, drafter))
            for i in range(min(len(row.get("ms_passes", {}).get(name, [])) for row in (target, drafter)
                               for name in (NOW, Q7H)))
        ]
        step = STARTUP.get((key[1], key[2]))
        out.append(
            f"| {shape(target)} | {fmt(old)} | {fmt(q7h)} | {fmt(now)} | {fmt(now - q7h)} ({pct(now, q7h)}) | "
            + (" / ".join(fmt(ms) for ms in passes) or "-") + " | "
            + (f"{100 * (now - q7h) / step:+.1f}% of {step} |" if step else "- |")
        )
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7i tables: {args.run.name}", ""]
    block = args.run / "kbench" / "block.json"
    if block.exists():
        rows = json.loads(block.read_text())
        lines += steps_table(rows) + part_table(rows, "target") + part_table(rows, "drafter")
    else:
        lines += ["No kbench/block.json in this run.", ""]
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
