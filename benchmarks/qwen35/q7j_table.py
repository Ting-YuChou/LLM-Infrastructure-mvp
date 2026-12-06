#!/usr/bin/env python3
"""Q7j's tables from one run directory: the speculative step's block attention with more programs
than today's launches, the drafter's by more splits and the target's by
smaller tiles, on the A100.

  python q7j_table.py results/q7j-...-colab [--out results/q7j-...-colab/q7j_tables.md]

From kbench/block.json (kbench_qwen35.py block, every launch timed three times: in order, reversed, rotated by
half): per part and shape, each launch's splits and programs, and its time against today's launch within each
pass (the order the model runs: the target's rows_first, the drafter's batch order), with the median of the
passes. A pass compares launches timed minutes apart at most; the smallest time of each launch (the table at
the end) can mix passes, which in Q7i made two cells read 20-25% slow. Then target and drafter
together per step shape: today's launches against the best candidate of each part, and the checks.
From ncu/block_attention.md, when the run has it: block_ncu.py's table as it is.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

# The launch each part ran at Q7j (speculative_block_launch, Qwen3.5's default): its kbench name. The target's
# "tuned" in run q7j is the launch before Q7k's tile (16:64:4); in later runs it has the tile.
TODAY = {"target": "tuned/rows", "drafter": "tuned/batch"}
# The order each part's candidates are compared in: the model's.
ORDER = {"target": "/rows", "drafter": "/batch"}
# Q7h's server (nano_q7h_blk) at startup: ms of a speculative step on an empty context, by sequences and verify
# length (6 and 16), its graphs replayed (logs/nano_q7h_blk_server.log); as q7i_table.py.
STARTUP = {
    (1, 6): 7.56, (1, 16): 7.85, (4, 6): 9.41, (4, 16): 13.30, (8, 6): 11.29, (8, 16): 19.42,
    (16, 6): 16.17, (16, 16): 32.62, (32, 6): 27.66, (32, 16): 62.05, (64, 6): 47.78, (64, 16): 123.95,
}
# The drafter's candidate is taken when it saves this much at 16 x 16 @ 7,168 spread in every pass
# and costs no more than COST_MS in the median at any short shape (contexts of 512 tokens or fewer).
SAVE_MS, COST_MS, SHORT = 0.3, 0.05, 512
KEY_SHAPE = (16, 16, 7168, True)


def fmt(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def pct(ratio) -> str:
    return "-" if ratio is None else f"{100 * (ratio - 1):+.1f}%"


def shape(row: dict) -> str:
    return f"{row['sequences']} x {row['block']} @ {row['context']:,}{' spread' if row['spread'] else ''}"


def key(row: dict) -> tuple:
    return row["sequences"], row["block"], row["context"], row["spread"]


def passes(row: dict, name: str) -> list[float]:
    return [ms for ms in row.get("ms_passes", {}).get(name, []) if isinstance(ms, float)]


def ratios(row: dict, name: str, base: str) -> list[float]:
    """name's time over base's, within each pass that timed both."""
    return [a / b for a, b in zip(passes(row, name), passes(row, base)) if b > 0]


def deltas(row: dict, name: str, base: str) -> list[float]:
    return [a - b for a, b in zip(passes(row, name), passes(row, base))]


def median(values: list[float]):
    return statistics.median(values) if values else None


def candidates(rows: list[dict], part: str) -> list[str]:
    names = dict.fromkeys(name for r in rows for name in r.get("ms_passes", {}))
    return [n for n in names if n.endswith(ORDER[part]) and n != TODAY[part]]


def part_table(rows: list[dict], part: str) -> list[str]:
    mine = [r for r in rows if r["part"] == part]
    if not mine:
        return []
    today, others = TODAY[part], candidates(mine, part)
    head = "| sequences x block @ context | today: splits, programs | today ms (median) |"
    rule = "|---|---|---|"
    for name in others:
        head += f" {name}: splits, programs | against today, each pass | median |"
        rule += "---|---|---|"
    out = [f"## The {part}'s {mine[0]['layers']} layers, one step: candidates against today's {today}", "",
           head, rule]
    for r in mine:
        if "error" in r:
            out.append(f"| {shape(r)} | error: {r['error'][:100]} |" + " |" * (1 + 3 * len(others)))
            continue
        grid = r.get("grid", {})
        g = grid.get(today, {})
        line = f"| {shape(r)} | {g.get('splits', '-')}, {g.get('programs', '-')} | {fmt(median(passes(r, today)))} |"
        for name in others:
            g = grid.get(name, {})
            rs = ratios(r, name, today)
            line += (f" {g.get('splits', '-')}, {g.get('programs', '-')} | {' / '.join(pct(x) for x in rs) or '-'}"
                     f" | {pct(median(rs))} ({fmt(median(deltas(r, name, today)))} ms) |")
        out.append(line)
    names = list(dict.fromkeys(name for r in mine for name in r.get("ms_step", {})))
    out += ["", "Every launch: the smallest of the passes (ms), and its largest difference from today's first "
            "launch's output (max diff; the first launch against the reference: ref err):", "",
            "| sequences x block @ context | " + " | ".join(names) + " | ref err |",
            "|---|" + "---|" * (len(names) + 1)]
    for r in mine:
        ms, diff = r.get("ms_step", {}), r.get("max_diff", {})
        cells = []
        for name in names:
            if isinstance(ms.get(name), float):
                cells.append(f"{fmt(ms[name])} ({diff.get(name, 0.0):.4f})")
            else:
                cells.append("failed" if name in ms else "-")
        out.append(f"| {shape(r)} | " + " | ".join(cells) + f" | {fmt(r.get('ref_err'), 4)} |")
    spread = [max(p) / min(p) - 1 for r in mine for p in (passes(r, n) for n in r.get("ms_passes", {}))
              if len(p) > 1 and min(p) > 0]
    if spread:
        spread.sort()
        out += ["", f"A launch's passes differ by {100 * spread[len(spread) // 2]:.1f}% at the median, "
                f"{100 * spread[-1]:.1f}% at most, by more than 10% in {sum(s > 0.1 for s in spread)} of "
                f"{len(spread)} launches."]
    return out + [""]


def best(row: dict, part: str) -> tuple[str, list[float]]:
    """The candidate with the smallest median time over today's, and its per-pass deltas (ms)."""
    picks = [(median(ratios(row, n, TODAY[part])), n) for n in candidates([row], part) if ratios(row, n, TODAY[part])]
    if not picks:
        return "", []
    _, name = min(picks)
    return name, deltas(row, name, TODAY[part])


def steps_table(rows: list[dict]) -> list[str]:
    by = {(r["part"], *key(r)): r for r in rows if "error" not in r}
    out = ["## A step: target and drafter together", "",
           "| sequences x block @ context | today (ms, median) | target's best candidate | ms, each pass | "
           "drafter's best candidate | ms, each pass | both, median | of the step at startup |",
           "|---|---|---|---|---|---|---|---|"]
    for k, target in by.items():
        if k[0] != "target" or ("drafter", *k[1:]) not in by:
            continue
        drafter = by[("drafter", *k[1:])]
        today = [a + b for a, b in zip(passes(target, TODAY["target"]), passes(drafter, TODAY["drafter"]))]
        t_name, t_deltas = best(target, "target")
        d_name, d_deltas = best(drafter, "drafter")
        gains = [min(a, 0.0) + min(b, 0.0) for a, b in zip(t_deltas, d_deltas)]
        step = STARTUP.get((target["sequences"], target["block"]))
        both = median(gains)
        out.append(
            f"| {shape(target)} | {fmt(median(today))} | {t_name or '-'} | {' / '.join(fmt(x) for x in t_deltas) or '-'}"
            f" | {d_name or '-'} | {' / '.join(fmt(x) for x in d_deltas) or '-'} | {fmt(both)} | "
            + (f"{100 * both / step:+.1f}% of {step} |" if step and both is not None else "- |")
        )
    out += ["", "A part's best candidate counts only where it is faster (a negative median); the column 'both' "
            "adds the two parts' savings."]
    return out + [""]


def checks(rows: list[dict]) -> list[str]:
    """Whether to take each drafter candidate, and whether each target candidate is faster."""
    out = ["## checks", ""]
    drafters = [r for r in rows if r["part"] == "drafter" and "error" not in r]
    key_rows = [r for r in drafters if key(r) == KEY_SHAPE]
    for name in candidates(drafters, "drafter"):
        saves = [-d for r in key_rows for d in deltas(r, name, TODAY["drafter"])]
        costs = {shape(r): median(deltas(r, name, TODAY["drafter"])) for r in drafters if r["context"] <= SHORT}
        worst = max((c for c in costs.values() if c is not None), default=None)
        save_ok = bool(saves) and min(saves) >= SAVE_MS
        cost_ok = worst is not None and worst <= COST_MS
        out.append(
            f"- drafter {name}: saves {' / '.join(fmt(s) for s in saves) or '-'} ms at {KEY_SHAPE[0]} x "
            f"{KEY_SHAPE[1]} @ {KEY_SHAPE[2]:,} spread (needs {SAVE_MS} in every pass: "
            f"{'yes' if save_ok else 'no'}); at contexts up to {SHORT}, the median cost is {fmt(worst)} ms at "
            f"worst (at most {COST_MS}: {'yes' if cost_ok else 'no'}) -> {'take it' if save_ok and cost_ok else 'no'}"
        )
    targets = [r for r in rows if r["part"] == "target" and "error" not in r and key(r) == KEY_SHAPE]
    for name in candidates(targets, "target"):
        ds = [d for r in targets for d in deltas(r, name, TODAY["target"])]
        faster = bool(ds) and max(ds) < 0
        out.append(
            f"- target {name}: {' / '.join(fmt(d) for d in ds) or '-'} ms against today at the same shape "
            f"(faster in every pass: {'yes' if faster else 'no'})"
        )
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7j tables: {args.run.name}", ""]
    block = args.run / "kbench" / "block.json"
    if block.exists():
        rows = json.loads(block.read_text())
        lines += checks(rows) + steps_table(rows) + part_table(rows, "drafter") + part_table(rows, "target")
    else:
        lines += ["No kbench/block.json in this run.", ""]
    ncu = args.run / "ncu" / "block_attention.md"
    if ncu.exists():
        lines += ["## ncu (block_ncu.py)", "", ncu.read_text().strip(), ""]
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
