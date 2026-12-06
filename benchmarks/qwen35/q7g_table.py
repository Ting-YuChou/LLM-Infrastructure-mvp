#!/usr/bin/env python3
"""Q7g's tables from one run directory: a speculative step's block attention alone on the A100.

  python q7g_table.py results/q7g-...-colab [--out results/q7g-...-colab/q7g_tables.md]

From kbench/block.json (kbench_qwen35.py block): per part (the target's 8 verify layers, the drafter's 6)
and shape, the step's milliseconds with the model's launch in the grid order it has always run (batch)
and with rows_first, the fastest launch, what each saves, and the KV rate; then the step shapes of
Q7c's long reasoning at c16 with target and drafter together against their time on top of the startup table.
From ncu/block_attention_kernels.json (block_ncu.py): per call, the DRAM reads over the KV it has to read
once, what the SMs read from the L2, occupancy and the largest stalls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = "model/batch"
ROWS = "model/rows"
# Q7c's c16 steps: (sequences, block, context, spread) -> (the step, ms on top of the startup table, the step's ms p50)
STEPS = {
    (16, 16, 7168, True): ("16 running, verify 16", 12.9, 45.3),
    (16, 6, 2880, True): ("16 running, at most 6", 3.9, 20.0),
    (8, 16, 10624, True): ("8 running, verify 16", 8.5, 27.7),
    (4, 16, 12864, True): ("4 running, verify 16", 4.0, 17.2),
    (1, 16, 14136, False): ("1 running, verify 16", 1.2, 9.07),
}


def fmt(value, digits: int = 2) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def pct(new, old) -> str:
    return "-" if new is None or not old else f"{100 * (new / old - 1):+.1f}%"


def timed(row: dict) -> dict[str, float]:
    return {name: ms for name, ms in row.get("ms_step", {}).items() if isinstance(ms, float)}


def shape(row: dict) -> str:
    return f"{row['sequences']} x {row['block']} @ {row['context']:,}{' spread' if row['spread'] else ''}"


def part_table(rows: list[dict], part: str) -> list[str]:
    mine = [r for r in rows if r["part"] == part]
    if not mine:
        return []
    out = [f"## The {part}'s {mine[0]['layers']} layers, one step (ms)", "",
           "| sequences x block @ context | KV MB | model, batch first | model, rows first | rows first saves | "
           "fastest launch | its ms | saves | GB/s: model / fastest | rows_first same bits | largest diff | ref err |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in mine:
        if "error" in r:
            out.append(f"| {shape(r)} | error: {r['error'][:100]} |" + " |" * 10)
            continue
        ms = timed(r)
        base, rows_first = ms.get(BASE), ms.get(ROWS)
        best = min(ms, key=ms.get) if ms else None
        diffs = r.get("max_diff", {})
        same = diffs.get(ROWS) == diffs.get(BASE) == 0.0 if ROWS in diffs else None
        gbps = r.get("gbps", {})
        out.append(
            f"| {shape(r)} | {fmt(r.get('kv_mb'), 0)} | {fmt(base, 3)} | {fmt(rows_first, 3)} | "
            f"{fmt(base - rows_first if base and rows_first else None, 3)} ({pct(rows_first, base)}) | {best or '-'} | "
            f"{fmt(ms.get(best), 3) if best else '-'} | "
            f"{fmt(base - ms[best] if base and best else None, 3)} ({pct(ms.get(best), base)}) | "
            f"{fmt(gbps.get(BASE), 0)} / {fmt(gbps.get(best), 0)} | {same if same is not None else '-'} | "
            f"{fmt(max(diffs.values()) if diffs else None, 4)} | {fmt(r.get('ref_err'), 4)} |"
        )
    names = list(dict.fromkeys(name for r in mine for name in r.get("ms_step", {})))
    out += ["", "Every launch (ms; config/order, config rows:keys:warps[:splits shift]):", "",
            "| sequences x block @ context | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for r in mine:
        ms = r.get("ms_step", {})
        out.append(f"| {shape(r)} | " + " | ".join(
            fmt(ms.get(name), 3) if isinstance(ms.get(name), float) else ("failed" if name in ms else "-") for name in names
        ) + " |")
    return out + [""]


def steps_table(rows: list[dict]) -> list[str]:
    by = {(r["part"], r["sequences"], r["block"], r["context"], r["spread"]): r for r in rows if "error" not in r}
    out = ["## Q7c's c16 steps: target and drafter together against the time on top of the startup table", "",
           "| step | shape | Q7c on top (ms) | model, batch first (target + drafter) | model, rows first | "
           "fastest of each part | saves a step | of the step's ms p50 |",
           "|---|---|---|---|---|---|---|---|"]
    empty = {part: timed(by[part, 16, 16, 64, False]).get(BASE) for part in ("target", "drafter")
             if (part, 16, 16, 64, False) in by}
    for key, (step, extra, whole) in STEPS.items():
        target, drafter = by.get(("target", *key)), by.get(("drafter", *key))
        if target is None:
            continue
        t, d = timed(target), timed(drafter) if drafter else {}
        base = (t.get(BASE) or 0) + (d.get(BASE) or 0)
        rows_first = (t.get(ROWS) or 0) + (d.get(ROWS) or 0)
        best = min(t.values()) + (min(d.values()) if d else 0)
        parts = f"{fmt(t.get(BASE), 2)} + {fmt(d.get(BASE), 2) if d else '-'}"
        out.append(
            f"| {step} | {key[0]} x {key[1]} @ {key[2]:,}{' spread' if key[3] else ''} | {extra} | {fmt(base, 2)} ({parts}) | "
            f"{fmt(rows_first, 2)} | {fmt(best, 2)} | {fmt(base - best, 2)} | "
            f"{100 * (base - best) / whole:.1f}% of {whole} |"
        )
    if empty:
        out += ["", "At an empty context (16 x 16 @ 64, what the startup table times): "
                + ", ".join(f"{part} {fmt(ms, 3)} ms" for part, ms in empty.items()) + "."]
    return out + [""]


def ncu_table(entries: list[dict]) -> list[str]:
    if not entries:
        return []
    out = ["## ncu: one layer's call (block_ncu.py)", "",
           "| part | layer | shape | launch | splits x row tiles | split us | reduce us | DRAM / KV | L2 to SM / KV | "
           "L2 hit % | achieved occupancy % | largest stalls |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in entries:
        where = e["step"]
        kv = where["kv_bytes"]
        dram = e.get("dram_read_bytes")
        l2 = e["l2_read_sectors"] * 32 if e.get("l2_read_sectors") is not None else None
        stalls = sorted(e.get("stalls", {}).items(), key=lambda kv_: -kv_[1])[:3]
        out.append(
            f"| {where['part']} | {where['layer']} | {where['shape']} | {where['config']} | "
            f"{where['splits']} x {where['row_tiles']} | {fmt(e.get('time_us'), 1)} | {fmt(e.get('reduce_us'), 1)} | "
            f"{fmt(dram / kv if dram else None)} | {fmt(l2 / kv if l2 else None)} | {fmt(e.get('l2_hit_pct'), 1)} | "
            f"{fmt(e.get('achieved_occ'), 1)} | " + ", ".join(f"{k} {v:.1f}" for k, v in stalls) + " |"
        )
    return out + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lines = [f"# Q7g tables: {args.run.name}", ""]
    block = args.run / "kbench" / "block.json"
    if block.exists():
        rows = json.loads(block.read_text())
        lines += steps_table(rows) + part_table(rows, "target") + part_table(rows, "drafter")
    kernels = args.run / "ncu" / "block_attention_kernels.json"
    if kernels.exists():
        lines += ncu_table(json.loads(kernels.read_text()))
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
