#!/usr/bin/env python3
"""How often a speculative step's block attention reads its KV: ncu's counters per launch.

    ncu --set full ... kbench_qwen35.py block_profile --out plan.json   (run_qwen35.sh: Q35_NCU_TARGET=block)
    ncu --import block_attention.ncu-rep --csv --page raw > block_attention_raw.csv
    python block_ncu.py block_attention_raw.csv plan.json --out block_attention.json > block_attention.md

block_profile ran one layer's block attention for each part (the target's
verify layer, the drafter's sliding and full layers), shape and launch,
and its plan lists each call's kernels in launch order; ncu's rows come in
the same order. For each call: the KV bytes it has to read once (each
sequence's context, or its window's part), what ncu counted read from DRAM
and that over the KV bytes (above 1: the same KV read again, the L2 cache
having let it go), what the SMs read from the L2 (row tiles each read their
slice, so about the KV bytes times the row tiles) and the L2 hit rate, the
time of the split kernel and of the reduce kernel after it, occupancy, the
grid in waves, registers and spilled loads / stores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gemm_ncu import COLUMNS, fmt, read_rows
from verify_ncu import LIMITS, binding_limit, label

BLOCK_COLUMNS = {
    **COLUMNS,
    "theoretical_occ": ["sm__maximum_warps_per_active_cycle_pct"],
    **{f"limit_{name}": [f"launch__occupancy_limit_{name}"] for name in LIMITS},
    "waves": ["launch__waves_per_multiprocessor"],
    "local_ld": ["smsp__sass_inst_executed_op_local_ld.sum", "sm__sass_inst_executed_op_local_ld.sum"],
    "local_st": ["smsp__sass_inst_executed_op_local_st.sum", "sm__sass_inst_executed_op_local_st.sum"],
    "dram_read_bytes": ["dram__bytes_read.sum"],
    "l2_hit_pct": ["lts__t_sector_hit_rate.pct"],
    "l2_read_sectors": ["lts__t_sectors_srcunit_tex_op_read.sum", "lts__t_sectors_op_read.sum"],
}
SECTOR = 32


def calls(rows: list[dict], labels: list[dict | None]) -> list[dict]:
    """One entry per call of the plan: its split kernel's counters, plus the reduce kernel's time."""
    out = []
    for row, where in zip(rows, labels):
        if where is None:
            continue
        if where["first_of_call"]:
            out.append({"where": where, "split": row, "reduce_us": None})
        elif out:
            out[-1]["reduce_us"] = row.get("time_us")
    return out


def table(entries: list[dict]) -> list[str]:
    out = [
        "| part | layer | shape | launch | splits x row tiles | programs | KV MB | DRAM read MB | DRAM / KV | "
        "L2 to SM MB | L2 / KV | L2 hit % | split us | reduce us | KV GB/s | occupancy: theoretical / achieved % | "
        "limited by | waves | registers | local ld / st |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in entries:
        where, row = entry["where"], entry["split"]
        kv = where["kv_bytes"]
        dram = row.get("dram_read_bytes")
        l2 = row["l2_read_sectors"] * SECTOR if row.get("l2_read_sectors") is not None else None
        us = (row.get("time_us") or 0) + (entry["reduce_us"] or 0)
        out.append(
            f"| {where['part']} | {where['layer']} | {where['shape']} | {where['config']} | "
            f"{where['splits']} x {where['row_tiles']} | {where['programs']} | {fmt(kv / 1e6)} | "
            f"{fmt(dram / 1e6 if dram else None)} | {fmt(dram / kv if dram else None, 2)} | "
            f"{fmt(l2 / 1e6 if l2 else None)} | {fmt(l2 / kv if l2 else None, 2)} | {fmt(row.get('l2_hit_pct'))} | "
            f"{fmt(row.get('time_us'))} | {fmt(entry['reduce_us'])} | {fmt(kv / us * 1e-3 if us else None, 0)} | "
            f"{fmt(row.get('theoretical_occ'))} / {fmt(row.get('achieved_occ'))} | {binding_limit(row)} | "
            f"{fmt(row.get('waves'), 2)} | {fmt(row.get('regs'), 0)} | "
            f"{fmt(row.get('local_ld'), 0)} / {fmt(row.get('local_st'), 0)} |"
        )
    out += ["", "Warp stalls of the split kernel: cycles a warp waits per instruction issued, the six largest.", "",
            "| part | layer | shape | launch | stalls |", "|---|---|---|---|---|"]
    for entry in entries:
        where, row = entry["where"], entry["split"]
        stalls = sorted(row["stalls"].items(), key=lambda kv: -kv[1])[:6]
        out.append(f"| {where['part']} | {where['layer']} | {where['shape']} | {where['config']} | "
                   + ", ".join(f"{key} {value:.2f}" for key, value in stalls) + " |")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.raw_csv, BLOCK_COLUMNS)
    plan = json.loads(args.plan.read_text())
    entries = calls(rows, label(rows, plan))
    print("## The block attention of a speculative step under ncu", "")
    print("One layer's call at each shape (sequences x block @ context) and launch (config/order: batch is the grid "
          "as it has always launched, rows is rows_first). KV MB: what the call has to read once. DRAM / KV above 1: "
          "KV read from memory again. L2 / KV: what the SMs read from the L2, about the row tiles.", "")
    print("\n".join(table(entries)))
    if args.out:
        args.out.write_text(json.dumps(
            [{**entry["split"], "reduce_us": entry["reduce_us"], "step": entry["where"]} for entry in entries], indent=2
        ))


if __name__ == "__main__":
    main()
