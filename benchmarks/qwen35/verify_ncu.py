#!/usr/bin/env python3
"""What holds the Gated DeltaNet verify and commit kernels back at many sequences: ncu's counters per launch.

    ncu --set full ... kbench_qwen35.py verify_profile --out plan.json   (run_qwen35.sh: Q35_NCU_TARGET=verify)
    ncu --import gdn_verify.ncu-rep --csv --page raw > gdn_verify_raw.csv
    python verify_ncu.py gdn_verify_raw.csv plan.json --out gdn_verify.json > gdn_verify.md

verify_profile ran one layer's verify, then its commit, for each step shape
(n sequences, blocks of Q tokens) with the kernels the model picks there, and
its plan lists each call's kernels in launch order; ncu's rows come in the
same order. For each launch: its time; the state bytes its call has to move
(verify reads the n states, commit reads and writes them) and the rate that
makes against the A100's 1,555 GB/s; what ncu counted at DRAM; occupancy,
theoretical and achieved, and the limit that binds it; registers and
local-memory (spilled) instructions; the grid in waves; how busy the issue
slots were; the warp stall reasons. Every metric gemm_ncu.KEEP matches is
kept in the JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gemm_ncu import COLUMNS, fmt, read_rows

A100_BANDWIDTH_GBS = 1555.0
VERIFY_COLUMNS = {
    **COLUMNS,
    "theoretical_occ": ["sm__maximum_warps_per_active_cycle_pct"],
    "limit_registers": ["launch__occupancy_limit_registers"],
    "limit_shared_mem": ["launch__occupancy_limit_shared_mem"],
    "limit_warps": ["launch__occupancy_limit_warps"],
    "limit_blocks": ["launch__occupancy_limit_blocks"],
    "block_size": ["launch__block_size"],
    "waves": ["launch__waves_per_multiprocessor"],
    "local_ld": ["smsp__sass_inst_executed_op_local_ld.sum", "sm__sass_inst_executed_op_local_ld.sum"],
    "local_st": ["smsp__sass_inst_executed_op_local_st.sum", "sm__sass_inst_executed_op_local_st.sum"],
    "dram_read_bytes": ["dram__bytes_read.sum"],
    "dram_write_bytes": ["dram__bytes_write.sum"],
}
LIMITS = ("registers", "shared_mem", "warps", "blocks")


def label(rows: list[dict], plan: list[dict]) -> list[dict | None]:
    """Each row's step of the plan and kernel, walking both in order; a row
    whose kernel is not the next one expected gets None."""
    expected = [(step, kernel) for step in plan for kernel in step["kernels"]]
    out, i = [], 0
    for row in rows:
        if i < len(expected) and expected[i][1] in row["name"]:
            step, kernel = expected[i]
            out.append({**step, "kernel": kernel, "first_of_call": kernel == step["kernels"][0]})
            i += 1
        else:
            out.append(None)
    return out


def binding_limit(row: dict) -> str:
    """The occupancy limit that binds (fewest blocks an SM), e.g. "registers (2)"."""
    limits = {name: row.get(f"limit_{name}") for name in LIMITS if row.get(f"limit_{name}") is not None}
    if not limits:
        return "-"
    name = min(limits, key=limits.get)
    return f"{name.replace('_', ' ')} ({limits[name]:.0f})"


def table(rows: list[dict], labels: list[dict | None]) -> list[str]:
    out = [
        "| # | step | call | build | kernel | us | state MB | state GB/s | of 1,555 | DRAM read + write MB | DRAM % | "
        "occupancy: theoretical / achieved % | limited by | registers | local ld / st | grid | waves | issue % |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row, where in zip(rows, labels):
        if where is None:
            out.append(f"| {row['id']} | (not in the plan) | | | {row['name'][:40]} | {fmt(row.get('time_us'))} |" + " |" * 12)
            continue
        us = row.get("time_us")
        # The call's state bytes go to its first kernel (the gated norm and the convolution shift move none of them).
        state = where["state_bytes"] if where["first_of_call"] else None
        rate = state / us * 1e-3 if state and us else None
        dram = (row.get("dram_read_bytes") or 0) + (row.get("dram_write_bytes") or 0)
        out.append(
            f"| {row['id']} | {where['shape']} | {where['call']} | {where['build']} | {where['kernel']} | {fmt(us)} | "
            f"{fmt(state / 1e6 if state else None)} | {fmt(rate, 0)} | "
            f"{f'{100 * rate / A100_BANDWIDTH_GBS:.0f}%' if rate else '-'} | {fmt(dram / 1e6 if dram else None)} | "
            f"{fmt(row.get('dram_pct'))} | {fmt(row.get('theoretical_occ'))} / {fmt(row.get('achieved_occ'))} | "
            f"{binding_limit(row)} | {fmt(row.get('regs'), 0)} | {fmt(row.get('local_ld'), 0)} / {fmt(row.get('local_st'), 0)} | "
            f"{fmt(row.get('grid'), 0)} | {fmt(row.get('waves'), 2)} | {fmt(row.get('issue_pct'))} |"
        )
    out += ["", "Warp stalls: cycles a warp waits per instruction issued, the six largest (WarpStateStats); "
            "then the share of sampled program counters by stall reason, the six largest (SourceCounters).", "",
            "| # | step | call | kernel | per issued instruction | sampled |", "|---|---|---|---|---|---|"]
    for row, where in zip(rows, labels):
        stalls = sorted(row["stalls"].items(), key=lambda kv: -kv[1])[:6]
        total = sum(row["sampled"].values())
        sampled = sorted(row["sampled"].items(), key=lambda kv: -kv[1])[:6]
        step = f"{where['shape']} | {where['call']} | {where['kernel']}" if where else f"- | - | {row['name'][:40]}"
        out.append(
            f"| {row['id']} | {step} | " + ", ".join(f"{key} {value:.2f}" for key, value in stalls)
            + " | " + (", ".join(f"{key} {100 * value / total:.0f}%" for key, value in sampled) if total else "-") + " |"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.raw_csv, VERIFY_COLUMNS)
    plan = json.loads(args.plan.read_text())
    labels = label(rows, plan)
    print("## The Gated DeltaNet verify and commit kernels under ncu", "")
    print("One layer's call of each, at the step shapes below (sequences x block), with the kernels the model picks "
          "there; every token of a block committed. State MB: what the call has to move (verify reads each "
          "sequence's 2 MiB fp32 state, commit reads and writes it).", "")
    print("\n".join(table(rows, labels)))
    if args.out:
        args.out.write_text(json.dumps([{**row, "step": where} for row, where in zip(rows, labels)], indent=2))


if __name__ == "__main__":
    main()
