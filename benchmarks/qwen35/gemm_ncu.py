#!/usr/bin/env python3
"""What holds the 4-bit products of a prefill-sized step back: ncu's counters per kernel.

    ncu --set full ... kbench_qwen35.py gemm_profile --out plan.json   (run_qwen35.sh: Q35_NCU_TARGET=gemm)
    ncu --import gemm.ncu-rep --csv --page raw > gemm_raw.csv
    python gemm_ncu.py gemm_raw.csv plan.json --out gemm.json > gemm.md

The rows come in launch order and gemm_profile's plan says which path made
which launches (gemm_w4g32 in launches of up to 512 rows, gemm_w4g32_large,
the dequantize kernel, cuBLAS's kernels). For each kernel: its time; how busy
the tensor pipe, the issue slots and the shared memory pipe were; shared
memory wavefronts against the requests that made them (bank conflicts); the
warp stall reasons, as cycles a warp waits per instruction issued (the
WarpStateStats section) and as sampled program counters (SourceCounters);
occupancy and registers. Every metric the patterns below match is kept in the
JSON, so a counter missing from the table can still be read there.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

UNIT_SCALE = {  # to microseconds; other units are kept as ncu writes them
    "nsecond": 1e-3, "ns": 1e-3, "usecond": 1.0, "us": 1.0, "msecond": 1e3, "ms": 1e3, "second": 1e6, "s": 1e6,
}
COLUMNS = {  # key: candidate metric names, first present wins
    "time_us": ["gpu__time_duration.sum"],
    "tensor_pct": [
        "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
        "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active",
    ],
    "issue_pct": ["smsp__issue_active.avg.pct_of_peak_sustained_active", "sm__inst_issued.avg.pct_of_peak_sustained_active"],
    "ipc": ["sm__inst_executed.avg.per_cycle_active", "smsp__inst_executed.avg.per_cycle_active"],
    "lsu_pct": ["sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active"],
    "l1_pct": ["l1tex__throughput.avg.pct_of_peak_sustained_active"],
    "shared_ld_wavefronts": ["l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"],
    "shared_st_wavefronts": ["l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum"],
    "shared_ld_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"],
    "shared_st_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"],
    "shared_ld_requests": ["smsp__inst_executed_op_shared_ld.sum", "sm__sass_inst_executed_op_shared_ld.sum"],
    "shared_st_requests": ["smsp__inst_executed_op_shared_st.sum", "sm__sass_inst_executed_op_shared_st.sum"],
    "ldsm_requests": ["smsp__inst_executed_op_ldsm.sum", "sm__sass_inst_executed_op_ldsm.sum"],
    "dram_pct": ["dram__throughput.avg.pct_of_peak_sustained_elapsed", "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"],
    "achieved_occ": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "regs": ["launch__registers_per_thread"],
    "grid": ["launch__grid_size"],
    "smem_per_block": ["launch__shared_mem_per_block_dynamic"],
}
STALL = re.compile(r"smsp__average_warps?_(?:latency_)?issue_stalled_(\w+?)(?:_per_issue_active)?\.ratio$")
SAMPLED = re.compile(r"smsp__pcsamp_warps_issue_stalled_(\w+)$")
KEEP = re.compile(r"(stall|pcsamp|shared|ldsm|bank|tensor|pipe_|issue|wavefront|throughput|warps_active|registers)")


def number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except (AttributeError, ValueError):
        return None


BYTE_SCALE = {"byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12}


def read_rows(path: Path, columns: dict[str, list[str]] | None = None) -> list[dict]:
    """ncu's raw page, a dict per profiled launch: ``columns`` (default
    COLUMNS) by key, times in us and byte counts (keys ending in _bytes) in
    bytes, plus the stall reasons and the metrics KEEP matches."""
    lines = path.read_text(errors="replace").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
    reader = csv.reader(lines[start:])
    header, units = next(reader), next(reader)
    rows = []
    for values in reader:
        if len(values) != len(header):
            continue
        row = {"id": values[header.index("ID")], "name": values[header.index("Kernel Name")]}
        for key, candidates in (columns or COLUMNS).items():
            for metric in candidates:
                if metric in header:
                    i = header.index(metric)
                    value = number(values[i])
                    if value is not None and key == "time_us":
                        value *= UNIT_SCALE.get(units[i], 1.0)
                    elif value is not None and key.endswith("_bytes"):
                        value *= BYTE_SCALE.get(units[i], 1.0)
                    row[key] = value
                    break
        row["stalls"], row["sampled"], row["metrics"] = {}, {}, {}
        for i, column in enumerate(header):
            value = number(values[i])
            if value is None:
                continue
            if match := STALL.match(column):
                row["stalls"][match.group(1)] = value
            elif match := SAMPLED.match(column):
                row["sampled"][match.group(1)] = value
            if KEEP.search(column):
                row["metrics"][column] = value
        rows.append(row)
    return rows


def family(name: str) -> str:
    if "w4g32_large" in name:
        return "large"
    if "gemm_w4g32" in name:
        return "gemm_w4g32"
    if "dequantize_w4g32" in name:
        return "dequantize"
    return "other"


def label(rows: list[dict], plan: list[dict]) -> list[str]:
    """Each row's step of the plan, walking both in order: a step with a
    known launch count takes that many rows of its kernel; cuBLAS's step
    (no count) takes the kernels up to the next of ours."""
    labels, i = [], 0
    for step in plan:
        name = f"{step['shape']}: {step['impl']}"
        impl = step["impl"]
        want = "large" if impl.startswith("large") else {"gemm_w4g32": "gemm_w4g32", "dequantize": "dequantize"}.get(impl)
        if want is None:
            while i < len(rows) and family(rows[i]["name"]) == "other":
                labels.append(name)
                i += 1
            continue
        for _ in range(step["launches"]):
            if i < len(rows) and family(rows[i]["name"]) == want:
                labels.append(name)
                i += 1
            else:
                labels.append(f"{name} (expected, not found)")
                break
    labels += ["(not in the plan)"] * (len(rows) - len(labels))
    return labels[: len(rows)]


def fmt(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def ratio(a, b) -> str:
    return "-" if not a or not b else f"{a / b:.2f}"


def table(rows: list[dict], labels: list[str]) -> list[str]:
    out = [
        "| # | path | kernel | us | tensor pipe % | issue % | IPC | LSU pipe % | L1/shared % | DRAM % | "
        "achieved occupancy % | registers |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row, name in zip(rows, labels):
        out.append(
            f"| {row['id']} | {name} | {family(row['name'])} | {fmt(row.get('time_us'))} | {fmt(row.get('tensor_pct'))} | "
            f"{fmt(row.get('issue_pct'))} | {fmt(row.get('ipc'), 2)} | {fmt(row.get('lsu_pct'))} | {fmt(row.get('l1_pct'))} | "
            f"{fmt(row.get('dram_pct'))} | {fmt(row.get('achieved_occ'))} | {fmt(row.get('regs'), 0)} |"
        )
    out += [
        "",
        "Shared memory: wavefronts per request (1.00: no bank conflict; ldmatrix x4 takes 4) and the conflicts ncu counts.",
        "",
        "| # | path | ld requests | ld wavefronts | per request | ld conflicts | st requests | st wavefronts | per request | "
        "st conflicts | ldmatrix requests |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row, name in zip(rows, labels):
        if family(row["name"]) == "other":
            continue
        out.append(
            f"| {row['id']} | {name} | {fmt(row.get('shared_ld_requests'), 0)} | {fmt(row.get('shared_ld_wavefronts'), 0)} | "
            f"{ratio(row.get('shared_ld_wavefronts'), row.get('shared_ld_requests'))} | {fmt(row.get('shared_ld_conflicts'), 0)} | "
            f"{fmt(row.get('shared_st_requests'), 0)} | {fmt(row.get('shared_st_wavefronts'), 0)} | "
            f"{ratio(row.get('shared_st_wavefronts'), row.get('shared_st_requests'))} | {fmt(row.get('shared_st_conflicts'), 0)} | "
            f"{fmt(row.get('ldsm_requests'), 0)} |"
        )
    out += ["", "Warp stalls: cycles a warp waits per instruction issued, the six largest (WarpStateStats); "
            "then the share of sampled program counters by stall reason, the six largest (SourceCounters).", ""]
    out += ["| # | path | per issued instruction | sampled |", "|---|---|---|---|"]
    for row, name in zip(rows, labels):
        stalls = sorted(row["stalls"].items(), key=lambda kv: -kv[1])[:6]
        total = sum(row["sampled"].values())
        sampled = sorted(row["sampled"].items(), key=lambda kv: -kv[1])[:6]
        out.append(
            f"| {row['id']} | {name} | " + ", ".join(f"{key} {value:.2f}" for key, value in stalls)
            + " | " + (", ".join(f"{key} {100 * value / total:.0f}%" for key, value in sampled) if total else "-") + " |"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.raw_csv)
    plan = json.loads(args.plan.read_text())
    labels = label(rows, plan)
    print("## The 4-bit products under ncu", "")
    print(f"{plan[0]['rows'] if plan else '?'} rows; one launch of each path (gemm_w4g32: as many as the rows take).", "")
    print("\n".join(table(rows, labels)))
    if args.out:
        args.out.write_text(json.dumps([{**row, "path": name} for row, name in zip(rows, labels)], indent=2))


if __name__ == "__main__":
    main()
