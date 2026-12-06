#!/usr/bin/env python3
"""Where a Qwen3.5-9B decode step goes, from nsys kernel summaries (Q0).

Phase 0's analyze_nsys.py sorts kernels by Llama's parts; this model also has
Gated DeltaNet layers, and its 4-bit GEMMs are Marlin's. Reads the
<label>_cuda_gpu_kern_sum.csv files `nsys stats` wrote next to each capture
and prints kernel time per decode step by part of the model.

  python breakdown_q35.py results/<run>/nsys [--steps 64] [--top 12]

--steps: decode steps in each capture (--profile-steps of vllm_offline_q35.py
and of nano_q35.py decode). --top N also lists each capture's N kernels with
the most time: nano_vllm's reference path is PyTorch operations, which the
parts below cannot tell apart by name.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

# First match wins.
PARTS = [
    ("W4A16 GEMM (Marlin)", r"marlin"),
    # nano_vllm's kernel for these checkpoints (kernels/csrc/w4a16_g32.cu), and its weights dequantized for cuBLAS.
    ("W4A16 GEMM (nano)", r"gemm_w4g32"),
    ("W4A16 dequantize (nano)", r"dequantize_w4g32"),
    # One cuBLAS GEMM per step over the 248,320 x 4096 head; the other BF16 GEMMs repeat per layer.
    ("lm_head", None),
    # nano_vllm's _gdn_decode_kernel is the whole step: convolution, gates, delta rule, output norm.
    ("GDN state update", r"gated_delta_rule|gdn_decode|delta_rule"),
    ("GDN conv, norm, gates", r"causal_conv1d|gdn_gated_rms_norm|gdn|mamba"),
    ("attention", r"flash_fwd|flash::|fmha|paged|attn"),
    ("attention QK norm, RoPE, cache write", r"qk_rmsnorm_rope|reshape_and_cache|rope|sigmoid_gate"),
    ("BF16 GEMM / GEMV", r"gemm|gemv|cublas|cutlass::kernel|dot_kernel|reduce_1block|splitkreduce"),
    ("RMSNorm + residual", r"rmsnorm|rms_norm|norm"),
    ("SiLU * up", r"act_and_mul|silu"),
    ("sampling", r"sample|argmax|gumbel|topk"),
    ("PyTorch elementwise, indexing, reductions, copies", r"at::native|elementwise|index|gather|scatter|copy"),
]


def part_of(name: str, instances: int, steps: int) -> str:
    lowered = name.lower()
    if (
        re.search(r"ampere_bf16_s16816gemm|sgemm|gemm", lowered) and instances == steps
        and "marlin" not in lowered and "w4g32" not in lowered
    ):
        return "lm_head"
    for part, pattern in PARTS:
        if pattern and re.search(pattern, lowered):
            return part
    return "other"


def breakdown(path: Path, steps: int) -> dict:
    parts: dict[str, dict] = {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    total_key = next(k for k in rows[0] if k.startswith("Total Time"))
    for row in rows:
        instances = int(row["Instances"])
        entry = parts.setdefault(part_of(row["Name"], instances, steps), {"ms": 0.0, "launches": 0.0})
        entry["ms"] += float(row[total_key]) / 1e6 / steps
        entry["launches"] += instances / steps
    total = sum(e["ms"] for e in parts.values())
    top = sorted(
        ({"name": row["Name"], "ms": float(row[total_key]) / 1e6 / steps, "launches": int(row["Instances"]) / steps}
         for row in rows),
        key=lambda kernel: -kernel["ms"],
    )
    return {"total_ms": total, "parts": dict(sorted(parts.items(), key=lambda kv: -kv[1]["ms"])), "top": top[:40]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("nsys_dir", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--top", type=int, default=0, help="also list each capture's N kernels with the most time")
    parser.add_argument("--out", type=Path, help="also write the numbers as JSON")
    args = parser.parse_args()

    results = {}
    for path in sorted(args.nsys_dir.glob("*_cuda_gpu_kern_sum.csv")):
        label = path.name.removesuffix("_cuda_gpu_kern_sum.csv")
        results[label] = breakdown(path, args.steps)
    names = []
    for result in results.values():
        names += [p for p in result["parts"] if p not in names]
    labels = list(results)
    print("| kernel time per step, ms (share) | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for name in names:
        cells = []
        for label in labels:
            entry = results[label]["parts"].get(name)
            cells.append(f"{entry['ms']:.2f} ({entry['ms'] / results[label]['total_ms'] * 100:.0f}%)" if entry else "-")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("| **total** | " + " | ".join(f"**{results[label]['total_ms']:.2f}**" for label in labels) + " |")
    print("| launches per step | " + " | ".join(
        f"{sum(e['launches'] for e in results[label]['parts'].values()):.0f}" for label in labels) + " |")
    for label in labels if args.top else ():
        print(f"\n{label}: kernels by time per step\n\n| ms | launches | kernel |\n|---|---|---|")
        for kernel in results[label]["top"][: args.top]:
            print(f"| {kernel['ms']:.3f} | {kernel['launches']:.0f} | {kernel['name'][:110]} |")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
