#!/usr/bin/env python3
"""Roofline bounds for Qwen3.5-9B decode on an A100 (Q0).

The model is a hybrid: 24 Gated DeltaNet layers (a fixed-size recurrent state
per sequence, read and written every step) and 8 full-attention layers (a KV
cache), each followed by a SwiGLU MLP. Bytes come from the shapes in the
checkpoint's config.json, so a bound counts what one decode step streams from
HBM: every linear weight once, lm_head once, each sequence's recurrent state
twice (read, write) and its KV cache once.

  python benchmarks/qwen35/roofline_qwen35.py                 # peak bandwidth
  python benchmarks/qwen35/roofline_qwen35.py --gbps 1300     # a measured one
  python benchmarks/qwen35/roofline_qwen35.py --out roofline.json > roofline.md
"""

from __future__ import annotations

import argparse
import json

QWEN35_9B = {
    "vocab": 248320,
    "hidden": 4096,
    "intermediate": 12288,
    "layers": 32,
    "full_attention_interval": 4,
    # full attention
    "heads": 16,
    "kv_heads": 4,
    "head_dim": 256,
    # Gated DeltaNet
    "linear_key_heads": 16,
    "linear_value_heads": 32,
    "linear_head_dim": 128,
    "conv_kernel": 4,
}

A100_40GB = {"hbm_GBps": 1555.0, "bf16_tflops": 312.0}
BATCHES = [1, 16, 64, 128, 256]

# Bits per weight of the quantized linears. cyankiwi: 4-bit symmetric, one
# 16-bit scale per 32 weights. QuantTrio (AutoAWQ): 4-bit, one 16-bit scale and
# one 4-bit zero point per 128 weights.
W4_BITS = {"g32_sym": 4 + 16 / 32, "g128_asym": 4 + 20 / 128}


def shapes(cfg: dict) -> dict:
    """Parameters of each group of linear weights, summed over the layers."""
    h, inter = cfg["hidden"], cfg["intermediate"]
    attn_layers = cfg["layers"] // cfg["full_attention_interval"]
    gdn_layers = cfg["layers"] - attn_layers
    key_dim = cfg["linear_key_heads"] * cfg["linear_head_dim"]
    value_dim = cfg["linear_value_heads"] * cfg["linear_head_dim"]
    q_dim = cfg["heads"] * cfg["head_dim"]
    kv_dim = cfg["kv_heads"] * cfg["head_dim"]
    gdn = h * (2 * key_dim + value_dim) + h * value_dim + value_dim * h  # in_proj_qkv, in_proj_z, out_proj
    gdn_gates = 2 * h * cfg["linear_value_heads"]  # in_proj_a, in_proj_b
    attn = h * 2 * q_dim + 2 * h * kv_dim + q_dim * h  # q_proj (query + gate), k, v, o
    mlp = 3 * h * inter
    return {
        "gdn_layers": gdn_layers,
        "attn_layers": attn_layers,
        "gdn_proj": gdn_layers * gdn,
        "gdn_gates": gdn_layers * gdn_gates,
        "attn_proj": attn_layers * attn,
        "mlp": cfg["layers"] * mlp,
        "mlp_first_layer": mlp,
        "lm_head": cfg["vocab"] * h,
        "embed": cfg["vocab"] * h,
        # Per sequence.
        "state_bytes": gdn_layers * cfg["linear_value_heads"] * cfg["linear_head_dim"] ** 2 * 4,  # fp32
        "conv_bytes": gdn_layers * (2 * key_dim + value_dim) * (cfg["conv_kernel"] - 1) * 2,
        "kv_bytes_per_token": attn_layers * 2 * kv_dim * 2,  # K and V, bf16
        "attn_flops_per_query_key": 4 * attn_layers * cfg["heads"] * cfg["head_dim"],
    }


def weight_bytes(s: dict, variant: str) -> dict:
    """Bytes of each weight group one decode step reads."""
    bf16 = {k: s[k] * 2 for k in ("gdn_proj", "gdn_gates", "attn_proj", "mlp", "lm_head")}
    if variant == "bf16":
        return bf16
    if variant == "w4_all_g32":  # cyankiwi: everything but the gates and lm_head
        bits = W4_BITS["g32_sym"] / 8
        return {**bf16, "gdn_proj": s["gdn_proj"] * bits, "attn_proj": s["attn_proj"] * bits, "mlp": s["mlp"] * bits}
    if variant == "w4_mlp_g128":  # QuantTrio: the MLPs of layers 1..31 only
        bits = W4_BITS["g128_asym"] / 8
        return {**bf16, "mlp": s["mlp_first_layer"] * 2 + (s["mlp"] - s["mlp_first_layer"]) * bits}
    raise ValueError(variant)


def step_bound(s: dict, weights: dict, batch: int, ctx: int, gbps: float, tflops: float) -> dict:
    state = batch * 2 * s["state_bytes"]  # read and write
    kv = batch * ctx * s["kv_bytes_per_token"]
    total = sum(weights.values()) + state + kv
    matmul_params = s["gdn_proj"] + s["gdn_gates"] + s["attn_proj"] + s["mlp"] + s["lm_head"]
    flops = batch * (2 * matmul_params + s["attn_flops_per_query_key"] * ctx)
    t_mem, t_compute = total / (gbps * 1e9), flops / (tflops * 1e12)
    return {
        "batch": batch,
        "ctx": ctx,
        "weights_GB": sum(weights.values()) / 1e9,
        "state_GB": state / 1e9,
        "kv_GB": kv / 1e9,
        "ms_memory": t_mem * 1e3,
        "ms_compute": t_compute * 1e3,
        "ms_per_step": max(t_mem, t_compute) * 1e3,
        "tok_per_s": batch / max(t_mem, t_compute),
        "bound": "memory" if t_mem >= t_compute else "compute",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gbps", type=float, default=A100_40GB["hbm_GBps"])
    parser.add_argument("--tflops", type=float, default=A100_40GB["bf16_tflops"])
    parser.add_argument("--ctx", type=int, default=1024)
    parser.add_argument("--out", help="also write the numbers as JSON")
    args = parser.parse_args()

    s = shapes(QWEN35_9B)
    linear = s["gdn_proj"] + s["gdn_gates"] + s["attn_proj"] + s["mlp"]
    result = {"shapes": s, "gbps": args.gbps, "tflops": args.tflops, "variants": {}}
    print("# Qwen3.5-9B decode roofline, A100 40GB\n")
    print(f"HBM {args.gbps:.0f} GB/s, {args.tflops:.0f} BF16 TFLOPs, context {args.ctx} tokens.\n")
    print("| quantity | value |\n|---|---|")
    print(f"| linear parameters | {linear / 1e9:.2f} B ({s['gdn_layers']} GDN + {s['attn_layers']} attention layers) |")
    print(f"| lm_head | {s['lm_head'] / 1e9:.2f} B = {s['lm_head'] * 2 / 1e9:.2f} GB in BF16 |")
    print(f"| recurrent state per sequence | {s['state_bytes'] / 2**20:.0f} MiB (fp32) |")
    print(f"| conv state per sequence | {s['conv_bytes'] / 2**20:.2f} MiB (bf16) |")
    print(f"| KV per token | {s['kv_bytes_per_token'] / 1024:.0f} KiB (bf16) |")
    for variant in ("bf16", "w4_all_g32", "w4_mlp_g128"):
        weights = weight_bytes(s, variant)
        rows = [step_bound(s, weights, b, args.ctx, args.gbps, args.tflops) for b in BATCHES]
        result["variants"][variant] = {"weight_bytes": weights, "steps": rows}
        parts = ", ".join(f"{k} {v / 1e9:.2f}" for k, v in weights.items())
        print(f"\n## {variant}\n\nWeights per step (GB): {parts}.\n")
        print("| batch | weights GB | state GB | KV GB | memory ms | compute ms | floor ms | tok/s | bound |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(
                f"| {r['batch']} | {r['weights_GB']:.2f} | {r['state_GB']:.2f} | {r['kv_GB']:.2f} | "
                f"{r['ms_memory']:.2f} | {r['ms_compute']:.2f} | {r['ms_per_step']:.2f} | "
                f"{r['tok_per_s']:.0f} | {r['bound']} |"
            )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
