#!/usr/bin/env python3
"""Sweep launch settings of the Phase 1 Triton kernels on the GPU.

For each kernel and shape, times every config with kbench's CUDA-graph
timer (inputs rotated past L2) and reports the fastest next to the config
the code currently picks for that shape on this GPU (its profile's
decode_config(B) and split count, prefill_config, gemv_config,
CUDA_GEMV_CONFIG, tiled_launch_config). Configs that fail to compile or run
(e.g. too much shared memory) are recorded and skipped.

  python tune.py --out results/tune                  # all kernels
  python tune.py --kernels gemv --out results/tune   # decode, decode_fp8, prefill, gemv, cuda_gemv, w4a16, w4a16_tiled, w4a16_large
"""

from __future__ import annotations

import argparse
import functools
import importlib
import itertools
import json
from pathlib import Path

import torch

from kbench import SCALE, _paged_inputs, copies_for, randn, time_us  # noqa: E402  (puts the repo on sys.path)
# import_module, not `from ...kernels import linear`: the package re-exports
# the linear() function under the submodule's name.
linear_mod = importlib.import_module("src.serving.nano_vllm.kernels.linear")
attention = importlib.import_module("src.serving.nano_vllm.kernels.paged_attention")
block_attention = importlib.import_module("src.serving.nano_vllm.kernels.block_attention")
fp8 = importlib.import_module("src.serving.nano_vllm.kernels.fp8")
device_mod = importlib.import_module("src.serving.nano_vllm.kernels.device")
cuda_ext = importlib.import_module("src.serving.nano_vllm.kernels.cuda_ext")
KV_HEADS = 8  # _paged_inputs' cache, Llama 3.1 8B's


@functools.lru_cache(maxsize=None)
def gpu() -> dict:
    """What the launch tables depend on, of device 0."""
    props = torch.cuda.get_device_properties(0)
    return {
        "l2_bytes": getattr(props, "L2_cache_size", 40 * 1024**2),
        "sms": props.multi_processor_count,
        "smem": cuda_ext.max_smem_per_block(0),
        "profile": device_mod.device_profile(0),
    }


def memo_inputs(build, key=lambda shape: shape):
    """``build(shape, copy)``, kept for the latest ``key(shape)`` only: the
    inputs a config is timed on do not depend on the config."""
    state = {"key": None, "items": {}}

    def get(shape, copy):
        name = json.dumps(key(shape), sort_keys=True)
        if state["key"] != name:
            state["key"], state["items"] = name, {}
        if copy not in state["items"]:
            state["items"][copy] = build(shape, copy)
        return state["items"][copy]

    return get


def timed(make_call, input_bytes: int) -> float:
    copies = copies_for(input_bytes, gpu()["l2_bytes"])
    fns = [make_call(copy) for copy in range(copies)]
    us, mode, _ = time_us(fns)
    if mode != "graph":
        raise RuntimeError(f"not capturable: {mode}")
    return us


def sweep(name, shapes, configs, make_call, input_bytes, default):
    """``configs`` and ``default`` (the current config) may be functions of
    the shape; ``make_call(shape, config, copy)`` builds the call on the
    copy-th set of inputs."""
    rows = []
    for shape in shapes:
        current = default(shape) if callable(default) else default
        candidates = configs(shape) if callable(configs) else configs
        results = []
        for config in candidates + ([current] if current not in candidates else []):
            try:
                us = timed(lambda copy: make_call(shape, config, copy), input_bytes(shape))
                results.append({"config": config, "us": us})
            except Exception as e:  # compile or launch failure for this config
                results.append({"config": config, "error": f"{type(e).__name__}: {str(e)[:120]}"})
            torch.cuda.empty_cache()
        ok = [r for r in results if "us" in r]
        best = min(ok, key=lambda r: r["us"]) if ok else None
        base = next((r for r in ok if r["config"] == current), None)
        row = {
            "kernel": name,
            "shape": shape,
            "best": best,
            "default": base,
            "speedup_vs_default": base["us"] / best["us"] if best and base else None,
            "all": results,
        }
        # Every config's time goes into the log too, so a later crash loses nothing.
        compact = {**{k: v for k, v in row.items() if k != "all"},
                   "all": [[r["config"], round(r["us"], 2)] for r in ok]}
        print("TUNE " + json.dumps(compact), flush=True)
        rows.append(row)
    return rows


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, values)) for values in itertools.product(*axes.values())]


def tune_decode():
    shapes = [
        {"B": b, "ctx": c}
        for b, c in ((1, 1024), (1, 4096), (16, 1024), (32, 1024), (64, 1024), (64, 4096), (128, 1024), (256, 512))
    ]
    launches = grid(block_n=[32, 64, 128], num_warps=[4, 8], num_stages=[1, 2, 3])
    device = torch.device("cuda", 0)

    def splits(shape):  # the split count the code picks, half and twice it
        current = attention.decode_num_splits(shape["B"], KV_HEADS, device)
        return sorted({max(1, current // 2), current, min(attention.MAX_DECODE_SPLITS, 2 * current)})

    def configs(shape):
        return [{**launch, "num_splits": s} for launch in launches for s in splits(shape)]

    def current(shape):
        return {
            **attention.decode_config(shape["B"], profile=gpu()["profile"]),
            "num_splits": attention.decode_num_splits(shape["B"], KV_HEADS, device),
        }

    inputs = memo_inputs(lambda shape, copy: _paged_inputs(shape["B"], shape["ctx"], [1] * shape["B"], "cuda"))

    def make_call(shape, config, copy):
        i = inputs(shape, copy)
        launch = {k: v for k, v in config.items() if k != "num_splits"}
        return lambda: attention.paged_decode_attention(
            i["q"], i["k_cache"], i["v_cache"], i["tables"], i["context_lens"], SCALE,
            use_triton=True, num_splits=config["num_splits"], config=launch,
        )

    def input_bytes(shape):
        return 2 * 2 * shape["B"] * shape["ctx"] * 8 * 128

    return sweep("decode", shapes, configs, make_call, input_bytes, current)


def tune_decode_fp8():
    """The decode kernel on an fp8 cache: half the bytes per tile, plus the
    integer decode, so the bf16 tiers need not be the best here."""
    shapes = [
        {"B": b, "ctx": c}
        for b, c in ((1, 1024), (1, 4096), (16, 1024), (16, 4096), (64, 1024), (64, 4096), (128, 1024))
    ]
    configs = grid(block_n=[32, 64, 128, 256], num_warps=[4, 8], num_stages=[1, 2, 3, 4])

    def make_call(shape, config, copy):
        i = _paged_inputs(shape["B"], shape["ctx"], [1] * shape["B"], "cuda")
        k, k_scales = fp8.fp8_quantize_reference(i["k_cache"])
        v, v_scales = fp8.fp8_quantize_reference(i["v_cache"])
        del i["k_cache"], i["v_cache"]
        return lambda: attention.paged_decode_attention(
            i["q"], k, v, i["tables"], i["context_lens"], SCALE, use_triton=True, config=config,
            key_scales=k_scales, value_scales=v_scales,
        )

    def input_bytes(shape):
        return 2 * shape["B"] * shape["ctx"] * 8 * (128 + 4)

    return sweep(
        "decode_fp8", shapes, configs, make_call, input_bytes,
        lambda s: attention.decode_config(s["B"], kv_fp8=True, profile=gpu()["profile"]),
    )


def tune_prefill():
    shapes = [{"seqs": n, "qlen": q} for n, q in ((1, 1024), (1, 4096), (4, 1024))]
    configs = grid(block_m=[64, 128], block_n=[32, 64, 128], num_warps=[4, 8], num_stages=[2, 3])

    def make_call(shape, config, copy):
        lens = [shape["qlen"]] * shape["seqs"]
        i = _paged_inputs(shape["seqs"], shape["qlen"], lens, "cuda")
        return lambda: attention.paged_prefill_attention(
            i["q"], i["k_cache"], i["v_cache"], i["tables"], i["cu_seqlens"], i["context_lens"],
            lens, lens, SCALE, use_triton=True, config=config,
        )

    def input_bytes(shape):
        return 3 * 2 * shape["seqs"] * shape["qlen"] * 32 * 128

    return sweep("prefill", shapes, configs, make_call, input_bytes, attention.prefill_config(gpu()["profile"]))


def tune_block():
    """The block kernel on a speculative step's verify rows (Q = 10): rows
    per program (block_r), launch settings, and the decode kernel's split
    count halved splits_shift times."""
    shapes = [
        {"B": b, "Q": 10, "ctx": c}
        for b, c in ((1, 256), (1, 1024), (1, 4096), (4, 1024), (4, 4096), (16, 256), (16, 1024),
                     (16, 4096), (64, 256), (64, 1024), (64, 4096))
    ]
    launches = [(64, 8, 1), (64, 4, 2), (32, 4, 2)]
    configs = [
        {"block_n": n, "num_warps": w, "num_stages": st, "block_r": r, "splits_shift": shift}
        for r in (16, 64) for n, w, st in launches for shift in (0, 1, 2)
    ]

    def current(shape):
        return {"block_r": 64, "splits_shift": 0, **block_attention.block_config(shape["B"], gpu()["profile"])}

    def make_call(shape, config, copy):
        i = _paged_inputs(shape["B"], shape["ctx"], [shape["Q"]] * shape["B"], "cuda")
        return lambda: block_attention.paged_block_attention(
            i["q"], i["k_cache"], i["v_cache"], i["tables"], i["context_lens"], None, shape["Q"],
            SCALE, True, use_triton=True, config=config,
        )

    def input_bytes(shape):
        return 2 * 2 * shape["B"] * shape["ctx"] * 8 * 128

    return sweep("block", shapes, configs, make_call, input_bytes, current)


def tune_gemv():
    shapes = [
        {"layer": layer, "N": n, "K": k}
        for layer, (n, k) in {
            "qkv": (6144, 4096), "o_proj": (4096, 4096), "gate_up": (28672, 4096),
            "down": (4096, 14336), "lm_head": (128256, 4096),
        }.items()
    ]
    configs = grid(block_n=[32, 64, 128], block_k=[128, 256, 512], num_warps=[4, 8], num_stages=[2, 3, 4])

    def make_call(shape, config, copy):
        x = randn(1, shape["K"], device="cuda")
        w = randn(shape["N"], shape["K"], device="cuda", scale=shape["K"] ** -0.5)
        return lambda: linear_mod.linear(x, w, backend="triton", config=config)

    def input_bytes(shape):
        return 2 * shape["N"] * shape["K"]

    return sweep("gemv", shapes, configs, make_call, input_bytes, linear_mod.gemv_config(gpu()["profile"]))


def tune_cuda_gemv():
    if linear_mod.load_cuda_extension() is None:
        raise RuntimeError("the CUDA GEMV did not build")
    shapes = [
        {"layer": layer, "M": m, "N": n, "K": k}
        for layer, (n, k) in {
            "qkv": (6144, 4096), "o_proj": (4096, 4096), "gate_up": (28672, 4096),
            "down": (4096, 14336), "lm_head": (128256, 4096),
        }.items()
        for m in (1, 4, 8)
    ]
    configs = grid(rows_per_warp=[1, 2, 4])

    def make_call(shape, config, copy):
        x = randn(shape["M"], shape["K"], device="cuda")
        w = randn(shape["N"], shape["K"], device="cuda", scale=shape["K"] ** -0.5)
        return lambda: linear_mod.linear(x, w, backend="cuda", config=config)

    def input_bytes(shape):
        return 2 * shape["N"] * shape["K"]

    return sweep("cuda_gemv", shapes, configs, make_call, input_bytes, linear_mod.CUDA_GEMV_CONFIG)


def tune_w4a16():
    w4a16 = importlib.import_module("src.serving.nano_vllm.kernels.w4a16")
    if linear_mod.load_cuda_extension("w4a16") is None:
        raise RuntimeError("the W4A16 kernels did not build")
    shapes = [
        {"layer": layer, "M": m, "N": n, "K": k}
        for layer, (n, k) in {
            "qkv": (6144, 4096), "o_proj": (4096, 4096), "gate_up": (28672, 4096),
            "down": (4096, 14336),
        }.items()
        for m in (1, 2, 4, 8, 16, 32, 64)
    ]
    configs = [{"kernel": "gemv", "rows_per_warp": r} for r in (1, 2, 4)] + [
        {"kernel": kernel, "splits": s} for kernel in ("mma", "wide") for s in (0, 1, 2, 4, 8)
    ]

    def make_call(shape, config, copy):
        if config.get("kernel") == "gemv" and shape["M"] > w4a16.W4A16_GEMV_MAX_ROWS:
            raise ValueError("outside the GEMV's row limit")
        x = randn(shape["M"], shape["K"], device="cuda")
        w = w4a16.quantize_w4a16(randn(shape["N"], shape["K"], device="cuda", scale=shape["K"] ** -0.5))
        return lambda: w4a16.w4a16_linear(x, w, config=config)

    def input_bytes(shape):
        return shape["N"] * shape["K"] // 2

    return sweep("w4a16", shapes, configs, make_call, input_bytes, w4a16.W4A16_CONFIG)


def tune_w4a16_tiled():
    """gemm_w4a16_tiled: the tile (every one built for the rows that fits this
    GPU's shared memory, with however many pipeline stages it gets there) and
    the persistent grid (blocks per SM, and grids whose stripes line up with
    the slices); from 128 rows gemm_w4a16_large's tiles too."""
    w4a16 = importlib.import_module("src.serving.nano_vllm.kernels.w4a16")
    if linear_mod.load_cuda_extension("w4a16") is None:
        raise RuntimeError("the W4A16 kernels did not build")
    shapes = [
        {"layer": layer, "M": m, "N": n, "K": k}
        for layer, (n, k) in {
            "qkv": (6144, 4096), "o_proj": (4096, 4096), "gate_up": (28672, 4096),
            "down": (4096, 14336),
        }.items()
        for m in (1, 16, 32, 48, 64, 128, 256, 512)
    ]
    sms, smem, profile = gpu()["sms"], gpu()["smem"], gpu()["profile"]

    def configs(shape):
        n, k = shape["N"], shape["K"]
        chunks, chunk_rows = w4a16.tiled_chunk_rows(shape["M"])
        out = []
        for name in w4a16._TILED_TILES_BY_MT[chunk_rows // 16]:
            tile_k, tile_n = w4a16.W4A16_TILED_TILES[name]
            if n % tile_n or k % tile_k or not w4a16.tiled_stages(chunk_rows // 16, tile_k, tile_n, smem):
                continue
            aligned = [w4a16.aligned_grid(n, k, tile_k, tile_n, limit, chunks) for limit in (sms, 2 * sms)]
            for grid_size in sorted({sms // 2, 3 * sms // 4, sms, 2 * sms, *aligned}):
                out.append({"tiled_tile": name, "tiled_grid": grid_size})
        if shape["M"] >= 128:
            out += [
                {"large": True, "tiled_max_rows": 0, "large_tile": name, "tiled_grid": grid_size}
                for name, (_, tile_n) in w4a16.W4A16_LARGE_TILES.items() if n % tile_n == 0
                for grid_size in (sms, 2 * sms)
            ]
        return out

    def weight(shape, copy):
        return w4a16.quantize_w4a16(
            randn(shape["N"], shape["K"], device="cuda", scale=shape["K"] ** -0.5), layout="tiled"
        )

    weights = memo_inputs(weight, key=lambda shape: [shape["N"], shape["K"]])

    def make_call(shape, config, copy):
        x = randn(shape["M"], shape["K"], device="cuda")
        w = weights(shape, copy)
        return lambda: w4a16.w4a16_linear(x, w, config=config)

    def input_bytes(shape):
        return shape["N"] * shape["K"] // 2

    def default(shape):
        """The launch this GPU's profile gives the shape, as one of the configs."""
        config = w4a16.w4a16_config(profile)
        if shape["M"] > config["tiled_max_rows"]:
            return {"tiled_max_rows": config["tiled_max_rows"], "large": config["large"]}
        tile_k, tile_n, grid_size = w4a16.tiled_launch_config(
            shape["M"], shape["N"], shape["K"], config, sms, smem, profile
        )
        name = next(name for name, tile in w4a16.W4A16_TILED_TILES.items() if tile == (tile_k, tile_n))
        return {"tiled_tile": name, "tiled_grid": grid_size}

    return sweep("w4a16_tiled", shapes, configs, make_call, input_bytes, default)


def tune_w4a16_large():
    """gemm_w4a16_large at prefill sizes: each tile on grids of half to twice
    the SMs and on the ones whose stripes line up with the slices, next to
    dequantize + cuBLAS (what a profile without "large" runs past 512 rows)."""
    w4a16 = importlib.import_module("src.serving.nano_vllm.kernels.w4a16")
    if linear_mod.load_cuda_extension("w4a16") is None:
        raise RuntimeError("the W4A16 kernels did not build")
    shapes = [
        {"layer": layer, "M": m, "N": n, "K": k}
        for layer, (n, k) in {
            "qkv": (6144, 4096), "o_proj": (4096, 4096), "gate_up": (28672, 4096),
            "down": (4096, 14336),
        }.items()
        for m in (768, 1024, 2048)
    ]
    sms, profile = gpu()["sms"], gpu()["profile"]

    def configs(shape):
        n, k = shape["N"], shape["K"]
        out = [{"large": False, "tiled_max_rows": 0}]
        for name, (tile_m, tile_n) in w4a16.W4A16_LARGE_TILES.items():
            if n % tile_n:
                continue
            chunks = -(-shape["M"] // tile_m)
            aligned = [w4a16.aligned_grid(n, k, 64, tile_n, limit, chunks) for limit in (sms, 2 * sms)]
            for grid_size in sorted({sms // 2, 3 * sms // 4, sms, 2 * sms, *aligned}):
                out.append({"large": True, "tiled_max_rows": 0, "large_tile": name, "tiled_grid": grid_size})
        return out

    def weight(shape, copy):
        return w4a16.quantize_w4a16(
            randn(shape["N"], shape["K"], device="cuda", scale=shape["K"] ** -0.5), layout="tiled"
        )

    weights = memo_inputs(weight, key=lambda shape: [shape["N"], shape["K"]])

    def make_call(shape, config, copy):
        x = randn(shape["M"], shape["K"], device="cuda")
        w = weights(shape, copy)
        return lambda: w4a16.w4a16_linear(x, w, config=config)

    def default(shape):
        config = w4a16.w4a16_config(profile)
        return {"tiled_max_rows": config["tiled_max_rows"], "large": config["large"]}

    return sweep("w4a16_large", shapes, configs, make_call, lambda shape: shape["N"] * shape["K"] // 2, default)


def markdown(rows) -> str:
    # "switch": the best config is more than 2% ahead of the current one (run-to-run noise is ~1%).
    info = gpu() if torch.cuda.is_available() else {}
    lines = ["# Launch-setting sweep", "",
             f"{torch.cuda.get_device_name(0)}: {info['sms']} SMs, {info['smem']} B of shared memory per block, "
             f"L2 {info['l2_bytes'] >> 20} MiB, launch tables \"{info['profile']}\"." if info else "", "",
             "| kernel | shape | best config | best us | current config | current us | speedup | switch |",
             "|---|---|---|---:|---|---:|---:|---|"]
    for r in rows:
        shape = " ".join(f"{k}={v}" for k, v in r["shape"].items())
        best, base = r["best"], r["default"]
        lines.append(
            f"| {r['kernel']} | {shape} | {best['config']} | {best['us']:.1f} | {base['config']} "
            f"| {base['us']:.1f} | {r['speedup_vs_default']:.2f}x | {'yes' if r['speedup_vs_default'] > 1.02 else ''} |"
            if best and base else f"| {r['kernel']} | {shape} | {best['config'] if best else '-'} "
            f"| {fmt_us(best)} | - | - | - | |"
        )
    return "\n".join(lines)


def fmt_us(result) -> str:
    return f"{result['us']:.1f}" if result else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernels", default="decode,prefill,gemv,cuda_gemv,w4a16")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "tune.py needs a GPU"
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.kernels.split(","):
        rows += {
            "decode": tune_decode,
            "decode_fp8": tune_decode_fp8,
            "prefill": tune_prefill,
            "block": tune_block,
            "gemv": tune_gemv,
            "cuda_gemv": tune_cuda_gemv,
            "w4a16": tune_w4a16,
            "w4a16_tiled": tune_w4a16_tiled,
            "w4a16_large": tune_w4a16_large,
        }[name]()
        # Written after each kernel so a failure in a later one keeps these.
        (out / "tune.json").write_text(json.dumps(rows, indent=2))
        (out / "tune.md").write_text(markdown(rows) + "\n")
    print(markdown(rows))


if __name__ == "__main__":
    main()
