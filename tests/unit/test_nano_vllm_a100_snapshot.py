"""The launch settings an A100 runs, pinned.

Every kernel table was tuned on an A100 (108 SMs, 163 KB of shared memory per
block). Other GPUs get their own tables through kernels/device.py's profiles;
these tests fail when an edit made for one of them changes what the A100
picks. The expected values are literals on purpose: update them only for a
change measured on an A100.
"""

import importlib
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from serving.nano_vllm import model_runner  # noqa: E402
from serving.nano_vllm.kernels import block_attention, device, paged_attention, w4a16, w8a16  # noqa: E402

linear = importlib.import_module("serving.nano_vllm.kernels.linear")  # the package exports the function

A100_SMS = 108
A100_SMEM = 163 * 1024

# Llama 3.1 8B's projections, (N, K).
SHAPES = {"qkv": (6144, 4096), "o_proj": (4096, 4096), "gate_up": (28672, 4096), "down": (4096, 14336)}
# rows: (TILE_K, TILE_N, grid, stages, chunks, rows per chunk, tiles per block, blocks)
TILED = {
    "qkv": (
        (1, 256, 128, 108, 4, 1, 16, 8, 96),
        (16, 256, 128, 108, 4, 1, 16, 8, 96),
        (17, 256, 128, 108, 4, 1, 32, 8, 96),
        (32, 256, 128, 108, 4, 1, 32, 8, 96),
        (33, 128, 128, 108, 4, 1, 48, 15, 103),
        (48, 128, 128, 108, 4, 1, 48, 15, 103),
        (64, 128, 128, 108, 4, 1, 64, 15, 103),
        (65, 128, 128, 108, 4, 2, 48, 29, 106),
        (96, 128, 128, 108, 4, 2, 48, 29, 106),
        (128, 128, 128, 108, 4, 2, 64, 29, 106),
        (129, 64, 256, 108, 4, 3, 48, 43, 108),
        (192, 64, 256, 108, 4, 3, 64, 43, 108),
        (256, 64, 256, 108, 4, 4, 64, 57, 108),
        (384, 64, 256, 108, 4, 6, 64, 86, 108),
        (512, 64, 256, 108, 4, 8, 64, 119, 104),
    ),
    "o_proj": (
        (1, 256, 128, 108, 4, 1, 16, 5, 103),
        (16, 256, 128, 108, 4, 1, 16, 5, 103),
        (17, 256, 128, 108, 4, 1, 32, 5, 103),
        (32, 256, 128, 108, 4, 1, 32, 5, 103),
        (33, 128, 128, 108, 4, 1, 48, 10, 103),
        (48, 128, 128, 108, 4, 1, 48, 10, 103),
        (64, 128, 128, 108, 4, 1, 64, 10, 103),
        (65, 128, 128, 108, 4, 2, 48, 19, 108),
        (96, 128, 128, 108, 4, 2, 48, 19, 108),
        (128, 128, 128, 108, 4, 2, 64, 19, 108),
        (129, 64, 256, 108, 4, 3, 48, 29, 108),
        (192, 64, 256, 108, 4, 3, 64, 29, 108),
        (256, 64, 256, 108, 4, 4, 64, 38, 108),
        (384, 64, 256, 108, 4, 6, 64, 57, 108),
        (512, 64, 256, 108, 4, 8, 64, 79, 104),
    ),
    "gate_up": (
        (1, 256, 128, 108, 4, 1, 16, 34, 106),
        (16, 256, 128, 108, 4, 1, 16, 34, 106),
        (17, 256, 128, 108, 4, 1, 32, 34, 106),
        (32, 256, 128, 108, 4, 1, 32, 34, 106),
        (33, 64, 256, 108, 4, 1, 48, 67, 107),
        (48, 64, 256, 108, 4, 1, 48, 67, 107),
        (64, 64, 256, 108, 4, 1, 64, 67, 107),
        (65, 64, 256, 108, 4, 2, 48, 133, 108),
        (96, 64, 256, 108, 4, 2, 48, 133, 108),
        (128, 64, 256, 108, 4, 2, 64, 133, 108),
        (129, 64, 256, 108, 4, 3, 48, 200, 108),
        (192, 64, 256, 108, 4, 3, 64, 200, 108),
        (256, 64, 256, 108, 4, 4, 64, 266, 108),
        (384, 64, 256, 108, 4, 6, 64, 399, 108),
        (512, 64, 256, 108, 4, 8, 64, 552, 104),
    ),
    "down": (
        (1, 256, 128, 108, 4, 1, 16, 17, 106),
        (16, 256, 128, 108, 4, 1, 16, 17, 106),
        (17, 256, 128, 108, 4, 1, 32, 17, 106),
        (32, 256, 128, 108, 4, 1, 32, 17, 106),
        (33, 128, 128, 108, 4, 1, 48, 34, 106),
        (48, 128, 128, 108, 4, 1, 48, 34, 106),
        (64, 128, 128, 108, 4, 1, 64, 34, 106),
        (65, 128, 128, 108, 4, 2, 48, 67, 108),
        (96, 128, 128, 108, 4, 2, 48, 67, 108),
        (128, 128, 128, 108, 4, 2, 64, 67, 108),
        (129, 64, 256, 108, 4, 3, 48, 100, 108),
        (192, 64, 256, 108, 4, 3, 64, 100, 108),
        (256, 64, 256, 108, 4, 4, 64, 133, 108),
        (384, 64, 256, 108, 4, 6, 64, 200, 108),
        (512, 64, 256, 108, 4, 8, 64, 276, 104),
    ),
}


def test_an_a100_takes_the_default_profile():
    assert device.DEFAULT_PROFILE == "a100"
    assert device.profile_for(8, 0) == "a100"
    assert device.A100_SMEM_BYTES == A100_SMEM


def test_w4a16_config_is_the_a100s():
    assert w4a16.W4A16_CONFIG == {
        "kernel": "auto",
        "auto_gemv_rows": 2,
        "auto_mma_rows": 16,
        "rows_per_warp": 2,
        "splits": 0,
        "layout": "tiled",
        "tiled_tile": "auto",
        "tiled_blocks_per_sm": 1,
        "tiled_grid": 0,
        "tiled_max_rows": 512,
        "large": False,
        "large_tile": "auto",
    }
    assert w4a16.w4a16_config("a100") == w4a16.W4A16_CONFIG
    assert w4a16.W4A16_TILED_TILES == {
        "128x128": (128, 128), "256x128": (256, 128), "64x256": (64, 256), "64x128": (64, 128)
    }
    assert w4a16._TILED_TILES_BY_MT == {
        1: ("128x128", "256x128", "64x256"),
        2: ("128x128", "256x128", "64x256"),
        3: ("64x256", "64x128", "128x128"),
        4: ("64x256", "64x128", "128x128"),
    }
    assert (w4a16.W4A16_TILED_MAX_ROWS, w4a16.W4A16_TILED_MAX_CHUNK_ROWS, w4a16.W4A16_LARGE_MAX_ROWS) == (512, 64, 2048)
    assert (w4a16.W4A16_GEMV_MAX_ROWS, w4a16.W4A16_MMA_MAX_ROWS) == (32, 64)


@pytest.mark.parametrize("layer", sorted(SHAPES))
def test_w4a16_tiled_launches_are_the_a100s(layer):
    n, k = SHAPES[layer]
    config = dict(w4a16.W4A16_CONFIG)
    for rows, tile_k, tile_n, grid, stages, chunks, chunk_rows, iters, blocks in TILED[layer]:
        # The defaults (163 KB, the "a100" profile) and the A100's own values spelled out.
        assert w4a16.tiled_launch_config(rows, n, k, config, A100_SMS) == (tile_k, tile_n, grid), rows
        assert w4a16.tiled_launch_config(rows, n, k, config, A100_SMS, A100_SMEM, "a100") == (
            tile_k, tile_n, grid
        ), rows
        assert w4a16.tiled_chunk_rows(rows) == (chunks, chunk_rows), rows
        assert w4a16.tiled_stages(chunk_rows // 16, tile_k, tile_n) == stages, rows
        schedule = w4a16.tiled_schedule(n, k, tile_k, tile_n, grid, chunks)
        assert (schedule["iters"], schedule["blocks"]) == (iters, blocks), rows


def test_w4a16_large_and_row_kernels_are_the_a100s():
    config = dict(w4a16.W4A16_CONFIG)
    for n, _ in SHAPES.values():
        assert [w4a16.large_launch_config(rows, n, config, A100_SMS) for rows in (768, 1024, 2048)] == [
            (128, 256, 108), (256, 128, 108), (256, 128, 108)
        ]
    weight = types.SimpleNamespace(group_size=128)
    picks = {rows: w4a16._pick_kernel(rows, weight, config) for rows in (0, 1, 2, 3, 16, 17, 64, 65)}
    assert picks == {0: None, 1: "gemv", 2: "gemv", 3: "mma", 16: "mma", 17: "wide", 64: "wide", 65: None}


def test_attention_tiers_are_the_a100s():
    assert paged_attention.DECODE_CONFIGS == (
        (1, {"block_n": 64, "num_warps": 8, "num_stages": 1}),
        (16, {"block_n": 32, "num_warps": 4, "num_stages": 2}),
        (64, {"block_n": 128, "num_warps": 4, "num_stages": 3}),
    )
    assert paged_attention.DECODE_CONFIGS_FP8 == (
        (1, {"block_n": 32, "num_warps": 4, "num_stages": 2}),
        (16, {"block_n": 128, "num_warps": 4, "num_stages": 3}),
    )
    assert paged_attention.PREFILL_CONFIG == {"block_m": 128, "block_n": 32, "num_warps": 4, "num_stages": 2}
    assert paged_attention.MAX_DECODE_SPLITS == 32
    assert block_attention.BLOCK_CONFIGS == (
        (1, {"block_n": 64, "num_warps": 4, "num_stages": 2, "block_r": 16, "splits_shift": 1}),
        (4, {"block_n": 64, "num_warps": 4, "num_stages": 2, "block_r": 16, "splits_shift": 2}),
        (64, {"block_n": 64, "num_warps": 4, "num_stages": 2}),
    )
    decode = {b: paged_attention.decode_config(b)["block_n"] for b in (1, 15, 16, 63, 64, 256)}
    assert decode == {1: 64, 15: 64, 16: 32, 63: 32, 64: 128, 256: 128}
    decode_fp8 = {b: paged_attention.decode_config(b, kv_fp8=True)["block_n"] for b in (1, 15, 16, 256)}
    assert decode_fp8 == {1: 32, 15: 32, 16: 128, 256: 128}
    assert paged_attention.prefill_config() is paged_attention.PREFILL_CONFIG
    block = {b: block_attention.block_config(b) for b in (1, 3, 4, 63, 64)}
    assert [block[b].get("splits_shift", 0) for b in (1, 3, 4, 63, 64)] == [1, 1, 2, 2, 0]
    assert [block[b].get("block_r") for b in (1, 3, 4, 63, 64)] == [16, 16, 16, 16, None]
    # The profile and the device's shared memory spelled out: the same tiers,
    # fp32 queries included (163 KB holds their tiles).
    for batch in (1, 16, 64):
        for kv_fp8 in (False, True):
            assert paged_attention.decode_config(batch, kv_fp8, "a100", narrow=False) is paged_attention.decode_config(
                batch, kv_fp8
            )
        assert block_attention.block_config(batch, "a100", narrow=False) is block_attention.block_config(batch)
    assert paged_attention.prefill_config("a100", narrow=False) is paged_attention.PREFILL_CONFIG


def test_decode_splits_are_the_a100s():
    splits = {b: paged_attention.decode_splits(b, 8, A100_SMS) for b in model_runner.GRAPH_BATCH_SIZES}
    assert splits == {1: 32, 2: 32, 4: 16, 8: 8, 16: 4, 24: 4, 32: 2, 48: 2, 64: 1, 96: 1, 128: 1}
    assert paged_attention.decode_splits(256, 8, A100_SMS, "a100") == 1


def test_gemv_settings_are_the_a100s():
    assert linear.GEMV_CONFIG == {"block_n": 32, "block_k": 128, "num_warps": 4, "num_stages": 3}
    assert linear.CUDA_GEMV_CONFIG == {"rows_per_warp": 2}
    assert (linear.GEMV_MAX_ROWS, linear.CUDA_GEMV_MAX_ROWS, linear.MAX_SPLIT_K) == (16, 2, 8)
    assert linear.gemv_config("a100") is linear.GEMV_CONFIG
    shapes = {**SHAPES, "lm_head": (128256, 4096)}
    split_k = {name: linear.split_k_for(n, k, A100_SMS) for name, (n, k) in shapes.items()}
    assert split_k == {"qkv": 2, "o_proj": 2, "gate_up": 1, "down": 2, "lm_head": 1}


def test_int8_head_and_graph_sizes_are_the_a100s():
    assert w8a16.W8A16_CONFIGS == (
        {"rows": 16, "block_m": 16, "block_n": 32, "block_k": 256, "num_warps": 4, "num_stages": 3},
        {"rows": 64, "block_m": 64, "block_n": 128, "block_k": 128, "num_warps": 4, "num_stages": 3},
        {"rows": 1 << 30, "block_m": 128, "block_n": 128, "block_k": 64, "num_warps": 8, "num_stages": 3},
    )
    assert w8a16.W8A16_DENSE_ROWS == 64
    assert model_runner.GRAPH_BATCH_SIZES == (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
    assert model_runner.PIECEWISE_TOKEN_SIZES == (
        8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512
    )
