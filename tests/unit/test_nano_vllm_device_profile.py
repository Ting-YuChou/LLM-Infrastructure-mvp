"""Device profiles (kernels/device.py) and what they change in the launch
tables; the A100's own choices are pinned in test_nano_vllm_a100_snapshot.py."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from serving.nano_vllm.kernels import block_attention, device, paged_attention, w4a16  # noqa: E402


def test_compute_capability_picks_the_profile():
    assert device.profile_for(12, 0) == "sm120"
    for capability in ((7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0)):
        assert device.profile_for(*capability) == "a100"
    assert device.profile_for(12, 0, "a100") == "a100"  # NANO_VLLM_DEVICE_PROFILE
    assert device.profile_for(8, 0, "sm120") == "sm120"
    assert device.profile_for(12, 0, "") == "sm120"
    with pytest.raises(ValueError, match="NANO_VLLM_DEVICE_PROFILE"):
        device.profile_for(12, 0, "h100")


def test_fp32_queries_on_little_shared_memory_take_tiles_that_fit():
    # narrow: fp32 queries on a device with less shared memory per block than the A100.
    for batch in (1, 16, 64, 256):
        assert paged_attention.decode_config(batch, narrow=True) == {"block_n": 64, "num_warps": 8, "num_stages": 1}
        assert paged_attention.decode_config(batch, kv_fp8=True, narrow=True) == {
            "block_n": 32, "num_warps": 4, "num_stages": 2
        }
    assert paged_attention.prefill_config(narrow=True) == {
        "block_m": 64, "block_n": 32, "num_warps": 4, "num_stages": 2
    }
    assert block_attention.block_config(1, narrow=True) is block_attention.block_config(1)  # 16 rows already
    assert block_attention.block_config(64, narrow=True) == {
        "block_n": 64, "num_warps": 4, "num_stages": 2, "block_r": 32
    }
    assert "block_r" not in block_attention.block_config(64)


def test_a_profile_changes_only_its_own_entries(monkeypatch):
    tiers = ((1, {"block_n": 16, "num_warps": 4, "num_stages": 1}),)
    monkeypatch.setitem(paged_attention.DECODE_CONFIGS_BY_PROFILE, ("sm120", False), tiers)
    monkeypatch.setitem(block_attention.BLOCK_CONFIGS_BY_PROFILE, "sm120", tiers)
    assert paged_attention.decode_config(64, profile="sm120") is tiers[0][1]
    assert paged_attention.decode_config(64, kv_fp8=True, profile="sm120") is paged_attention.decode_config(64, True)
    assert paged_attention.decode_config(64) is paged_attention.DECODE_CONFIGS[2][1]
    assert block_attention.block_config(64, "sm120") is tiers[0][1]
    assert block_attention.block_config(64) is block_attention.BLOCK_CONFIGS[2][1]
    # 188 SMs (an RTX PRO 6000 Blackwell): the default fill of 4 programs per SM, then 2.
    assert [paged_attention.decode_splits(b, 8, 188) for b in (1, 16, 32, 64, 128)] == [32, 8, 4, 2, 1]
    assert [paged_attention.decode_splits(b, 8, 188, "sm120") for b in (1, 16, 32, 64, 128)] == [32, 4, 2, 1, 1]


def test_sm120_tiled_launches():
    config = w4a16.w4a16_config("sm120")
    smem = 99 * 1024
    launch = lambda rows, n, k: w4a16.tiled_launch_config(rows, n, k, config, 188, smem, "sm120")  # noqa: E731
    qkv, o_proj, gate_up, down = (6144, 4096), (4096, 4096), (28672, 4096), (4096, 14336)
    for rows in (1, 16, 17, 32):  # stripes lined up with the slices
        assert launch(rows, *qkv) == (128, 128, 96)
        assert launch(rows, *o_proj) == (128, 128, 128)
        assert launch(rows, *gate_up) == (128, 128, 112)
        assert launch(rows, *down) == (128, 128, 128)
    assert launch(48, *o_proj) == (128, 128, 128) and launch(48, *down) == (128, 128, 128)
    assert launch(48, *gate_up) == (64, 128, 188)
    assert launch(64, *o_proj) == (64, 128, 128)
    assert launch(64, *qkv) == (64, 128, 188) and launch(64, *down) == (64, 128, 188)
    for rows in (65, 128, 256, 512):
        assert launch(rows, *down) == (64, 128, 188)
    # Explicit settings win; a weight the tiles do not divide takes the default rule.
    assert w4a16.tiled_launch_config(1, *o_proj, {**config, "tiled_grid": 7}, 188, smem, "sm120")[2] == 7
    assert w4a16.tiled_launch_config(1, *o_proj, {**config, "tiled_tile": "256x128"}, 188, smem, "sm120") == (
        256, 128, 188
    )
    assert w4a16.tiled_launch_config(8, 4096, 384, {**config, "tiled_tile": "auto"}, 188, smem, "sm120")[:2] == (
        128, 128
    )
    # Every launch the rule makes fits the device and lines up as promised.
    for n, k in (qkv, o_proj, gate_up, down):
        for rows in range(1, 513):
            tile_k, tile_n, grid = launch(rows, n, k)
            chunks, chunk_rows = w4a16.tiled_chunk_rows(rows)
            assert w4a16.tiled_stages(chunk_rows // 16, tile_k, tile_n, smem) >= 2
            assert w4a16.tiled_schedule(n, k, tile_k, tile_n, grid, chunks)["blocks"] <= 188
    assert config["large"] is True  # past 512 rows
    for rows in (768, 1024, 2048):
        assert w4a16.large_launch_config(rows, 4096, config, 188, "sm120") == (128, 256, 188)
    assert w4a16.large_launch_config(1024, 384, config, 188, "sm120")[:2] == (256, 128)  # 256 does not divide N


def test_a_profiles_w4a16_settings_yield_to_explicit_ones(monkeypatch):
    monkeypatch.setitem(w4a16.W4A16_CONFIG_BY_PROFILE, "sm120", {"large": True, "tiled_blocks_per_sm": 2})
    assert w4a16.w4a16_config("a100") == w4a16.W4A16_CONFIG
    config = w4a16.w4a16_config("sm120")
    assert (config["large"], config["tiled_blocks_per_sm"]) == (True, 2)
    assert w4a16.w4a16_config("sm120", {"large": False})["large"] is False
    # A key changed in W4A16_CONFIG itself (nano_bench's --w4a16-layout, quality.py's large) stays as set.
    monkeypatch.setitem(w4a16.W4A16_CONFIG, "tiled_blocks_per_sm", 3)
    assert w4a16.w4a16_config("sm120")["tiled_blocks_per_sm"] == 3
    assert w4a16.W4A16_CONFIG["large"] is False
