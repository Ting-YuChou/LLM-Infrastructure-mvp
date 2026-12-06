"""Qwen3.5's W4A16 checkpoints on the CPU: compressed-tensors' packing,
kernels/w4a16_g32.py's layout and its PyTorch path, and the model that loads
them (qwen35.py). The kernel itself is tests/gpu's."""

import dataclasses
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import torch.nn.functional as F  # noqa: E402
from tiny_qwen35 import PACKED_CONFIG, TINY, grouped_prefill, write_toy_checkpoint  # noqa: E402

from serving.nano_vllm.config import NanoVLLMConfig  # noqa: E402
from serving.nano_vllm.core import EngineCore, EngineRequest, load_model  # noqa: E402
from serving.nano_vllm.kernels.w4a16_g32 import (  # noqa: E402
    W4G32_CONFIG,
    W4G32_LARGE_AHEAD,
    W4G32_LARGE_CHUNK_ROWS,
    W4G32_LARGE_MAX_CHUNKS,
    W4G32_MAX_ROWS,
    W4G32Weight,
    compressed_pack,
    compressed_unpack,
    dequantize_w4g32,
    pack_w4g32,
    quantize_w4g32,
    w4g32_codes,
    w4g32_large_chunk_rows,
    w4g32_large_launches,
    w4g32_large_smem_bytes,
    w4g32_launch_config,
    w4g32_launches,
    w4g32_linear,
    w4g32_linear_reference,
    w4g32_row_scales,
    w4g32_supported,
)
from serving.nano_vllm.qwen35 import (  # noqa: E402
    NanoQwen35ForCausalLM,
    PackedTensors,
    Qwen35Config,
    group_packed,
    packed_weight_quant,
)
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402

VOCAB = TINY["vocab_size"]


def _random_weight(n, k, seed=0, dense=0, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), generator=generator, dtype=torch.uint8)
    scales = (torch.rand(n, k // 32, generator=generator) * 0.02 + 0.001).to(dtype)
    rows = torch.randn(dense, k, generator=generator).to(dtype) if dense else None
    return codes, scales, rows


# --- compressed-tensors' packing --------------------------------------------


def test_a_packed_word_holds_eight_inputs_low_nibble_first():
    codes = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 15, 0, 0, 0, 0, 0, 0, 15] + [8] * 16], dtype=torch.uint8)
    packed = compressed_pack(codes)
    assert packed.dtype == torch.int32 and packed.shape == (1, 4)
    assert packed[0].tolist() == [0x87654321 - 2**32, 0xF000000F - 2**32, 0x88888888 - 2**32, 0x88888888 - 2**32]
    scale = torch.full((1, 1), 0.5)
    got, scales = compressed_unpack(packed, scale, (1, 32))
    assert got.dtype == torch.uint8 and torch.equal(got, codes) and scales is not None


def test_packing_is_compressed_tensors_own():
    """Against the library that wrote the checkpoint, where it is installed."""
    pytest.importorskip("compressed_tensors")
    import importlib

    for module in (  # 0.20 and the versions before it
        "compressed_tensors.compressors.pack_quantized.helpers",
        "compressed_tensors.compressors.quantized_compressors.pack_quantized",
    ):
        try:
            helpers = importlib.import_module(module)
            pack_to_int32, unpack_from_int32 = helpers.pack_to_int32, helpers.unpack_from_int32
            break
        except (ImportError, AttributeError):
            continue
    else:
        pytest.skip("this compressed-tensors keeps its packing elsewhere")
    codes, _, _ = _random_weight(16, 96)
    q = (codes.to(torch.int16) - 8).to(torch.int8)
    theirs = pack_to_int32(q, 4)
    assert torch.equal(theirs, compressed_pack(codes))
    assert torch.equal(unpack_from_int32(theirs, 4, torch.Size((16, 96))).to(torch.int16) + 8, codes.to(torch.int16))
    got, _ = compressed_unpack(theirs, torch.ones(16, 3), (16, 96))
    assert torch.equal(got, codes)


def test_unpacking_checks_what_it_is_given():
    codes, scales, _ = _random_weight(4, 64)
    packed = compressed_pack(codes)
    with pytest.raises(ValueError, match="weight_packed"):
        compressed_unpack(packed.long(), scales, (4, 64))
    with pytest.raises(ValueError, match="weight_packed"):
        compressed_unpack(packed, scales, (8, 32))
    with pytest.raises(ValueError, match="weight_scale"):
        compressed_unpack(packed, scales[:, :1], (4, 64))
    # A scale stored [N, groups, 1] reads the same.
    assert compressed_unpack(packed, scales.unsqueeze(-1), (4, 64))[1].shape == (4, 2)


# --- the layout --------------------------------------------------------------


def test_the_layout_round_trips_codes_scales_and_dense_rows():
    codes, scales, rows = _random_weight(256, 384, dense=8)
    weight = pack_w4g32(codes, scales, rows)
    assert weight.shape == (264, 384) and weight.quantized_rows == 256
    assert weight.qweight.shape == (24, 4, 32, 4) and weight.qweight.dtype == torch.int32
    assert weight.scales.shape == (12, 4, 8, 8) and weight.dtype == torch.float32
    assert torch.equal(w4g32_codes(weight), codes)
    assert torch.equal(w4g32_row_scales(weight), scales)
    # [group, t, g, j] is column 64t + 8j + g.
    for group, t, g, j in ((0, 0, 0, 0), (5, 1, 3, 7), (11, 3, 7, 2)):
        assert weight.scales[group, t, g, j] == scales[64 * t + 8 * j + g, group]
    want = (codes.float() - 8) * scales.repeat_interleave(32, dim=1)
    assert torch.equal(dequantize_w4g32(weight), torch.cat((want, rows)))
    assert weight.nbytes() == 256 * 384 // 2 + 4 * scales.numel() + 4 * rows.numel()


def test_dequantizing_rounds_once_to_the_scales_dtype():
    codes, scales, _ = _random_weight(128, 128, dtype=torch.bfloat16)
    weight = pack_w4g32(codes, scales)
    want = ((codes.float() - 8) * scales.float().repeat_interleave(32, dim=1)).to(torch.bfloat16)
    assert torch.equal(dequantize_w4g32(weight), want)
    as_float = dequantize_w4g32(weight, torch.float32)
    assert as_float.dtype == torch.float32 and torch.equal(as_float, want.float())


def test_rounding_to_nearest_stays_within_a_scale():
    weight = torch.randn(128, 256, generator=torch.Generator().manual_seed(3))
    quantized = quantize_w4g32(weight)
    step = w4g32_row_scales(quantized).repeat_interleave(32, dim=1)
    error = (dequantize_w4g32(quantized) - weight).abs()
    assert bool((error <= step * 1.0001).all())  # the largest value of a group clamps from 8 to 7
    assert float((error <= step * 0.5001).float().mean()) > 0.95


def test_the_layout_refuses_what_the_kernel_cannot_take():
    assert w4g32_supported(12288, 4096) and w4g32_supported(4096, 12288)
    assert not w4g32_supported(64, 128) and not w4g32_supported(128, 96)
    codes, scales, rows = _random_weight(128, 128, dense=8)
    with pytest.raises(ValueError, match="multiples of 128"):
        pack_w4g32(codes[:64], scales[:64])
    with pytest.raises(ValueError, match="scales must be"):
        pack_w4g32(codes, scales[:, :2])
    with pytest.raises(ValueError, match="dense rows"):
        pack_w4g32(codes, scales, rows[:4])
    with pytest.raises(ValueError, match="dense rows"):
        pack_w4g32(codes, scales, rows.double())
    with pytest.raises(ValueError, match="dense rows"):
        pack_w4g32(codes, scales, rows[:, :64])


def test_linear_on_the_cpu_multiplies_by_the_dequantized_weight():
    weight = pack_w4g32(*_random_weight(128, 256, dense=8))
    x = torch.randn(3, 5, 256, generator=torch.Generator().manual_seed(1))
    out = w4g32_linear(x, weight)
    assert out.shape == (3, 5, 136)
    torch.testing.assert_close(out, F.linear(x, dequantize_w4g32(weight)))
    torch.testing.assert_close(w4g32_linear_reference(x, weight), out, rtol=1e-5, atol=1e-5)
    assert w4g32_linear(x[:0], weight).shape == (0, 5, 136)
    with pytest.raises(ValueError, match="features"):
        w4g32_linear(torch.randn(2, 128), weight)


@pytest.mark.parametrize(
    "rows, n, k, tile",
    [
        (1, 12288, 4096, (256, 128)),
        (32, 4096, 12288, (256, 128)),
        (33, 24576, 4096, (64, 256)),
        (64, 4096, 4096, (128, 128)),
        (64, 10240, 4096, (128, 128)),
        (128, 12288, 4096, (128, 128)),  # two chunks of 64 rows
        (192, 12288, 4096, (64, 256)),  # three
        (512, 4096, 4096, (64, 256)),
        (16, 256, 384, (128, 128)),  # K is not a multiple of 256
    ],
)
def test_auto_takes_the_tiled_kernels_rule(rows, n, k, tile):
    assert w4g32_launch_config(rows, n, k, W4G32_CONFIG, 108) == (*tile, 108)


@pytest.mark.parametrize(
    "rows, launches",
    [
        (1, [1]), (17, [17]), (512, [512]), (513, [272, 241]), (600, [304, 296]), (1024, [512, 512]),
        (1025, [352, 352, 321]), (1040, [352, 352, 336]), (2048, [512] * 4),
    ],
)
def test_rows_past_a_launch_are_split_into_even_launches(rows, launches):
    assert w4g32_launches(rows) == launches


def test_launches_take_every_row_in_the_fewest_launches():
    for rows in range(1, 4200, 7):
        launches = w4g32_launches(rows)
        assert sum(launches) == rows and max(launches) <= W4G32_MAX_ROWS
        assert len(launches) == -(-rows // W4G32_MAX_ROWS)
        # Whole 16-row tiles but the last launch, which is the shortest.
        assert all(part % 16 == 0 for part in launches[:-1]) and launches[-1] == min(launches)


def test_the_launch_plan_is_the_launches_and_their_settings_worked_out_once(monkeypatch):
    from serving.nano_vllm.kernels import w4a16_g32

    asked = []
    monkeypatch.setattr(w4a16_g32, "_sm_count", lambda device: asked.append(device) or 108)
    monkeypatch.setattr(w4a16_g32, "_PLANS", {})
    device = torch.device("cpu")
    for rows in (1, 17, 64, 512, 513, 896):
        plan = w4a16_g32.w4g32_plan(rows, 12288, 4096, W4G32_CONFIG, device)
        starts = [sum(w4g32_launches(rows)[:i]) for i in range(len(w4g32_launches(rows)))]
        assert plan == tuple(
            (start, part, *w4g32_launch_config(part, 12288, 4096, W4G32_CONFIG, 108))
            for start, part in zip(starts, w4g32_launches(rows))
        )
        assert w4a16_g32.w4g32_plan(rows, 12288, 4096, W4G32_CONFIG, device) is plan
    assert len(asked) == 6  # once per shape
    # Another setting is another plan.
    forced = {**W4G32_CONFIG, "blocks_per_sm": 2}
    assert w4a16_g32.w4g32_plan(64, 12288, 4096, forced, device)[0][4] == 216


def test_launch_settings_can_be_forced_and_are_checked():
    config = {**W4G32_CONFIG, "tile": "64x128", "grid": 40}
    assert w4g32_launch_config(64, 4096, 4096, config, 108) == (64, 128, 40)
    assert w4g32_launch_config(64, 4096, 4096, {**W4G32_CONFIG, "blocks_per_sm": 2}, 108)[2] == 216
    with pytest.raises(ValueError, match="not built"):
        w4g32_launch_config(16, 4096, 4096, config, 108)
    with pytest.raises(ValueError, match="divisible"):
        w4g32_launch_config(16, 256, 384, {**W4G32_CONFIG, "tile": "256x128"}, 108)


# --- the kernel of prefill-sized batches ---------------------------------------


@pytest.mark.parametrize(
    "rows, launches",
    [
        (1, [(1, 128)]), (128, [(128, 128)]), (129, [(129, 192)]), (200, [(200, 256)]), (513, [(513, 192)]),
        (897, [(897, 192)]),  # 5 x 192 = 960 rows multiplied; 4 x 256 and 8 x 128 would be 1,024
        (1024, [(1024, 256)]), (1100, [(1100, 192)]), (2048, [(2048, 256)]),
        (2049, [(1088, 192), (961, 256)]), (4352, [(1472, 256), (1472, 256), (1408, 256)]),
        (8192, [(2048, 256)] * 4),
    ],
)
def test_a_large_launch_takes_the_chunk_that_pads_its_rows_least(rows, launches):
    assert w4g32_large_launches(rows) == launches


@pytest.mark.parametrize(
    "rows, k, launches",
    [
        # down (K = 12,288): 24 KB of x a row, so 512 rows (two chunks of 256) in 16 MiB
        (2048, 12288, [(512, 256)] * 4), (1000, 12288, [(512, 256), (488, 256)]), (300, 12288, [(300, 192)]),
        # K = 4,096: 2,048 rows fit, as without the limit
        (2048, 4096, [(2048, 256)]), (4352, 4096, [(1472, 256), (1472, 256), (1408, 256)]),
    ],
)
def test_a_large_launch_keeps_its_x_within_the_budget(rows, k, launches):
    assert w4g32_large_launches(rows, k=k, x_bytes=W4G32_CONFIG["large_x_bytes"]) == launches
    # A budget below one chunk still takes a chunk of the largest size a launch.
    assert w4g32_large_launches(600, k=12288, x_bytes=1) == [(256, 256), (256, 256), (88, 128)]


def test_large_launches_take_every_row_in_at_most_eight_chunks():
    cases = [(chunk_rows, 0, 0) for chunk_rows in (W4G32_LARGE_CHUNK_ROWS, (192, 128), (128,))]
    cases += [(W4G32_LARGE_CHUNK_ROWS, 12288, 16 << 20), (W4G32_LARGE_CHUNK_ROWS, 3584, 7 << 20), ((192, 128), 12288, 1)]
    for chunk_rows, k, x_bytes in cases:
        limit = W4G32_LARGE_MAX_CHUNKS * max(chunk_rows)
        if k:
            limit = min(limit, max(max(chunk_rows), x_bytes // (2 * k) // max(chunk_rows) * max(chunk_rows)))
        for rows in range(1, 9000, 13):
            launches = w4g32_large_launches(rows, chunk_rows, k, x_bytes)
            assert sum(part for part, _ in launches) == rows
            assert len(launches) == -(-rows // limit)
            for part, chunk in launches:
                assert part <= limit
                assert chunk in chunk_rows and -(-part // chunk) <= W4G32_LARGE_MAX_CHUNKS
                padded = -(-part // chunk) * chunk
                # No other chunk that takes the launch pads it less, and no larger one as little.
                for other in chunk_rows:
                    if -(-part // other) <= W4G32_LARGE_MAX_CHUNKS:
                        assert padded <= -(-part // other) * other
                        assert other <= chunk or padded < -(-part // other) * other


def test_a_large_blocks_shared_memory_is_the_kernels():
    # csrc/w4a16_g32_large.cu's Shape<MT, D>::kSmemBytes, by hand.
    assert w4g32_large_smem_bytes(256, 2) == 3 * 256 * 64 * 2 + 2 * 16384 + 3 * 8192 + 16 == 155664
    assert w4g32_large_smem_bytes(256, 1) == 114704
    assert w4g32_large_smem_bytes(128, 1) == 81936
    a100, sm120 = 163 * 1024, 99 * 1024
    for ahead in W4G32_LARGE_AHEAD:
        assert w4g32_large_chunk_rows(ahead, a100) == W4G32_LARGE_CHUNK_ROWS
    assert w4g32_large_chunk_rows(1, sm120) == (192, 128)
    assert w4g32_large_chunk_rows(2, sm120) == ()  # 128 rows: 106,512 bytes
    assert w4g32_large_chunk_rows(1, 48 * 1024) == ()


def test_the_large_kernel_is_off_and_the_cpu_never_takes_it():
    assert W4G32_CONFIG["large"] is False
    weight = pack_w4g32(*_random_weight(128, 256, dense=8))
    x = torch.randn(40, 256, generator=torch.Generator().manual_seed(2))
    want = F.linear(x, dequantize_w4g32(weight))
    assert torch.equal(w4g32_linear(x, weight, {"large": True, "max_rows": 0}), want)
    assert torch.equal(w4g32_linear(x.to(torch.bfloat16), weight, {"large": True, "max_rows": 16}).float(),
                       F.linear(x.to(torch.bfloat16), dequantize_w4g32(weight, torch.bfloat16)).float())


# --- the model ---------------------------------------------------------------


def _load(path, **kwargs):
    return NanoQwen35ForCausalLM.from_pretrained(path, device="cpu", attention_backend="torch", **kwargs)


@pytest.fixture(scope="module")
def packed_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("w4") / "packed"
    write_toy_checkpoint(path, packed=True)
    return path


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """A pack-quantized toy checkpoint as the loader reads it, and a model on
    the full-precision weights its tensors stand for."""
    path = tmp_path_factory.mktemp("w4") / "pair"
    _, weights = write_toy_checkpoint(path, packed=True)
    config = dataclasses.replace(Qwen35Config.from_pretrained(path), quantization_config=None)
    dense = NanoQwen35ForCausalLM(config, weights, torch.device("cpu"), torch.float32)
    return _load(path), dense


def test_a_packed_checkpoint_loads_as_4_bit_weights(models):
    packed, dense = models
    assert packed.weight_quant == "awq" and dense.weight_quant == "none"
    assert all(isinstance(weight, W4G32Weight) for weight in packed.linears())
    assert all(isinstance(weight, torch.Tensor) for weight in dense.linears())
    assert isinstance(packed.lm_head_weight, torch.Tensor) and isinstance(packed.embed_tokens, torch.Tensor)
    gdn, attention = packed.layers[0], packed.layers[3]
    # in_proj_qkv and in_proj_z in 4 bits, in_proj_b and in_proj_a after them as they are.
    assert gdn.mixer.in_proj.shape == (392, 128) and gdn.mixer.in_proj.dense.shape == (8, 128)
    assert attention.mixer.in_proj.shape == (384, 128) and attention.mixer.in_proj.dense is None
    assert gdn.mixer.out_proj.shape == attention.mixer.out_proj.shape == (128, 128)
    assert gdn.gate_up.shape == (512, 128) and gdn.down.shape == (128, 256)
    for mine, theirs in zip(packed.linears(), dense.linears()):
        assert torch.equal(dequantize_w4g32(mine), theirs)


def test_packed_and_full_precision_weights_give_the_same_logits(models):
    packed, dense = models
    ids = torch.randint(0, VOCAB, (2, 12), generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(
        packed.forward(ids, packed.new_cache(2, 16)), dense.forward(ids, dense.new_cache(2, 16))
    )
    _, _, mine = grouped_prefill(packed, VOCAB)
    _, _, theirs = grouped_prefill(dense, VOCAB)
    for slot in theirs:
        torch.testing.assert_close(mine[slot], theirs[slot])


def _engine_config(path, **overrides):
    settings = dict(
        model_name=str(path), device="cpu", kvcache_block_size=4, num_kvcache_blocks=64, max_num_seqs=4,
        max_num_batched_tokens=16, max_model_len=256, attention_backend="torch", linear_backend="torch",
        eager_load=False,
    )
    return NanoVLLMConfig(**{**settings, **overrides})


def test_the_engine_serves_a_packed_checkpoint(packed_path, models):
    _, dense = models
    config = _engine_config(packed_path)
    model = load_model(config)
    assert model.weight_quant == "awq"
    assert load_model(_engine_config(packed_path, weight_quant="awq")).weight_quant == "awq"
    core = EngineCore(config, model)
    generator = torch.Generator().manual_seed(11)
    prompts = [torch.randint(0, VOCAB, (9 + 3 * i,), generator=generator).tolist() for i in range(3)]
    tokens = {index: [] for index in range(len(prompts))}
    for index, prompt in enumerate(prompts):
        core.add_request(EngineRequest(index, prompt, SamplingOptions(max_tokens=6, temperature=0.0, top_p=1.0, top_k=-1)))
    for _ in range(200):
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
        if not core.has_work():
            break
    for index, prompt in enumerate(prompts):  # the static path on the full-precision weights, alone
        cache = dense.new_cache(1, len(prompt) + 6)
        logits = dense.forward(torch.tensor([prompt]), cache)
        want = []
        for step in range(6):
            want.append(int(logits[0, -1].argmax()))
            logits = dense.forward(torch.tensor([[want[-1]]]), cache, start_pos=len(prompt) + step)
        assert tokens[index] == want


def test_the_quantization_config_decides_what_loads(packed_path):
    config = Qwen35Config.from_pretrained(packed_path)
    assert {packed_weight_quant(config, asked) for asked in ("none", "auto", "awq")} == {"awq"}
    with pytest.raises(ValueError, match="already"):
        packed_weight_quant(config, "w4a16")
    plain = dataclasses.replace(config, quantization_config=None)
    assert packed_weight_quant(plain, "none") == packed_weight_quant(plain, "auto") == "none"
    for asked in ("w4a16", "awq"):
        with pytest.raises(NotImplementedError, match="quantized checkpoint"):
            packed_weight_quant(plain, asked)

    def changed(**weights):
        quant = {**PACKED_CONFIG, "config_groups": {"group_0": dict(PACKED_CONFIG["config_groups"]["group_0"])}}
        quant["config_groups"]["group_0"]["weights"] = {**quant["config_groups"]["group_0"]["weights"], **weights}
        return quant

    two_groups = {**PACKED_CONFIG, "config_groups": {**PACKED_CONFIG["config_groups"], "group_1": {}}}
    activations = changed()
    activations["config_groups"]["group_0"]["input_activations"] = {"num_bits": 8}
    for quant in (
        changed(group_size=128),
        changed(symmetric=False),
        changed(num_bits=8),
        changed(strategy="channel"),
        {**PACKED_CONFIG, "format": "int-quantized"},
        {**PACKED_CONFIG, "quant_method": "awq"},
        two_groups,
        activations,
    ):
        with pytest.raises(NotImplementedError, match="BF16"):
            packed_weight_quant(dataclasses.replace(config, quantization_config=quant), "none")


def test_a_linears_tensors_are_grouped_under_its_weight():
    codes, scales, _ = _random_weight(4, 64)
    stored = {
        "model.layers.0.mlp.down_proj.weight_packed": compressed_pack(codes),
        "model.layers.0.mlp.down_proj.weight_scale": scales,
        "model.layers.0.mlp.down_proj.weight_shape": torch.tensor([4, 64]),
        "model.layers.0.mlp.down_proj.weight_zero_point": torch.zeros(4, 2, dtype=torch.int8),
        "model.norm.weight": torch.ones(4),
    }
    grouped = group_packed(stored)
    assert set(grouped) == {"model.layers.0.mlp.down_proj.weight", "model.norm.weight"}
    entry = grouped["model.layers.0.mlp.down_proj.weight"]
    assert isinstance(entry, PackedTensors) and entry.shape == (4, 64)
    assert torch.equal(compressed_unpack(entry.packed, entry.scale, entry.shape)[0], codes)
    with pytest.raises(NotImplementedError, match="zero points"):
        group_packed({**stored, "model.layers.0.mlp.down_proj.weight_zero_point": torch.ones(4, 2, dtype=torch.int8)})
    missing = {name: tensor for name, tensor in stored.items() if not name.endswith("weight_scale")}
    with pytest.raises(ValueError, match="weight_scale"):
        group_packed(missing)


def test_shapes_and_orders_the_layout_cannot_hold_are_refused(tmp_path, models):
    packed, _ = models
    write_toy_checkpoint(tmp_path / "small", packed=True, **{key: TINY[key] for key in ("hidden_size", "intermediate_size")})
    with pytest.raises(NotImplementedError, match="does not fit"):
        _load(tmp_path / "small")
    codes, scales, _ = _random_weight(128, 128)
    entry = PackedTensors(compressed_pack(codes), scales, (128, 128))
    with pytest.raises(NotImplementedError, match="stacked after"):
        packed._weight(torch.zeros(8, 128), entry)
    with pytest.raises(ValueError, match="already"):
        _load(tmp_path / "small", weight_quant="w4a16")
