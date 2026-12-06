"""Qwen3.5's 8-bit KV cache (kernels/kv_pairs.py; kv_cache_dtype "fp8") on the CPU.

The byte order and both codecs, the cache's writes and reads, the attention
references against the dequantized cache, whole forwards and the engine
against the full-precision cache; and the kernels' packed decode, whose PTX
text is run here word by word (the Triton kernels themselves run in
benchmarks/qwen35/interp/interp_kv8.py and tests/gpu).
"""

import math
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from tiny_qwen35 import PagedDriver, write_toy_checkpoint  # noqa: E402

from serving.nano_vllm import qwen35  # noqa: E402
from serving.nano_vllm.kernels import kv_pairs as KP  # noqa: E402
from serving.nano_vllm.kernels import rope_cos_sin  # noqa: E402
from serving.nano_vllm.kernels.fp8 import fp8_quantize_reference  # noqa: E402
from serving.nano_vllm.kernels.gated_attention import qk_norm_rope_reference  # noqa: E402
from serving.nano_vllm.kernels.paged_attention import (  # noqa: E402
    paged_decode_attention_reference,
    paged_prefill_attention_reference,
)
from serving.nano_vllm.kernels.block_attention import paged_block_attention_reference  # noqa: E402
from serving.nano_vllm.kv_cache import PagedKVCache  # noqa: E402
from serving.nano_vllm.qwen35 import HybridPagedCache, NanoQwen35ForCausalLM  # noqa: E402

VOCAB = 40
both = pytest.mark.parametrize("codec", KP.KV_CODECS)


@pytest.fixture
def use_codec(monkeypatch):
    return lambda codec: monkeypatch.setenv(qwen35.KV_CODEC_ENV, codec)


# --- the format ---------------------------------------------------------------


def test_a_word_holds_a_dim_and_the_dim_half_a_head_on():
    codes = torch.tensor([[0x01, 0x82, 0x03, 0x84, 0x55, 0x66, 0xF7, 0x08]], dtype=torch.uint8)
    fp8 = KP.pair_codes(codes)
    assert fp8.tolist() == [[0x01, 0x55, 0x82, 0x66, 0x03, 0xF7, 0x84, 0x08]]
    # Each byte its own dim's magnitude under the other dim's sign.
    int8 = KP.pair_codes(codes, "int8")
    assert int8.tolist() == [[0x01, 0x55, 0x02, 0xE6, 0x83, 0x77, 0x04, 0x88]]
    with pytest.raises(ValueError, match="codec"):
        KP.pair_codes(codes, "e5m2")


@both
def test_pairs_are_undone(codec):
    codes = torch.arange(256, dtype=torch.uint8).repeat(3, 1)[:, torch.randperm(256, generator=torch.Generator().manual_seed(0))]
    for tensor in (codes, codes.view(torch.float8_e4m3fn)):
        paired = KP.pair_codes(tensor, codec)
        assert paired.dtype == tensor.dtype and paired.is_contiguous()
        assert torch.equal(KP.unpair_codes(paired, codec).view(torch.uint8), codes)
    # The fp8 codec's are fp8.py's codes.
    x = torch.randn(5, 32)
    stored, scale = KP.kv_pairs_quantize_reference(x)
    want, want_scale = fp8_quantize_reference(x)
    assert torch.equal(KP.unpair_codes(stored), want.view(torch.uint8)) and torch.equal(scale, want_scale)


def test_int8_codes_use_the_full_range_and_stay_within_half_a_step():
    torch.manual_seed(0)
    x = torch.randn(64, 3, 16) * torch.logspace(-3, 3, 64).view(-1, 1, 1)
    codes, scale = KP.int8_quantize_reference(x)
    assert codes.dtype == torch.uint8 and scale.shape == x.shape[:-1]
    assert torch.equal((codes & 0x7F).amax(dim=-1), torch.full_like(scale, 127, dtype=torch.uint8))
    back = KP.int8_dequantize_reference(codes, scale)
    assert ((back - x).abs() <= scale.unsqueeze(-1) * 0.5001).all()
    assert torch.equal(torch.signbit(back), torch.signbit(x))
    zeros, zero_scale = KP.int8_quantize_reference(torch.zeros(3, 16))
    assert torch.equal(zero_scale, torch.ones(3)) and not zeros.any()


def test_int8_is_the_closer_codec_unless_one_value_dwarfs_the_rest():
    """Noise over signal: int8's step is fixed by a vector's largest value,
    e4m3's by each value, about 0.06%. Their break-even is a largest value of
    10.8 times the root mean square of the vector."""
    torch.manual_seed(1)

    def noise(x, codec):
        return float((KP.kv_pairs_dequantize_reference(*KP.kv_pairs_quantize_reference(x, codec), codec) - x).square().sum() / x.square().sum())

    flat = torch.randn(512, 256)  # its largest is about 3 root mean squares
    assert noise(flat, "int8") < noise(flat, "fp8") / 10
    spiky = flat.clone()
    spiky[:, 7] = 40.0
    assert noise(spiky, "int8") > noise(spiky, "fp8")


# --- the kernels' packed decode -------------------------------------------------


def _packed_decodes():
    """The two PTX texts of kernels/kv_pairs.py, fp8's and int8's, as instruction lists."""
    source = (ROOT / "src/serving/nano_vllm/kernels/kv_pairs.py").read_text()
    texts = re.findall(r'asm="""(.*?)"""', source, re.S)
    assert len(texts) == 2
    programs = []
    for text in texts:
        lines = [line.strip() for line in text.strip().strip("{}").split(";")]
        programs.append([re.split(r"[ ,]+", line) for line in lines if line and not line.startswith(".reg")])
    return programs


def _run_ptx(program, word):
    """``program`` on 32-bit registers $2 = ``word`` (int64 tensors): ($0, $1)."""
    registers = {"$2": word}

    def value(name):
        return registers[name] if name in registers else int(name, 0)

    for op, target, *sources in program:
        if op == "and.b32":
            registers[target] = value(sources[0]) & value(sources[1])
        elif op == "shl.b32":
            registers[target] = (value(sources[0]) << value(sources[1])) & 0xFFFFFFFF
        elif op == "prmt.b32":
            pair = value(sources[0]) | (value(sources[1]) << 32)
            select, out = value(sources[2]), 0
            for byte in range(4):
                control = (select >> (4 * byte)) & 0xF
                picked = (pair >> (8 * (control & 7))) & 0xFF
                if control & 8:  # the byte's sign in all its bits
                    picked = (picked >> 7) * 0xFF
                out = out | (picked << (8 * byte))
            registers[target] = out
        else:
            raise AssertionError(f"unknown instruction {op}")
    return registers["$0"], registers["$1"]


def _as_bf16(halves):
    signed = torch.where(halves >= 0x8000, halves - 0x10000, halves).to(torch.int16)
    return signed.view(torch.bfloat16).double()


@pytest.mark.parametrize("codec, factor", [("fp8", 2.0**-120), ("int8", 2.0**-133)])
def test_the_packed_decode_gives_every_words_values(codec, factor):
    """Every 16-bit word, next to any other word in its register: the low
    code's value and the high code's, exactly, in both halves."""
    words = torch.arange(1 << 16)
    other = words[torch.randperm(1 << 16, generator=torch.Generator().manual_seed(2))]
    bytes_ = torch.stack((words & 0xFF, words >> 8), dim=-1).to(torch.uint8)
    want = KP.kv_pairs_dequantize_reference(bytes_, torch.ones(1 << 16), codec).double() * factor
    program = _packed_decodes()[KP.KV_CODECS.index(codec)]
    for shift, register in ((0, words | (other << 16)), (16, other | (words << 16))):
        low, high = ((half >> shift) & 0xFFFF for half in _run_ptx(program, register))
        got = torch.stack((_as_bf16(low), _as_bf16(high)), dim=-1)
        real = ~want.isnan()  # e4m3's NaN code is never written
        assert torch.equal(got[real], want[real])
        if codec == "int8":
            assert real.all()


# --- the cache and the attention references --------------------------------------


def _hybrid_cache(codec, blocks=16):
    config = qwen35.Qwen35Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, layer_types=("full_attention",), linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
    )
    return HybridPagedCache(config, blocks, 4, 1, torch.float32, torch.device("cpu"), "fp8", kv_codec=codec)


@both
def test_cache_update_and_read_sequence_round_trip(codec):
    cache = _hybrid_cache(codec)
    assert cache.quantized and cache.keys[0].shape == (17, 4, 2, 16) and cache.key_scales[0].shape == (17, 4, 2)
    torch.manual_seed(0)
    key, value = torch.randn(6, 2, 16), torch.randn(6, 2, 16) * 50
    slots = torch.tensor([12, 13, 14, 15, 36, 37])
    cache.update(0, slots, key, value)
    stored, scale = KP.kv_pairs_quantize_reference(key, codec)
    assert torch.equal(cache.keys[0].view(torch.uint8).view(-1, 2, 16)[slots], stored)
    assert torch.equal(cache.key_scales[0].view(-1, 2)[slots], scale)
    got_k, got_v = cache.read_sequence(0, [3, 9], 6)
    for got, want in ((got_k, key), (got_v, value)):
        assert got.dtype == torch.float32
        steps = want.abs() / 16 + want.abs().amax(-1, keepdim=True) / 254 * 1.0001
        assert ((got[0].transpose(0, 1) - want).abs() <= steps).all()
    # A cache made as PagedKVCache keeps fp8.py's order (Llama's).
    plain = PagedKVCache(1, 16, 4, 2, 16, torch.float32, "cpu", kv_cache_dtype="fp8")
    plain.update(0, slots, key, value)
    codes, _ = fp8_quantize_reference(key)
    assert torch.equal(plain.keys[0].view(torch.uint8).view(-1, 2, 16)[slots], codes.view(torch.uint8))


def test_bytes_a_block_of_the_9b_model_takes():
    full = PagedKVCache.bytes_per_block(8, 16, 4, 256, torch.bfloat16)
    assert full == 512 * 1024
    assert full / PagedKVCache.bytes_per_block(8, 16, 4, 256, torch.bfloat16, "fp8") == pytest.approx(1.969, abs=1e-3)


@both
def test_attention_references_read_the_dequantized_cache(codec):
    torch.manual_seed(0)
    q_heads, kv_heads, dim, page, scale = 4, 2, 8, 4, 8**-0.5
    (kc, ks), (vc, vs) = (KP.kv_pairs_quantize_reference(torch.randn(17, page, kv_heads, dim), codec) for _ in range(2))
    keys, values = (KP.kv_pairs_dequantize_reference(c, s, codec) for c, s in ((kc, ks), (vc, vs)))
    kv = (kc.view(torch.float8_e4m3fn), vc.view(torch.float8_e4m3fn), ks, vs)  # a cache's storage dtype
    tables = torch.tensor([[3, 1, 4, 16], [9, 2, 16, 16]], dtype=torch.int32)
    lens = torch.tensor([13, 6], dtype=torch.int32)
    query = torch.randn(2, q_heads, dim)
    out = torch.empty_like(query)
    got = KP.paged_decode_attention_pairs(query, *kv, tables, lens, scale, codec, use_triton=True, out=out)
    assert got is out
    assert torch.equal(out, paged_decode_attention_reference(query, keys, values, tables, lens, scale))
    block = torch.randn(2 * 3, q_heads, dim)
    torch.testing.assert_close(
        KP.paged_block_attention_pairs(block, *kv, tables, lens, 3, scale, codec, use_triton=True),
        paged_block_attention_reference(block, keys, values, tables, lens, None, 3, scale, causal=True),
        rtol=0, atol=0,
    )
    prompt = torch.randn(5 + 2, q_heads, dim)
    torch.testing.assert_close(
        KP.paged_prefill_attention_pairs(
            prompt, *kv, tables, torch.tensor([0, 5, 7]), lens, [5, 2], [13, 6], scale, codec, use_triton=True
        ),
        paged_prefill_attention_reference(prompt, keys, values, tables, [5, 2], [13, 6], scale),
        rtol=0, atol=0,
    )


@both
def test_the_cache_write_quantizes_the_full_precision_writes_keys_and_values(codec):
    torch.manual_seed(0)
    heads, kv_heads, dim, rotary, tokens = 4, 2, 16, 4, 5
    proj = torch.randn(tokens, (2 * heads + 2 * kv_heads) * dim + 3)
    scales = (1 + 0.3 * torch.randn(2, dim)).contiguous()
    cos, sin = rope_cos_sin(1.0 / (10000.0 ** (torch.arange(0, rotary, 2, dtype=torch.float32) / rotary)), 48, torch.float32)
    positions, slots = torch.tensor([0, 3, 4, 9, 47]), torch.tensor([0, 5, 6, 7, 30])
    full = [torch.zeros(9, 4, kv_heads, dim) for _ in range(2)]
    want = qk_norm_rope_reference(proj, scales, cos, sin, positions, slots, *full, heads, 1e-6)
    codes = [torch.zeros(9, 4, kv_heads, dim, dtype=torch.float8_e4m3fn) for _ in range(2)]
    vector_scales = [torch.zeros(9, 4, kv_heads) for _ in range(2)]
    got = KP.qk_norm_rope_pairs(
        proj, scales, cos, sin, positions, slots, *codes, *vector_scales, heads, 1e-6, codec, use_triton=True
    )
    assert torch.equal(got, want)
    for cache, scale, reference in zip(codes, vector_scales, full):
        stored, stored_scale = KP.kv_pairs_quantize_reference(reference.view(-1, kv_heads, dim)[slots], codec)
        assert torch.equal(cache.view(torch.uint8).view(-1, kv_heads, dim)[slots], stored)
        assert torch.equal(scale.view(-1, kv_heads)[slots], stored_scale)
        untouched = [slot for slot in range(36) if slot not in slots.tolist()]
        assert not cache.view(torch.uint8).view(-1, kv_heads, dim)[untouched].any()


def test_launch_settings_by_batch_and_dtype():
    decode = [KP.pairs_config(KP.PAIRS_DECODE_CONFIGS, b) for b in (1, 3, 4, 63, 64, 200)]
    assert [(c["block_n"], c["num_stages"]) for c in decode] == [(32, 2), (32, 2), (64, 3), (64, 3), (128, 3), (128, 3)]
    # Verify rows by (sequences, rows a kv head): 32 rows a program, 32 context tokens a tile only from 64
    # sequences with the rows in one row tile.
    shapes = ((1, 64), (1, 24), (16, 24), (63, 24), (64, 24), (64, 32), (64, 33), (64, 64), (200, 24), (200, 64))
    verify = [KP.pairs_verify_config(b, r) for b, r in shapes]
    assert [c["block_n"] for c in verify] == [64, 64, 64, 64, 32, 32, 64, 64, 32, 64]
    assert all(c["block_r"] == 32 and c["rows_first"] and c["skip_empty"] and c["splits_shift"] == 1 for c in verify)
    fp32 = KP.pairs_config(KP.PAIRS_DECODE_CONFIGS, 64, torch.float32)
    assert (fp32["block_n"], fp32["num_stages"]) == (32, 2)
    fp32 = KP.pairs_verify_config(16, 64, torch.float32)
    assert (fp32["block_r"], fp32["block_n"], fp32["rows_first"]) == (16, 32, True)
    assert KP.pairs_prefill_config() is KP.PAIRS_PREFILL_CONFIG
    assert KP.pairs_prefill_config(torch.float32) is KP.PAIRS_FP32_PREFILL_CONFIG


def test_the_kernels_factors_undo_the_prescales_and_the_decoded_values():
    """A score is the dot of the query times 2**60 with decoded values, times
    K's scale and the factor; the output the probabilities times V's scale
    times 2**60 with decoded values, times the factor."""
    scale = 1 / 16
    for codec, dtype, decoded in (("fp8", torch.bfloat16, 2.0**-120), ("int8", torch.bfloat16, 2.0**-133),
                                  ("fp8", torch.float32, 2.0**-120), ("int8", torch.float32, 2.0**-120)):
        score, out = KP._factors(codec, dtype, scale)
        assert 2.0**60 * decoded * score == pytest.approx(scale * math.log2(math.e))
        assert 2.0**60 * decoded * out == 1.0


def test_the_kernels_operands_are_checked():
    kv = [torch.zeros(3, 4, 2, 32, dtype=torch.uint8) for _ in range(2)] + [torch.zeros(3, 4, 2) for _ in range(2)]
    query = torch.zeros(2, 4, 32)
    keys, values, kv_strides, scale_strides = KP._operands(query, *kv, "fp8")
    assert keys.dtype == torch.uint16 and keys.shape == (3, 4, 2, 16)
    assert kv_strides == (128, 32, 16) and scale_strides == (8, 2)
    with pytest.raises(NotImplementedError, match="bf16 or fp32"):
        KP._operands(query.half(), *kv, "fp8")
    with pytest.raises(ValueError, match="codec"):
        KP._operands(query, *kv, "fp4")
    narrow = [t[..., :16].contiguous() for t in kv[:2]] + kv[2:]
    with pytest.raises(ValueError, match="power-of-two"):
        KP._operands(query[..., :16].contiguous(), *narrow, "fp8")
    with pytest.raises(ValueError, match="contiguous"):
        KP._operands(query, kv[0][:, :, :, :].transpose(0, 1).contiguous().transpose(0, 1), kv[1], *kv[2:], "fp8")
    with pytest.raises(ValueError, match="head layouts"):
        KP._operands(torch.zeros(2, 3, 32), *kv, "fp8")


# --- the model ------------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen35kv8") / "toy"
    write_toy_checkpoint(path)
    return path


def _load(path, **settings):
    return NanoQwen35ForCausalLM.from_pretrained(path, device="cpu", use_triton=False, **settings)


def _ids(count, seed):
    return torch.randint(0, VOCAB, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def _verify_step(model, driver, rows):
    """Verify rows (one length) of state slots, and prompt chunks after them."""
    from serving.nano_vllm.metadata import build_batch

    verify = [slot for slot, kind, _ in rows if kind == "verify"]
    ids, positions, slots, tables, contexts, queries = [], [], [], [], [], []
    for slot, _, tokens in rows:
        table = driver.tables.setdefault(slot, [])
        start = driver.lengths.get(slot, 0)
        end = start + len(tokens)
        while len(table) * driver.block_size < end:
            table.append(driver.free.pop())
        ids += tokens
        positions += range(start, end)
        slots += [table[p // 4] * 4 + p % 4 for p in range(start, end)]
        tables.append(list(table))
        contexts.append(end)
        queries.append(len(tokens))
    ids_t, positions_t, metadata = build_batch(
        input_ids=ids, positions=positions, slots=slots, block_tables=tables, context_lens=contexts,
        query_lens=queries, is_prefill=True, null_block=driver.cache.null_block, num_slots=driver.cache.total_slots,
        device=model.device, block_rows=len(verify), state_slots=[slot for slot, _, _ in rows],
    )
    return model.forward_batch(ids_t, positions_t, driver.cache, metadata)


def _logits(model):
    """Every kind of batch: prompts, prompts beside decode rows, decode rows, verify rows beside a prompt."""
    driver = PagedDriver(model, num_blocks=96, num_state_slots=5, block_size=4)
    parts = [driver.step([(0, _ids(13, 1)), (1, _ids(6, 2))])]
    parts.append(driver.step([(0, [5]), (1, [6]), (2, _ids(11, 3))]))
    parts += [driver.step([(slot, [slot + step]) for slot in range(3)]) for step in range(3)]
    parts.append(_verify_step(model, driver, [(0, "verify", [3, 9, 1]), (1, "verify", [7, 7, 2]), (3, "prompt", _ids(9, 4))]))
    return torch.cat(parts), driver.cache


@both
def test_forward_with_an_8_bit_cache_stays_close_to_the_full_precision_one(checkpoint, codec, use_codec):
    use_codec(codec)
    full_model, model = _load(checkpoint), _load(checkpoint, kv_cache_dtype="fp8")
    assert model.kv_codec == codec
    (full, full_cache), (quantized, cache) = _logits(full_model), _logits(model)
    assert cache.quantized and cache.kv_codec == codec and not full_cache.quantized
    assert not torch.equal(full, quantized)
    bound = {"fp8": 0.05, "int8": 0.02}[codec]
    assert (full - quantized).abs().max() < bound * full.abs().max()
    assert torch.nn.functional.cosine_similarity(full, quantized, dim=-1).min() > 1 - bound / 10
    # The Gated DeltaNet states are not the cache's: they differ only through the attention layers' outputs.
    assert cache.recurrent_states[0].dtype == torch.float32


def test_verify_rows_and_decode_steps_read_one_8_bit_cache(checkpoint):
    """The logits of verify rows are those of the decode steps of the same tokens."""
    model = _load(checkpoint, kv_cache_dtype="fp8")
    prompts, blocks = [_ids(9, 1), _ids(14, 2)], [[4, 8, 2, 1], [0, 3, 3, 9]]
    driver = PagedDriver(model, num_blocks=64, num_state_slots=2, block_size=4)
    driver.step(list(enumerate(prompts)))
    verify = _verify_step(model, driver, [(slot, "verify", tokens) for slot, tokens in enumerate(blocks)])
    driver = PagedDriver(model, num_blocks=64, num_state_slots=2, block_size=4)
    driver.step(list(enumerate(prompts)))
    steps = [driver.step([(slot, [tokens[t]]) for slot, tokens in enumerate(blocks)]) for t in range(4)]
    torch.testing.assert_close(verify, torch.stack(steps, dim=1).reshape(-1, VOCAB), rtol=1e-4, atol=1e-4)


def test_the_codec_is_nano_kv_codecs(checkpoint, monkeypatch):
    monkeypatch.delenv(qwen35.KV_CODEC_ENV, raising=False)
    assert qwen35.kv_codec() == qwen35.DEFAULT_KV_CODEC == "int8"
    assert _load(checkpoint, kv_cache_dtype="fp8").kv_codec == "int8"
    monkeypatch.setenv(qwen35.KV_CODEC_ENV, " FP8 ")
    assert qwen35.kv_codec() == "fp8"
    monkeypatch.setenv(qwen35.KV_CODEC_ENV, "int4")
    with pytest.raises(ValueError, match="NANO_KV_CODEC"):
        _load(checkpoint)
    monkeypatch.delenv(qwen35.KV_CODEC_ENV)
    with pytest.raises(NotImplementedError, match="bf16 or fp32"):
        _load(checkpoint, kv_cache_dtype="fp8", dtype="float16")
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        _load(checkpoint, kv_cache_dtype="int8")
    assert _load(checkpoint).new_paged_cache(8, 4).quantized is False


@both
def test_the_load_check_covers_every_kernel_and_refuses_a_failing_one(checkpoint, codec, monkeypatch):
    config = qwen35.Qwen35Config.from_pretrained(checkpoint)
    cpu = torch.device("cpu")
    seen = []
    for name in ("paged_decode_attention_pairs", "paged_block_attention_pairs", "paged_prefill_attention_pairs", "qk_norm_rope_pairs"):
        real = getattr(qwen35, name)
        monkeypatch.setattr(qwen35, name, lambda *a, real=real, name=name, **k: (seen.append(name), real(*a, **k))[1])
    # On the CPU both runs of a check are the reference.
    assert qwen35.kv_pairs_failures(config, torch.float32, cpu, codec) == []
    assert seen.count("qk_norm_rope_pairs") == 2 and seen.count("paged_prefill_attention_pairs") == 2
    assert seen.count("paged_decode_attention_pairs") == 2 * len(KP.PAIRS_DECODE_CONFIGS)
    assert seen.count("paged_block_attention_pairs") == 2 * len(KP.PAIRS_VERIFY_CONFIGS)
    broken = qwen35.paged_block_attention_pairs
    monkeypatch.setattr(
        qwen35, "paged_block_attention_pairs",
        lambda *a, use_triton=False, **k: broken(*a, use_triton=use_triton, **k) * (1.5 if use_triton else 1.0),
    )
    failures = qwen35.kv_pairs_failures(config, torch.float32, cpu, codec)
    assert len(failures) == len(KP.PAIRS_VERIFY_CONFIGS) and all(f.startswith("verify") for f in failures)
    with pytest.raises(RuntimeError, match="use kv_cache_dtype auto"):
        qwen35.check_kv_pairs(config, torch.float32, cpu, codec)
    monkeypatch.setattr(qwen35, "paged_block_attention_pairs", broken)
    qwen35.check_kv_pairs(config, torch.float32, cpu, codec)  # a failure is not remembered


# --- the engine -------------------------------------------------------------------


def _core(checkpoint, **overrides):
    from test_nano_vllm_qwen35_engine import _config

    from serving.nano_vllm.core import EngineCore, load_model

    config = _config(checkpoint, kv_cache_dtype="fp8", **overrides)
    return EngineCore(config, load_model(config))


def _run(core, prompts, max_tokens, arrivals=None):
    from test_nano_vllm_qwen35_engine import _run as run

    return run(core, prompts, max_tokens, arrivals)


def _paged_greedy(checkpoint, prompt, max_tokens):
    """One request alone, every token through the paged path with the 8-bit cache."""
    return _run(_core(checkpoint), [prompt], max_tokens)[0]


@both
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("memory", ["slots", "kv"])
def test_prefix_cache_hits_with_an_8_bit_cache(checkpoint, codec, use_codec, async_scheduling, memory):
    """Requests arriving at different steps, prompts in chunks; then the same
    prompts from checkpoints (in KV blocks: as bytes of an 8-bit cache). The
    tokens are those of each request alone without a prefix cache."""
    use_codec(codec)
    core = _core(
        checkpoint, enable_prefix_cache=True, num_state_checkpoints=8, max_num_batched_tokens=8,
        async_scheduling=async_scheduling, state_checkpoint_memory=memory,
    )
    cache = core.paged_cache
    assert cache.quantized and cache.kv_codec == codec
    if memory == "kv":
        states = cache.state_bytes_per_slot(core.model.config, core.model.dtype)
        assert core.block_manager.checkpoint_blocks == -(-states // cache.kv[:, :, 0].numel())  # a byte a value
    prompts = [_ids(count, 30 + count) for count in (13, 17, 22)]
    expected = [_paged_greedy(checkpoint, prompt, 10) for prompt in prompts]
    assert _run(core, prompts, 10, arrivals=[0, 2, 3]) == expected
    hits = core.block_manager.checkpoint_hits
    assert _run(core, prompts, 10) == expected
    assert core.block_manager.checkpoint_hits > hits


def test_preempted_sequences_recompute_their_8_bit_kv(checkpoint):
    core = _core(checkpoint, num_kvcache_blocks=24, max_num_batched_tokens=64, scheduling="mixed")
    preempted = []
    preempt = core.scheduler.preempt
    core.scheduler.preempt = lambda seq: (preempted.append(seq.seq_id), preempt(seq))[1]
    prompts = [_ids(count, 60 + count) for count in (18, 22, 19)]
    assert _run(core, prompts, 20) == [_paged_greedy(checkpoint, prompt, 20) for prompt in prompts]
    assert preempted


@both
def test_a_drafter_keeps_the_model_dtype_and_the_tokens_are_the_targets(checkpoint, tmp_path, codec, use_codec):
    from test_nano_vllm_qwen35_spec import _drafter_path

    use_codec(codec)
    core = _core(
        checkpoint, speculative_model=_drafter_path(tmp_path), num_speculative_tokens=3, enable_prefix_cache=True,
        num_state_checkpoints=8, max_num_batched_tokens=8,
    )
    drafter = core.proposer.drafter
    assert drafter.kv_cache_dtype == "auto" and not core.proposer.cache.quantized
    assert core.proposer.cache.keys[0].dtype == torch.float32 and core.paged_cache.quantized
    prompts = [_ids(count, 40 + count) for count in (9, 15, 20)]
    expected = [_paged_greedy(checkpoint, prompt, 16) for prompt in prompts]
    assert _run(core, prompts, 16, arrivals=[0, 1, 4]) == expected
    assert core.stats()["spec_num_drafts"] > 0
    assert _run(core, prompts, 16) == expected  # from checkpoints


def test_a_llama_target_gives_its_drafter_its_own_kv_dtype():
    from test_nano_vllm_dflash import _target

    assert getattr(_target(kv_cache_dtype="fp8"), "drafter_kv_cache_dtype", None) is None
    assert NanoQwen35ForCausalLM.drafter_kv_cache_dtype == "auto"
