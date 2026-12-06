"""GPU checks for Qwen3.5's 8-bit KV cache (kernels/kv_pairs.py): the packed decode of every word, the
cache write and the decode, verify and prefill attention kernels at the 9B model's heads against their references,
and the engine with one (CUDA graphs, state checkpoints in KV blocks, a drafter, no compile after the warm-up).

Run on Colab by `benchmarks/qwen35/run_qwen35.sh` (tests step); on a machine
without CUDA every test here is skipped.
"""

import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "unit"))
sys.path.insert(0, str(Path(__file__).parent))

import serving.nano_vllm.qwen35 as qwen35  # noqa: E402
from serving.nano_vllm.core import EngineCore, EngineRequest, load_model  # noqa: E402
from serving.nano_vllm.kernels import kv_pairs as KP  # noqa: E402
from serving.nano_vllm.kernels import rope_cos_sin  # noqa: E402
from serving.nano_vllm.sampling import SamplingOptions  # noqa: E402
from test_nano_vllm_qwen35_gpu import BLOCK_SIZE, SIZES, _config, _ids, _paged_logits, checkpoint  # noqa: E402,F401

BF16, FP32 = torch.bfloat16, torch.float32
HEADS, KV_HEADS, HEAD_DIM, ROTARY, PAGE = 16, 4, 256, 64, 16
SCALE = HEAD_DIM**-0.5
CONFIG = qwen35.Qwen35Config(
    vocab_size=64, hidden_size=4096, intermediate_size=64, num_hidden_layers=1, num_attention_heads=HEADS,
    num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM, layer_types=("full_attention",), linear_num_key_heads=2,
    linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
)
both = pytest.mark.parametrize("codec", KP.KV_CODECS)
dtypes = pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])


# --- the packed decode --------------------------------------------------------


@both
def test_the_packed_decode_of_every_word(codec):
    """What the PTX of _unpack_fp8 and _unpack_int8 makes of all 65,536 words, next to one another and next to others."""
    import triton
    import triton.language as tl

    from serving.nano_vllm.kernels.kv_pairs import _unpack_fp8, _unpack_int8

    @triton.jit
    def unpack(words_ptr, low_ptr, high_ptr, INT8: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        words = tl.load(words_ptr + offsets)
        if INT8:
            low, high = _unpack_int8(words)
        else:
            low, high = _unpack_fp8(words)
        tl.store(low_ptr + offsets, low)
        tl.store(high_ptr + offsets, high)

    generator = torch.Generator().manual_seed(0)
    for order in (torch.arange(1 << 16), torch.randperm(1 << 16, generator=generator)):
        words = order.to(torch.uint16).cuda()
        low, high = (torch.empty(1 << 16, dtype=BF16, device="cuda") for _ in range(2))
        unpack[(256,)](words, low, high, INT8=codec == "int8", BLOCK=256)
        stored = torch.stack((order & 0xFF, order >> 8), dim=-1).to(torch.uint8)
        want = KP.kv_pairs_dequantize_reference(stored, torch.ones(1 << 16), codec).double()
        want *= 2.0 ** (-133 if codec == "int8" else -120)
        got = torch.stack((low, high), dim=-1).cpu().double()
        real = ~want.isnan()  # e4m3's NaN code is never written
        assert torch.equal(got[real], want[real])


# --- the cache write ------------------------------------------------------------


@dtypes
@both
@pytest.mark.parametrize("tokens, extra", [(1, 0), (64, 0), (300, 5), (2048, 64)])
def test_the_cache_write_matches_the_reference(dtype, codec, tokens, extra):
    generator = torch.Generator().manual_seed(tokens)
    proj = (torch.randn(tokens, (2 * HEADS + 2 * KV_HEADS) * HEAD_DIM + extra, generator=generator) * 2).to(dtype).cuda()
    proj[0, 2 * HEADS * HEAD_DIM : (2 * HEADS + 1) * HEAD_DIM] = 0  # an all-zero key
    scales = (1 + 0.3 * torch.randn(2, HEAD_DIM, generator=generator)).cuda()
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, ROTARY, 2, dtype=FP32, device="cuda") / ROTARY))
    cos, sin = rope_cos_sin(inv_freq, 4096, dtype)
    positions = torch.randint(0, 4096, (tokens,), generator=generator).cuda()
    slots = torch.randperm(tokens + 40, generator=generator)[:tokens].cuda()
    blocks = -(-(tokens + 40) // PAGE)
    runs = []
    for use_triton in (True, False):
        kv = [torch.zeros(blocks, PAGE, KV_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn, device="cuda") for _ in range(2)]
        kv += [torch.full((blocks, PAGE, KV_HEADS), 7.0, device="cuda") for _ in range(2)]
        query = KP.qk_norm_rope_pairs(
            proj, scales, cos, sin, positions, slots, *kv, HEADS, 1e-6, codec, use_triton=use_triton
        )
        runs.append((query, *kv))
    (query, *kv), (want_query, *want) = runs
    # bf16: the kernel rounds the rotation once where the reference's operations round it three times.
    near = 1e-5 if dtype == FP32 else 2.0**-6
    assert bool(((query.float() - want_query.float()).abs() <= near * want_query.float().abs().amax(-1, keepdim=True)).all())
    if dtype == BF16:  # the three quarters that do not turn are rounded once in both
        assert float((query == want_query).float().mean()) > 0.5
    for i in (0, 1):
        got_scales, want_scales = kv[i + 2].view(-1, KV_HEADS), want[i + 2].view(-1, KV_HEADS)
        torch.testing.assert_close(got_scales, want_scales, rtol=near, atol=0)
        got, reference = (
            KP.kv_pairs_dequantize_reference(c[i], c[i + 2], codec).view(-1, KV_HEADS, HEAD_DIM) for c in (kv, want)
        )
        largest = reference.abs().amax(-1, keepdim=True)
        # A code's step, where a rounding went the other way: an eighth of the value (e4m3) or the scale (int8).
        step = reference.abs() / 8 + largest / 448 if codec == "fp8" else largest / 127
        assert bool(((got - reference).abs() <= step * 1.01 + near * largest * 2).all())
        if i == 1 or dtype == FP32:  # the values are the projection's: quantized alike but for the division's last bit
            same = kv[i].view(torch.uint8) == want[i].view(torch.uint8)
            assert float(same.float().mean()) > 0.999
    written = torch.zeros(blocks * PAGE, dtype=torch.bool, device="cuda")
    written[slots] = True
    assert not kv[0].view(torch.uint8).view(blocks * PAGE, -1)[~written].any()
    assert bool((kv[2].view(blocks * PAGE, -1)[~written] == 7.0).all())


# --- attention --------------------------------------------------------------------


def _filled(codec, dtype, contexts, seed=0):
    """A pairs cache of random K and V (rounded to ``dtype`` as the model's are) over shuffled blocks."""
    generator = torch.Generator().manual_seed(seed)
    need = [-(-context // PAGE) for context in contexts]
    blocks = sum(need) + 3
    shape = (blocks + 1, PAGE, KV_HEADS, HEAD_DIM)
    kv = []
    for factor in (1.0, 3.0):
        x = (torch.randn(shape, generator=generator) * factor).to(dtype).cuda()
        kv.append(KP.kv_pairs_quantize_reference(x, codec))
    ids = torch.randperm(blocks, generator=generator)[: sum(need)]
    width = -(-max(max(need), 1) // 16) * 16
    tables = torch.full((len(contexts), width), blocks, dtype=torch.int32)  # padding: the null block
    start = 0
    for row, count in enumerate(need):
        tables[row, :count] = ids[start : start + count]
        start += count
    lens = torch.tensor(contexts, dtype=torch.int32, device="cuda")
    return (kv[0][0], kv[1][0], kv[0][1], kv[1][1]), tables.cuda(), lens


def _query(rows, dtype, seed=9):
    return torch.randn(rows, HEADS, HEAD_DIM, generator=torch.Generator().manual_seed(seed)).to(dtype).cuda()


def _near(got, want, dtype):
    assert got.dtype == want.dtype == dtype
    error = (got.float() - want.float()).abs()
    tolerance = 1e-4 if dtype == FP32 else 2e-2
    assert bool(error.mean() <= tolerance * want.float().abs().mean()), float(error.mean() / want.float().abs().mean())
    assert bool(error.max() <= 5 * tolerance * want.float().abs().max()), float(error.max())


@both
@pytest.mark.parametrize("contexts, dtype", [
    ([1], BF16), ([77], BF16), ([4097], BF16), ([1000, 0, 300, 17], BF16), ([900 - 41 * i for i in range(16)], BF16),
    ([600 - 7 * i for i in range(64)], BF16), ([300 - i for i in range(128)], BF16),
    ([1000, 0, 300, 17], FP32), ([600 - 7 * i for i in range(64)], FP32),
], ids=lambda v: {BF16: "bf16", FP32: "fp32"}.get(v) if isinstance(v, torch.dtype) else f"{len(v)}x{max(v)}")
def test_decode_attention_matches_the_reference(dtype, codec, contexts):
    kv, tables, lens = _filled(codec, dtype, contexts)
    query = _query(len(contexts), dtype)
    got = KP.paged_decode_attention_pairs(query, *kv, tables, lens, SCALE, codec, use_triton=True)
    _near(got, KP.paged_decode_attention_pairs(query, *kv, tables, lens, SCALE, codec), dtype)
    out = torch.empty_like(query)
    assert KP.paged_decode_attention_pairs(query, *kv, tables, lens, SCALE, codec, use_triton=True, out=out) is out
    assert torch.equal(out, got)


@both
@pytest.mark.parametrize("config", [
    dict(block_n=n, num_warps=w, num_stages=s) for n, w, s in ((32, 4, 1), (32, 4, 2), (64, 4, 3), (64, 8, 1), (128, 4, 2), (128, 8, 2))
], ids=lambda c: f"n{c['block_n']}w{c['num_warps']}s{c['num_stages']}")
def test_decode_attention_in_other_tiles(codec, config):
    kv, tables, lens = _filled(codec, BF16, [700, 33, 130])
    query = _query(3, BF16)
    want = KP.paged_decode_attention_pairs(query, *kv, tables, lens, SCALE, codec)
    for splits in (1, 4):
        got = KP.paged_decode_attention_pairs(
            query, *kv, tables, lens, SCALE, codec, use_triton=True, num_splits=splits, config=config
        )
        _near(got, want, BF16)


@both
@pytest.mark.parametrize("q_max, contexts, dtype", [
    (16, [2100], BF16), (6, [90], BF16), (16, [800, 0, 300, 40], BF16), (6, [400 - 20 * i for i in range(16)], BF16),
    (16, [1024] * 16, BF16), (16, [500 - 5 * i for i in range(64)], BF16), (2, [64, 65, 31], BF16),
    (16, [800, 0, 300, 40], FP32),
], ids=lambda v: {BF16: "bf16", FP32: "fp32"}.get(v) if isinstance(v, torch.dtype) else (
    str(v) if isinstance(v, int) else f"{len(v)}x{max(v)}"))
def test_verify_attention_matches_the_reference(dtype, codec, q_max, contexts):
    kv, tables, lens = _filled(codec, dtype, contexts)
    query = _query(len(contexts) * q_max, dtype)
    got = KP.paged_block_attention_pairs(query, *kv, tables, lens, q_max, SCALE, codec, use_triton=True)
    _near(got, KP.paged_block_attention_pairs(query, *kv, tables, lens, q_max, SCALE, codec), dtype)


@both
@pytest.mark.parametrize("rows_first, skip_empty, block_r, block_n", [
    (False, False, 16, 32), (True, False, 32, 32), (False, True, 32, 64), (True, True, 64, 32),
])
def test_verify_attention_in_other_launches(codec, rows_first, skip_empty, block_r, block_n):
    kv, tables, lens = _filled(codec, BF16, [300, 47, 900])
    query = _query(3 * 16, BF16)
    want = KP.paged_block_attention_pairs(query, *kv, tables, lens, 16, SCALE, codec)
    config = dict(block_r=block_r, block_n=block_n, num_warps=4, num_stages=2, rows_first=rows_first, skip_empty=skip_empty)
    for splits in (1, 8):
        got = KP.paged_block_attention_pairs(
            query, *kv, tables, lens, 16, SCALE, codec, use_triton=True, num_splits=splits, config=config
        )
        _near(got, want, BF16)


@both
@pytest.mark.parametrize("lens, dtype", [
    (((150, 70), (97, 0), (1, 300)), BF16), (((1024, 0),), BF16), (((272, 2048),), BF16), (((5, 40),) * 6, BF16),
    (((150, 70), (97, 0), (1, 300)), FP32),
], ids=lambda v: {BF16: "bf16", FP32: "fp32"}.get(v) if isinstance(v, torch.dtype) else (
    "+".join(f"{n}after{c}" for n, c in v[:3])))
def test_prefill_attention_matches_the_reference(dtype, codec, lens):
    news, contexts = [new for new, _ in lens], [new + old for new, old in lens]
    kv, tables, context_lens = _filled(codec, dtype, contexts)
    cu = torch.tensor([sum(news[:i]) for i in range(len(news) + 1)], dtype=torch.int32, device="cuda")
    query = _query(sum(news), dtype)
    args = (query, *kv, tables, cu, context_lens, news, contexts, SCALE, codec)
    want = KP.paged_prefill_attention_pairs(*args)
    _near(KP.paged_prefill_attention_pairs(*args, use_triton=True), want, dtype)
    if dtype == BF16:
        for block_m, block_n, warps, stages in ((64, 32, 4, 2), (64, 64, 8, 2), (128, 32, 8, 2)):
            config = dict(block_m=block_m, block_n=block_n, num_warps=warps, num_stages=stages)
            _near(KP.paged_prefill_attention_pairs(*args, use_triton=True, config=config), want, dtype)


@both
def test_codes_that_decode_to_subnormals_count(codec):
    """Every int8 code, and e4m3's own subnormals, are bf16 subnormals once decoded: the tensor cores have to multiply
    them as they are. Keys whose largest value is far above the rest, and a query that only sees the rest."""
    small, strength = {"int8": (3 / 127, 100.0), "fp8": (1.5e-5, 1e5)}[codec]
    (keys, values, key_scales, value_scales), tables, lens = _filled(codec, BF16, [200])
    x = torch.randn(keys.shape, generator=torch.Generator().manual_seed(3)) * small
    x[..., 0] = 1.0
    keys, key_scales = KP.kv_pairs_quantize_reference(x.cuda(), codec)
    kv = (keys, values, key_scales, value_scales)
    query = (_query(1, FP32) * strength).to(BF16)
    query[..., 0] = 0
    got = KP.paged_decode_attention_pairs(query, *kv, tables, lens, SCALE, codec, use_triton=True)
    want = KP.paged_decode_attention_pairs(query, *kv, tables, lens, SCALE, codec)
    flat = KP.paged_decode_attention_pairs(query * 0, *kv, tables, lens, SCALE, codec)
    assert float((want - flat).float().abs().mean()) > 10 * float((got - want).float().abs().mean())
    _near(got, want, BF16)


@both
def test_the_load_check_passes_at_the_9b_sizes(codec):
    with torch.inference_mode():
        assert qwen35.kv_pairs_failures(CONFIG, BF16, torch.device("cuda"), codec) == []


# --- the model and the engine -------------------------------------------------------


def _load(path, **settings):
    return qwen35.NanoQwen35ForCausalLM.from_pretrained(path, device="cuda", kv_cache_dtype="fp8", **settings)


@both
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_the_paged_path_on_the_kernels_matches_the_reference_path(checkpoint, monkeypatch, codec, dtype):  # noqa: F811
    """Prefill, a mixed step and decode steps with the attention layers on the pairs kernels, against the same
    model on the reference operations over an 8-bit cache, and near the full-precision cache."""
    monkeypatch.setenv(qwen35.KV_CODEC_ENV, codec)
    logits = []
    for backend in ("triton", "torch"):
        model = _load(checkpoint, dtype=dtype, attention_backend=backend, linear_backend="torch")
        model.gdn_backend = model.gdn_prefill_backend = model.norm_backend = "torch"
        model.fuse_backend = backend
        assert model.kv_codec == codec and model.fused == {"attention"}
        logits.append(_paged_logits(model)[1])
    model = qwen35.NanoQwen35ForCausalLM.from_pretrained(
        checkpoint, device="cuda", dtype=dtype, attention_backend="torch", linear_backend="torch"
    )
    model.gdn_backend = model.gdn_prefill_backend = model.norm_backend = model.fuse_backend = "torch"
    full = _paged_logits(model)[1]
    for slot, got in logits[0].items():
        want = logits[1][slot].float()
        near = 2e-3 if dtype == "float32" else 0.05
        assert float((got.float() - want).abs().max()) <= near * float(want.abs().max())
        assert float((got.float() - full[slot].float()).abs().mean()) <= 0.05 * float(full[slot].float().abs().mean())


def _run(core, prompts, max_tokens, arrivals=None):
    arrivals = arrivals or [0] * len(prompts)
    tokens, finished, step = {index: [] for index in range(len(prompts))}, set(), 0
    while len(finished) < len(prompts):
        for index, prompt in enumerate(prompts):
            if arrivals[index] == step:
                core.add_request(EngineRequest(index, prompt, SamplingOptions(max_tokens=max_tokens, temperature=0.0)))
        for output in core.step():
            assert output.error is None, output.error
            if output.token_id is not None:
                tokens[output.req_id].append(output.token_id)
            if output.finished:
                finished.add(output.req_id)
        step += 1
        assert step < 3000
    while core.has_work():
        core.step()
    return [tokens[index] for index in range(len(prompts))]


def _core(path, **overrides):
    config = _config(path, kv_cache_dtype="fp8", **overrides)
    core = EngineCore(config, load_model(config))
    core.capture_graphs()
    return core


@both
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_the_engine_with_graphs_and_checkpoints_gives_the_eager_engines_tokens(
    checkpoint, monkeypatch, codec, async_scheduling,  # noqa: F811
):
    """fp32: the tokens of requests arriving at different steps, then again from state checkpoints in (8-bit) KV
    blocks, are those of an eager engine without a prefix cache."""
    monkeypatch.setenv(qwen35.KV_CODEC_ENV, codec)
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    plain = _core(checkpoint, enforce_eager=True, num_state_checkpoints=0)
    expected = _run(plain, prompts, 24)
    core = _core(
        checkpoint, async_scheduling=async_scheduling, enable_prefix_cache=True, num_kvcache_blocks=2048,
        state_checkpoint_interval=32,
    )  # a checkpoint of the toy's states takes about 200 of its 8-bit blocks
    assert core.paged_cache.quantized and core.paged_cache.kv_codec == codec
    assert core.block_manager.memory == "kv" and core.model_runner._graphs is not None
    assert _run(core, prompts, 24, arrivals=[0, 0, 4]) == expected
    hits = core.block_manager.checkpoint_hits
    assert _run(core, prompts, 24, arrivals=[0, 1, 2]) == expected
    assert core.block_manager.checkpoint_hits > hits


@both
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_a_drafter_next_to_an_8_bit_target(checkpoint, tmp_path, monkeypatch, codec, async_scheduling):  # noqa: F811
    """fp32: the cycles (captured as CUDA graphs) give the tokens of the engine without a drafter; the drafter's KV
    keeps the model dtype."""
    from test_nano_vllm_dflash import _drafter_state, _save_checkpoint
    from test_nano_vllm_qwen35_spec_gpu import DRAFTER

    monkeypatch.setenv(qwen35.KV_CODEC_ENV, codec)
    drafter = str(_save_checkpoint(tmp_path / "drafter", DRAFTER, _drafter_state(DRAFTER, seed=2)))
    prompts = [_ids(40, 7), _ids(9, 8), _ids(75, 9)]
    expected = _run(_core(checkpoint, enforce_eager=True, num_state_checkpoints=0), prompts, 24)
    core = _core(
        checkpoint, speculative_model=drafter, num_speculative_tokens=4, async_scheduling=async_scheduling,
    )
    assert core.paged_cache.quantized and not core.proposer.cache.quantized
    assert _run(core, prompts, 24, arrivals=[0, 0, 4]) == expected
    assert core.stats()["spec_num_drafts"] > 0


@both
def test_no_kernel_compiles_after_warm_up_with_an_8_bit_cache(checkpoint, monkeypatch, codec):  # noqa: F811
    from test_nano_vllm_qwen35_warmup_gpu import _requests
    from test_nano_vllm_warmup import _TritonCompiles

    monkeypatch.setenv(qwen35.KV_CODEC_ENV, codec)
    core = _core(
        checkpoint, dtype="bfloat16", num_kvcache_blocks=512, max_num_seqs=16, max_num_batched_tokens=160,
        max_model_len=512, cuda_graph_max_bs=8,
    )
    rng, pending, steps = random.Random(1), _requests(64), 0
    with _TritonCompiles() as compiles:
        while pending or core.has_work():
            if pending and steps % 2 == 0:
                for _ in range(rng.randrange(1, 11)):
                    if pending:
                        core.add_request(pending.pop(0))
            for output in core.step():
                assert output.error is None, output.error
            steps += 1
            assert steps < 5000
    assert compiles.kernels == [], compiles.kernels


def test_sizing_counts_an_8_bit_targets_blocks_and_a_drafters_bf16_ones(checkpoint, tmp_path):  # noqa: F811
    from serving.nano_vllm.kv_cache import PagedKVCache

    model = _load(checkpoint, dtype="bfloat16")
    cache = model.new_paged_cache(8, BLOCK_SIZE)
    per_block = PagedKVCache.bytes_per_block(
        model.num_kv_layers, BLOCK_SIZE, SIZES["num_key_value_heads"], SIZES["head_dim"], model.dtype, model.kv_cache_dtype
    )
    tensors = (*cache.keys, *cache.values, *cache.key_scales, *cache.value_scales)
    assert sum(t.numel() * t.element_size() for t in tensors) == per_block * 9
    assert model.drafter_kv_cache_dtype == "auto"
