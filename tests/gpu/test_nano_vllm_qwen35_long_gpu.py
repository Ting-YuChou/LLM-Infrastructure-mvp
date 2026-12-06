"""Q7: the attention kernels at Qwen3.5-9B's heads past
8,192 tokens of context. The other kernel tests stop at 4,097 tokens and use Llama's
and a tiny model's heads; serving long outputs takes the decode kernel (one query a
sequence, its split count fixed by the batch size), the verify kernel (a block of
queries, causal) and the DFlash drafter's attention (a block, bidirectional, 32
heads on 8 of 128; since Q7c its sliding layers causal within a
window of 4,096) over contexts of up to 32k tokens, from a cache of tens of
thousands of blocks."""

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from serving.nano_vllm.kernels.block_attention import (  # noqa: E402
    block_config,
    paged_block_attention,
    paged_block_attention_reference,
)
from serving.nano_vllm.kernels.paged_attention import (  # noqa: E402
    decode_num_splits,
    is_triton_available,
    launch_env,
    paged_decode_attention,
    paged_decode_attention_reference,
)
from serving.nano_vllm.dflash import drafter_block_config  # noqa: E402
from serving.nano_vllm.qwen35 import (  # noqa: E402
    BLOCK_ATTENTION_WIDE_HEAD,
    BLOCK_ATTENTION_WIDE_ROWS,
    DRAFTER_BLOCK_LAUNCH,
    verify_block_launch,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_triton_available(),
    reason="requires CUDA and Triton",
)

QWEN_9B = (16, 4, 256)  # q heads, kv heads, head_dim of the 8 attention layers
DRAFTER = (32, 8, 128)  # the DFlash drafter's layers
PAGE = 16


def _long_case(context_lens, heads, q_rows=1, cache_blocks=None, seed=0):
    """A bf16 cache (``cache_blocks`` blocks, default just enough, plus the null
    block), each sequence's blocks drawn at random from all of them (so the
    ids run as high as a serving cache's), and ``q_rows`` queries a sequence."""
    q_heads, kv_heads, head_dim = heads
    generator = torch.Generator().manual_seed(seed)
    need = [-(-c // PAGE) for c in context_lens]
    blocks = max(cache_blocks or 0, sum(need) + 4)
    shape = (blocks + 1, PAGE, kv_heads, head_dim)
    keys = torch.randn(shape, generator=generator).to(torch.bfloat16).cuda()
    values = torch.randn(shape, generator=generator).to(torch.bfloat16).cuda()
    ids = torch.randperm(blocks, generator=generator)[: sum(need)]
    width = max(need)
    tables = torch.full((len(context_lens), width), blocks, dtype=torch.int32)  # padding: the null block
    start = 0
    for row, count in enumerate(need):
        tables[row, :count] = ids[start : start + count]
        start += count
    query = torch.randn(len(context_lens) * q_rows, q_heads, head_dim, generator=generator).to(torch.bfloat16).cuda()
    lens = torch.tensor(context_lens, dtype=torch.int32, device="cuda")
    return query, keys, values, tables.cuda(), lens


DECODE_CASES = [  # (batch, context): the A100's 32, 8 and 2 splits a sequence
    (1, 8193),
    (1, 16384),
    (1, 32769),
    (16, 16384),
    (64, 4096),
]


@pytest.mark.parametrize("batch, context", DECODE_CASES, ids=[f"b{b}_ctx{c}" for b, c in DECODE_CASES])
def test_decode_kernel_at_long_contexts(batch, context):
    # Lengths around the context: one past a tile, a whole page, the context itself.
    lens = [max(1, context - (i * 37) % 300) for i in range(batch)]
    query, keys, values, tables, lens_t = _long_case(lens, QWEN_9B)
    scale = 1.0 / math.sqrt(QWEN_9B[2])
    splits = decode_num_splits(batch, QWEN_9B[1], query.device)
    out = paged_decode_attention(query, keys, values, tables, lens_t, scale, use_triton=True)
    expected = paged_decode_attention_reference(query, keys, values, tables, lens_t, scale)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2, msg=f"{splits} splits")


def test_decode_kernel_reads_a_serving_sized_cache():
    """48,000 blocks (1.5 GiB a tensor, as a cache with few state checkpoints
    holds): a 16k context whose blocks lie anywhere in it."""
    query, keys, values, tables, lens_t = _long_case([16384, 9000], QWEN_9B, cache_blocks=48000, seed=1)
    assert int(tables.max()) > 40000
    scale = 1.0 / math.sqrt(QWEN_9B[2])
    out = paged_decode_attention(query, keys, values, tables, lens_t, scale, use_triton=True)
    expected = paged_decode_attention_reference(query, keys, values, tables, lens_t, scale)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)


VERIFY_CASES = [(1, 16400), (1, 32768), (4, 16384), (16, 8192)]


@pytest.mark.parametrize("batch, context", VERIFY_CASES, ids=[f"b{b}_ctx{c}" for b, c in VERIFY_CASES])
@pytest.mark.parametrize("q_max", [16, 7])
def test_verify_kernel_at_long_contexts(batch, context, q_max):
    """The target's verify rows as qwen35.py launches them: causal within the
    block, at most BLOCK_ATTENTION_WIDE_ROWS query rows a program for 256-wide heads."""
    assert QWEN_9B[2] > BLOCK_ATTENTION_WIDE_HEAD
    lens = [context - (i * 53) % 200 for i in range(batch)]
    query, keys, values, tables, lens_t = _long_case(lens, QWEN_9B, q_rows=q_max, seed=2)
    scale = 1.0 / math.sqrt(QWEN_9B[2])
    config = dict(block_config(batch, *launch_env(query)))
    config["block_r"] = min(config.get("block_r", BLOCK_ATTENTION_WIDE_ROWS), BLOCK_ATTENTION_WIDE_ROWS)
    out = paged_block_attention(
        query, keys, values, tables, lens_t, None, q_max, scale, causal=True, use_triton=True, config=config,
    )
    expected = paged_block_attention_reference(query, keys, values, tables, lens_t, None, q_max, scale, True)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("batch, context", [(1, 16400), (4, 16384)], ids=["b1_ctx16400", "b4_ctx16384"])
def test_drafter_attention_at_long_contexts(batch, context):
    """The drafter's block of 16 (its anchor and 15 masks) attending to the whole
    context and the whole block: its full layer, and every layer without
    layer_attention."""
    lens = [context - (i * 29) % 100 for i in range(batch)]
    query, keys, values, tables, lens_t = _long_case(lens, DRAFTER, q_rows=16, seed=3)
    scale = 1.0 / math.sqrt(DRAFTER[2])
    out = paged_block_attention(query, keys, values, tables, lens_t, None, 16, scale, causal=False, use_triton=True)
    expected = paged_block_attention_reference(query, keys, values, tables, lens_t, None, 16, scale, False)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)


WINDOW_CASES = [  # (batch, context, causal, window)
    (1, 16400, True, 4096),  # the drafter's sliding layers
    (4, 16384, True, 4096),
    (2, 32768, True, 4096),
    (16, 8192, True, 4096),
    (64, 6000, True, 4096),
    (1, 3000, True, 4096),  # the window reaching past the context's start
    (2, 9000, False, 4096),  # a window on both sides
    (3, 2048, True, 37),  # windows that cut pages and splits
]


@pytest.mark.parametrize(
    "batch, context, causal, window", WINDOW_CASES,
    ids=[f"b{b}_ctx{c}_{'causal' if k else 'both'}_w{w}" for b, c, k, w in WINDOW_CASES],
)
def test_drafter_window_at_long_contexts(batch, context, causal, window):
    """Q7c: the drafter's block in a sliding layer, as layer_attention
    runs it (the DFlash reference's mask: p - k < window, causal), from the
    kernel's own block configs; it reads only the keys after the first query's
    window."""
    lens = [context - (i * 29) % 100 for i in range(batch)]
    query, keys, values, tables, lens_t = _long_case(lens, DRAFTER, q_rows=16, seed=4)
    scale = 1.0 / math.sqrt(DRAFTER[2])
    out = paged_block_attention(
        query, keys, values, tables, lens_t, None, 16, scale, causal=causal, use_triton=True, window=window,
    )
    expected = paged_block_attention_reference(
        query, keys, values, tables, lens_t, None, 16, scale, causal, window=window,
    )
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)


ROWS_FIRST_CASES = [  # (heads, batch, context, q_max, causal, window, launch over the model's)
    (QWEN_9B, 16, 8192, 16, True, 0, {}),  # 2 splits x 4 row tiles
    (QWEN_9B, 16, 4096, 6, True, 0, {}),  # 2 row tiles
    (QWEN_9B, 64, 2048, 16, True, 0, {}),  # 2 splits x 4 row tiles, 2,048 programs
    (QWEN_9B, 1, 16400, 7, True, 0, {}),  # 16 splits
    (QWEN_9B, 8, 4096, 16, True, 0, {"block_r": 32, "block_n": 32, "num_warps": 8}),
    (DRAFTER, 16, 8192, 16, True, 4096, {}),  # a sliding layer: 1 split x 4 row tiles
    (DRAFTER, 16, 8192, 16, False, 0, {}),  # the full layer
    (DRAFTER, 16, 6000, 16, True, 4096, {"block_r": 64, "num_warps": 8}),
    (QWEN_9B, 16, 8192, 16, True, 0, {"splits_shift": 1}),  # speculative_block_launch's verify launch at b16
    (QWEN_9B, 16, 8192, 16, True, 0, {"splits_shift": 1, "block_r": 32, "block_n": 32}),  # with Q7j's tile
    (QWEN_9B, 1, 16400, 7, True, 0, {"block_n": 32}),  # and at b1, 16 rows a program
    (DRAFTER, 16, 8192, 16, True, 4096, {"block_r": 64}),  # and its drafter launch: a sliding layer
    (DRAFTER, 16, 8192, 16, False, 0, {"block_r": 64}),  # the full layer
]


@pytest.mark.parametrize(
    "heads, batch, context, q_max, causal, window, launch", ROWS_FIRST_CASES,
    ids=[f"{'target' if h == QWEN_9B else 'drafter'}_b{b}_ctx{c}_q{q}_{'causal' if k else 'both'}_w{w}"
         f"{'_' + '_'.join(f'{key}{value}' for key, value in extra.items()) if extra else ''}"
         for h, b, c, q, k, w, extra in ROWS_FIRST_CASES],
)
def test_block_attention_rows_first_is_the_same_bits(heads, batch, context, q_max, causal, window, launch):
    """block_attention's rows_first launches the same programs in another order:
    the output is the batch-first grid's bit for bit, and the reference's."""
    lens = [context - (i * 53) % 200 for i in range(batch)]
    query, keys, values, tables, lens_t = _long_case(lens, heads, q_rows=q_max, seed=5)
    scale = 1.0 / math.sqrt(heads[2])
    config = dict(block_config(batch, *launch_env(query)))
    if heads[2] > BLOCK_ATTENTION_WIDE_HEAD:
        config["block_r"] = min(config.get("block_r", BLOCK_ATTENTION_WIDE_ROWS), BLOCK_ATTENTION_WIDE_ROWS)
    config.update(launch)
    outs = [
        paged_block_attention(
            query, keys, values, tables, lens_t, None, q_max, scale, causal=causal, use_triton=True,
            config=dict(config, rows_first=rows_first), window=window,
        )
        for rows_first in (False, True)
    ]
    assert torch.equal(outs[0], outs[1])
    expected = paged_block_attention_reference(
        query, keys, values, tables, lens_t, None, q_max, scale, causal, window=window,
    )
    torch.testing.assert_close(outs[1].float(), expected.float(), rtol=2e-2, atol=2e-2)


SKIP_EMPTY_CASES = [  # (heads, batch, context, q_max, causal, window, launch over the model's)
    (QWEN_9B, 1, 300, 16, True, 0, {}),  # 16 splits, 3 used
    (QWEN_9B, 4, 400, 16, True, 0, {"splits_shift": 1}),  # 16 splits, 2 to 4 used
    (QWEN_9B, 16, 300, 6, True, 0, {"splits_shift": 1}),  # 4 splits, 1 to 3 used
    (QWEN_9B, 8, 700, 16, True, 0, {"splits_shift": 1}),  # 8 splits, 5 or 6 used
    (QWEN_9B, 16, 7168, 16, True, 0, {"splits_shift": 1}),  # every split used
    (QWEN_9B, 1, 300, 16, True, 0, {"block_n": 32}),  # Q7j's tile: splits of 64 tokens or more, 5 of 16 used
    (QWEN_9B, 4, 400, 16, True, 0, {"splits_shift": 1, "block_r": 32, "block_n": 32}),  # 4 to 7 of 16 used
    (QWEN_9B, 16, 200, 6, True, 0, {"splits_shift": 1, "block_r": 32, "block_n": 32}),  # 1 row tile, 1 to 4 of 4
    (DRAFTER, 4, 260, 16, True, 4096, {"block_r": 64}),  # a sliding layer, 4 splits, 1 to 3 used
    (DRAFTER, 2, 1000, 16, False, 9, {"block_r": 64}),  # a window of 9 both ways: 1 of 16 splits used
    (DRAFTER, 1, 500, 16, False, 0, {"block_r": 64}),  # the full layer, 16 splits, 4 used
]


def _nan_empty(real):
    """torch.empty with every floating tensor NaN: a partial result the split
    kernel never stored poisons the output wherever the reduce reads it."""

    def empty(*args, **kwargs):
        out = real(*args, **kwargs)
        if out.is_floating_point():
            out.fill_(float("nan"))
        return out

    return empty


@pytest.mark.parametrize(
    "heads, batch, context, q_max, causal, window, launch", SKIP_EMPTY_CASES,
    ids=[f"{'target' if h == QWEN_9B else 'drafter'}_b{b}_ctx{c}_q{q}_{'causal' if k else 'both'}_w{w}"
         f"{'_' + '_'.join(f'{key}{value}' for key, value in extra.items()) if extra else ''}"
         for h, b, c, q, k, w, extra in SKIP_EMPTY_CASES],
)
def test_block_attention_skip_empty_is_the_same_bits(heads, batch, context, q_max, causal, window, launch, monkeypatch):
    """block_attention's skip_empty, with rows
    first as speculative_block_launch runs it: the splits past a short
    context store nothing and the reduce does not read them (its scratch
    buffers start NaN here), and the output is the batch-first grid's without
    it, bit for bit, and the reference's."""
    lens = [context - (i * 53) % 200 for i in range(batch)]
    query, keys, values, tables, lens_t = _long_case(lens, heads, q_rows=q_max, seed=8)
    scale = 1.0 / math.sqrt(heads[2])
    config = dict(block_config(batch, *launch_env(query)))
    if heads[2] > BLOCK_ATTENTION_WIDE_HEAD:
        config["block_r"] = min(config.get("block_r", BLOCK_ATTENTION_WIDE_ROWS), BLOCK_ATTENTION_WIDE_ROWS)
    config.update(launch)
    base = paged_block_attention(
        query, keys, values, tables, lens_t, None, q_max, scale, causal=causal, use_triton=True,
        config=config, window=window,
    )
    monkeypatch.setattr(torch, "empty", _nan_empty(torch.empty))
    out = paged_block_attention(
        query, keys, values, tables, lens_t, None, q_max, scale, causal=causal, use_triton=True,
        config=dict(config, rows_first=True, skip_empty=True), window=window,
    )
    monkeypatch.undo()
    assert torch.equal(out, base)
    expected = paged_block_attention_reference(
        query, keys, values, tables, lens_t, None, q_max, scale, causal, window=window,
    )
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)


TUNED_CASES = [
    (4, 12864, 16), (16, 7168, 16), (16, 2880, 6), (64, 2048, 6), (32, 4096, 16),
    (1, 14136, 16), (2, 3000, 6),  # Q7j's tile of 16 rows
]


@pytest.mark.parametrize("batch, context, q_max", TUNED_CASES, ids=[f"b{b}_ctx{c}_q{q}" for b, c, q in TUNED_CASES])
def test_speculative_block_launch_matches_the_reference(batch, context, q_max):
    """speculative_block_launch at the step shapes
    Q7g measured, contexts spread from half to one and a half times: the
    target's tuned verify launch (rows first, twice the splits from 4
    sequences, since Q7j 32 context tokens a tile with 16 rows up to 3
    sequences and 32 from 4) and the drafter's (block_r 64) in a sliding and
    the full layer, each against the reference."""
    lens = [max(q_max, round(context * (0.5 + i / max(batch - 1, 1)))) for i in range(batch)]
    query, keys, values, tables, lens_t = _long_case(lens, QWEN_9B, q_rows=q_max, seed=6)
    scale = 1.0 / math.sqrt(QWEN_9B[2])
    out = paged_block_attention(
        query, keys, values, tables, lens_t, None, q_max, scale, causal=True, use_triton=True,
        config=verify_block_launch(batch, *launch_env(query), tuned=True),
    )
    expected = paged_block_attention_reference(query, keys, values, tables, lens_t, None, q_max, scale, True)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)
    query, keys, values, tables, lens_t = _long_case(lens, DRAFTER, q_rows=q_max, seed=7)
    scale = 1.0 / math.sqrt(DRAFTER[2])
    for causal, window in ((True, 4096), (False, 0)):
        out = paged_block_attention(
            query, keys, values, tables, lens_t, None, q_max, scale, causal=causal, use_triton=True,
            config=drafter_block_config(batch, *launch_env(query), DRAFTER_BLOCK_LAUNCH), window=window,
        )
        expected = paged_block_attention_reference(
            query, keys, values, tables, lens_t, None, q_max, scale, causal, window=window,
        )
        torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=2e-2)
