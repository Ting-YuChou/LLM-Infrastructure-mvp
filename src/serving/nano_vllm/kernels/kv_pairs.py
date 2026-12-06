"""An 8-bit KV cache stored as pairs of codes, and the attention over it (Qwen3.5).

A vector of head_dim D values is D one-byte codes and an fp32 scale, as in
kernels/fp8.py; what differs is where a code lies. Word i of a vector (16
bits) holds the codes of dims i and i + D / 2 (:func:`pair_codes`), so a cache
takes the bytes fp8.py's takes. Two codecs:

- "fp8": fp8.py's e4m3 code and scale (the largest magnitude over 448). The
  low byte is dim i's code, the high byte dim i + D / 2's.
- "int8": sign and 7-bit magnitude, the scale the largest magnitude over 127.
  Each byte holds its dim's magnitude and, in bit 7, its partner's sign.

Why pairs: the A100 has no 8-bit float instructions, and fp8.py's decode of one
byte at a time makes the attention loops over 256-wide heads 2.2 (a speculative
step's verify rows), 2.8 (prefill) and 4.2 (decode rows) times as long as bf16's
(instructions of the loop's body compiled for sm_80:
benchmarks/qwen35/interp/smem_kv8.py). V's bytes, too, reach the tensor cores'
operands one by one, as ldmatrix moves 16-bit elements. Words take the paths
bf16 elements take, and a register of two words becomes two bf16 values of the
low dims and two of the high dims in 6 instructions (fp8) or 3 (int8: an AND, a
byte swap and an AND). Each half then has a dot of its own: K's two add into
one score, V's two make the halves of the output. The loops are 1.0, 1.4 and
1.6 times as long as bf16's (fp8) and 0.86, 1.2 and 1.2 times (int8).

What the decoded values are: the fp8 codes' values times 2**-120, in bf16's
exponent range; the int8 codes' magnitudes as bf16 subnormals, the integers
times 2**-133. The factor goes into the scores and the output with the scales
(:func:`_factors`), and the products stay far from fp32's subnormals since the
query and the probabilities are scaled up by 2**60 first. fp32 queries (the
tests) decode to fp32 values times 2**-120 for both. The PTX ISA leaves open
what a bf16 mma does with subnormal inputs: a device that flushed them would
lose the whole int8 cache (and of fp8's codes the ones below 3.5e-5 of their
vector's largest), which qwen35.check_kv_pairs tells at load.

One split kernel serves decode rows (a block of one query) and a speculative
step's verify rows (causal within the block); block_attention.py's kernel
merges its splits. The prefill kernel is paged_attention.py's over this cache,
and :func:`qk_norm_rope_pairs` is gated_attention.py's qk_norm_rope writing
it. The launches go through fast_launch.CachedLaunch. bf16 and fp32 queries.

The references gather the block tables' vectors, dequantize them and run
paged_attention.py's and block_attention.py's references.
"""

from __future__ import annotations

from typing import Optional

import torch

from .block_attention import TRITON_AVAILABLE, paged_block_attention_reference
from .fast_launch import CachedLaunch, cdiv, pow2
from .fp8 import FP8_HALF_SCALE, FP8_MAX, fp8_dequantize_reference, fp8_quantize_reference
from .gated_attention import _check_projection, gated_attention_available, qk_norm_rope_reference
from .paged_attention import (
    decode_num_splits,
    paged_decode_attention_reference,
    paged_prefill_attention_reference,
)

if TRITON_AVAILABLE:  # pragma: no cover - exercised only in CUDA/Triton environments
    import triton
    import triton.language as tl

KV_CODECS = ("fp8", "int8")
INT8_MAX = 127.0
# The int8 codec's bf16 values are the codes times 2**-133, 2**13 below the
# fp8 codec's scale and fp32 queries' (2**-120).
INT8_BF16_FACTOR = 2.0**13

# Launch settings, measured on the A100 (kbench_qwen35.py kv8, run q5a: each
# tile's fastest of three passes, as some passes ran 15-25% slow).
# Decode rows, (smallest batch, settings): block_n context tokens a tile. 32
# tokens at one sequence (64 or 128 cost it 18-38% at 1,024 tokens of
# context and saved 5-12% at 8,192); 64 tokens in 3 stages from 4 (5% faster
# than 32 at 4 x 4,096, within 1% of 2 stages at 16); 128 from 64 (64 within
# 1% there).
PAIRS_DECODE_CONFIGS = (
    (1, {"block_n": 32, "num_warps": 4, "num_stages": 2}),
    (4, {"block_n": 64, "num_warps": 4, "num_stages": 3}),
    (64, {"block_n": 128, "num_warps": 4, "num_stages": 3}),
)
# Verify rows, (smallest batch, smallest rows a kv head, settings): rows a kv
# head are the block's queries times the query heads a kv head (64 for a
# block of 16 at the 9B's 4). The grid order, split count and empty splits of
# qwen35's tuned launch for a bf16 cache, 32 rows a program
# and 64 context tokens a tile: 5-26% faster than 32 tokens with a block of 16
# at 1-64 sequences, 11-13% with a block of 6 at 16. From 64 sequences a
# block whose rows fit one row tile takes 32 tokens: 64 x 6 at 2,048 tokens
# of context ran 20% slower with 64.
_VERIFY_GRID = {"rows_first": True, "splits_shift": 1, "skip_empty": True}
PAIRS_VERIFY_CONFIGS = (
    (1, 1, {"block_r": 32, "block_n": 64, "num_warps": 4, "num_stages": 2, **_VERIFY_GRID}),
    (64, 1, {"block_r": 32, "block_n": 32, "num_warps": 4, "num_stages": 2, **_VERIFY_GRID}),
    (64, 33, {"block_r": 32, "block_n": 64, "num_warps": 4, "num_stages": 2, **_VERIFY_GRID}),
)
# Prefill: query rows x context tokens a tile (qwen35.ATTENTION_PREFILL_CONFIGS').
# 64 rows ran 3-6% faster from 2,048 prompt tokens a step and 2-33% slower at
# 1,024 or fewer (run q5a): 0.3-0.5 ms of a 2,048-token step, not worth a
# second setting for the warm-up to compile.
PAIRS_PREFILL_CONFIG = {"block_m": 32, "block_n": 32, "num_warps": 4, "num_stages": 2}
# fp32 queries (tests) double the operands' tiles: small ones, whatever the batch.
PAIRS_FP32_TILE = {"block_r": 16, "block_n": 32, "num_warps": 4, "num_stages": 2}
PAIRS_FP32_PREFILL_CONFIG = {"block_m": 16, "block_n": 16, "num_warps": 4, "num_stages": 1}


def pairs_config(configs: tuple, batch: int, dtype: torch.dtype = torch.bfloat16) -> dict:
    """The entry of PAIRS_DECODE_CONFIGS for ``batch`` sequences and queries
    of ``dtype``."""
    config = next(config for smallest, config in reversed(configs) if batch >= smallest)
    return {**config, **PAIRS_FP32_TILE} if dtype == torch.float32 else config


def pairs_verify_config(batch: int, rows: int, dtype: torch.dtype = torch.bfloat16) -> dict:
    """The entry of PAIRS_VERIFY_CONFIGS for ``batch`` sequences of ``rows``
    query rows a kv head and queries of ``dtype``."""
    config = next(
        config for smallest, fewest, config in reversed(PAIRS_VERIFY_CONFIGS) if batch >= smallest and rows >= fewest
    )
    return {**config, **PAIRS_FP32_TILE} if dtype == torch.float32 else config


def pairs_prefill_config(dtype: torch.dtype = torch.bfloat16) -> dict:
    return PAIRS_FP32_PREFILL_CONFIG if dtype == torch.float32 else PAIRS_PREFILL_CONFIG


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton
    from .block_attention import _paged_block_reduce_kernel
    from .fp8 import fp8_encode, fp8_prescale_query

    _HALF = tl.constexpr(FP8_HALF_SCALE)
    _FP32_DECODE = tl.constexpr(2.0**-120)
    # As in block_attention.py: a row that sees no key of a split must not make exp2(-inf - -inf).
    _NO_SCORE = tl.constexpr(-1.0e30)

    @triton.jit
    def _unpack_fp8(words):
        """uint16 words of two e4m3 codes -> the low codes' values and the high
        codes', bf16 times 2**-120. Two words a register: sign-extending each
        byte to 16 bits puts a code's sign in bits 7 to 15; shifted left by 4
        its 7 exponent and mantissa bits are bf16's bits 4 to 10 and bit 15 the
        sign. The mask clears the rest, the neighbour's bits in 0 to 3 too."""
        low, high = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 low, high;
                prmt.b32 low, $2, 0, 0xa280;
                prmt.b32 high, $2, 0, 0xb391;
                shl.b32 low, low, 4;
                shl.b32 high, high, 4;
                and.b32 $0, low, 0x87f087f0;
                and.b32 $1, high, 0x87f087f0;
            }
            """,
            constraints="=r,=r,r",
            args=[words],
            dtype=(tl.int16, tl.int16),
            is_pure=True,
            pack=2,
        )
        return low.to(tl.bfloat16, bitcast=True), high.to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _unpack_int8(words):
        """uint16 words of two sign-and-magnitude codes -> the low codes' values
        and the high codes', bf16 times 2**-133: a magnitude in a bf16's 7
        mantissa bits with exponent 0 is that integer times the smallest
        subnormal. A word's bit 15 is the low code's sign, so the low value is
        the word masked; swapping its bytes makes the same of the high code."""
        low, high = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b32 swapped;
                and.b32 $0, $2, 0x807f807f;
                prmt.b32 swapped, $2, 0, 0x2301;
                and.b32 $1, swapped, 0x807f807f;
            }
            """,
            constraints="=r,=r,r",
            args=[words],
            dtype=(tl.int16, tl.int16),
            is_pure=True,
            pack=2,
        )
        return low.to(tl.bfloat16, bitcast=True), high.to(tl.bfloat16, bitcast=True)

    @triton.jit
    def _unpack_fp32(words, INT8: tl.constexpr):
        """The low and the high codes' values in fp32 times 2**-120, as operations."""
        w = words.to(tl.int32)
        if INT8:
            low = (w & 0x7F).to(tl.float32) * _FP32_DECODE
            high = ((w >> 8) & 0x7F).to(tl.float32) * _FP32_DECODE
            low = tl.where((w & 0x8000) != 0, -low, low)
            high = tl.where((w & 0x80) != 0, -high, high)
        else:
            low = (((w & 0x80) << 24) | ((w & 0x7F) << 20)).to(tl.float32, bitcast=True)
            high = (((w & 0x8000) << 16) | ((w & 0x7F00) << 12)).to(tl.float32, bitcast=True)
        return low, high

    @triton.jit
    def _unpack(words, q, INT8: tl.constexpr):
        """The words' two values in the prescaled query's dtype."""
        if q.dtype == tl.float32:
            return _unpack_fp32(words, INT8)
        elif INT8:
            return _unpack_int8(words)
        else:
            return _unpack_fp8(words)

    @triton.jit
    def _int8_encode(y):
        """fp32 values already divided by their scale -> sign (bit 7) and
        magnitude, nearest even, in int32."""
        t = tl.abs(y)
        f = tl.floor(t)
        r = t - f
        fi = f.to(tl.int32)
        magnitude = fi + ((r > 0.5) | ((r == 0.5) & ((fi & 1) == 1))).to(tl.int32)
        return ((y.to(tl.int32, bitcast=True) >> 24) & 0x80) | tl.minimum(magnitude, 127)

    @triton.jit
    def _pack(low, high, INT8: tl.constexpr):
        """fp32 values already divided by their scale, of the low dims and of
        the high ones -> the cache's uint16 words."""
        if INT8:
            low, high = _int8_encode(low), _int8_encode(high)
            word = (low & 0x7F) | (high & 0x80) | ((high & 0x7F) << 8) | ((low & 0x80) << 8)
        else:
            word = fp8_encode(low).to(tl.int32) | (fp8_encode(high).to(tl.int32) << 8)
        return word.to(tl.uint16)

    @triton.jit
    def _pairs_split_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        block_tables_ptr,
        context_lens_ptr,
        out_ptr,
        part_out_ptr,
        part_lse_ptr,
        k_scale_ptr,
        v_scale_ptr,
        score_factor,
        out_factor,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_sb,
        stride_st,
        stride_bt,
        stride_ob,
        stride_oh,
        stride_pb,
        stride_ph,
        stride_ps,
        stride_lb,
        stride_lh,
        Q_MAX: tl.constexpr,
        GROUP: tl.constexpr,
        BLOCK_R: tl.constexpr,
        ROW_TILES: tl.constexpr,
        HALF_DIM: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        INT8: tl.constexpr,
        ROWS_FIRST: tl.constexpr,
        SKIP_EMPTY: tl.constexpr,
    ):
        """block_attention.py's split kernel over code pairs, causal, every
        sequence with Q_MAX queries (Q_MAX 1: decode rows). The caches are
        uint16 words, HALF_DIM a vector, their strides in words."""
        if ROWS_FIRST:
            seq = tl.program_id(2)
            split = tl.program_id(0) // ROW_TILES
            row_tile = tl.program_id(0) % ROW_TILES
        else:
            seq = tl.program_id(0)
            split = tl.program_id(2) // ROW_TILES
            row_tile = tl.program_id(2) % ROW_TILES
        kv_head = tl.program_id(1)

        # A split is whole context tiles, at least two; splits past the end do no work.
        context_len = tl.load(context_lens_ptr + seq)
        split_len = (context_len + NUM_SPLITS - 1) // NUM_SPLITS
        split_len = tl.maximum(split_len, 2 * BLOCK_N)
        split_len = (split_len + BLOCK_N - 1) // BLOCK_N * BLOCK_N
        start = split * split_len
        end = tl.minimum(start + split_len, context_len)

        # Row r is block token r // GROUP under query head r % GROUP of this
        # kv head; the last row tile is padded.
        offs_r = row_tile * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_t = offs_r // GROUP
        heads = kv_head * GROUP + offs_r % GROUP
        row_mask = offs_r < Q_MAX * GROUP
        rows = (seq * Q_MAX + offs_t).to(tl.int64)
        offs_d = tl.arange(0, HALF_DIM)
        q_mask = row_mask[:, None]
        if SKIP_EMPTY:  # a split past the context's end needs no query
            q_mask = q_mask & (start < end)
        q_rows = q_ptr + rows[:, None] * stride_qb + heads[:, None] * stride_qh + offs_d[None, :]
        q_low = fp8_prescale_query(tl.load(q_rows, mask=q_mask, other=0.0))
        q_high = fp8_prescale_query(tl.load(q_rows + HALF_DIM, mask=q_mask, other=0.0))
        # Keys below a row's limit are visible to it: through its own position.
        limit = tl.where(row_mask, context_len - Q_MAX + offs_t + 1, 0)

        m_i = tl.full([BLOCK_R], _NO_SCORE, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_R], dtype=tl.float32)
        acc_low = tl.zeros([BLOCK_R, HALF_DIM], dtype=tl.float32)
        acc_high = tl.zeros([BLOCK_R, HALF_DIM], dtype=tl.float32)
        table = block_tables_ptr + seq.to(tl.int64) * stride_bt
        for tile_start in range(start, end, BLOCK_N):
            offs_n = tile_start + tl.arange(0, BLOCK_N)
            n_mask = offs_n < end
            blocks = tl.load(table + offs_n // PAGE_SIZE, mask=n_mask, other=0).to(tl.int64)
            within = (offs_n % PAGE_SIZE).to(tl.int64)
            kv_rows = blocks * stride_kb + within * stride_kt + kv_head * stride_kh
            s_rows = blocks * stride_sb + within * stride_st + kv_head
            k = tl.load(k_ptr + kv_rows[:, None] + offs_d[None, :], mask=n_mask[:, None], other=0)
            k_scale = tl.load(k_scale_ptr + s_rows, mask=n_mask, other=0.0)
            v_scale = tl.load(v_scale_ptr + s_rows, mask=n_mask, other=0.0)
            k_low, k_high = _unpack(k, q_low, INT8)
            scores = tl.dot(q_low, tl.trans(k_low), input_precision=INPUT_PRECISION)
            scores = tl.dot(q_high, tl.trans(k_high), acc=scores, input_precision=INPUT_PRECISION)
            scores = scores * (k_scale * score_factor)[None, :]
            scores = tl.where(offs_n[None, :] < limit[:, None], scores, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(v_ptr + kv_rows[:, None] + offs_d[None, :], mask=n_mask[:, None], other=0)
            v_low, v_high = _unpack(v, q_low, INT8)
            pv = (p * (v_scale * _HALF)[None, :]).to(q_low.dtype)
            acc_low = acc_low * alpha[:, None] + tl.dot(pv, v_low, input_precision=INPUT_PRECISION)
            acc_high = acc_high * alpha[:, None] + tl.dot(pv, v_high, input_precision=INPUT_PRECISION)
            m_i = m_new

        # A row that saw nothing has l_i == 0: write 0, not 0/0.
        norm = tl.where(l_i > 0, 1.0 / l_i, 0.0) * out_factor
        acc_low = acc_low * norm[:, None]
        acc_high = acc_high * norm[:, None]
        if NUM_SPLITS == 1:
            dst = out_ptr + rows[:, None] * stride_ob + heads[:, None] * stride_oh + offs_d[None, :]
            out_type = out_ptr.dtype.element_ty
            tl.store(dst, acc_low.to(out_type), mask=row_mask[:, None])
            tl.store(dst + HALF_DIM, acc_high.to(out_type), mask=row_mask[:, None])
        else:
            part_mask = row_mask[:, None]
            if SKIP_EMPTY:  # nor stores a partial result: the reduce skips it by its lse
                part_mask = part_mask & (start < end)
            dst = (
                part_out_ptr
                + rows[:, None] * stride_pb
                + heads[:, None] * stride_ph
                + split * stride_ps
                + offs_d[None, :]
            )
            tl.store(dst, acc_low, mask=part_mask)
            tl.store(dst + HALF_DIM, acc_high, mask=part_mask)
            # Base-2 log-sum-exp of the scores this row saw; -inf for none.
            tl.store(
                part_lse_ptr + rows * stride_lb + heads * stride_lh + split,
                m_i + tl.log2(l_i),
                mask=row_mask,
            )

    @triton.jit
    def _pairs_prefill_tile(
        acc_low,
        acc_high,
        m_i,
        l_i,
        q_low,
        q_high,
        q_pos,
        table,
        k_ptr,
        v_ptr,
        k_scale_ptr,
        v_scale_ptr,
        tile_start,
        kv_end,
        kv_head,
        score_factor,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_sb,
        stride_st,
        HALF_DIM: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        MASKED: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        INT8: tl.constexpr,
    ):
        """One context tile of the prefill kernel; MASKED: it may reach past
        kv_end or past a row's own position."""
        offs_n = tile_start + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HALF_DIM)
        n_mask = offs_n < kv_end
        blocks = tl.load(table + offs_n // PAGE_SIZE, mask=n_mask, other=0).to(tl.int64)
        within = (offs_n % PAGE_SIZE).to(tl.int64)
        kv_rows = blocks * stride_kb + within * stride_kt + kv_head * stride_kh
        s_rows = blocks * stride_sb + within * stride_st + kv_head
        k_scale = tl.load(k_scale_ptr + s_rows, mask=n_mask, other=0.0)
        v_scale = tl.load(v_scale_ptr + s_rows, mask=n_mask, other=0.0)
        k_cells = k_ptr + kv_rows[:, None] + offs_d[None, :]
        v_cells = v_ptr + kv_rows[:, None] + offs_d[None, :]
        if MASKED:
            k = tl.load(k_cells, mask=n_mask[:, None], other=0)
        else:
            k = tl.load(k_cells)
        k_low, k_high = _unpack(k, q_low, INT8)
        scores = tl.dot(q_low, tl.trans(k_low), input_precision=INPUT_PRECISION)
        scores = tl.dot(q_high, tl.trans(k_high), acc=scores, input_precision=INPUT_PRECISION)
        scores = scores * (k_scale * score_factor)[None, :]
        if MASKED:
            visible = n_mask[None, :] & (offs_n[None, :] <= q_pos[:, None])
            scores = tl.where(visible, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if MASKED:
            v = tl.load(v_cells, mask=n_mask[:, None], other=0)
        else:
            v = tl.load(v_cells)
        v_low, v_high = _unpack(v, q_low, INT8)
        pv = (p * (v_scale * _HALF)[None, :]).to(q_low.dtype)
        acc_low = acc_low * alpha[:, None] + tl.dot(pv, v_low, input_precision=INPUT_PRECISION)
        acc_high = acc_high * alpha[:, None] + tl.dot(pv, v_high, input_precision=INPUT_PRECISION)
        return acc_low, acc_high, m_new, l_i

    @triton.jit
    def _pairs_prefill_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        block_tables_ptr,
        cu_seqlens_ptr,
        context_lens_ptr,
        out_ptr,
        k_scale_ptr,
        v_scale_ptr,
        score_factor,
        out_factor,
        stride_qt,
        stride_qh,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_sb,
        stride_st,
        stride_bt,
        stride_ot,
        stride_oh,
        GROUP: tl.constexpr,
        HALF_DIM: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        INT8: tl.constexpr,
    ):
        """paged_attention.py's prefill kernel over code pairs."""
        seq = tl.program_id(0)
        tile = tl.program_id(1)
        head = tl.program_id(2)
        kv_head = head // GROUP

        q_start = tl.load(cu_seqlens_ptr + seq)
        q_len = tl.load(cu_seqlens_ptr + seq + 1) - q_start
        context_len = tl.load(context_lens_ptr + seq)
        # The new tokens sit at the end of the context, after any cached
        # prefix (an earlier chunk or a prefix-cache hit).
        prefix = context_len - q_len
        row0 = tile * BLOCK_M
        offs_m = row0 + tl.arange(0, BLOCK_M)
        m_mask = offs_m < q_len
        q_pos = prefix + offs_m
        offs_d = tl.arange(0, HALF_DIM)
        q_rows = (q_start + offs_m).to(tl.int64)
        q_cells = q_ptr + q_rows[:, None] * stride_qt + head * stride_qh + offs_d[None, :]
        q_low = fp8_prescale_query(tl.load(q_cells, mask=m_mask[:, None], other=0.0))
        q_high = fp8_prescale_query(tl.load(q_cells + HALF_DIM, mask=m_mask[:, None], other=0.0))

        # Causal: the last row of this tile sees keys up to prefix + row0 +
        # BLOCK_M - 1. Programs past the end of a short sequence do no work.
        kv_end = tl.minimum(context_len, prefix + row0 + BLOCK_M)
        kv_end = tl.where(row0 < q_len, kv_end, 0)
        # Keys below prefix + row0 + 1 are visible to every row of the tile:
        # those whole tiles skip the masks.
        full_end = tl.minimum((prefix + row0 + 1) // BLOCK_N * BLOCK_N, kv_end)
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_low = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.float32)
        acc_high = tl.zeros([BLOCK_M, HALF_DIM], dtype=tl.float32)
        table = block_tables_ptr + seq.to(tl.int64) * stride_bt
        for tile_start in range(0, full_end, BLOCK_N):
            acc_low, acc_high, m_i, l_i = _pairs_prefill_tile(
                acc_low, acc_high, m_i, l_i, q_low, q_high, q_pos, table, k_ptr, v_ptr, k_scale_ptr, v_scale_ptr,
                tile_start, kv_end, kv_head, score_factor, stride_kb, stride_kt, stride_kh, stride_sb, stride_st,
                HALF_DIM, PAGE_SIZE, BLOCK_N, False, INPUT_PRECISION, INT8,
            )
        for tile_start in range(full_end, kv_end, BLOCK_N):
            acc_low, acc_high, m_i, l_i = _pairs_prefill_tile(
                acc_low, acc_high, m_i, l_i, q_low, q_high, q_pos, table, k_ptr, v_ptr, k_scale_ptr, v_scale_ptr,
                tile_start, kv_end, kv_head, score_factor, stride_kb, stride_kt, stride_kh, stride_sb, stride_st,
                HALF_DIM, PAGE_SIZE, BLOCK_N, True, INPUT_PRECISION, INT8,
            )

        norm = tl.where(l_i > 0, 1.0 / l_i, 0.0) * out_factor
        dst = out_ptr + q_rows[:, None] * stride_ot + head * stride_oh + offs_d[None, :]
        out_type = out_ptr.dtype.element_ty
        tl.store(dst, (acc_low * norm[:, None]).to(out_type), mask=m_mask[:, None])
        tl.store(dst + HALF_DIM, (acc_high * norm[:, None]).to(out_type), mask=m_mask[:, None])

    @triton.jit
    def _qk_norm_rope_pairs_kernel(
        proj_ptr, scale_ptr, cos_ptr, sin_ptr, positions_ptr, slots_ptr, query_ptr, key_ptr, value_ptr,
        k_scale_ptr, v_scale_ptr, stride_proj, stride_slot, stride_scale_slot, max_code, eps,
        Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HALF_DIM: tl.constexpr, ROTARY: tl.constexpr,
        BLOCK: tl.constexpr, INT8: tl.constexpr,
    ):
        """gated_attention.py's qk_norm_rope kernel with the keys (as they are
        in the model dtype) and the values quantized into uint16 words: program
        (token, unit), a unit a query head, then a key head, then a value head.
        The rotated dimensions lie in the low half."""
        row = tl.program_id(0).to(tl.int64)
        unit = tl.program_id(1)
        is_query = unit < Q_HEADS
        is_value = unit >= Q_HEADS + KV_HEADS
        is_key = (unit >= Q_HEADS) & (unit < Q_HEADS + KV_HEADS)
        kv_unit = unit - Q_HEADS
        source = tl.where(is_query, unit * 4 * HALF_DIM, Q_HEADS * 4 * HALF_DIM + kv_unit * 2 * HALF_DIM)
        base = proj_ptr + row * stride_proj + source
        offsets = tl.arange(0, BLOCK)
        mask = offsets < HALF_DIM
        out_type = query_ptr.dtype.element_ty

        x_low = tl.load(base + offsets, mask=mask, other=0.0).to(tl.float32)
        x_high = tl.load(base + HALF_DIM + offsets, mask=mask, other=0.0).to(tl.float32)
        # Row 0 of the scales is the queries', row 1 the keys'.
        scales = scale_ptr + tl.where(is_query, 0, 2 * HALF_DIM)
        squares = tl.sum(x_low * x_low, axis=0) + tl.sum(x_high * x_high, axis=0)
        factor = tl.rsqrt(squares / (2 * HALF_DIM) + eps)
        normed_low = (x_low * factor * tl.load(scales + offsets, mask=mask, other=0.0)).to(out_type)
        normed_high = (x_high * factor * tl.load(scales + HALF_DIM + offsets, mask=mask, other=0.0)).to(out_type)

        # As gated_attention.py's: the rotation in fp32 on the rounded norm outputs, rounded once.
        half = ROTARY // 2
        turns = offsets < ROTARY
        partner = tl.where(offsets < half, offsets + half, offsets - half)
        partner_x = tl.load(base + partner, mask=turns, other=0.0).to(tl.float32)
        partner_scale = tl.load(scales + partner, mask=turns, other=0.0)
        partner_normed = (partner_x * factor * partner_scale).to(out_type).to(tl.float32)
        rotated = tl.where(offsets < half, -partner_normed, partner_normed)
        position = tl.load(positions_ptr + row)
        cos = tl.load(cos_ptr + position * ROTARY + offsets, mask=turns, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + position * ROTARY + offsets, mask=turns, other=0.0).to(tl.float32)
        out_low = tl.where(turns, (normed_low.to(tl.float32) * cos + rotated * sin).to(out_type), normed_low)
        query = query_ptr + (row * Q_HEADS + unit) * 2 * HALF_DIM + offsets
        tl.store(query, out_low, mask=mask & is_query)
        tl.store(query + HALF_DIM, normed_high, mask=mask & is_query)

        low = tl.where(is_value, x_low, out_low.to(tl.float32))
        high = tl.where(is_value, x_high, normed_high.to(tl.float32))
        amax = tl.maximum(tl.max(tl.abs(low), axis=0), tl.max(tl.abs(high), axis=0))
        vector_scale = tl.where(amax > 0, amax / max_code, 1.0)
        words = _pack(low / vector_scale, high / vector_scale, INT8)
        slot = tl.load(slots_ptr + row)
        tl.store(key_ptr + slot * stride_slot + kv_unit * HALF_DIM + offsets, words, mask=mask & is_key)
        tl.store(value_ptr + slot * stride_slot + (kv_unit - KV_HEADS) * HALF_DIM + offsets, words, mask=mask & is_value)
        tl.store(k_scale_ptr + slot * stride_scale_slot + kv_unit, vector_scale, mask=is_key)
        tl.store(v_scale_ptr + slot * stride_scale_slot + (kv_unit - KV_HEADS), vector_scale, mask=is_value)

    _SPLIT = CachedLaunch(_pairs_split_kernel)
    _REDUCE = CachedLaunch(_paged_block_reduce_kernel)
    _PREFILL = CachedLaunch(_pairs_prefill_kernel)
    _QK_NORM_ROPE_PAIRS = CachedLaunch(_qk_norm_rope_pairs_kernel)


# --- the format ---------------------------------------------------------------


def _check_codec(codec: str) -> None:
    if codec not in KV_CODECS:
        raise ValueError(f"codec must be one of: {', '.join(KV_CODECS)}")


def pair_codes(codes: torch.Tensor, codec: str = "fp8") -> torch.Tensor:
    """One-byte codes [..., D] in the dims' order -> in the cache's byte order."""
    _check_codec(codec)
    low, high = codes.view(torch.uint8).chunk(2, dim=-1)
    if codec == "int8":  # each byte its dim's magnitude under its partner's sign
        low, high = (low & 0x7F) | (high & 0x80), (high & 0x7F) | (low & 0x80)
    return torch.stack((low, high), dim=-1).flatten(-2).contiguous().view(codes.dtype)


def unpair_codes(codes: torch.Tensor, codec: str = "fp8") -> torch.Tensor:
    """:func:`pair_codes` undone."""
    _check_codec(codec)
    pairs = codes.view(torch.uint8).unflatten(-1, (-1, 2))
    low, high = pairs[..., 0], pairs[..., 1]
    if codec == "int8":
        low, high = (low & 0x7F) | (high & 0x80), (high & 0x7F) | (low & 0x80)
    return torch.cat((low, high), dim=-1).view(codes.dtype)


def int8_quantize_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[..., head_dim] -> (sign-and-magnitude codes, uint8, and the fp32 scale
    per vector: its largest magnitude over 127, 1 for an all-zero vector)."""
    x = x.float()
    amax = x.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / INT8_MAX, torch.ones_like(amax))
    y = x / scale.unsqueeze(-1)
    magnitude = y.abs().round().clamp(max=INT8_MAX).to(torch.uint8)
    return magnitude | (torch.signbit(y).to(torch.uint8) << 7), scale


def int8_dequantize_reference(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Sign-and-magnitude codes [..., head_dim] and scales [...] -> fp32 values."""
    values = (codes & 0x7F).float()
    return torch.where(codes >= 0x80, -values, values) * scale.unsqueeze(-1)


def kv_pairs_quantize_reference(x: torch.Tensor, codec: str = "fp8") -> tuple[torch.Tensor, torch.Tensor]:
    """[..., head_dim] -> (the cache's bytes, uint8, and an fp32 scale per vector)."""
    _check_codec(codec)
    codes, scale = int8_quantize_reference(x) if codec == "int8" else fp8_quantize_reference(x)
    return pair_codes(codes.view(torch.uint8), codec), scale


def kv_pairs_dequantize_reference(codes: torch.Tensor, scale: torch.Tensor, codec: str = "fp8") -> torch.Tensor:
    """The cache's bytes [..., head_dim] (any one-byte dtype) and scales [...] -> fp32 values in the dims' order."""
    codes = unpair_codes(codes.view(torch.uint8), codec)
    if codec == "int8":
        return int8_dequantize_reference(codes, scale)
    return fp8_dequantize_reference(codes.view(torch.float8_e4m3fn), scale)


def _dense(
    key_cache: torch.Tensor, value_cache: torch.Tensor, key_scales: torch.Tensor, value_scales: torch.Tensor,
    block_tables: torch.Tensor, codec: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The block tables' K and V blocks in fp32, and the tables over them."""
    index = block_tables.reshape(-1).long()
    keys, values = (
        # Through uint8: not every device implements index ops for float8.
        kv_pairs_dequantize_reference(cache.view(torch.uint8)[index], scales[index], codec)
        for cache, scales in ((key_cache, key_scales), (value_cache, value_scales))
    )
    return keys, values, torch.arange(index.numel(), device=block_tables.device).view(block_tables.shape)


# --- attention ----------------------------------------------------------------


def _factors(codec: str, dtype: torch.dtype, scale: float) -> tuple[float, float]:
    """What a kernel multiplies a score by besides K's scale (with log2(e): it
    uses exp2), and the output by: with the prescales, 2**60 each of the query
    and the probabilities, they undo the decoded values' factor."""
    factor = FP8_HALF_SCALE
    if codec == "int8" and dtype != torch.float32:
        factor *= INT8_BF16_FACTOR
    return scale * 1.4426950408889634 * factor, factor


def _operands(
    query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor,
    key_scales: torch.Tensor, value_scales: torch.Tensor, codec: str,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int], tuple[int, int]]:
    """(K words, V words, their strides [block, token, head] in words, the scales' [block, token])."""
    _check_codec(codec)
    _, _, kv_heads, head_dim = key_cache.shape
    if query.dtype not in (torch.bfloat16, torch.float32):
        raise NotImplementedError("the 8-bit pairs kernels take bf16 or fp32 queries")
    if query.shape[-1] != head_dim or query.shape[-2] % kv_heads != 0:
        raise ValueError("query and KV cache head layouts do not match")
    if head_dim & (head_dim - 1) or head_dim < 32:
        raise ValueError("the 8-bit pairs kernels need a power-of-two head_dim >= 32")
    if query.stride(-1) != 1:
        raise ValueError("head_dim must be the query's contiguous dimension")
    if key_cache.shape != value_cache.shape or key_scales.shape != value_scales.shape:
        raise ValueError("the key and value caches must have one shape")
    if not all(t.is_contiguous() for t in (key_cache, value_cache, key_scales, value_scales)):
        raise ValueError("the KV caches and their scales must be contiguous")
    keys, values = key_cache.view(torch.uint16), value_cache.view(torch.uint16)
    return keys, values, keys.stride()[:3], key_scales.stride()[:2]


def paged_block_attention_pairs(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    q_max: int,
    scale: float,
    codec: str = "fp8",
    use_triton: bool = False,
    num_splits: Optional[int] = None,
    config: Optional[dict] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """block_attention.paged_block_attention over a pairs cache: ``q_max``
    causal queries a sequence, [batch * q_max, q_heads, head_dim] -> the same
    shape (into ``out`` when given). ``config``: PAIRS_VERIFY_CONFIGS' keys."""
    if not (use_triton and TRITON_AVAILABLE and query.is_cuda):
        keys, values, tables = _dense(key_cache, value_cache, key_scales, value_scales, block_tables, codec)
        result = paged_block_attention_reference(
            query, keys, values, tables, context_lens, None, q_max, scale, causal=True
        )
        return result if out is None else out.copy_(result)
    rows = q_max * (query.shape[1] // key_cache.shape[2])
    return _split_attention(
        query, key_cache, value_cache, key_scales, value_scales, block_tables, context_lens, q_max, scale, codec,
        num_splits, config or pairs_verify_config(block_tables.shape[0], rows, query.dtype), out,
    )


def paged_decode_attention_pairs(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    codec: str = "fp8",
    use_triton: bool = False,
    num_splits: Optional[int] = None,
    config: Optional[dict] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """paged_attention.paged_decode_attention over a pairs cache."""
    if not (use_triton and TRITON_AVAILABLE and query.is_cuda):
        keys, values, tables = _dense(key_cache, value_cache, key_scales, value_scales, block_tables, codec)
        result = paged_decode_attention_reference(query, keys, values, tables, context_lens, scale)
        return result if out is None else out.copy_(result)
    return _split_attention(
        query, key_cache, value_cache, key_scales, value_scales, block_tables, context_lens, 1, scale, codec,
        num_splits, config or pairs_config(PAIRS_DECODE_CONFIGS, query.shape[0], query.dtype), out,
    )


def _split_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    q_max: int,
    scale: float,
    codec: str,
    num_splits: Optional[int],
    config: dict,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    rows, q_heads, head_dim = query.shape
    batch = block_tables.shape[0]
    if rows != batch * q_max:
        raise ValueError(f"query has {rows} rows, expected batch * q_max = {batch * q_max}")
    keys, values, kv_strides, scale_strides = _operands(query, key_cache, value_cache, key_scales, value_scales, codec)
    page_size, kv_heads = key_cache.shape[1], key_cache.shape[2]
    group = q_heads // kv_heads
    if num_splits is None:
        num_splits = max(1, decode_num_splits(batch, kv_heads, query.device) >> config.get("splits_shift", 0))
    if num_splits & (num_splits - 1):
        raise ValueError("num_splits must be a power of two")
    if out is None:
        out = torch.empty_like(query)
    if rows == 0:
        return out
    if num_splits == 1:
        part_out = part_lse = out  # unused
        part_strides, lse_strides = (0, 0, 0), (0, 0)
    else:
        part_out = torch.empty(rows, q_heads, num_splits, head_dim, dtype=torch.float32, device=query.device)
        part_lse = torch.empty(rows, q_heads, num_splits, dtype=torch.float32, device=query.device)
        part_strides, lse_strides = part_out.stride()[:3], part_lse.stride()[:2]
    # Rows a program: all of a kv head's q_max * group queries, or
    # config["block_r"] of them with the rest in further row tiles.
    block_r = max(16, pow2(q_max * group))
    block_r = min(block_r, config.get("block_r", block_r))
    row_tiles = cdiv(q_max * group, block_r)
    rows_first, skip_empty = bool(config.get("rows_first", False)), bool(config.get("skip_empty", False))
    grid = (num_splits * row_tiles, kv_heads, batch) if rows_first else (batch, kv_heads, num_splits * row_tiles)
    _SPLIT(
        grid, query, keys, values, block_tables, context_lens, out, part_out, part_lse, key_scales, value_scales,
        *_factors(codec, query.dtype, scale),
        query.stride(0), query.stride(1), *kv_strides, *scale_strides, block_tables.stride(0),
        out.stride(0), out.stride(1), *part_strides, *lse_strides,
        q_max, group, block_r, row_tiles, head_dim // 2, page_size, config["block_n"], num_splits,
        "ieee" if query.dtype == torch.float32 else "tf32", codec == "int8", rows_first, skip_empty,
        num_warps=config["num_warps"], num_stages=config["num_stages"],
    )
    if num_splits > 1:
        _REDUCE(
            (rows, kv_heads), part_out, part_lse, out, *part_strides, *lse_strides, out.stride(0), out.stride(1),
            group, pow2(group), head_dim, num_splits, skip_empty, num_warps=4,
        )
    return out


def paged_prefill_attention_pairs(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    context_lens: torch.Tensor,
    query_lens_host: list[int],
    context_lens_host: list[int],
    scale: float,
    codec: str = "fp8",
    use_triton: bool = False,
    config: Optional[dict] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """paged_attention.paged_prefill_attention over a pairs cache."""
    if not (use_triton and TRITON_AVAILABLE and query.is_cuda):
        keys, values, tables = _dense(key_cache, value_cache, key_scales, value_scales, block_tables, codec)
        result = paged_prefill_attention_reference(
            query, keys, values, tables, query_lens_host, context_lens_host, scale
        )
        return result if out is None else out.copy_(result)
    return _prefill_attention(
        query, key_cache, value_cache, key_scales, value_scales, block_tables, cu_seqlens_q, context_lens,
        max(query_lens_host, default=0), scale, codec, config or pairs_prefill_config(query.dtype), out,
    )


def _prefill_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    context_lens: torch.Tensor,
    max_query_len: int,
    scale: float,
    codec: str,
    config: dict,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    num_tokens, q_heads, head_dim = query.shape
    keys, values, kv_strides, scale_strides = _operands(query, key_cache, value_cache, key_scales, value_scales, codec)
    page_size, kv_heads = key_cache.shape[1], key_cache.shape[2]
    if out is None:
        out = torch.empty_like(query)
    num_seqs = cu_seqlens_q.numel() - 1
    if num_tokens == 0 or num_seqs == 0:
        return out
    _PREFILL(
        (num_seqs, cdiv(max_query_len, config["block_m"]), q_heads), query, keys, values, block_tables, cu_seqlens_q,
        context_lens, out, key_scales, value_scales, *_factors(codec, query.dtype, scale),
        query.stride(0), query.stride(1), *kv_strides, *scale_strides, block_tables.stride(0),
        out.stride(0), out.stride(1),
        q_heads // kv_heads, head_dim // 2, page_size, config["block_m"], config["block_n"],
        "ieee" if query.dtype == torch.float32 else "tf32", codec == "int8",
        num_warps=config["num_warps"], num_stages=config["num_stages"],
    )
    return out


# --- the cache write ----------------------------------------------------------


def qk_norm_rope_pairs_reference(
    proj: torch.Tensor,
    scales: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    num_heads: int,
    eps: float,
    codec: str = "fp8",
) -> torch.Tensor:
    """:func:`qk_norm_rope_pairs` as PyTorch operations."""
    tokens, (kv_heads, head_dim) = proj.shape[0], key_cache.shape[-2:]
    # The keys and values at full precision, a slot a token, then quantized.
    keys = torch.empty(tokens, 1, kv_heads, head_dim, dtype=proj.dtype, device=proj.device)
    values = torch.empty_like(keys)
    here = torch.arange(tokens, device=proj.device)
    query = qk_norm_rope_reference(proj, scales, cos, sin, positions, here, keys, values, num_heads, eps)
    for full, cache, cache_scales in ((keys, key_cache, key_scales), (values, value_cache, value_scales)):
        codes, vector_scales = kv_pairs_quantize_reference(full[:, 0], codec)
        # Through uint8: not every device implements index ops for float8.
        cache.view(torch.uint8).view(-1, kv_heads, head_dim)[slots] = codes
        cache_scales.view(-1, kv_heads)[slots] = vector_scales
    return query


def qk_norm_rope_pairs(
    proj: torch.Tensor,
    scales: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    num_heads: int,
    eps: float,
    codec: str = "fp8",
    use_triton: bool = False,
) -> torch.Tensor:
    """gated_attention.qk_norm_rope with the keys and values quantized into a
    pairs cache: codes [blocks, block size, kv heads, head_dim] (a one-byte
    dtype) and their fp32 scales [blocks, block size, kv heads]. The kernel
    takes a rotation within the first half of the head's dimensions."""
    kv_heads, head_dim = key_cache.shape[-2:]
    _check_codec(codec)
    if head_dim % 2:
        raise ValueError("a pairs cache needs an even head_dim")
    kernel = use_triton and gated_attention_available(proj, head_dim) and 2 * cos.shape[-1] <= head_dim
    if not kernel:
        return qk_norm_rope_pairs_reference(
            proj, scales, cos, sin, positions, slots, key_cache, value_cache, key_scales, value_scales, num_heads,
            eps, codec,
        )
    return _qk_norm_rope_pairs(
        proj, scales, cos, sin, positions, slots, key_cache, value_cache, key_scales, value_scales, num_heads, eps,
        codec,
    )


def _qk_norm_rope_pairs(
    proj: torch.Tensor,
    scales: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    num_heads: int,
    eps: float,
    codec: str,
) -> torch.Tensor:
    kv_heads, head_dim = key_cache.shape[-2:]
    tokens, rotary, half_dim = proj.shape[0], cos.shape[-1], head_dim // 2
    _check_projection(proj, 2 * num_heads + 2 * kv_heads, head_dim)
    if scales.shape != (2, head_dim) or scales.dtype != torch.float32 or not scales.is_contiguous():
        raise ValueError("scales must be a contiguous fp32 [2, head_dim]: the query norm's, the key norm's")
    if cos.shape != sin.shape or cos.ndim != 2 or rotary % 2 or not 0 < rotary <= half_dim:
        raise ValueError("cos and sin must be [positions, rotary] with an even rotary <= head_dim / 2")
    if not (cos.is_contiguous() and sin.is_contiguous()) or cos.dtype != proj.dtype or sin.dtype != proj.dtype:
        raise ValueError("cos and sin must be contiguous tables of proj's dtype")
    for name, tensor in (("positions", positions), ("slots", slots)):
        if tensor.shape != (tokens,) or tensor.dtype != torch.long or tensor.stride(0) != 1:
            raise ValueError(f"{name} must be int64, contiguous, an entry per token")
    if not all(t.is_contiguous() for t in (key_cache, value_cache, key_scales, value_scales)):
        raise ValueError("the KV caches and their scales must be contiguous")
    query = torch.empty(tokens, num_heads, head_dim, dtype=proj.dtype, device=proj.device)
    if tokens == 0:
        return query
    _QK_NORM_ROPE_PAIRS(
        (tokens, num_heads + 2 * kv_heads), proj, scales, cos, sin, positions, slots, query,
        key_cache.view(torch.uint16), value_cache.view(torch.uint16), key_scales, value_scales,
        proj.stride(0), kv_heads * half_dim, kv_heads, INT8_MAX if codec == "int8" else FP8_MAX, eps,
        num_heads, kv_heads, half_dim, rotary, pow2(half_dim), codec == "int8",
    )
    return query
