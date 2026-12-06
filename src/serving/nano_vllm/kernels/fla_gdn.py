"""The delta rule of a Gated DeltaNet prefill step in chunks, as FLA computes it (Qwen3.5).

A port of flash-linear-attention's ``chunk_gated_delta_rule`` forward, the
kernels vLLM runs for a Qwen3.5 prefill on the A100 (vLLM 0.34's copy,
vllm/third_party/flash_linear_attention/ops: chunk.py,
chunk_scaled_dot_kkt.py, cumsum.py, solve_tril.py, wy_fast.py,
chunk_delta_h.py, chunk_o.py), under the MIT license below. The arithmetic
of every kernel is FLA's: 64-token chunks, the inverse of a chunk's
unit lower triangular system from 16 x 16 blocks, the products' inputs in the
model's dtype (bf16) with fp32 accumulation, the states between chunks
stored in bf16 and carried in fp32. S15f measured vLLM's copy at 0.74-1.3 ms a
layer where the token-by-token kernels take 0.9-4.7 ms.

What changed is how the kernels find their tensors, so they take
kernels/gdn_prefill.py's as they are:

- a stretch is (its first row, its tokens) from ``starts`` and ``lens``, not
  cu_seqlens: a wave of a step with snapshots has gaps between its stretches;
- the query and the key come from gdn_prefill_inputs' ``keys`` [tokens,
  2 * key dim] (the model's dtype, the query already scaled by key dim^-1/2:
  ``scale`` is 1), beta and the log decay from its ``gates`` [tokens,
  key heads + 2 * value heads] (fp32), the values from its ``values``;
- the states are read from and written back to the pool in place:
  ``recurrent_states[slots[i]]`` [value heads, key dim, value dim] fp32 (FLA's
  are [value dim, key dim], separate tensors), from zero where ``keep[i]``
  is 0;
- the chunk's cumulative decay is computed in the k k^T kernel (FLA's cumsum
  is a launch of its own), the triangular solve writes the inverse's upper
  blocks (FLA clears the whole buffer first), and the corrected values
  overwrite u: five launches a layer;
- the 64-token chunk only, forward only, NVIDIA only.

The host plans a launch's chunks (:func:`fla_chunk_plan`): every stretch's
chunks in order, which the kernels index, and where each stretch's start in
that list; qwen35.py packs them with the step's other indices, once for all
the layers.

Chunks start at each stretch's first token, so a sequence cut between two
launches anywhere but at a multiple of 64 of its stretch goes through other
chunks than in one launch: the same values up to rounding, not the same bits
(kernels/gdn_chunk.py aligns its chunks to the positions instead).

Copyright notice of the original (flash-linear-attention):

    MIT License

    Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import os

import torch

try:  # pragma: no cover - exercised only in CUDA/Triton environments
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - default on CPU-only hosts
    triton = None
    tl = None
    TRITON_AVAILABLE = False

# What a caller names this kernel by where it names a build of the chunked
# rule (qwen35.verified_gdn_chunk_build, gdn_prefill's ``chunk``).
GDN_FLA = "fla"
FLA_CHUNK = 64
# The 16 x 16 inverses' merging products: FLA's default (FLA_TRIL_PRECISION).
TRIL_PRECISION = "ieee"


def fla_chunk_plan(lens: list[int], chunk: int = FLA_CHUNK) -> tuple[list[int], list[int], int]:
    """A launch's chunks, for the kernels: (stretch, chunk of it) for every
    chunk of every stretch in order, flat; where each stretch's first chunk is
    in that list, and the end; the number of chunks."""
    pairs: list[int] = []
    offsets = [0]
    for stretch, count in enumerate(lens):
        chunks = -(-count // chunk)
        for index in range(chunks):
            pairs += [stretch, index]
        offsets.append(offsets[-1] + chunks)
    return pairs, offsets, offsets[-1]


def _configs(configs):
    """Every candidate on the GPU; the first under TRITON_INTERPRET, whose
    CPU cannot time them."""
    return configs[:1] if os.environ.get("TRITON_INTERPRET") == "1" else configs


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton

    # Triton 3.8's interpreter multiplies bf16 tiles wrongly (tl.dot of two
    # bf16 16 x 16 tiles is off by 1e10 there; fp32 and fp16 are right): under
    # it the products of the model's dtype take their operands as fp32, which
    # holds bf16 exactly. Compiled, they are bf16 products as in FLA.
    _INTERPRET = tl.constexpr(os.environ.get("TRITON_INTERPRET") == "1")

    @triton.jit
    def _dot(a, b):
        if _INTERPRET:
            return tl.dot(a.to(tl.float32), b.to(tl.float32))
        return tl.dot(a, b)

    @triton.autotune(
        configs=_configs([
            triton.Config({"BK": bk}, num_warps=warps, num_stages=stages)
            for bk in (64, 32, 128) for warps in (4, 2, 8) for stages in (2, 3, 4)
        ]),
        key=["H", "K", "BT"],
    )
    @triton.jit
    def _fla_kkt_kernel(
        keys,  # [tokens, 2 * Hg * K]: the queries, then the keys
        gates,  # [tokens, Hg + 2 * H] fp32: q . k, beta, the log decay
        gcum,  # [tokens, H] fp32: the log decay summed from the chunk's first token
        A,  # [tokens, H, BT] fp32
        starts,
        lens,
        chunk_index,
        stride_keys,
        stride_gates,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
    ):
        """chunk_local_cumsum and chunk_scaled_dot_kkt_fwd: A = beta K K^T
        exp(g_i - g_j), strictly lower, per (chunk, head)."""
        i_t, i_h = tl.program_id(0), tl.program_id(1)
        i_n = tl.load(chunk_index + i_t * 2).to(tl.int32)
        i_c = tl.load(chunk_index + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(starts + i_n).to(tl.int64)
        T = tl.load(lens + i_n).to(tl.int32)
        o_t = i_c * BT + tl.arange(0, BT)
        m_t = o_t < T
        rows = bos + o_t
        b_beta = tl.load(gates + rows * stride_gates + Hg + i_h, mask=m_t, other=0.0)
        b_g = tl.load(gates + rows * stride_gates + Hg + H + i_h, mask=m_t, other=0.0)
        b_g = tl.cumsum(b_g, axis=0)
        tl.store(gcum + rows * H + i_h, b_g, mask=m_t)

        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        k = keys + Hg * K + (i_h // (H // Hg)) * K
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            b_k = tl.load(k + rows[:, None] * stride_keys + o_k[None, :], mask=m_t[:, None] & (o_k < K)[None, :],
                          other=0.0)
            b_kb = b_k * b_beta[:, None]
            # The beta-scaled operand keeps its promoted precision (FLA's choice).
            b_A += tl.dot(b_kb, tl.trans(b_k).to(b_kb.dtype))
        b_A = b_A * tl.exp(b_g[:, None] - b_g[None, :])
        m_A = (o_t[:, None] > o_t[None, :]) & (m_t[:, None] & m_t)
        b_A = tl.where(m_A, b_A, 0)
        tl.store(A + (rows[:, None] * H + i_h) * BT + tl.arange(0, BT)[None, :], b_A, mask=m_t[:, None])

    @triton.autotune(
        configs=_configs([
            triton.Config({}, num_warps=warps, num_stages=stages) for warps in (4, 2, 8) for stages in (2, 3, 4, 5)
        ]),
        key=["H", "BT"],
    )
    @triton.jit
    def _fla_solve_tril_kernel(
        A,  # [tokens, H, BT] fp32
        Ai,  # [tokens, H, BT]: (I + A)^-1, the model's dtype
        starts,
        lens,
        chunk_index,
        H: tl.constexpr,
        BT: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        """merge_16x16_to_64x64_inverse_kernel: the four 16 x 16 diagonal
        blocks' inverses by forward substitution, merged with products; the
        upper blocks written as zeros."""
        i_t, i_h = tl.program_id(0), tl.program_id(1)
        i_n = tl.load(chunk_index + i_t * 2).to(tl.int32)
        i_c = tl.load(chunk_index + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(starts + i_n).to(tl.int64)
        T = tl.load(lens + i_n).to(tl.int32)

        o_i = tl.arange(0, 16)
        m_A = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]
        A += (bos * H + i_h) * BT
        Ai += (bos * H + i_h) * BT

        o_t = (i_c * BT + o_i).to(tl.int64)
        p_A_11 = A + o_t[:, None] * (H * BT) + o_i[None, :]
        p_A_22 = A + (o_t[:, None] + 16) * (H * BT) + (o_i[None, :] + 16)
        p_A_33 = A + (o_t[:, None] + 32) * (H * BT) + (o_i[None, :] + 32)
        p_A_44 = A + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 48)
        b_Ai_11 = tl.load(p_A_11, mask=(o_t[:, None] < T), other=0.0).to(tl.float32)
        b_Ai_22 = tl.load(p_A_22, mask=(o_t[:, None] + 16 < T), other=0.0).to(tl.float32)
        b_Ai_33 = tl.load(p_A_33, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
        b_Ai_44 = tl.load(p_A_44, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)

        b_Ai_11 = -tl.where(m_A, b_Ai_11, 0)
        b_Ai_22 = -tl.where(m_A, b_Ai_22, 0)
        b_Ai_33 = -tl.where(m_A, b_Ai_33, 0)
        b_Ai_44 = -tl.where(m_A, b_Ai_44, 0)

        for i in range(2, min(16, T - i_c * BT)):
            b_a_11 = -tl.load(A + (i_c * BT + i).to(tl.int64) * H * BT + o_i)
            b_a_11 += tl.sum(b_a_11[:, None] * b_Ai_11, 0)
            b_Ai_11 = tl.where((o_i == i)[:, None], b_a_11, b_Ai_11)
        for i in range(16 + 2, min(32, T - i_c * BT)):
            b_a_22 = -tl.load(A + (i_c * BT + i).to(tl.int64) * H * BT + o_i + 16)
            b_a_22 += tl.sum(b_a_22[:, None] * b_Ai_22, 0)
            b_Ai_22 = tl.where((o_i == i - 16)[:, None], b_a_22, b_Ai_22)
        for i in range(32 + 2, min(48, T - i_c * BT)):
            b_a_33 = -tl.load(A + (i_c * BT + i).to(tl.int64) * H * BT + o_i + 32)
            b_a_33 += tl.sum(b_a_33[:, None] * b_Ai_33, 0)
            b_Ai_33 = tl.where((o_i == i - 32)[:, None], b_a_33, b_Ai_33)
        for i in range(48 + 2, min(64, T - i_c * BT)):
            b_a_44 = -tl.load(A + (i_c * BT + i).to(tl.int64) * H * BT + o_i + 48)
            b_a_44 += tl.sum(b_a_44[:, None] * b_Ai_44, 0)
            b_Ai_44 = tl.where((o_i == i - 48)[:, None], b_a_44, b_Ai_44)
        b_Ai_11 += m_I
        b_Ai_22 += m_I
        b_Ai_33 += m_I
        b_Ai_44 += m_I

        p_A_21 = A + (o_t[:, None] + 16) * (H * BT) + o_i[None, :]
        p_A_31 = A + (o_t[:, None] + 32) * (H * BT) + o_i[None, :]
        p_A_32 = A + (o_t[:, None] + 32) * (H * BT) + (o_i[None, :] + 16)
        p_A_41 = A + (o_t[:, None] + 48) * (H * BT) + o_i[None, :]
        p_A_42 = A + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 16)
        p_A_43 = A + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 32)
        b_A_21 = tl.load(p_A_21, mask=(o_t[:, None] + 16 < T), other=0.0).to(tl.float32)
        b_A_31 = tl.load(p_A_31, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
        b_A_32 = tl.load(p_A_32, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
        b_A_41 = tl.load(p_A_41, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)
        b_A_42 = tl.load(p_A_42, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)
        b_A_43 = tl.load(p_A_43, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)

        b_Ai_21 = -tl.dot(
            tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION), b_Ai_11, input_precision=DOT_PRECISION
        )
        b_Ai_32 = -tl.dot(
            tl.dot(b_Ai_33, b_A_32, input_precision=DOT_PRECISION), b_Ai_22, input_precision=DOT_PRECISION
        )
        b_Ai_43 = -tl.dot(
            tl.dot(b_Ai_44, b_A_43, input_precision=DOT_PRECISION), b_Ai_33, input_precision=DOT_PRECISION
        )
        b_Ai_31 = -tl.dot(
            b_Ai_33,
            tl.dot(b_A_31, b_Ai_11, input_precision=DOT_PRECISION)
            + tl.dot(b_A_32, b_Ai_21, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )
        b_Ai_42 = -tl.dot(
            b_Ai_44,
            tl.dot(b_A_42, b_Ai_22, input_precision=DOT_PRECISION)
            + tl.dot(b_A_43, b_Ai_32, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )
        b_Ai_41 = -tl.dot(
            b_Ai_44,
            tl.dot(b_A_41, b_Ai_11, input_precision=DOT_PRECISION)
            + tl.dot(b_A_42, b_Ai_21, input_precision=DOT_PRECISION)
            + tl.dot(b_A_43, b_Ai_31, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )

        out_type = Ai.dtype.element_ty
        zero = tl.zeros([16, 16], dtype=out_type)
        m_1 = o_t[:, None] < T
        m_2 = o_t[:, None] + 16 < T
        m_3 = o_t[:, None] + 32 < T
        m_4 = o_t[:, None] + 48 < T
        row_1 = Ai + o_t[:, None] * (H * BT) + o_i[None, :]
        row_2 = Ai + (o_t[:, None] + 16) * (H * BT) + o_i[None, :]
        row_3 = Ai + (o_t[:, None] + 32) * (H * BT) + o_i[None, :]
        row_4 = Ai + (o_t[:, None] + 48) * (H * BT) + o_i[None, :]
        tl.store(row_1, b_Ai_11.to(out_type, fp_downcast_rounding="rtne"), mask=m_1)
        tl.store(row_1 + 16, zero, mask=m_1)
        tl.store(row_1 + 32, zero, mask=m_1)
        tl.store(row_1 + 48, zero, mask=m_1)
        tl.store(row_2, b_Ai_21.to(out_type, fp_downcast_rounding="rtne"), mask=m_2)
        tl.store(row_2 + 16, b_Ai_22.to(out_type, fp_downcast_rounding="rtne"), mask=m_2)
        tl.store(row_2 + 32, zero, mask=m_2)
        tl.store(row_2 + 48, zero, mask=m_2)
        tl.store(row_3, b_Ai_31.to(out_type, fp_downcast_rounding="rtne"), mask=m_3)
        tl.store(row_3 + 16, b_Ai_32.to(out_type, fp_downcast_rounding="rtne"), mask=m_3)
        tl.store(row_3 + 32, b_Ai_33.to(out_type, fp_downcast_rounding="rtne"), mask=m_3)
        tl.store(row_3 + 48, zero, mask=m_3)
        tl.store(row_4, b_Ai_41.to(out_type, fp_downcast_rounding="rtne"), mask=m_4)
        tl.store(row_4 + 16, b_Ai_42.to(out_type, fp_downcast_rounding="rtne"), mask=m_4)
        tl.store(row_4 + 32, b_Ai_43.to(out_type, fp_downcast_rounding="rtne"), mask=m_4)
        tl.store(row_4 + 48, b_Ai_44.to(out_type, fp_downcast_rounding="rtne"), mask=m_4)

    @triton.autotune(
        configs=_configs([
            triton.Config({}, num_warps=warps, num_stages=stages) for warps in (4, 2, 8) for stages in (2, 3, 4)
        ]),
        key=["H", "K", "V", "BT"],
    )
    @triton.jit
    def _fla_w_u_kernel(
        keys,
        gates,
        values,  # [tokens, H * V], the model's dtype
        gcum,
        Ai,
        w,  # [tokens, H, K]
        u,  # [tokens, H, V]
        starts,
        lens,
        chunk_index,
        stride_keys,
        stride_gates,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """recompute_w_u_fwd: u = Ai (beta v), w = Ai (beta k exp(g))."""
        i_t, i_h = tl.program_id(0), tl.program_id(1)
        i_n = tl.load(chunk_index + i_t * 2).to(tl.int32)
        i_c = tl.load(chunk_index + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(starts + i_n).to(tl.int64)
        T = tl.load(lens + i_n).to(tl.int32)
        o_t = i_c * BT + tl.arange(0, BT)
        o_A = tl.arange(0, BT)
        m_t = o_t < T
        rows = bos + o_t
        b_beta = tl.load(gates + rows * stride_gates + Hg + i_h, mask=m_t, other=0.0)
        b_A = tl.load(Ai + (rows[:, None] * H + i_h) * BT + o_A[None, :], mask=m_t[:, None], other=0.0)
        b_g = tl.exp(tl.load(gcum + rows * H + i_h, mask=m_t, other=0.0))

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = m_t[:, None] & (o_v[None, :] < V)
            b_v = tl.load(values + rows[:, None] * (H * V) + i_h * V + o_v[None, :], mask=m_v, other=0.0)
            b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
            b_u = _dot(b_A, b_vb)
            tl.store(u + (rows[:, None] * H + i_h) * V + o_v[None, :], b_u.to(u.dtype.element_ty), mask=m_v)

        k = keys + Hg * K + (i_h // (H // Hg)) * K
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = m_t[:, None] & (o_k[None, :] < K)
            b_k = tl.load(k + rows[:, None] * stride_keys + o_k[None, :], mask=m_k, other=0.0)
            b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
            b_w = _dot(b_A, b_kb)
            tl.store(w + (rows[:, None] * H + i_h) * K + o_k[None, :], b_w.to(w.dtype.element_ty), mask=m_k)

    @triton.autotune(
        configs=_configs([
            triton.Config({"BV": bv}, num_warps=warps, num_stages=stages)
            for bv in (32, 64) for warps in (4, 2) for stages in (2, 3, 4)
        ]),
        key=["H", "K", "V", "BT"],
        # Each benchmark run of a candidate advances the states and rewrites u in place.
        restore_value=["u", "states"],
    )
    @triton.jit
    def _fla_states_kernel(
        keys,
        w,
        u,  # [tokens, H, V]: u in, the corrected values (u - w h) out
        gcum,
        h,  # [chunks, H, V, K], the model's dtype: the state at each chunk's start
        states,  # [slots, H, K, V] fp32, in place
        starts,
        lens,
        slots,
        keep,
        chunk_offsets,
        stride_keys,
        stride_state,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
    ):
        """chunk_gated_delta_rule_fwd_kernel_h_blockdim64: a stretch's chunks
        in order per (block of value columns, stretch, head), the state in
        registers in 64-row blocks of the key dim."""
        i_v, i_nh = tl.program_id(0), tl.program_id(1)
        i_n, i_h = i_nh // H, i_nh % H
        bos = tl.load(starts + i_n).to(tl.int64)
        T = tl.load(lens + i_n).to(tl.int32)
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
        resume = tl.load(keep + i_n) != 0

        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

        h += (boh * H + i_h) * V * K
        u += (bos * H + i_h) * V
        k = keys + Hg * K + (i_h // (H // Hg)) * K + bos * stride_keys
        w += (bos * H + i_h) * K
        stride_v = H * V
        # A chunk's offset inside a stretch (int32: 256 chunks of the 9B's 32 x 128 x 128 are 2^27);
        # h itself is offset to the stretch's first chunk in int64.
        stride_h = H * V * K
        stride_w = H * K
        state = states + tl.load(slots + i_n).to(tl.int64) * stride_state + i_h * K * V

        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        o_k1 = tl.arange(0, 64)
        m_k1 = o_k1 < K
        o_k2 = 64 + o_k1
        m_k2 = o_k2 < K
        o_k3 = 128 + o_k1
        m_k3 = o_k3 < K
        o_k4 = 192 + o_k1
        m_k4 = o_k4 < K
        # The pool's state is [K, V]: element (v, k) of a [BV, 64] block is at k * V + v.
        p_s1 = state + o_k1[None, :] * V + o_v[:, None]
        p_s2 = state + o_k2[None, :] * V + o_v[:, None]
        p_s3 = state + o_k3[None, :] * V + o_v[:, None]
        p_s4 = state + o_k4[None, :] * V + o_v[:, None]
        m_s1 = m_v[:, None] & m_k1[None, :] & resume
        m_s2 = m_v[:, None] & m_k2[None, :] & resume
        m_s3 = m_v[:, None] & m_k3[None, :] & resume
        m_s4 = m_v[:, None] & m_k4[None, :] & resume
        b_h1 += tl.load(p_s1, mask=m_s1, other=0.0)
        if K > 64:
            b_h2 += tl.load(p_s2, mask=m_s2, other=0.0)
        if K > 128:
            b_h3 += tl.load(p_s3, mask=m_s3, other=0.0)
        if K > 192:
            b_h4 += tl.load(p_s4, mask=m_s4, other=0.0)

        for i_t in range(NT):
            o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
            m_t = o_t < T
            p_h1 = h + i_t * stride_h + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_v[:, None] & m_k1[None, :])
            if K > 64:
                p_h2 = h + i_t * stride_h + o_v[:, None] * K + o_k2[None, :]
                tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_v[:, None] & m_k2[None, :])
            if K > 128:
                p_h3 = h + i_t * stride_h + o_v[:, None] * K + o_k3[None, :]
                tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_v[:, None] & m_k3[None, :])
            if K > 192:
                p_h4 = h + i_t * stride_h + o_v[:, None] * K + o_k4[None, :]
                tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_v[:, None] & m_k4[None, :])

            p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
            b_v = _dot(b_w, tl.trans(b_h1).to(b_w.dtype))
            if K > 64:
                p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
                b_v += _dot(b_w, tl.trans(b_h2).to(b_w.dtype))
            if K > 128:
                p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
                b_v += _dot(b_w, tl.trans(b_h3).to(b_w.dtype))
            if K > 192:
                p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
                b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
                b_v += _dot(b_w, tl.trans(b_h4).to(b_w.dtype))
            p_v = u + o_t[:, None] * stride_v + o_v[None, :]
            b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v
            # The corrected values over u: this program alone reads and writes these cells.
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

            last_idx = min((i_t + 1) * BT, T) - 1
            b_g_last = tl.load(gcum + (bos + last_idx) * H + i_h)
            b_g = tl.load(gcum + (bos + o_t) * H + i_h, mask=m_t, other=0.0)
            b_v = b_v * tl.where(m_t, tl.exp(b_g_last - b_g), 0)[:, None]
            b_g_last = tl.exp(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last
            b_v = b_v.to(k.dtype.element_ty)

            p_k = k + o_k1[:, None] + o_t[None, :] * stride_keys
            b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            b_h1 += tl.trans(_dot(b_k, b_v))
            if K > 64:
                p_k = k + o_k2[:, None] + o_t[None, :] * stride_keys
                b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
                b_h2 += tl.trans(_dot(b_k, b_v))
            if K > 128:
                p_k = k + o_k3[:, None] + o_t[None, :] * stride_keys
                b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
                b_h3 += tl.trans(_dot(b_k, b_v))
            if K > 192:
                p_k = k + o_k4[:, None] + o_t[None, :] * stride_keys
                b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
                b_h4 += tl.trans(_dot(b_k, b_v))

        tl.store(p_s1, b_h1, mask=m_v[:, None] & m_k1[None, :])
        if K > 64:
            tl.store(p_s2, b_h2, mask=m_v[:, None] & m_k2[None, :])
        if K > 128:
            tl.store(p_s3, b_h3, mask=m_v[:, None] & m_k3[None, :])
        if K > 192:
            tl.store(p_s4, b_h4, mask=m_v[:, None] & m_k4[None, :])

    @triton.autotune(
        configs=_configs([
            triton.Config({"BK": bk, "BV": bv}, num_warps=warps, num_stages=stages)
            for bk in (64, 128) for bv in (64, 128) for warps in (4, 2, 8) for stages in (2, 3, 4)
        ]),
        key=["H", "K", "V", "BT"],
    )
    @triton.jit
    def _fla_output_kernel(
        keys,
        u,  # [tokens, H, V]: the corrected values
        h,
        gcum,
        out,  # [tokens, H * V]
        starts,
        lens,
        chunk_index,
        stride_keys,
        H: tl.constexpr,
        Hg: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        """chunk_fwd_kernel_o: o = (q exp(g)) h^T + (q k^T exp(g_i - g_j), on
        and below the diagonal) v_new, per (block of value columns, chunk,
        head); the query is already scaled."""
        i_v, i_t, i_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i_n = tl.load(chunk_index + i_t * 2).to(tl.int32)
        i_c = tl.load(chunk_index + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(starts + i_n).to(tl.int64)
        T = tl.load(lens + i_n).to(tl.int32)

        key_col = (i_h // (H // Hg)) * K
        q = keys + key_col
        k = keys + Hg * K + key_col
        h += (i_t.to(tl.int64) * H + i_h) * V * K

        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        b_A = tl.zeros([BT, BT], dtype=tl.float32)
        o_t = i_c * BT + tl.arange(0, BT)
        m_t = o_t < T
        rows = bos + o_t
        o_v = i_v * BV + tl.arange(0, BV)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            b_q = tl.load(q + rows[:, None] * stride_keys + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
            b_k = tl.load(k + o_k[:, None] + rows[None, :] * stride_keys, mask=m_k[:, None] & m_t[None, :], other=0.0)
            b_h = tl.load(h + o_v[:, None] * K + o_k[None, :], mask=(o_v[:, None] < V) & m_k[None, :], other=0.0)
            b_o += _dot(b_q, tl.trans(b_h))
            b_A += _dot(b_q, b_k)

        b_g = tl.load(gcum + rows * H + i_h, mask=m_t, other=0.0)
        b_o = b_o * tl.exp(b_g)[:, None]
        b_A = b_A * tl.exp(b_g[:, None] - b_g[None, :])
        m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
        b_A = tl.where(m_A, b_A, 0)

        m_ov = m_t[:, None] & (o_v < V)[None, :]
        b_v = tl.load(u + (rows[:, None] * H + i_h) * V + o_v[None, :], mask=m_ov, other=0.0)
        b_o = b_o + _dot(b_A.to(b_v.dtype), b_v)
        tl.store(out + rows[:, None] * (H * V) + i_h * V + o_v[None, :], b_o.to(out.dtype.element_ty), mask=m_ov)


def fla_chunk_rule(
    keys: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    recurrent_states: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    slots: torch.Tensor,
    keep: torch.Tensor,
    raw: torch.Tensor,
    key_heads: int,
    chunk_index: torch.Tensor,
    chunk_offsets: torch.Tensor,
    chunks: int,
) -> None:
    """The delta rule over ``lens`` tokens from rows ``starts``, FLA's way:
    the states of ``slots`` advanced in place (from zero where ``keep`` is 0)
    and the outputs written to those rows of ``raw``. ``keys``, ``gates``,
    ``values``: as gdn_prefill_inputs leaves them with ``fla=True`` (the keys
    in the model's dtype, the log decay in the gates); ``chunk_index``,
    ``chunk_offsets``, ``chunks``: :func:`fla_chunk_plan` of ``lens``, on the
    device."""
    _, value_heads, key_head_dim, value_head_dim = recurrent_states.shape
    if value_heads % key_heads:
        raise ValueError("value heads must be a multiple of key heads")
    if keys.dtype not in (torch.bfloat16, torch.float16) or values.dtype != keys.dtype or raw.dtype != keys.dtype:
        raise ValueError("FLA's kernels take the keys, values and outputs in bf16 or fp16, one dtype")
    if keys.shape[1] != 2 * key_heads * key_head_dim or keys.stride(1) != 1:
        raise ValueError("keys are [tokens, 2 * key dim] rows: the queries, then the keys")
    if gates.dtype != torch.float32 or gates.shape[1] != key_heads + 2 * value_heads or gates.stride(1) != 1:
        raise ValueError("gates are [tokens, key heads + 2 * value heads] fp32 rows")
    if not values.is_contiguous() or not raw.is_contiguous() or not recurrent_states.is_contiguous():
        raise ValueError("values, raw and the state pool are contiguous")
    if key_head_dim > 256:
        raise ValueError("FLA's state kernel takes key heads of 256 or less")
    if chunks == 0 or starts.shape[0] == 0:
        return
    tokens = keys.shape[0]
    device, dtype = keys.device, keys.dtype
    H, Hg, K, V, BT = value_heads, key_heads, key_head_dim, value_head_dim, FLA_CHUNK
    gcum = torch.empty(tokens, H, dtype=torch.float32, device=device)
    A = torch.empty(tokens, H, BT, dtype=torch.float32, device=device)
    Ai = torch.empty(tokens, H, BT, dtype=dtype, device=device)
    w = torch.empty(tokens, H, K, dtype=dtype, device=device)
    u = torch.empty(tokens, H, V, dtype=dtype, device=device)
    h = torch.empty(chunks, H, V, K, dtype=dtype, device=device)
    _fla_kkt_kernel[(chunks, H)](
        keys, gates, gcum, A, starts, lens, chunk_index, keys.stride(0), gates.stride(0), H=H, Hg=Hg, K=K, BT=BT,
    )
    _fla_solve_tril_kernel[(chunks, H)](A, Ai, starts, lens, chunk_index, H=H, BT=BT, DOT_PRECISION=TRIL_PRECISION)
    _fla_w_u_kernel[(chunks, H)](
        keys, gates, values, gcum, Ai, w, u, starts, lens, chunk_index, keys.stride(0), gates.stride(0),
        H=H, Hg=Hg, K=K, V=V, BT=BT, BK=64, BV=64,
    )
    _fla_states_kernel[lambda meta: (triton.cdiv(V, meta["BV"]), starts.shape[0] * H)](
        keys, w, u, gcum, h, recurrent_states, starts, lens, slots, keep, chunk_offsets, keys.stride(0),
        recurrent_states.stride(0), H=H, Hg=Hg, K=K, V=V, BT=BT,
    )
    _fla_output_kernel[lambda meta: (triton.cdiv(V, meta["BV"]), chunks, H)](
        keys, u, h, gcum, raw, starts, lens, chunk_index, keys.stride(0), H=H, Hg=Hg, K=K, V=V, BT=BT,
    )


def fla_warm_up(
    key_heads: int, value_heads: int, key_head_dim: int, value_head_dim: int, dtype: torch.dtype,
    device: torch.device, tokens: int = 4096,
) -> None:
    """One launch on random inputs of a large prefill step (two sequences of
    ``tokens`` / 2): the autotuner keeps, per kernel, the candidate fastest at
    the sizes it is timed on (its key is the head sizes, not the tokens), and
    the first launch is the one timed. Before this, the check at load (70
    tokens) was, and kept candidates that spill on large steps (S16a: the state
    kernel with 64 columns, 1 KB of spills; 7-9% behind vLLM's FLA there)."""
    generator = torch.Generator().manual_seed(0)
    half = tokens // 2
    q = torch.randn(tokens, key_heads, key_head_dim, generator=generator)
    k = torch.randn(tokens, key_heads, key_head_dim, generator=generator)
    q = q / q.norm(dim=-1, keepdim=True) * key_head_dim**-0.5
    k = k / k.norm(dim=-1, keepdim=True)
    keys = torch.cat((q.reshape(tokens, -1), k.reshape(tokens, -1)), dim=1).to(dtype).to(device)
    gates = torch.cat((
        torch.zeros(tokens, key_heads), torch.rand(tokens, value_heads, generator=generator),
        -torch.rand(tokens, value_heads, generator=generator),
    ), dim=1).to(device)
    values = torch.randn(tokens, value_heads * value_head_dim, generator=generator).to(dtype).to(device)
    states = torch.zeros(2, value_heads, key_head_dim, value_head_dim, device=device)
    pairs, offsets, chunks = fla_chunk_plan([half, tokens - half])
    as_tensor = lambda x: torch.tensor(x, dtype=torch.long, device=device)  # noqa: E731
    fla_chunk_rule(
        keys, gates, values, states, as_tensor([0, half]), as_tensor([half, tokens - half]), as_tensor([0, 1]),
        as_tensor([0, 0]), torch.empty_like(values), key_heads, as_tensor(pairs), as_tensor(offsets), chunks,
    )

