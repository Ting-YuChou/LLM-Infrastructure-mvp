"""The delta rule of a Gated DeltaNet prefill step in chunks, on the tensor cores (Qwen3.5).

Launch 3 of kernels/gdn_prefill.py (the delta rule over every stretch's
tokens) as qwen35.py's chunked form, gdn_chunks: inside a chunk of C tokens
the tokens' corrections depend on each other through a unit lower-triangular
system, solved once; the chunks then run in order, each a few matrix products
on the state. The token-by-token kernels take a sequence's tokens one after
another; here a sequence of n tokens is n / C steps of products, and the
products run on the tensor cores.

Two launches:

1. prep, a program per (stretch, chunk, value head), all independent:
   cum = the chunk's cumulative log decays, the system
   L_ij = beta_i k_i . k_j exp(cum_i - cum_j) (i > j), T = (I + L)^-1 by
   forward substitution, then
       u = T (beta v),  w = T (beta k exp(cum)),  P_ij = q_i . k_j exp(cum_i - cum_j) (i >= j)
   stored per token row.
2. scan, a program per (stretch, value head, block of value columns): the
   block of the state [key dim, block] in registers, the stretch's chunks in
   order:
       corr = u - w S
       o    = (q exp(cum)) S + P corr
       S    = exp(cum_last) S + (k exp(cum_last - cum))^T corr

Chunks are aligned to the sequence's positions, not to the stretch: a stretch
whose first token is at position p (``phases`` = p mod C) starts in chunk
slot p mod C, and the slots before it are tokens that write nothing (beta 0,
no decay), as the reference pads. A sequence cut where a step or a snapshot
ends at a multiple of C so goes through the same chunks as without the cut,
and its states and outputs are the same bits (state checkpoints are at
multiples of 1,024 tokens). A cut elsewhere makes a chunk two: the same
values up to rounding.

A build is (value columns a scan program, the prep's warps, the scan's warps,
the products' precision: "ieee", "tf32" or "tf32x3", the scan's pipeline
stages); a caller uses one after it has reproduced the reference at its sizes
on its device (qwen35.verified_gdn_chunk_build), as for every other kernel
here. The stages are the scan loop's software pipelining: Triton's default on
sm_80 is 3, which keeps three copies of every tile the loop loads ([C, key
dim] fp32 is 32 KB) and asks 279-361 KB of shared memory at the 9B sizes, past
the A100's 163 KB; 1 stage asks 41-98 KB, 2 stages 156-230 KB
(benchmarks/qwen35/interp/smem_gdn_chunk.py compiles every build for sm_80
without a GPU and checks it fits).
"""

from __future__ import annotations

from typing import Optional

import torch

try:  # pragma: no cover - exercised only in CUDA/Triton environments
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - default on CPU-only hosts
    triton = None
    tl = None
    TRITON_AVAILABLE = False

CHUNK = 64
# Smallest log decay a token gets here: alpha = 0 (the state forgotten at
# once) would make cum -inf and exp(cum_i - cum_j) undefined; e^-60 is zero
# for the state's purposes.
MIN_LOG_DECAY = -60.0
# Candidates in the order a caller should try them: (value columns a scan
# program, prep warps, scan warps, precision, scan stages).
GDN_CHUNK_BUILDS: tuple[tuple[int, int, int, str, int], ...] = (
    (32, 4, 4, "tf32", 1), (32, 4, 4, "tf32", 2), (64, 4, 4, "tf32", 1), (32, 4, 4, "tf32x3", 1),
    (32, 4, 4, "ieee", 1),
)
# The most shared memory a program of an A100 (sm_80) can have, in bytes.
SM80_SHARED_LIMIT = 166912


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton

    @triton.jit
    def _gdn_chunk_prep_kernel(
        keys_ptr,  # [tokens, 2 * key dim] fp32: the queries (scaled), then the keys
        gates_ptr,  # [tokens, key heads + 2 * value heads] fp32: q . k, beta, alpha
        values_ptr,  # [tokens, value dim]
        starts_ptr,  # [stretches] int64: its first row
        lens_ptr,  # [stretches] int64
        phases_ptr,  # [stretches] int64: its first token's position mod C
        w_ptr,  # [tokens, value heads, KD] fp32
        u_ptr,  # [tokens, value heads, VD] fp32
        within_ptr,  # [tokens, value heads, C] fp32
        cum_ptr,  # [tokens, value heads] fp32
        min_log_decay,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        C: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        stretch = tl.program_id(0)
        chunk = tl.program_id(1)
        head = tl.program_id(2)
        start = tl.load(starts_ptr + stretch)
        count = tl.load(lens_ptr + stretch)
        phase = tl.load(phases_ptr + stretch)
        if chunk * C - phase >= count:
            return
        key_head = head // REPEAT
        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        gates = KEY_HEADS + 2 * value_heads
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, BLOCK_V)
        t = chunk * C - phase + offs_c  # the slots' tokens, counted from the stretch's first
        valid = (t >= 0) & (t < count)
        row = (start + t).to(tl.int64)
        mask_k = valid[:, None] & (offs_k < KD)[None, :]
        mask_v = valid[:, None] & (offs_v < VD)[None, :]

        row_keys = keys_ptr + row[:, None] * (2 * key_dim) + key_head * KD + offs_k[None, :]
        q = tl.load(row_keys, mask=mask_k, other=0.0)
        k = tl.load(row_keys + key_dim, mask=mask_k, other=0.0)
        row_gates = gates_ptr + row * gates
        beta = tl.load(row_gates + KEY_HEADS + head, mask=valid, other=0.0)
        alpha = tl.load(row_gates + KEY_HEADS + value_heads + head, mask=valid, other=1.0)
        v = tl.load(
            values_ptr + row[:, None] * (value_heads * VD) + head * VD + offs_v[None, :], mask=mask_v, other=0.0
        ).to(tl.float32)
        g = tl.maximum(tl.log(alpha), min_log_decay)
        cum = tl.cumsum(g, axis=0)
        diff = cum[:, None] - cum[None, :]
        later = offs_c[:, None] > offs_c[None, :]
        on_or_later = offs_c[:, None] >= offs_c[None, :]

        k_beta = k * beta[:, None]
        system = tl.dot(k_beta, tl.trans(k), input_precision=PRECISION)
        system = system * tl.exp(tl.where(later, diff, float("-inf")))
        # T = (I + L)^-1, unit lower triangular, row by row:
        # T_i = e_i - sum_{j < i} L_ij T_j.
        inverse = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, 0.0)
        for i in range(1, C):
            pick = offs_c == i
            l_i = tl.sum(tl.where(pick[:, None], system, 0.0), axis=0)
            row_i = tl.where(pick, 1.0, 0.0) - tl.sum(l_i[:, None] * inverse, axis=0)
            inverse = tl.where(pick[:, None], row_i[None, :], inverse)

        u = tl.dot(inverse, v * beta[:, None], input_precision=PRECISION)
        w = tl.dot(inverse, k_beta * tl.exp(cum)[:, None], input_precision=PRECISION)
        within = tl.dot(q, tl.trans(k), input_precision=PRECISION)
        within = within * tl.exp(tl.where(on_or_later, diff, float("-inf")))

        per_row = row[:, None] * value_heads + head
        tl.store(w_ptr + per_row * KD + offs_k[None, :], w, mask=mask_k)
        tl.store(u_ptr + per_row * VD + offs_v[None, :], u, mask=mask_v)
        tl.store(within_ptr + per_row * C + offs_c[None, :], within, mask=valid[:, None])
        tl.store(cum_ptr + row * value_heads + head, cum, mask=valid)

    @triton.jit
    def _gdn_chunk_scan_kernel(
        keys_ptr,
        w_ptr,
        u_ptr,
        within_ptr,
        cum_ptr,
        state_ptr,  # [slots, value heads, KD, VD] fp32
        starts_ptr,
        lens_ptr,
        phases_ptr,
        slots_ptr,
        keep_ptr,
        out_ptr,  # [tokens, value dim]
        stride_state,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        C: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        PRECISION: tl.constexpr,
    ):
        stretch = tl.program_id(0)
        head = tl.program_id(1)
        start = tl.load(starts_ptr + stretch)
        count = tl.load(lens_ptr + stretch)
        phase = tl.load(phases_ptr + stretch)
        keep = tl.load(keep_ptr + stretch) != 0
        key_head = head // REPEAT
        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.program_id(2) * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_k = offs_k < KD
        mask_v = offs_v < VD

        cells = (
            state_ptr + tl.load(slots_ptr + stretch) * stride_state + head * (KD * VD)
            + offs_k[:, None] * VD + offs_v[None, :]
        )
        mask_s = mask_k[:, None] & mask_v[None, :]
        state = tl.load(cells, mask=mask_s, other=0.0)
        state = tl.where(keep, state, 0.0)
        chunks = tl.where(count > 0, (phase + count + C - 1) // C, 0)
        for chunk in range(chunks):
            t = chunk * C - phase + offs_c
            valid = (t >= 0) & (t < count)
            row = (start + t).to(tl.int64)
            per_row = row[:, None] * value_heads + head
            vk = valid[:, None] & mask_k[None, :]
            vv = valid[:, None] & mask_v[None, :]
            w = tl.load(w_ptr + per_row * KD + offs_k[None, :], mask=vk, other=0.0)
            u = tl.load(u_ptr + per_row * VD + offs_v[None, :], mask=vv, other=0.0)
            corr = u - tl.dot(w, state, input_precision=PRECISION)
            cum = tl.load(cum_ptr + row * value_heads + head, mask=valid, other=0.0)
            row_keys = keys_ptr + row[:, None] * (2 * key_dim) + key_head * KD + offs_k[None, :]
            q = tl.load(row_keys, mask=vk, other=0.0) * tl.exp(cum)[:, None]
            within = tl.load(within_ptr + per_row * C + offs_c[None, :], mask=valid[:, None], other=0.0)
            out = tl.dot(q, state, input_precision=PRECISION) + tl.dot(within, corr, input_precision=PRECISION)
            tl.store(
                out_ptr + row[:, None] * (value_heads * VD) + head * VD + offs_v[None, :],
                out.to(out_ptr.dtype.element_ty), mask=vv,
            )
            last = tl.minimum(count - 1, chunk * C - phase + C - 1)
            cum_last = tl.load(cum_ptr + (start + last).to(tl.int64) * value_heads + head)
            k = tl.load(row_keys + key_dim, mask=vk, other=0.0)
            carry = k * tl.exp(tl.where(valid, cum_last - cum, 0.0))[:, None]
            state = state * tl.exp(cum_last) + tl.dot(tl.trans(carry), corr, input_precision=PRECISION)
        tl.store(cells, state, mask=mask_s)


def gdn_chunk_rule(
    keys: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    recurrent_states: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    phases: torch.Tensor,
    max_chunks: int,
    slots: torch.Tensor,
    keep: torch.Tensor,
    raw: torch.Tensor,
    key_heads: int,
    build: tuple[int, int, int, str, int],
    chunk: int = CHUNK,
    scratch: Optional[dict] = None,
) -> None:
    """The delta rule over ``lens`` tokens from rows ``starts`` (stretch i's
    first token at a position ``phases[i]`` mod ``chunk``), the states of
    ``slots`` advanced in place and the outputs written to those rows of
    ``raw``; the inputs as gdn_prefill_inputs leaves them. ``max_chunks``: the
    most chunks a stretch spans, ceil((phase + len) / chunk), from the host."""
    block_v, prep_warps, scan_warps, precision, scan_stages = build
    _, value_heads, key_head_dim, value_head_dim = recurrent_states.shape
    if value_heads % key_heads:
        raise ValueError("value heads must be a multiple of key heads")
    if chunk < 16 or chunk & (chunk - 1):
        raise ValueError("a chunk is a power of two of 16 or more (the tensor cores' smallest tile)")
    if precision not in ("ieee", "tf32", "tf32x3"):
        raise ValueError("the products' precision is ieee, tf32 or tf32x3")
    if phases.dtype != torch.long or phases.shape != starts.shape or not phases.is_contiguous():
        raise ValueError("phases is contiguous int64, one per stretch")
    stretches, tokens = starts.shape[0], keys.shape[0]
    if stretches == 0 or max_chunks <= 0:
        return
    block_k = max(16, triton.next_power_of_2(key_head_dim))
    block_vp = max(16, triton.next_power_of_2(value_head_dim))
    block_v = max(16, min(block_v, block_vp))
    device = keys.device
    w = torch.empty(tokens, value_heads, key_head_dim, dtype=torch.float32, device=device)
    u = torch.empty(tokens, value_heads, value_head_dim, dtype=torch.float32, device=device)
    within = torch.empty(tokens, value_heads, chunk, dtype=torch.float32, device=device)
    cum = torch.empty(tokens, value_heads, dtype=torch.float32, device=device)
    repeat = value_heads // key_heads
    _gdn_chunk_prep_kernel[(stretches, max_chunks, value_heads)](
        keys, gates, values, starts, lens, phases, w, u, within, cum, MIN_LOG_DECAY,
        KEY_HEADS=key_heads, REPEAT=repeat, KD=key_head_dim, VD=value_head_dim, C=chunk,
        BLOCK_K=block_k, BLOCK_V=block_vp, PRECISION=precision, num_warps=prep_warps, num_stages=1,
    )
    _gdn_chunk_scan_kernel[(stretches, value_heads, triton.cdiv(value_head_dim, block_v))](
        keys, w, u, within, cum, recurrent_states, starts, lens, phases, slots, keep, raw,
        recurrent_states.stride(0),
        KEY_HEADS=key_heads, REPEAT=repeat, KD=key_head_dim, VD=value_head_dim, C=chunk,
        BLOCK_K=block_k, BLOCK_V=block_v, PRECISION=precision, num_warps=scan_warps, num_stages=scan_stages,
    )


def chunk_phases(positions: list[int], lens: list[int], chunk: int = CHUNK) -> tuple[list[int], int]:
    """Each stretch's phase (its first token's position mod ``chunk``) and the
    most chunks one spans, for :func:`gdn_chunk_rule`."""
    phases = [position % chunk for position in positions]
    most = max((-(-(phase + count) // chunk) for phase, count in zip(phases, lens)), default=0)
    return phases, most
