"""The small steps around a gated attention layer's attention, as two kernels (Qwen3.5).

Between a Qwen3.5 attention layer's input projection and the attention itself
lie a per-head RMSNorm of the queries and of the keys, a rotation of their
first ``rotary`` dimensions (partial RoPE) and the KV cache write; after it,
the output is multiplied by the sigmoid of a gate the projection also made. As
PyTorch operations that is about twenty launches a layer, most of a decode
step's launches that are not a GEMM.

- :func:`qk_norm_rope`: reads the projection's output where it lies, writes
  the queries ready for the attention kernel and the keys and values into the
  paged KV cache. One program per (token, head).
- :func:`sigmoid_gate`: attention output times sigmoid(gate), the gate read
  from the projection's output in place.

Both round a value once where the reference operations round it several
times: the norm's output is rounded to the model dtype as the reference's is,
then the rotation is computed in fp32 and rounded once (the reference rounds
each of its two products and their sum), and the sigmoid is rounded once
before the product. In half precision the results are the reference's up to
a step of the format; in fp32 up to the order of the norm's sum of squares.
"""

from __future__ import annotations

import torch

from .fast_launch import CachedLaunch, pow2
from .scaled_rmsnorm import scaled_rms_norm_reference

try:  # pragma: no cover - exercised only in CUDA/Triton environments
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - default on CPU-only hosts
    triton = None
    tl = None
    TRITON_AVAILABLE = False

MAX_HEAD_DIM = 1024


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton

    @triton.jit
    def _qk_norm_rope_kernel(
        proj_ptr, scale_ptr, cos_ptr, sin_ptr, positions_ptr, slots_ptr, query_ptr, key_ptr, value_ptr,
        stride_proj, stride_slot, eps,
        Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr, ROTARY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Program (token, unit): a query head (units 0 .. Q_HEADS - 1), then a
        key head, then a value head. A token's projection is Q_HEADS x [query,
        gate], then the key heads, then the value heads, D wide each."""
        row = tl.program_id(0).to(tl.int64)
        unit = tl.program_id(1)
        is_query = unit < Q_HEADS
        is_value = unit >= Q_HEADS + KV_HEADS
        is_key = (unit >= Q_HEADS) & (unit < Q_HEADS + KV_HEADS)
        kv_unit = unit - Q_HEADS
        source = tl.where(is_query, unit * 2 * D, Q_HEADS * 2 * D + kv_unit * D)
        base = proj_ptr + row * stride_proj + source
        offsets = tl.arange(0, BLOCK)
        mask = offsets < D
        out_type = query_ptr.dtype.element_ty

        raw = tl.load(base + offsets, mask=mask, other=0.0)
        x = raw.to(tl.float32)
        # Row 0 of the scales is the queries', row 1 the keys'.
        scales = scale_ptr + tl.where(is_query, 0, D)
        factor = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        normed = (x * factor * tl.load(scales + offsets, mask=mask, other=0.0)).to(out_type)

        # Dimension i < ROTARY turns with its partner half a rotary block away:
        # out = n[i] * cos + (-n[i + half] or n[i - half]) * sin on the rounded
        # norm outputs, in fp32, rounded once. (Rounding each product first, as
        # the reference's operations do, cannot be asked for here: the compiler
        # narrows fp32 arithmetic on widened bf16 values to bf16 arithmetic,
        # which the GPU then carries out in fp32 without the rounding.)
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
        out = tl.where(turns, (normed.to(tl.float32) * cos + rotated * sin).to(out_type), normed)

        slot = tl.load(slots_ptr + row)
        tl.store(query_ptr + (row * Q_HEADS + unit) * D + offsets, out, mask=mask & is_query)
        tl.store(key_ptr + slot * stride_slot + kv_unit * D + offsets, out, mask=mask & is_key)
        tl.store(value_ptr + slot * stride_slot + (kv_unit - KV_HEADS) * D + offsets, raw, mask=mask & is_value)

    @triton.jit
    def _sigmoid_gate_kernel(
        attn_ptr, proj_ptr, out_ptr, stride_proj, HEADS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr
    ):
        """Program (token, head): the head's gate is the second half of its
        2 * D values in the projection."""
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        offsets = tl.arange(0, BLOCK)
        mask = offsets < D
        cell = (row * HEADS + head) * D + offsets
        attn = tl.load(attn_ptr + cell, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(proj_ptr + row * stride_proj + head * 2 * D + D + offsets, mask=mask, other=0.0).to(tl.float32)
        out_type = out_ptr.dtype.element_ty
        sigmoid = (1.0 / (1.0 + tl.exp(-gate))).to(out_type).to(tl.float32)
        tl.store(out_ptr + cell, (attn * sigmoid).to(out_type), mask=mask)

    _QK_NORM_ROPE = CachedLaunch(_qk_norm_rope_kernel)
    _SIGMOID_GATE = CachedLaunch(_sigmoid_gate_kernel)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``cos.shape[-1]`` dimensions of ``x`` (half-split
    pairs inside them); the rest pass through."""
    rotary = cos.shape[-1]
    turned, rest = x[..., :rotary], x[..., rotary:]
    half = rotary // 2
    rotated = torch.cat((-turned[..., half:], turned[..., :half]), dim=-1)
    return torch.cat((turned * cos + rotated * sin, rest), dim=-1)


def split_projection(
    proj: torch.Tensor, num_heads: int, kv_heads: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The first (2 * heads + 2 * kv heads) * head_dim values of an attention
    layer's input projection as views: queries and gates [..., heads,
    head_dim], keys and values [..., kv heads, head_dim]."""
    lead = proj.shape[:-1]
    q_size, kv_size = num_heads * head_dim, kv_heads * head_dim
    query_gate, key, value = proj[..., : 2 * (q_size + kv_size)].split([2 * q_size, kv_size, kv_size], dim=-1)
    query, gate = query_gate.reshape(*lead, num_heads, 2 * head_dim).chunk(2, dim=-1)
    return query, gate, key.reshape(*lead, kv_heads, head_dim), value.reshape(*lead, kv_heads, head_dim)


def qk_norm_rope_reference(
    proj: torch.Tensor,
    scales: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_heads: int,
    eps: float,
) -> torch.Tensor:
    """:func:`qk_norm_rope` as PyTorch operations."""
    kv_heads, head_dim = key_cache.shape[-2:]
    query, _, key, value = split_projection(proj, num_heads, kv_heads, head_dim)
    cos, sin = cos[positions].unsqueeze(1), sin[positions].unsqueeze(1)
    query = apply_partial_rope(scaled_rms_norm_reference(query, scales[0], eps), cos, sin)
    key = apply_partial_rope(scaled_rms_norm_reference(key, scales[1], eps), cos, sin)
    key_cache.view(-1, kv_heads, head_dim)[slots] = key
    value_cache.view(-1, kv_heads, head_dim)[slots] = value
    return query


def sigmoid_gate_reference(attn: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """:func:`sigmoid_gate` as PyTorch operations."""
    rows, heads, head_dim = attn.shape
    gate = proj[:, : 2 * heads * head_dim].reshape(rows, heads, 2 * head_dim)[..., head_dim:]
    # The gate copied out first, as the layer's own operations have it.
    return attn.reshape(rows, heads * head_dim) * torch.sigmoid(gate.reshape(rows, heads * head_dim))


def gated_attention_available(proj: torch.Tensor, head_dim: int) -> bool:
    """True when the kernels can take this projection: Triton, CUDA, a head
    they hold in one program."""
    return TRITON_AVAILABLE and proj.is_cuda and head_dim <= MAX_HEAD_DIM


def _check_projection(proj: torch.Tensor, units: int, head_dim: int) -> None:
    if proj.ndim != 2 or proj.stride(1) != 1 or proj.shape[1] < units * head_dim:
        raise ValueError(f"proj must be [tokens, >= {units * head_dim}] with contiguous rows")


def qk_norm_rope(
    proj: torch.Tensor,
    scales: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_heads: int,
    eps: float,
    use_triton: bool = False,
) -> torch.Tensor:
    """The queries [tokens, heads, head_dim] of an attention layer, normed and
    rotated, with the tokens' keys (normed, rotated) and values written into
    the paged KV cache.

    ``proj`` [tokens, (2 * heads + 2 * kv heads) * head_dim] is the input
    projection's output: per head its query and its gate, then the keys, then
    the values. ``scales`` [2, head_dim] fp32 holds the query norm's and the
    key norm's 1 + weight; ``cos`` / ``sin`` [positions, rotary] are
    rope_cos_sin's tables in the model dtype and token i is at
    ``positions[i]``. Its key and value go to slot ``slots[i]`` of
    ``key_cache`` / ``value_cache`` [blocks, block size, kv heads, head_dim].
    """
    kv_heads, head_dim = key_cache.shape[-2:]
    if not (use_triton and gated_attention_available(proj, head_dim)):
        return qk_norm_rope_reference(
            proj, scales, cos, sin, positions, slots, key_cache, value_cache, num_heads, eps
        )
    tokens = proj.shape[0]
    rotary = cos.shape[-1]
    _check_projection(proj, 2 * num_heads + 2 * kv_heads, head_dim)
    if scales.shape != (2, head_dim) or scales.dtype != torch.float32 or not scales.is_contiguous():
        raise ValueError("scales must be a contiguous fp32 [2, head_dim]: the query norm's, the key norm's")
    if cos.shape != sin.shape or cos.ndim != 2 or rotary % 2 or not 0 < rotary <= head_dim:
        raise ValueError("cos and sin must be [positions, rotary] with an even rotary <= head_dim")
    if not (cos.is_contiguous() and sin.is_contiguous()) or cos.dtype != proj.dtype or sin.dtype != proj.dtype:
        raise ValueError("cos and sin must be contiguous tables of proj's dtype")
    if positions.shape != (tokens,) or slots.shape != (tokens,):
        raise ValueError("positions and slots name one entry per token")
    if positions.dtype != torch.long or slots.dtype != torch.long:
        raise ValueError("positions and slots are int64")
    if positions.stride(0) != 1 or slots.stride(0) != 1:
        raise ValueError("positions and slots must be contiguous")
    for cache in (key_cache, value_cache):
        if cache.shape[-2:] != (kv_heads, head_dim) or cache.dtype != proj.dtype or not cache.is_contiguous():
            raise ValueError("the KV caches must be contiguous [.., kv heads, head_dim] of proj's dtype")
    query = torch.empty(tokens, num_heads, head_dim, dtype=proj.dtype, device=proj.device)
    if tokens == 0:
        return query
    _QK_NORM_ROPE(
        (tokens, num_heads + 2 * kv_heads), proj, scales, cos, sin, positions, slots, query, key_cache, value_cache,
        proj.stride(0), kv_heads * head_dim, eps, num_heads, kv_heads, head_dim, rotary, pow2(head_dim),
    )
    return query


def sigmoid_gate(attn: torch.Tensor, proj: torch.Tensor, use_triton: bool = False) -> torch.Tensor:
    """attn * sigmoid(gate) as [tokens, heads * head_dim]: ``attn`` [tokens,
    heads, head_dim] is the attention's output and head h's gate is
    ``proj[:, (2 * h + 1) * head_dim : (2 * h + 2) * head_dim]``."""
    tokens, heads, head_dim = attn.shape
    if not (use_triton and gated_attention_available(proj, head_dim)):
        return sigmoid_gate_reference(attn, proj)
    _check_projection(proj, 2 * heads, head_dim)
    if proj.shape[0] != tokens or proj.dtype != attn.dtype or not attn.is_contiguous():
        raise ValueError("attn must be contiguous, with proj's dtype and one row per row of proj")
    out = torch.empty(tokens, heads * head_dim, dtype=attn.dtype, device=attn.device)
    if tokens:
        _SIGMOID_GATE((tokens, heads), attn, proj, out, proj.stride(0), heads, head_dim, pow2(head_dim))
    return out
