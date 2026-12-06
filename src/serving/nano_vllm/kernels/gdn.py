"""One decode step of a Gated DeltaNet layer in one kernel launch (Qwen3.5).

Between in_proj and out_proj a decode row of a Gated DeltaNet layer runs a
depthwise causal convolution over its last inputs, SiLU, the L2 norms of the
query and the key, the two gates, the delta rule on the recurrent state, the
read of the new state and the gated RMSNorm of the output. As PyTorch
operations (qwen35.py, the reference) that is some forty launches a layer, and
the delta rule passes over each value head's state a dozen times: 2 MiB per
sequence and layer in the 9B model, the bulk of a decode step at batch 64.

Here one program takes one (row, key head): its queries and keys once, then
each of the value heads that key head serves in turn. A value head's state
[key dim, value dim] is read once and written once:

    u = S^T k,  w = S^T q                       (one pass over S)
    delta = beta * (v - alpha * u)
    S' = alpha * S + k delta^T                  (written back)
    o = S'^T q = alpha * w + (q . k) * delta    (needs no second read)

The programs of a row share nothing but read-only inputs: the convolution
state of a channel is read and shifted by the one program that owns the
channel (a program per value head would race on the key head's channels).
"""

from __future__ import annotations

import torch

from .fast_launch import CachedLaunch, pow2

try:  # pragma: no cover - exercised only in CUDA/Triton environments
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - default on CPU-only hosts
    triton = None
    tl = None
    TRITON_AVAILABLE = False

L2_EPS = 1e-6
# Warps of a program, in the order a caller should try them; its threads hold a
# [key dim, value dim] state tile in registers (128 x 128 fp32 over 4 warps is
# 128 values a thread). Not a free tuning knob: on the A100 with Triton 3.8.0
# the compiled kernel returns wrong states and outputs for some combinations
# of head size and warps (128 x 128 heads: right with 1, 2 and 4, wrong with 8
# and 16; 32 x 32 heads: wrong with 4), while the interpreter is right for all
# of them. The two sums over the state tile go wrong, independently of each
# other; writing the new state somewhere else changes nothing, so it is not
# the update in place. The cause was not found. So a caller checks the kernel
# against the reference operations at its own sizes on its own device before
# using it (qwen35.verified_gdn_warps) and passes the count that passed.
GDN_DECODE_WARPS = (4, 2, 1)


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton

    @triton.jit
    def _conv_silu(x_ptr, state_ptr, weight_ptr, channels, mask, keep, TAPS: tl.constexpr):
        """SiLU of the causal convolution over ``channels`` of one row, in
        fp32 from values rounded to the model dtype, and the row's convolution
        state shifted by this token. x_ptr: the row's in_proj output;
        state_ptr: its slot's state [conv dim, TAPS - 1], oldest input first;
        weight_ptr: [conv dim, TAPS]; ``keep`` false drops the state (the
        sequence starts here)."""
        x = tl.load(x_ptr + channels, mask=mask, other=0.0)
        weight = tl.load(weight_ptr + channels * TAPS + (TAPS - 1), mask=mask, other=0.0)
        acc = x.to(tl.float32) * weight.to(tl.float32)
        for tap in tl.static_range(TAPS - 1):
            past = tl.load(state_ptr + channels * (TAPS - 1) + tap, mask=mask, other=0.0).to(tl.float32)
            past = tl.where(keep, past, 0.0)
            weight = tl.load(weight_ptr + channels * TAPS + tap, mask=mask, other=0.0)
            acc += past * weight.to(tl.float32)
            if tap > 0:  # this position was read in the previous iteration
                tl.store(state_ptr + channels * (TAPS - 1) + tap - 1, past.to(x.dtype), mask=mask)
        tl.store(state_ptr + channels * (TAPS - 1) + TAPS - 2, x, mask=mask)
        out = acc / (1.0 + tl.exp(-acc))
        return out.to(x.dtype).to(tl.float32)

    @triton.jit
    def _gdn_decode_kernel(
        proj_ptr,  # [rows, conv dim + value dim + 2 * value heads]: conv input, z, beta and decay logits
        conv_ptr,  # [slots, conv dim, TAPS - 1]
        state_ptr,  # [slots, value heads, KD, VD] fp32
        slots_ptr,  # [rows] int64
        positions_ptr,  # [rows] int64: 0 starts a sequence
        weight_ptr,  # [conv dim, TAPS]
        a_log_ptr,  # [value heads] fp32
        dt_bias_ptr,  # [value heads] fp32
        norm_ptr,  # [VD]
        out_ptr,  # [rows, value dim]
        stride_proj,
        stride_conv,
        stride_state,
        stride_out,
        eps,
        l2_eps,
        query_scale,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        TAPS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        key_head = tl.program_id(1)
        slot = tl.load(slots_ptr + row)
        keep = tl.load(positions_ptr + row) != 0
        x_ptr = proj_ptr + row * stride_proj
        row_conv_ptr = conv_ptr + slot * stride_conv
        row_state_ptr = state_ptr + slot * stride_state
        row_out_ptr = out_ptr + row * stride_out
        out_type = out_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        conv_dim = 2 * key_dim + value_dim
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, BLOCK_V)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        mask = mask_k[:, None] & mask_v[None, :]

        q = _conv_silu(x_ptr, row_conv_ptr, weight_ptr, key_head * KD + offs_k, mask_k, keep, TAPS)
        k = _conv_silu(x_ptr, row_conv_ptr, weight_ptr, key_dim + key_head * KD + offs_k, mask_k, keep, TAPS)
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + l2_eps) * query_scale
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + l2_eps)
        qk = tl.sum(q * k, axis=0)

        for j in tl.static_range(REPEAT):
            head = key_head * REPEAT + j
            v = _conv_silu(x_ptr, row_conv_ptr, weight_ptr, 2 * key_dim + head * VD + offs_v, mask_v, keep, TAPS)
            beta_logit = tl.load(x_ptr + conv_dim + value_dim + head).to(tl.float32)
            beta = (1.0 / (1.0 + tl.exp(-beta_logit))).to(out_type).to(tl.float32)
            decay = tl.load(x_ptr + conv_dim + value_dim + value_heads + head).to(tl.float32)
            decay += tl.load(dt_bias_ptr + head)
            softplus = tl.where(decay > 20.0, decay, tl.log(1.0 + tl.exp(decay)))
            alpha = tl.exp(-tl.exp(tl.load(a_log_ptr + head)) * softplus)

            cells = row_state_ptr + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
            state = tl.load(cells, mask=mask, other=0.0)
            state = tl.where(keep, state, 0.0)
            predicted = tl.sum(state * k[:, None], axis=0)
            read = tl.sum(state * q[:, None], axis=0)
            delta = beta * (v - alpha * predicted)
            tl.store(cells, alpha * state + k[:, None] * delta[None, :], mask=mask)
            out = (alpha * read + qk * delta).to(out_type).to(tl.float32)

            # weight * rmsnorm(out) * silu(z), rounded where the reference rounds.
            var = tl.sum(out * out, axis=0) / VD
            normalized = (out * tl.rsqrt(var + eps)).to(out_type).to(tl.float32)
            scale = tl.load(norm_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            scaled = (scale * normalized).to(out_type).to(tl.float32)
            z = tl.load(x_ptr + conv_dim + head * VD + offs_v, mask=mask_v, other=0.0).to(tl.float32)
            gated = scaled * (z / (1.0 + tl.exp(-z)))
            tl.store(row_out_ptr + head * VD + offs_v, gated.to(out_type), mask=mask_v)

    _GDN_DECODE = CachedLaunch(_gdn_decode_kernel)


def gdn_decode(
    proj: torch.Tensor,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
    slots: torch.Tensor,
    positions: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
    num_warps: int | None = None,
) -> torch.Tensor:
    """One token of each row through a Gated DeltaNet layer's mixer, from
    in_proj's output to out_proj's input [rows, value dim].

    ``proj`` [rows, conv dim + value dim + 2 * value heads] is in_proj's
    output (convolution input, z, beta logits, decay logits); row i's states
    are ``conv_states[slots[i]]`` [conv dim, kernel - 1] and
    ``recurrent_states[slots[i]]`` [value heads, key dim, value dim] (fp32),
    both advanced in place. ``positions[i] == 0`` starts the sequence: its
    slot's old states are not read. Rows must name different slots, except
    rows whose output and state nobody reads (padding on the null slot).

    ``num_warps``: one the caller has checked at these sizes (see
    GDN_DECODE_WARPS); the default is the first candidate, unchecked.
    """
    rows = proj.shape[0]
    _, value_heads, key_head_dim, value_head_dim = recurrent_states.shape
    conv_dim, taps = conv_weight.shape
    value_dim = value_heads * value_head_dim
    key_dim = (conv_dim - value_dim) // 2
    key_heads = key_dim // key_head_dim
    if key_heads * key_head_dim * 2 + value_dim != conv_dim or value_heads % key_heads:
        raise ValueError("the convolution's channels do not match the state's heads")
    if proj.shape[1] != conv_dim + value_dim + 2 * value_heads:
        raise ValueError("proj must hold the convolution input, z and the two gates' logits")
    if taps < 2 or conv_states.shape[1:] != (conv_dim, taps - 1):
        raise ValueError("conv_states must be [slots, conv dim, kernel - 1] with a kernel of 2 or more")
    if recurrent_states.dtype != torch.float32 or a_log.dtype != torch.float32 or dt_bias.dtype != torch.float32:
        raise ValueError("the recurrent state and its decay parameters are fp32")
    if slots.dtype != torch.long or positions.dtype != torch.long:
        raise ValueError("slots and positions are int64")
    if proj.stride(1) != 1 or not conv_states.is_contiguous() or not recurrent_states.is_contiguous():
        raise ValueError("proj rows and the state pools must be contiguous")
    if out is None:
        out = torch.empty(rows, value_dim, dtype=proj.dtype, device=proj.device)
    elif out.shape != (rows, value_dim) or out.dtype != proj.dtype or out.stride(1) != 1:
        raise ValueError("out must be [rows, value dim] of proj's dtype")
    if rows == 0:
        return out
    _GDN_DECODE(
        (rows, key_heads),
        proj, conv_states, recurrent_states, slots, positions, conv_weight, a_log, dt_bias, norm_weight, out,
        proj.stride(0), conv_states.stride(0), recurrent_states.stride(0), out.stride(0),
        eps, L2_EPS, key_head_dim**-0.5,
        key_heads, value_heads // key_heads, key_head_dim, value_head_dim,
        pow2(key_head_dim), pow2(value_head_dim), taps,
        num_warps=num_warps or GDN_DECODE_WARPS[0],
    )
    return out
