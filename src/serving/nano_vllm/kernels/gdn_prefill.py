"""A prefill step of a Gated DeltaNet layer in four kernel launches (Qwen3.5).

The tokens of a prefill step, between in_proj and out_proj, as the token by
token rule gdn.py's decode kernel runs for one token (the same formulas and
rounding points), over the rows of every sequence of the step at once; no
sequence is padded:

1. inputs, a program per (token, key head): the depthwise causal convolution
   and SiLU (a token's earlier inputs are the rows before it, or its
   sequence's convolution state), the L2 norms of the query and the key, the
   gates. Tokens are independent of each other here.
2. the convolution states the step leaves, a program per (sequence, block of
   channels).
3. the delta rule, a program per (sequence, value head, block of value
   columns): the columns of a head's state [key dim, value dim] do not mix, so
   a program keeps [key dim, block] of it in registers and walks the
   sequence's tokens in order; the state is read once before and written once
   after, whatever the number of tokens.

       u = S^T k,  w = S^T q
       delta = beta * (v - alpha * u)
       S' = alpha * S + k delta^T
       o = alpha * w + (q . k) * delta

4. the gated RMSNorm of the output, a program per (token, value head).

qwen35.py's chunked form (gdn_chunks) computes the same values up to rounding
as PyTorch operations and is the reference.

The third launch has a second kernel, kernels/gdn_rule.py's (CUDA), which a
caller names a build of (``rule``): the same rule with a token's inputs staged
in shared memory ahead of the threads that use them, for the one long
sequence this module's kernel is slow on. And a third, kernels/gdn_chunk.py's
(``chunk``): the chunked form on the tensor cores, two launches. And a
fourth, kernels/fla_gdn.py's (``chunk="fla"``): the chunked form as FLA (and
vLLM) compute it, five launches; launch 1 then writes the keys in the
model's dtype and the log of the decay, as those kernels take them.
"""

from __future__ import annotations

import torch

try:  # pragma: no cover - exercised only in CUDA/Triton environments
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - default on CPU-only hosts
    triton = None
    tl = None
    TRITON_AVAILABLE = False

from .fast_launch import CachedLaunch, cdiv, pow2
from .fla_gdn import GDN_FLA, fla_chunk_rule
from .gdn_chunk import gdn_chunk_rule
from .gdn_rule import gdn_rule

L2_EPS = 1e-6
# (value columns a program of the delta rule takes, its warps), in the order
# a caller should try them. As for gdn.py's kernel, a build is used only
# after it has reproduced the reference at the caller's sizes on its device
# (qwen35.verified_gdn_prefill_build): Triton's compiled code was wrong there
# for some tile sizes and warp counts.
GDN_PREFILL_BUILDS = ((8, 1), (16, 1), (32, 1), (32, 2), (64, 2), (128, 4))
# Channels a program of the convolution-state kernel takes.
CONV_STATE_BLOCK = 1024
# Values a program of copy_slots moves (a 9B layer's recurrent state is
# 524,288 fp32 values a slot: 128 programs).
COPY_SLOTS_BLOCK = 4096


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton

    @triton.jit
    def _conv_silu_token(x_ptr, stride_x, state_ptr, weight_ptr, channels, mask, offset, keep, TAPS: tl.constexpr):
        """SiLU of the causal convolution over ``channels`` at one token, in
        fp32 from values of the model dtype, rounded to it. x_ptr: the token's
        row of in_proj's output; the rows before it are the tokens before it,
        ``offset`` of them its own sequence's. Inputs further back come from
        the sequence's convolution state at state_ptr [conv dim, TAPS - 1],
        oldest first, or are zero when ``keep`` is false (the sequence starts
        in this step)."""
        x = tl.load(x_ptr + channels, mask=mask, other=0.0)
        weight = tl.load(weight_ptr + channels * TAPS + (TAPS - 1), mask=mask, other=0.0)
        acc = x.to(tl.float32) * weight.to(tl.float32)
        for tap in tl.static_range(TAPS - 1):
            back = TAPS - 1 - tap  # this tap's input is ``back`` tokens before the token
            past = tl.load(x_ptr + (channels - back * stride_x), mask=mask & (offset >= back), other=0.0)
            old = tl.load(
                state_ptr + channels * (TAPS - 1) + offset + tap, mask=mask & (offset < back) & keep, other=0.0
            )
            weight = tl.load(weight_ptr + channels * TAPS + tap, mask=mask, other=0.0)
            acc += (past.to(tl.float32) + old.to(tl.float32)) * weight.to(tl.float32)
        out = acc / (1.0 + tl.exp(-acc))
        return out.to(x.dtype).to(tl.float32)

    @triton.jit
    def _gdn_prefill_inputs_kernel(
        proj_ptr,  # [tokens, conv dim + value dim + 2 * value heads]: conv input, z, beta and decay logits
        conv_ptr,  # [slots, conv dim, TAPS - 1]
        seqs_ptr,  # [tokens] int64: the token's sequence
        starts_ptr,  # [sequences] int64: its first row
        slots_ptr,  # [sequences] int64
        keep_ptr,  # [sequences] int64: 0 starts the sequence here
        weight_ptr,  # [conv dim, TAPS]
        a_log_ptr,  # [value heads] fp32
        dt_bias_ptr,  # [value heads] fp32
        keys_ptr,  # [tokens, 2 * key dim] fp32: the queries, then the keys
        gates_ptr,  # [tokens, key heads + 2 * value heads] fp32: q . k, beta, alpha
        values_ptr,  # [tokens, value dim]
        stride_proj,
        stride_conv,
        l2_eps,
        query_scale,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        TAPS: tl.constexpr,
        LOG_DECAY: tl.constexpr,  # the gates' third part is log(alpha), for kernels/fla_gdn.py
    ):
        row = tl.program_id(0).to(tl.int64)
        key_head = tl.program_id(1)
        seq = tl.load(seqs_ptr + row)
        offset = row - tl.load(starts_ptr + seq)
        keep = tl.load(keep_ptr + seq) != 0
        x_ptr = proj_ptr + row * stride_proj
        state_ptr = conv_ptr + tl.load(slots_ptr + seq) * stride_conv
        model_type = proj_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        conv_dim = 2 * key_dim + value_dim
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, BLOCK_V)
        mask_k = offs_k < KD
        mask_v = offs_v < VD

        q = _conv_silu_token(
            x_ptr, stride_proj, state_ptr, weight_ptr, key_head * KD + offs_k, mask_k, offset, keep, TAPS
        )
        k = _conv_silu_token(
            x_ptr, stride_proj, state_ptr, weight_ptr, key_dim + key_head * KD + offs_k, mask_k, offset, keep, TAPS
        )
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + l2_eps) * query_scale
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + l2_eps)
        row_keys = keys_ptr + row * (2 * key_dim) + key_head * KD
        key_type = keys_ptr.dtype.element_ty
        tl.store(row_keys + offs_k, q.to(key_type), mask=mask_k)
        tl.store(row_keys + key_dim + offs_k, k.to(key_type), mask=mask_k)
        row_gates = gates_ptr + row * (KEY_HEADS + 2 * value_heads)
        tl.store(row_gates + key_head, tl.sum(q * k, axis=0))

        for j in tl.static_range(REPEAT):
            head = key_head * REPEAT + j
            v = _conv_silu_token(
                x_ptr, stride_proj, state_ptr, weight_ptr, 2 * key_dim + head * VD + offs_v, mask_v, offset, keep,
                TAPS,
            )
            tl.store(values_ptr + row * value_dim + head * VD + offs_v, v.to(model_type), mask=mask_v)
            beta_logit = tl.load(x_ptr + conv_dim + value_dim + head).to(tl.float32)
            beta = (1.0 / (1.0 + tl.exp(-beta_logit))).to(model_type).to(tl.float32)
            decay = tl.load(x_ptr + conv_dim + value_dim + value_heads + head).to(tl.float32)
            decay += tl.load(dt_bias_ptr + head)
            softplus = tl.where(decay > 20.0, decay, tl.log(1.0 + tl.exp(decay)))
            log_alpha = -tl.exp(tl.load(a_log_ptr + head)) * softplus
            tl.store(row_gates + KEY_HEADS + head, beta)
            if LOG_DECAY:
                tl.store(row_gates + KEY_HEADS + value_heads + head, log_alpha)
            else:
                tl.store(row_gates + KEY_HEADS + value_heads + head, tl.exp(log_alpha))

    @triton.jit
    def _gdn_prefill_conv_state_kernel(
        proj_ptr,  # [tokens, conv dim + ...]: the convolution's inputs are its first columns
        conv_ptr,  # [slots, conv dim, TAPS - 1]
        starts_ptr,
        lens_ptr,
        slots_ptr,  # where the state goes
        src_ptr,  # the slot of the state the sequence came with (its own; another slot for a snapshot)
        keep_ptr,
        stride_proj,
        stride_conv,
        conv_dim,
        TAPS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """A sequence's convolution state after its tokens: its last
        TAPS - 1 inputs, which are rows of this step or, for a sequence with
        fewer tokens here, entries of the state it came with."""
        seq = tl.program_id(0)
        start = tl.load(starts_ptr + seq)
        count = tl.load(lens_ptr + seq)
        keep = tl.load(keep_ptr + seq) != 0
        state_ptr = conv_ptr + tl.load(slots_ptr + seq) * stride_conv
        old_ptr = conv_ptr + tl.load(src_ptr + seq) * stride_conv
        channels = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        entries = tl.arange(0, BLOCK_T)
        mask = (channels < conv_dim)[:, None] & (entries < TAPS - 1)[None, :]
        back = count - (TAPS - 1) + entries  # the entry's input as a token of this step; negative: before it
        in_step = (back >= 0)[None, :]
        new = tl.load(
            proj_ptr + (start + back)[None, :] * stride_proj + channels[:, None], mask=mask & in_step, other=0.0
        )
        old = tl.load(
            old_ptr + channels[:, None] * (TAPS - 1) + (back + (TAPS - 1))[None, :],
            mask=mask & (back < 0)[None, :] & keep,
            other=0.0,
        )
        tl.store(state_ptr + channels[:, None] * (TAPS - 1) + entries[None, :], new + old, mask=mask)

    @triton.jit
    def _copy_slots_kernel(pool_ptr, src_ptr, dst_ptr, stride_slot, BLOCK: tl.constexpr):
        """Program (copy, block of values): slot src[copy]'s values to slot dst[copy]."""
        copy = tl.program_id(0)
        offsets = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < stride_slot
        src = tl.load(src_ptr + copy)
        dst = tl.load(dst_ptr + copy)
        values = tl.load(pool_ptr + src * stride_slot + offsets, mask=mask)
        tl.store(pool_ptr + dst * stride_slot + offsets, values, mask=mask)

    @triton.jit
    def _gdn_prefill_rule_kernel(
        keys_ptr,  # [tokens, 2 * key dim] fp32
        gates_ptr,  # [tokens, key heads + 2 * value heads] fp32
        values_ptr,  # [tokens, value dim]
        state_ptr,  # [slots, value heads, KD, VD] fp32
        starts_ptr,
        lens_ptr,
        slots_ptr,
        keep_ptr,
        out_ptr,  # [tokens, value dim]
        stride_state,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        seq = tl.program_id(0)
        head = tl.program_id(1)
        start = tl.load(starts_ptr + seq)
        count = tl.load(lens_ptr + seq)
        keep = tl.load(keep_ptr + seq) != 0
        key_head = head // REPEAT
        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        gates = KEY_HEADS + 2 * value_heads
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.program_id(2) * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        mask = mask_k[:, None] & mask_v[None, :]

        cells = (
            state_ptr + tl.load(slots_ptr + seq) * stride_state + head * (KD * VD)
            + offs_k[:, None] * VD + offs_v[None, :]
        )
        state = tl.load(cells, mask=mask, other=0.0)
        state = tl.where(keep, state, 0.0)
        for t in range(count):
            row = start + t
            row_keys = keys_ptr + row * (2 * key_dim) + key_head * KD
            q = tl.load(row_keys + offs_k, mask=mask_k, other=0.0)
            k = tl.load(row_keys + key_dim + offs_k, mask=mask_k, other=0.0)
            row_gates = gates_ptr + row * gates
            qk = tl.load(row_gates + key_head)
            beta = tl.load(row_gates + KEY_HEADS + head)
            alpha = tl.load(row_gates + KEY_HEADS + value_heads + head)
            cols = row * value_dim + head * VD + offs_v
            v = tl.load(values_ptr + cols, mask=mask_v, other=0.0).to(tl.float32)
            predicted = tl.sum(state * k[:, None], axis=0)
            read = tl.sum(state * q[:, None], axis=0)
            delta = beta * (v - alpha * predicted)
            state = alpha * state + k[:, None] * delta[None, :]
            out = alpha * read + qk * delta
            tl.store(out_ptr + cols, out.to(out_ptr.dtype.element_ty), mask=mask_v)
        tl.store(cells, state, mask=mask)

    @triton.jit
    def _gdn_prefill_norm_kernel(
        raw_ptr,  # [tokens, value dim]: the rule's output, rounded to the model dtype
        proj_ptr,  # [tokens, ...]: z follows the convolution's inputs
        norm_ptr,  # [VD]
        out_ptr,  # [tokens, value dim]
        stride_proj,
        stride_out,
        z_offset,
        eps,
        VALUE_HEADS: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """weight * rmsnorm(out) * silu(z) of one value head of one token,
        rounded where the reference rounds."""
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        offs_v = tl.arange(0, BLOCK_V)
        mask_v = offs_v < VD
        out_type = out_ptr.dtype.element_ty
        out = tl.load(raw_ptr + row * (VALUE_HEADS * VD) + head * VD + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        var = tl.sum(out * out, axis=0) / VD
        normalized = (out * tl.rsqrt(var + eps)).to(out_type).to(tl.float32)
        scale = tl.load(norm_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        scaled = (scale * normalized).to(out_type).to(tl.float32)
        z = tl.load(proj_ptr + row * stride_proj + z_offset + head * VD + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        gated = scaled * (z / (1.0 + tl.exp(-z)))
        tl.store(out_ptr + row * stride_out + head * VD + offs_v, gated.to(out_type), mask=mask_v)

    _INPUTS = CachedLaunch(_gdn_prefill_inputs_kernel)
    _CONV_STATE = CachedLaunch(_gdn_prefill_conv_state_kernel)
    _COPY_SLOTS = CachedLaunch(_copy_slots_kernel)
    _RULE = CachedLaunch(_gdn_prefill_rule_kernel)
    _NORM = CachedLaunch(_gdn_prefill_norm_kernel)


def copy_slots(pool: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> None:
    """``pool.index_copy_(0, dst, pool.index_select(0, src))`` in one launch,
    for a contiguous pool [slots, ...] and int64 ``src`` and ``dst``: no
    slot of ``dst`` may be in ``src`` (a snapshot's slot is no sequence's)."""
    if not (TRITON_AVAILABLE and pool.is_cuda):
        pool.index_copy_(0, dst, pool.index_select(0, src))
        return
    count, per_slot = src.shape[0], pool.stride(0)
    if count:
        _COPY_SLOTS((count, cdiv(per_slot, COPY_SLOTS_BLOCK)), pool, src, dst, per_slot, COPY_SLOTS_BLOCK)


def _sizes(proj: torch.Tensor, recurrent_states: torch.Tensor, conv_weight: torch.Tensor) -> tuple[int, ...]:
    """(key heads, value heads per key head, key head dim, value head dim,
    taps) of the layer these tensors belong to."""
    _, value_heads, key_head_dim, value_head_dim = recurrent_states.shape
    conv_dim, taps = conv_weight.shape
    value_dim = value_heads * value_head_dim
    key_dim = (conv_dim - value_dim) // 2
    key_heads = key_dim // key_head_dim
    if key_heads * key_head_dim * 2 + value_dim != conv_dim or value_heads % key_heads:
        raise ValueError("the convolution's channels do not match the state's heads")
    if proj.shape[1] != conv_dim + value_dim + 2 * value_heads:
        raise ValueError("proj must hold the convolution input, z and the two gates' logits")
    return key_heads, value_heads // key_heads, key_head_dim, value_head_dim, taps


def gdn_prefill_inputs(
    proj: torch.Tensor,
    conv_states: torch.Tensor,
    token_seqs: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    slots: torch.Tensor,
    keep: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    sizes: tuple[int, ...],
    fla: bool = False,
    buffers: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launches 1 and 2 of :func:`gdn_prefill`: what the delta rule takes for
    every token, (keys [tokens, 2 * key dim] fp32: queries then keys, both
    L2-normalized; gates [tokens, key heads + 2 * value heads] fp32: q . k,
    beta, the state's decay; values [tokens, value dim]), and the sequences'
    convolution states advanced in place. ``fla``: as kernels/fla_gdn.py
    takes them, the keys in proj's dtype and the decay's log in the gates.
    ``buffers``: :func:`gdn_prefill`'s."""
    key_heads, repeat, key_head_dim, value_head_dim, taps = sizes
    tokens = proj.shape[0]
    key_dim, value_heads = key_heads * key_head_dim, key_heads * repeat
    name = ("inputs", tokens, fla, proj.dtype)
    made = None if buffers is None else buffers.get(name)
    if made is None:
        made = (
            torch.empty(tokens, 2 * key_dim, dtype=proj.dtype if fla else torch.float32, device=proj.device),
            torch.empty(tokens, key_heads + 2 * value_heads, dtype=torch.float32, device=proj.device),
            torch.empty(tokens, value_heads * value_head_dim, dtype=proj.dtype, device=proj.device),
        )
        if buffers is not None:
            buffers[name] = made
    keys, gates, values = made
    _INPUTS(
        (tokens, key_heads),
        proj, conv_states, token_seqs, starts, slots, keep, conv_weight, a_log, dt_bias, keys, gates, values,
        proj.stride(0), conv_states.stride(0), L2_EPS, key_head_dim**-0.5,
        key_heads, repeat, key_head_dim, value_head_dim, pow2(key_head_dim), pow2(value_head_dim), taps, fla,
        num_warps=1,
    )
    _launch_conv_state(proj, conv_states, starts, lens, slots, keep, conv_weight.shape[0], taps)
    return keys, gates, values


def _launch_conv_state(
    proj: torch.Tensor,
    conv_states: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    slots: torch.Tensor,
    keep: torch.Tensor,
    conv_dim: int,
    taps: int,
    src: torch.Tensor | None = None,
) -> None:
    """Launch 2: the convolution states of ``slots`` after ``lens`` tokens
    from rows ``starts``, the entries before them from the states of slots
    ``src`` (default ``slots`` themselves)."""
    _CONV_STATE(
        (starts.shape[0], cdiv(conv_dim, CONV_STATE_BLOCK)),
        proj, conv_states, starts, lens, slots, slots if src is None else src, keep, proj.stride(0),
        conv_states.stride(0), conv_dim, taps, CONV_STATE_BLOCK, pow2(taps - 1), num_warps=4,
    )


def gdn_prefill_rule(
    keys: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    proj: torch.Tensor,
    recurrent_states: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    slots: torch.Tensor,
    keep: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    sizes: tuple[int, ...],
    block_v: int,
    num_warps: int,
    rule: tuple[int, int, int, int] | None = None,
    chunk: tuple[int, int, int, str, int] | str | None = None,
    phases: torch.Tensor | None = None,
    max_chunks: int = 0,
    fla_plan: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    buffers: dict | None = None,
) -> torch.Tensor:
    """Launches 3 and 4 of :func:`gdn_prefill`: the delta rule over every
    sequence's tokens (the recurrent states advanced in place) and the gated
    norm of its output, into ``out`` [tokens, value dim]. ``buffers``:
    :func:`gdn_prefill`'s."""
    raw = _raw_buffer(values, buffers)
    _launch_rule(
        keys, gates, values, recurrent_states, starts, lens, slots, keep, raw, sizes, block_v, num_warps, rule,
        chunk, phases, max_chunks, fla_plan,
    )
    return _launch_norm(raw, proj, norm_weight, eps, out, sizes)


def _raw_buffer(values: torch.Tensor, buffers: dict | None) -> torch.Tensor:
    """Where the delta rule writes its output: like ``values``."""
    if buffers is None:
        return torch.empty_like(values)
    name = ("raw", values.shape, values.dtype)
    raw = buffers.get(name)
    if raw is None:
        raw = buffers[name] = torch.empty_like(values)
    return raw


def _launch_rule(
    keys: torch.Tensor,
    gates: torch.Tensor,
    values: torch.Tensor,
    recurrent_states: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    slots: torch.Tensor,
    keep: torch.Tensor,
    raw: torch.Tensor,
    sizes: tuple[int, ...],
    block_v: int,
    num_warps: int,
    rule: tuple[int, int, int, int] | None = None,
    chunk: tuple[int, int, int, str, int] | str | None = None,
    phases: torch.Tensor | None = None,
    max_chunks: int = 0,
    fla_plan: tuple[torch.Tensor, torch.Tensor, int] | None = None,
) -> None:
    """Launch 3: the delta rule over ``lens`` tokens from rows ``starts``, into
    those rows of ``raw``; as kernels/gdn_rule.py's kernel when ``rule`` names
    a build of it, as kernels/gdn_chunk.py's when ``chunk`` does (the
    stretches' ``phases`` and ``max_chunks`` as gdn_chunk_rule takes them), as
    kernels/fla_gdn.py's when ``chunk`` is "fla" (``fla_plan``: the
    stretches' fla_chunk_plan on the device and its number of chunks)."""
    key_heads, repeat, key_head_dim, value_head_dim, _ = sizes
    if chunk == GDN_FLA:
        fla_chunk_rule(
            keys, gates, values, recurrent_states, starts, lens, slots, keep, raw, key_heads, *fla_plan
        )
        return
    if chunk is not None:
        gdn_chunk_rule(
            keys, gates, values, recurrent_states, starts, lens, phases, max_chunks, slots, keep, raw, key_heads,
            chunk,
        )
        return
    if rule is not None:
        gdn_rule(keys, gates, values, recurrent_states, starts, lens, slots, keep, raw, key_heads, rule)
        return
    value_heads = key_heads * repeat
    _RULE(
        (starts.shape[0], value_heads, cdiv(value_head_dim, block_v)),
        keys, gates, values, recurrent_states, starts, lens, slots, keep, raw, recurrent_states.stride(0),
        key_heads, repeat, key_head_dim, value_head_dim, pow2(key_head_dim), block_v, num_warps=num_warps,
    )


def _launch_norm(
    raw: torch.Tensor, proj: torch.Tensor, norm_weight: torch.Tensor, eps: float, out: torch.Tensor,
    sizes: tuple[int, ...],
) -> torch.Tensor:
    """Launch 4: the gated norm of every row of ``raw`` into ``out``."""
    key_heads, repeat, key_head_dim, value_head_dim, _ = sizes
    value_heads = key_heads * repeat
    _NORM(
        (raw.shape[0], value_heads),
        raw, proj, norm_weight, out, proj.stride(0), out.stride(0),
        2 * key_heads * key_head_dim + value_heads * value_head_dim, eps,
        value_heads, value_head_dim, pow2(value_head_dim), num_warps=1,
    )
    return out


def gdn_prefill(
    proj: torch.Tensor,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
    token_seqs: torch.Tensor,
    starts: torch.Tensor,
    lens: torch.Tensor,
    slots: torch.Tensor,
    keep: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
    block_v: int | None = None,
    num_warps: int | None = None,
    snapshots=None,
    rule: tuple[int, int, int, int] | None = None,
    chunk: tuple[int, int, int, str, int] | str | None = None,
    phases: torch.Tensor | None = None,
    max_chunks: int = 0,
    fla_plan: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    buffers: dict | None = None,
    checked: bool = False,
) -> torch.Tensor:
    """The tokens of several sequences through a Gated DeltaNet layer's
    mixer, from in_proj's output to out_proj's input [tokens, value dim].

    ``proj`` [tokens, conv dim + value dim + 2 * value heads] is in_proj's
    output (convolution input, z, beta logits, decay logits); sequence i's
    tokens are its rows ``starts[i]`` to ``starts[i] + lens[i]``, in order, and
    ``token_seqs`` [tokens] names each row's sequence. The sequence's states
    are ``conv_states[slots[i]]`` [conv dim, kernel - 1] and
    ``recurrent_states[slots[i]]`` [value heads, key dim, value dim] (fp32),
    both advanced in place; ``keep[i] == 0`` starts the sequence here: its
    slot's old states are not read. Sequences must name different slots.

    ``block_v``, ``num_warps``: a build of the delta rule's kernel the caller
    has checked at these sizes (see GDN_PREFILL_BUILDS); the default is the
    first candidate, unchecked.

    ``snapshots`` (qwen35.PrefillSnapshots): some sequences' states partway
    through their tokens are copied to other slots, which no sequence names.
    The same kernels: the delta rule runs once per wave of stretches
    (``snapshots.waves``, which together are every sequence's tokens) with
    the copies in between, and one more launch writes the snapshots'
    convolution states. Without snapshots the result is the same bits.

    ``rule`` (rows a thread, computing warps, moving warps, tokens a slot):
    the delta rule goes through kernels/gdn_rule.py's CUDA kernel, built so,
    instead of this module's; a build the caller has checked like the others.

    ``chunk`` (value columns a scan program, prep warps, scan warps,
    precision): the delta rule in chunks, kernels/gdn_chunk.py, instead; it
    needs each sequence's ``phases`` [sequences] (its first token's position
    mod the chunk) and ``max_chunks`` (the most chunks one spans), and with
    snapshots each wave's (``wave.phases``, ``wave.max_chunks``).

    ``chunk="fla"``: the delta rule as kernels/fla_gdn.py's port of FLA's
    kernels computes it (bf16 or fp16 only); it needs the sequences'
    ``fla_plan`` (fla_chunk_plan of ``lens`` on the device, its number of
    chunks), with snapshots each wave's (``wave.fla_plan``).

    ``buffers``: a dict the calls of one step share (its layers'), where the
    launches' intermediate tensors are made once and kept: a layer's are
    free again once its launches are queued, since the next layer's come
    after them on the stream. ``checked``: the caller has passed these
    arguments, as they are but for the layer's own tensors, through an
    earlier call (that step's first layer), so the checks are skipped.
    """
    sizes = _sizes(proj, recurrent_states, conv_weight)
    tokens, sequences = proj.shape[0], starts.shape[0]
    value_dim = recurrent_states.shape[1] * recurrent_states.shape[3]
    if not checked:
        if sizes[4] < 2 or conv_states.shape[1:] != (conv_weight.shape[0], sizes[4] - 1):
            raise ValueError("conv_states must be [slots, conv dim, kernel - 1] with a kernel of 2 or more")
        if recurrent_states.dtype != torch.float32 or a_log.dtype != torch.float32 or dt_bias.dtype != torch.float32:
            raise ValueError("the recurrent state and its decay parameters are fp32")
        index = (token_seqs, starts, lens, slots, keep)
        if any(t.dtype != torch.long or not t.is_contiguous() for t in index):
            raise ValueError("token_seqs, starts, lens, slots and keep are contiguous int64")
        if token_seqs.shape != (tokens,) or any(t.shape != (sequences,) for t in index[1:]):
            raise ValueError("token_seqs names a sequence per row; starts, lens, slots and keep are per sequence")
        if proj.stride(1) != 1 or not conv_states.is_contiguous() or not recurrent_states.is_contiguous():
            raise ValueError("proj rows and the state pools must be contiguous")
    if out is None:
        out = torch.empty(tokens, value_dim, dtype=proj.dtype, device=proj.device)
    elif not checked and (out.shape != (tokens, value_dim) or out.dtype != proj.dtype or out.stride(1) != 1):
        raise ValueError("out must be [tokens, value dim] of proj's dtype")
    if tokens == 0:
        return out
    fla = chunk == GDN_FLA
    if not checked and fla and (
        fla_plan is None if snapshots is None else any(getattr(wave, "fla_plan", None) is None for wave in snapshots.waves)
    ):
        raise ValueError("FLA's kernels need the stretches' fla_plan")
    if not checked and chunk is not None and not fla and (
        phases is None if snapshots is None else any(wave.phases is None for wave in snapshots.waves)
    ):
        raise ValueError("the chunked rule needs the stretches' phases")
    if block_v is None or num_warps is None:
        block_v, num_warps = GDN_PREFILL_BUILDS[0]
    block_v = min(block_v, pow2(sizes[3]))
    if snapshots is None:
        keys, gates, values = gdn_prefill_inputs(
            proj, conv_states, token_seqs, starts, lens, slots, keep, conv_weight, a_log, dt_bias, sizes, fla=fla,
            buffers=buffers,
        )
        return gdn_prefill_rule(
            keys, gates, values, proj, recurrent_states, starts, lens, slots, keep, norm_weight, eps, out, sizes,
            block_v, num_warps, rule, chunk, phases, max_chunks, fla_plan, buffers=buffers,
        )
    # A snapshot's convolution state: its inputs up to the snapshot over the
    # sequence's old state (what a snapshot fewer tokens in than the kernel is
    # wide still needs of it), read from the sequence's slot before the
    # launches below replace it.
    _launch_conv_state(
        proj, conv_states, snapshots.conv_starts, snapshots.conv_lens, snapshots.conv_slots, snapshots.conv_keep,
        conv_weight.shape[0], sizes[4], src=snapshots.conv_src,
    )
    keys, gates, values = gdn_prefill_inputs(
        proj, conv_states, token_seqs, starts, lens, slots, keep, conv_weight, a_log, dt_bias, sizes, fla=fla,
        buffers=buffers,
    )
    raw = _raw_buffer(values, buffers)
    for wave in snapshots.waves:
        _launch_rule(
            keys, gates, values, recurrent_states, wave.starts, wave.lens, wave.slots, wave.keep, raw, sizes,
            block_v, num_warps, rule, chunk, getattr(wave, "phases", None), getattr(wave, "max_chunks", 0),
            getattr(wave, "fla_plan", None),
        )
        if wave.copy_src is not None:
            copy_slots(recurrent_states, wave.copy_src, wave.copy_dst)
    return _launch_norm(raw, proj, norm_weight, eps, out, sizes)
