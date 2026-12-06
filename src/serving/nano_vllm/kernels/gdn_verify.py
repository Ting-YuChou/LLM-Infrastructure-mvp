"""A speculative step's verify rows through a Gated DeltaNet layer (Qwen3.5),
and the commit of the accepted ones, each one kernel launch.

A verify row is a block of Q tokens of one sequence (its last accepted token
and Q - 1 drafts). The target's output at every one of them is what Q decode
steps would give, but how many of the drafts it accepts is known only after
the step has sampled, so the states cannot be advanced here:

- :func:`gdn_verify` runs the Q tokens from the sequence's states and keeps
  the recurrent state in registers from one token to the next, like
  kernels/gdn.py's decode kernel does for one token (one program per
  (sequence, key head), a value head at a time: its state is read once),
  and writes neither state back. It leaves each token's convolution input
  and gate logits in ``saved`` (in_proj's output without z) for the commit.
- :func:`gdn_commit` runs, from ``saved``, the first ``counts[i]`` tokens of
  each block again (the anchor and the accepted drafts) and writes both
  states: the recurrent state after them, and the last kernel - 1
  convolution inputs up to them.

So a cycle reads a sequence's recurrent state twice and writes it once,
where Q decode steps would read and write it Q times; nothing is kept per
draft position.

The token-by-token arithmetic is the decode kernel's, so a verify row's
outputs are the decode steps' up to the order of the sums.

With few sequences these kernels have few programs (16 for one sequence of
the 9B model, each walking the block's tokens one after another: 113 and 51
us a layer in run q4c), so both take ``split``: a program per (sequence,
value head, ``split`` value columns), the same arithmetic on a slice of the
state's columns, with the gated norm and the convolution-state shift in
launches of their own.

``chunk`` (Q4e) keeps the split's programs and launches but drops the walk:
each program takes its block's tokens at once in the chunked form of the
delta rule (a PAD x PAD triangular solve, then products with the state
tile), so its latency no longer grows with Q token steps.
"""

from __future__ import annotations

import os

import torch

from .fast_launch import CachedLaunch, cdiv, pow2
from .gdn import GDN_DECODE_WARPS, L2_EPS, TRITON_AVAILABLE

if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton
    import triton
    import triton.language as tl

    @triton.jit
    def _window_conv(
        proj_ptr, stride_proj, first_row, state_ptr, weight_ptr, channels, mask, token, TAPS: tl.constexpr
    ):
        """SiLU of the causal convolution at ``token`` of a block, over
        ``channels``: its taps are the window [state (TAPS - 1 inputs, oldest
        first), the block's inputs] at token .. token + TAPS - 1. proj_ptr
        holds the block's inputs in rows first_row onwards (stride_proj
        apart); state_ptr is the sequence's convolution state."""
        acc = tl.zeros(channels.shape, dtype=tl.float32)
        for tap in tl.static_range(TAPS):
            j = token + tap
            past = j < TAPS - 1
            from_state = tl.load(state_ptr + channels * (TAPS - 1) + j, mask=mask & past, other=0.0)
            from_block = tl.load(
                proj_ptr + (first_row + j - (TAPS - 1)) * stride_proj + channels, mask=mask & (j >= TAPS - 1),
                other=0.0,
            )
            x = tl.where(past, from_state.to(tl.float32), from_block.to(tl.float32))
            weight = tl.load(weight_ptr + channels * TAPS + tap, mask=mask, other=0.0)
            acc += x * weight.to(tl.float32)
        out = acc / (1.0 + tl.exp(-acc))
        return out.to(proj_ptr.dtype.element_ty).to(tl.float32)

    @triton.jit
    def _gates(logits_ptr, head, value_heads, dt_bias_ptr, a_log_ptr, out_type):
        """(beta, alpha = exp(g)) of value head ``head`` from a token's beta
        logits at logits_ptr and decay logits value_heads after them."""
        beta_logit = tl.load(logits_ptr + head).to(tl.float32)
        beta = (1.0 / (1.0 + tl.exp(-beta_logit))).to(out_type).to(tl.float32)
        decay = tl.load(logits_ptr + value_heads + head).to(tl.float32) + tl.load(dt_bias_ptr + head)
        softplus = tl.where(decay > 20.0, decay, tl.log(1.0 + tl.exp(decay)))
        alpha = tl.exp(-tl.exp(tl.load(a_log_ptr + head)) * softplus)
        return beta, alpha

    @triton.jit
    def _gdn_verify_kernel(
        proj_ptr,  # [rows * BLOCK, conv dim + value dim + 2 * value heads]
        conv_ptr,  # [slots, conv dim, TAPS - 1]
        state_ptr,  # [slots, value heads, KD, VD] fp32
        slots_ptr,  # [rows] int64
        weight_ptr,  # [conv dim, TAPS]
        a_log_ptr,
        dt_bias_ptr,
        norm_ptr,  # [VD]
        out_ptr,  # [rows * BLOCK, value dim]
        saved_ptr,  # [rows * BLOCK, conv dim + 2 * value heads]
        stride_proj,
        stride_conv,
        stride_state,
        stride_out,
        stride_saved,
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
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        key_head = tl.program_id(1)
        slot = tl.load(slots_ptr + row)
        first = row * BLOCK
        row_conv_ptr = conv_ptr + slot * stride_conv
        row_state_ptr = state_ptr + slot * stride_state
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
        q_channels = key_head * KD + offs_k
        k_channels = key_dim + key_head * KD + offs_k
        scale = tl.load(norm_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        # This program's share of the saved inputs: its key head's query and
        # key channels here, each value head's channels and logits below.
        for token in range(BLOCK):
            src = proj_ptr + (first + token) * stride_proj
            dst = saved_ptr + (first + token) * stride_saved
            tl.store(dst + q_channels, tl.load(src + q_channels, mask=mask_k), mask=mask_k)
            tl.store(dst + k_channels, tl.load(src + k_channels, mask=mask_k), mask=mask_k)

        for j in tl.static_range(REPEAT):
            head = key_head * REPEAT + j
            v_channels = 2 * key_dim + head * VD + offs_v
            cells = row_state_ptr + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
            state = tl.load(cells, mask=mask, other=0.0)
            for token in range(BLOCK):
                src = proj_ptr + (first + token) * stride_proj
                dst = saved_ptr + (first + token) * stride_saved
                tl.store(dst + v_channels, tl.load(src + v_channels, mask=mask_v), mask=mask_v)
                tl.store(dst + conv_dim + head, tl.load(src + conv_dim + value_dim + head))
                tl.store(dst + conv_dim + value_heads + head, tl.load(src + conv_dim + value_dim + value_heads + head))

                q = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, q_channels, mask_k, token, TAPS)
                k = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, k_channels, mask_k, token, TAPS)
                q = q * tl.rsqrt(tl.sum(q * q, axis=0) + l2_eps) * query_scale
                k = k * tl.rsqrt(tl.sum(k * k, axis=0) + l2_eps)
                qk = tl.sum(q * k, axis=0)
                v = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, v_channels, mask_v, token, TAPS)
                beta, alpha = _gates(src + conv_dim + value_dim, head, value_heads, dt_bias_ptr, a_log_ptr, out_type)

                predicted = tl.sum(state * k[:, None], axis=0)
                read = tl.sum(state * q[:, None], axis=0)
                delta = beta * (v - alpha * predicted)
                state = alpha * state + k[:, None] * delta[None, :]
                out = (alpha * read + qk * delta).to(out_type).to(tl.float32)

                # weight * rmsnorm(out) * silu(z), rounded where the reference rounds.
                var = tl.sum(out * out, axis=0) / VD
                normalized = (out * tl.rsqrt(var + eps)).to(out_type).to(tl.float32)
                scaled = (scale * normalized).to(out_type).to(tl.float32)
                z = tl.load(src + conv_dim + head * VD + offs_v, mask=mask_v, other=0.0).to(tl.float32)
                gated = scaled * (z / (1.0 + tl.exp(-z)))
                tl.store(out_ptr + (first + token) * stride_out + head * VD + offs_v, gated.to(out_type), mask=mask_v)

    @triton.jit
    def _shift_conv(saved_ptr, stride_saved, first, state_ptr, channels, mask, count, TAPS: tl.constexpr):
        """A sequence's convolution state after ``count`` (>= 1) tokens of its
        block: entry ``tap`` becomes the window's input count + tap. In
        increasing tap order, so an entry read from the old state (count +
        tap > tap) is never one already written; a thread reads and writes
        the same channels, in program order."""
        for tap in tl.static_range(TAPS - 1):
            j = count + tap
            past = j < TAPS - 1
            from_state = tl.load(state_ptr + channels * (TAPS - 1) + j, mask=mask & past, other=0.0)
            from_block = tl.load(
                saved_ptr + (first + j - (TAPS - 1)) * stride_saved + channels, mask=mask & (j >= TAPS - 1),
                other=0.0,
            )
            tl.store(state_ptr + channels * (TAPS - 1) + tap, tl.where(past, from_state, from_block), mask=mask)

    @triton.jit
    def _gdn_commit_kernel(
        saved_ptr,  # [rows * BLOCK, conv dim + 2 * value heads]
        counts_ptr,  # [rows] int64: tokens to commit, 1 .. BLOCK
        conv_ptr,
        state_ptr,
        slots_ptr,
        weight_ptr,
        a_log_ptr,
        dt_bias_ptr,
        stride_saved,
        stride_conv,
        stride_state,
        l2_eps,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        key_head = tl.program_id(1)
        slot = tl.load(slots_ptr + row)
        count = tl.minimum(tl.maximum(tl.load(counts_ptr + row), 1), BLOCK)
        first = row * BLOCK
        row_conv_ptr = conv_ptr + slot * stride_conv
        row_state_ptr = state_ptr + slot * stride_state
        in_type = saved_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        conv_dim = 2 * key_dim + value_dim
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, BLOCK_V)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        mask = mask_k[:, None] & mask_v[None, :]
        k_channels = key_dim + key_head * KD + offs_k

        for j in tl.static_range(REPEAT):
            head = key_head * REPEAT + j
            v_channels = 2 * key_dim + head * VD + offs_v
            cells = row_state_ptr + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
            state = tl.load(cells, mask=mask, other=0.0)
            for token in range(count):
                src = saved_ptr + (first + token) * stride_saved
                k = _window_conv(saved_ptr, stride_saved, first, row_conv_ptr, weight_ptr, k_channels, mask_k, token, TAPS)
                k = k * tl.rsqrt(tl.sum(k * k, axis=0) + l2_eps)
                v = _window_conv(saved_ptr, stride_saved, first, row_conv_ptr, weight_ptr, v_channels, mask_v, token, TAPS)
                beta, alpha = _gates(src + conv_dim, head, value_heads, dt_bias_ptr, a_log_ptr, in_type)
                predicted = tl.sum(state * k[:, None], axis=0)
                delta = beta * (v - alpha * predicted)
                state = alpha * state + k[:, None] * delta[None, :]
            tl.store(cells, state, mask=mask)

        # The convolution states last: every head above read the old ones.
        # This program owns its key head's query and key channels and its
        # value heads' channels.
        _shift_conv(saved_ptr, stride_saved, first, row_conv_ptr, key_head * KD + offs_k, mask_k, count, TAPS)
        _shift_conv(saved_ptr, stride_saved, first, row_conv_ptr, k_channels, mask_k, count, TAPS)
        for j in tl.static_range(REPEAT):
            head = key_head * REPEAT + j
            _shift_conv(saved_ptr, stride_saved, first, row_conv_ptr, 2 * key_dim + head * VD + offs_v, mask_v,
                        count, TAPS)

    # --- split: a program per (sequence, value head, COLUMNS value columns) ---
    #
    # Column j of a value head's state, S[:, j], is updated and read with
    # that column's value and output only (with the key head's q and k, which
    # every program of the key head computes for itself), so the columns run
    # in programs of their own: a block of few sequences gets value_heads *
    # VD / COLUMNS programs per sequence instead of key_heads, each walking
    # the block with a KD x COLUMNS tile of the state. What needs a whole
    # value head or a whole row's convolution state goes to its own launch:
    # the verify's gated norm (over the head's VD outputs) and the commit's
    # convolution-state shift (after every program has read the old state).

    @triton.jit
    def _gdn_verify_split_kernel(
        proj_ptr,
        conv_ptr,
        state_ptr,
        slots_ptr,
        weight_ptr,
        a_log_ptr,
        dt_bias_ptr,
        out_ptr,  # [rows * BLOCK, value dim]: the outputs before the gated norm
        saved_ptr,
        stride_proj,
        stride_conv,
        stride_state,
        stride_out,
        stride_saved,
        l2_eps,
        query_scale,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COLUMNS: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        part = tl.program_id(2)
        key_head = head // REPEAT
        slot = tl.load(slots_ptr + row)
        first = row * BLOCK
        row_conv_ptr = conv_ptr + slot * stride_conv
        row_state_ptr = state_ptr + slot * stride_state
        out_type = out_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        conv_dim = 2 * key_dim + value_dim
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = part * COLUMNS + tl.arange(0, COLUMNS)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        mask = mask_k[:, None] & mask_v[None, :]
        q_channels = key_head * KD + offs_k
        k_channels = key_dim + key_head * KD + offs_k
        v_channels = 2 * key_dim + head * VD + offs_v
        # One program of each key head saves its query and key inputs, one of
        # each value head its gate logits; every program its value columns.
        saves_qk = (head % REPEAT == 0) & (part == 0)
        saves_gates = part == 0

        cells = row_state_ptr + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
        state = tl.load(cells, mask=mask, other=0.0)
        for token in range(BLOCK):
            src = proj_ptr + (first + token) * stride_proj
            dst = saved_ptr + (first + token) * stride_saved
            tl.store(dst + q_channels, tl.load(src + q_channels, mask=mask_k), mask=mask_k & saves_qk)
            tl.store(dst + k_channels, tl.load(src + k_channels, mask=mask_k), mask=mask_k & saves_qk)
            tl.store(dst + v_channels, tl.load(src + v_channels, mask=mask_v), mask=mask_v)
            tl.store(dst + conv_dim + head, tl.load(src + conv_dim + value_dim + head), mask=saves_gates)
            tl.store(
                dst + conv_dim + value_heads + head, tl.load(src + conv_dim + value_dim + value_heads + head),
                mask=saves_gates,
            )

            q = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, q_channels, mask_k, token, TAPS)
            k = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, k_channels, mask_k, token, TAPS)
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + l2_eps) * query_scale
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + l2_eps)
            qk = tl.sum(q * k, axis=0)
            v = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, v_channels, mask_v, token, TAPS)
            beta, alpha = _gates(src + conv_dim + value_dim, head, value_heads, dt_bias_ptr, a_log_ptr, out_type)

            predicted = tl.sum(state * k[:, None], axis=0)
            read = tl.sum(state * q[:, None], axis=0)
            delta = beta * (v - alpha * predicted)
            state = alpha * state + k[:, None] * delta[None, :]
            out = alpha * read + qk * delta
            tl.store(out_ptr + (first + token) * stride_out + head * VD + offs_v, out.to(out_type), mask=mask_v)

    @triton.jit
    def _gdn_gated_norm_kernel(
        out_ptr,  # [tokens, value dim]: the outputs, normed in place
        proj_ptr,
        norm_ptr,
        stride_out,
        stride_proj,
        z_offset,  # z's first column in proj: the convolution's channels
        eps,
        VD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """weight * rmsnorm(out) * silu(z) of one token's value head, rounded
        where _gdn_verify_kernel rounds."""
        token = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        out_type = out_ptr.dtype.element_ty
        offs_v = tl.arange(0, BLOCK_V)
        mask_v = offs_v < VD
        cells = out_ptr + token * stride_out + head * VD + offs_v
        out = tl.load(cells, mask=mask_v, other=0.0).to(tl.float32)
        var = tl.sum(out * out, axis=0) / VD
        normalized = (out * tl.rsqrt(var + eps)).to(out_type).to(tl.float32)
        scale = tl.load(norm_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        scaled = (scale * normalized).to(out_type).to(tl.float32)
        z = tl.load(proj_ptr + token * stride_proj + z_offset + head * VD + offs_v, mask=mask_v, other=0.0)
        z = z.to(tl.float32)
        tl.store(cells, (scaled * (z / (1.0 + tl.exp(-z)))).to(out_type), mask=mask_v)

    @triton.jit
    def _gdn_commit_split_kernel(
        saved_ptr,
        counts_ptr,
        conv_ptr,
        state_ptr,
        slots_ptr,
        weight_ptr,
        a_log_ptr,
        dt_bias_ptr,
        stride_saved,
        stride_conv,
        stride_state,
        l2_eps,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COLUMNS: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """The recurrent state of the first counts[row] tokens; the
        convolution states are _gdn_conv_shift_kernel's, launched after."""
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        part = tl.program_id(2)
        key_head = head // REPEAT
        slot = tl.load(slots_ptr + row)
        count = tl.minimum(tl.maximum(tl.load(counts_ptr + row), 1), BLOCK)
        first = row * BLOCK
        row_conv_ptr = conv_ptr + slot * stride_conv
        row_state_ptr = state_ptr + slot * stride_state
        in_type = saved_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        conv_dim = 2 * key_dim + value_dim
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = part * COLUMNS + tl.arange(0, COLUMNS)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        mask = mask_k[:, None] & mask_v[None, :]
        k_channels = key_dim + key_head * KD + offs_k
        v_channels = 2 * key_dim + head * VD + offs_v

        cells = row_state_ptr + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
        state = tl.load(cells, mask=mask, other=0.0)
        for token in range(count):
            src = saved_ptr + (first + token) * stride_saved
            k = _window_conv(saved_ptr, stride_saved, first, row_conv_ptr, weight_ptr, k_channels, mask_k, token, TAPS)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + l2_eps)
            v = _window_conv(saved_ptr, stride_saved, first, row_conv_ptr, weight_ptr, v_channels, mask_v, token, TAPS)
            beta, alpha = _gates(src + conv_dim, head, value_heads, dt_bias_ptr, a_log_ptr, in_type)
            predicted = tl.sum(state * k[:, None], axis=0)
            delta = beta * (v - alpha * predicted)
            state = alpha * state + k[:, None] * delta[None, :]
        tl.store(cells, state, mask=mask)

    @triton.jit
    def _gdn_conv_shift_kernel(
        saved_ptr,
        counts_ptr,
        conv_ptr,
        slots_ptr,
        stride_saved,
        stride_conv,
        conv_dim,
        CHANNELS: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """A row's convolution state after its first counts[row] tokens, for
        CHANNELS of its channels."""
        row = tl.program_id(0).to(tl.int64)
        part = tl.program_id(1)
        slot = tl.load(slots_ptr + row)
        count = tl.minimum(tl.maximum(tl.load(counts_ptr + row), 1), BLOCK)
        channels = part * CHANNELS + tl.arange(0, CHANNELS)
        _shift_conv(saved_ptr, stride_saved, row * BLOCK, conv_ptr + slot * stride_conv, channels,
                    channels < conv_dim, count, TAPS)


    # --- chunk: a block's tokens at once, no loop over them (Q4e) ---------------
    #
    # Within a block of T tokens, with decay g_t = log alpha_t, G its running
    # sum and gamma = exp(G), the delta rule's corrections delta_t (state
    # S_t = alpha_t S_{t-1} + k_t delta_t^T) solve the lower-triangular system
    #   (I + B) Delta = beta * (V - gamma * (K S_0)),
    #   B[t, i] = beta_t exp(G_t - G_i) (k_t . k_i) for i < t,
    # and then
    #   O[t]  = gamma_t S_0^T q_t + sum_{i <= t} exp(G_t - G_i) (q_t . k_i) delta_i,
    #   S_T   = exp(G_T) S_0 + sum_i exp(G_T - G_i) k_i delta_i^T,
    # the sequential rule's outputs and state, summed in another order. B is
    # nilpotent (B^T = 0 for T = PAD rows), so (I + B)^-1 = (I - B)(I + B^2)
    # (I + B^4)...: log2(PAD) - 1 products of PAD x PAD matrices. Every product
    # is an fp32 tl.dot (input_precision "ieee"). A token past the block (or,
    # in the commit, past its count) gets beta 0 and g 0: no correction, no
    # decay, as the references mask them.

    @triton.jit
    def _block_conv(
        src_ptr, stride_src, first, state_ptr, weight_ptr, channels, mask_c, tokens, mask_t, TAPS: tl.constexpr
    ):
        """_window_conv for every token of a block at once: [PAD, channels]."""
        acc = tl.zeros((tokens.shape[0], channels.shape[0]), dtype=tl.float32)
        for tap in tl.static_range(TAPS):
            j = tokens + tap
            past = j < TAPS - 1
            from_state = tl.load(
                state_ptr + channels[None, :] * (TAPS - 1) + j[:, None],
                mask=(mask_t & past)[:, None] & mask_c[None, :], other=0.0,
            )
            from_block = tl.load(
                src_ptr + (first + j - (TAPS - 1))[:, None] * stride_src + channels[None, :],
                mask=(mask_t & (j >= TAPS - 1))[:, None] & mask_c[None, :], other=0.0,
            )
            x = tl.where(past[:, None], from_state.to(tl.float32), from_block.to(tl.float32))
            weight = tl.load(weight_ptr + channels * TAPS + tap, mask=mask_c, other=0.0).to(tl.float32)
            acc += x * weight[None, :]
        out = acc / (1.0 + tl.exp(-acc))
        return out.to(src_ptr.dtype.element_ty).to(tl.float32)

    @triton.jit
    def _block_gates(logits_ptr, stride, first, tokens, valid, head, value_heads, dt_bias_ptr, a_log_ptr, out_type):
        """(beta, g = log alpha) of value head ``head`` for a block's tokens
        [PAD], from the beta logits at logits_ptr (decay logits value_heads
        after them) in each token's row; 0 and 0 where not ``valid``."""
        rows = logits_ptr + (first + tokens) * stride
        beta_logit = tl.load(rows + head, mask=valid, other=0.0).to(tl.float32)
        beta = (1.0 / (1.0 + tl.exp(-beta_logit))).to(out_type).to(tl.float32)
        decay = tl.load(rows + value_heads + head, mask=valid, other=0.0).to(tl.float32) + tl.load(dt_bias_ptr + head)
        softplus = tl.where(decay > 20.0, decay, tl.log(1.0 + tl.exp(decay)))
        g = -tl.exp(tl.load(a_log_ptr + head)) * softplus
        return tl.where(valid, beta, 0.0), tl.where(valid, g, 0.0)

    @triton.jit
    def _block_solve(k, beta, g, tokens, SQUARINGS: tl.constexpr, DOT: tl.constexpr):
        """(I + B)^-1 [PAD, PAD], the running decay G [PAD] and the pairwise
        decay exp(G_t - G_i) for i <= t (0 above the diagonal)."""
        G = tl.cumsum(g, axis=0)
        lower = tokens[:, None] >= tokens[None, :]
        pair = tl.where(lower, tl.exp(tl.where(lower, G[:, None] - G[None, :], 0.0)), 0.0)
        kk = tl.dot(k, tl.trans(k), input_precision=DOT)
        b = tl.where(tokens[:, None] > tokens[None, :], beta[:, None] * pair * kk, 0.0)
        eye = tl.where(tokens[:, None] == tokens[None, :], 1.0, 0.0)
        inverse = eye - b
        power = b
        for _ in tl.static_range(SQUARINGS):  # log2(PAD) - 1; PAD 16: B^2, B^4, B^8
            power = tl.dot(power, power, input_precision=DOT)
            inverse = inverse + tl.dot(inverse, power, input_precision=DOT)
        return inverse, G, pair

    @triton.jit
    def _gdn_verify_chunk_kernel(
        proj_ptr,
        conv_ptr,
        state_ptr,
        slots_ptr,
        weight_ptr,
        a_log_ptr,
        dt_bias_ptr,
        out_ptr,  # [rows * BLOCK, value dim]: the outputs before the gated norm
        saved_ptr,
        stride_proj,
        stride_conv,
        stride_state,
        stride_out,
        stride_saved,
        l2_eps,
        query_scale,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COLUMNS: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK: tl.constexpr,
        PAD: tl.constexpr,  # BLOCK rounded up to a power of two, 16 at least (tl.dot)
        SQUARINGS: tl.constexpr,  # log2(PAD) - 1
        DOT: tl.constexpr,  # tl.dot's input precision (CHUNK_DOT)
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        part = tl.program_id(2)
        key_head = head // REPEAT
        slot = tl.load(slots_ptr + row)
        first = row * BLOCK
        row_conv_ptr = conv_ptr + slot * stride_conv
        row_state_ptr = state_ptr + slot * stride_state
        out_type = out_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        conv_dim = 2 * key_dim + value_dim
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = part * COLUMNS + tl.arange(0, COLUMNS)
        tokens = tl.arange(0, PAD)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        valid = tokens < BLOCK
        q_channels = key_head * KD + offs_k
        k_channels = key_dim + key_head * KD + offs_k
        v_channels = 2 * key_dim + head * VD + offs_v

        # The saved inputs, as _gdn_verify_split_kernel shares them out.
        src_rows = proj_ptr + (first + tokens)[:, None] * stride_proj
        dst_rows = saved_ptr + (first + tokens)[:, None] * stride_saved
        saves_qk = (head % REPEAT == 0) & (part == 0)
        qk_mask = valid[:, None] & mask_k[None, :] & saves_qk
        tl.store(dst_rows + q_channels[None, :], tl.load(src_rows + q_channels[None, :], mask=qk_mask), mask=qk_mask)
        tl.store(dst_rows + k_channels[None, :], tl.load(src_rows + k_channels[None, :], mask=qk_mask), mask=qk_mask)
        v_mask = valid[:, None] & mask_v[None, :]
        tl.store(dst_rows + v_channels[None, :], tl.load(src_rows + v_channels[None, :], mask=v_mask), mask=v_mask)
        gate_mask = valid & (part == 0)
        gate_src = proj_ptr + (first + tokens) * stride_proj + conv_dim + value_dim
        gate_dst = saved_ptr + (first + tokens) * stride_saved + conv_dim
        tl.store(gate_dst + head, tl.load(gate_src + head, mask=gate_mask), mask=gate_mask)
        tl.store(gate_dst + value_heads + head, tl.load(gate_src + value_heads + head, mask=gate_mask), mask=gate_mask)

        q = _block_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, q_channels, mask_k, tokens, valid, TAPS)
        k = _block_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, k_channels, mask_k, tokens, valid, TAPS)
        q = q * tl.rsqrt(tl.sum(q * q, axis=1) + l2_eps)[:, None] * query_scale
        k = k * tl.rsqrt(tl.sum(k * k, axis=1) + l2_eps)[:, None]
        v = _block_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, v_channels, mask_v, tokens, valid, TAPS)
        beta, g = _block_gates(
            proj_ptr + conv_dim + value_dim, stride_proj, first, tokens, valid, head, value_heads, dt_bias_ptr,
            a_log_ptr, out_type,
        )
        inverse, G, pair = _block_solve(k, beta, g, tokens, SQUARINGS, DOT)

        cells = row_state_ptr + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
        state = tl.load(cells, mask=mask_k[:, None] & mask_v[None, :], other=0.0)
        gamma = tl.exp(G)
        ks = tl.dot(k, state, input_precision=DOT)
        delta = tl.dot(inverse, beta[:, None] * (v - gamma[:, None] * ks), input_precision=DOT)
        qs = tl.dot(q, state, input_precision=DOT)
        qk = tl.dot(q, tl.trans(k), input_precision=DOT)
        out = gamma[:, None] * qs + tl.dot(qk * pair, delta, input_precision=DOT)
        tl.store(
            out_ptr + (first + tokens)[:, None] * stride_out + head * VD + offs_v[None, :], out.to(out_type),
            mask=v_mask,
        )

    @triton.jit
    def _gdn_commit_chunk_kernel(
        saved_ptr,
        counts_ptr,
        conv_ptr,
        state_ptr,
        slots_ptr,
        weight_ptr,
        a_log_ptr,
        dt_bias_ptr,
        stride_saved,
        stride_conv,
        stride_state,
        l2_eps,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COLUMNS: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK: tl.constexpr,
        PAD: tl.constexpr,
        SQUARINGS: tl.constexpr,
        DOT: tl.constexpr,
    ):
        """The recurrent state after the first counts[row] tokens; the
        convolution states are _gdn_conv_shift_kernel's, launched after."""
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        part = tl.program_id(2)
        key_head = head // REPEAT
        slot = tl.load(slots_ptr + row)
        count = tl.minimum(tl.maximum(tl.load(counts_ptr + row), 1), BLOCK)
        first = row * BLOCK
        row_conv_ptr = conv_ptr + slot * stride_conv
        row_state_ptr = state_ptr + slot * stride_state
        in_type = saved_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        conv_dim = 2 * key_dim + value_dim
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = part * COLUMNS + tl.arange(0, COLUMNS)
        tokens = tl.arange(0, PAD)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        valid = tokens < count
        k_channels = key_dim + key_head * KD + offs_k
        v_channels = 2 * key_dim + head * VD + offs_v

        k = _block_conv(saved_ptr, stride_saved, first, row_conv_ptr, weight_ptr, k_channels, mask_k, tokens, valid, TAPS)
        k = k * tl.rsqrt(tl.sum(k * k, axis=1) + l2_eps)[:, None]
        v = _block_conv(saved_ptr, stride_saved, first, row_conv_ptr, weight_ptr, v_channels, mask_v, tokens, valid, TAPS)
        beta, g = _block_gates(
            saved_ptr + conv_dim, stride_saved, first, tokens, valid, head, value_heads, dt_bias_ptr, a_log_ptr, in_type
        )
        inverse, G, pair = _block_solve(k, beta, g, tokens, SQUARINGS, DOT)

        mask = mask_k[:, None] & mask_v[None, :]
        cells = row_state_ptr + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
        state = tl.load(cells, mask=mask, other=0.0)
        gamma = tl.exp(G)
        ks = tl.dot(k, state, input_precision=DOT)
        delta = tl.dot(inverse, beta[:, None] * (v - gamma[:, None] * ks), input_precision=DOT)
        # Past the count g is 0, so G's last entry is G at the last committed token.
        last = tl.sum(tl.where(tokens == PAD - 1, G, 0.0), axis=0)
        weight = tl.exp(last - G)
        state = tl.exp(last) * state + tl.dot(tl.trans(k * weight[:, None]), delta, input_precision=DOT)
        tl.store(cells, state, mask=mask)

    # --- prep: each token's inputs once, then the state walk (B1) ---------------
    #
    # The split kernels' programs of a key head (value heads x VD / COLUMNS of
    # them) each work out its query and key, their norms and the gates again
    # for every token, which made the split slower than whole heads from 8
    # sequences on (run q4d). Here a launch per token and key head does that
    # once (and fills ``saved``), into a row of fp32 inputs a token:
    #   verify: [q (key dim), k (key dim), v (value dim), beta, alpha (value
    #           heads each), q . k (key heads)], q and k normalized, q scaled;
    #   commit: [k (key dim), v (value dim), beta, alpha (value heads each)],
    # and the walk's programs (sequence, value head, COLUMNS value columns)
    # read them: a KD x COLUMNS tile of the state each, nothing else in
    # registers across the tokens (run q4p: the whole-head kernels' 255
    # registers left 12.5% occupancy, latency-bound). The arithmetic is the
    # other kernels', in their order.

    @triton.jit
    def _gdn_verify_prep_kernel(
        proj_ptr,  # [rows * BLOCK, conv dim + value dim + 2 * value heads]
        conv_ptr,  # [slots, conv dim, TAPS - 1]
        slots_ptr,  # [rows] int64
        weight_ptr,  # [conv dim, TAPS]
        a_log_ptr,
        dt_bias_ptr,
        saved_ptr,  # [rows * BLOCK, conv dim + 2 * value heads]
        prep_ptr,  # [rows * BLOCK, 2 * key dim + value dim + 2 * value heads + key heads] fp32
        stride_proj,
        stride_conv,
        stride_saved,
        stride_prep,
        l2_eps,
        query_scale,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """A verify token's inputs for key head program_id(1) and its value
        heads, and their share of ``saved`` (as _gdn_verify_kernel saves)."""
        index = tl.program_id(0).to(tl.int64)  # the token's row of proj
        key_head = tl.program_id(1)
        row = index // BLOCK
        token = index - row * BLOCK
        first = row * BLOCK
        slot = tl.load(slots_ptr + row)
        row_conv_ptr = conv_ptr + slot * stride_conv
        out_type = proj_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        conv_dim = 2 * key_dim + value_dim
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, BLOCK_V)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        q_channels = key_head * KD + offs_k
        k_channels = key_dim + key_head * KD + offs_k
        src = proj_ptr + index * stride_proj
        dst = saved_ptr + index * stride_saved
        prep = prep_ptr + index * stride_prep

        tl.store(dst + q_channels, tl.load(src + q_channels, mask=mask_k), mask=mask_k)
        tl.store(dst + k_channels, tl.load(src + k_channels, mask=mask_k), mask=mask_k)
        q = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, q_channels, mask_k, token, TAPS)
        k = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, k_channels, mask_k, token, TAPS)
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + l2_eps) * query_scale
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + l2_eps)
        tl.store(prep + q_channels, q, mask=mask_k)
        tl.store(prep + k_channels, k, mask=mask_k)
        tl.store(prep + 2 * key_dim + value_dim + 2 * value_heads + key_head, tl.sum(q * k, axis=0))
        for j in tl.static_range(REPEAT):
            head = key_head * REPEAT + j
            v_channels = 2 * key_dim + head * VD + offs_v
            tl.store(dst + v_channels, tl.load(src + v_channels, mask=mask_v), mask=mask_v)
            tl.store(dst + conv_dim + head, tl.load(src + conv_dim + value_dim + head))
            tl.store(dst + conv_dim + value_heads + head, tl.load(src + conv_dim + value_dim + value_heads + head))
            v = _window_conv(proj_ptr, stride_proj, first, row_conv_ptr, weight_ptr, v_channels, mask_v, token, TAPS)
            beta, alpha = _gates(src + conv_dim + value_dim, head, value_heads, dt_bias_ptr, a_log_ptr, out_type)
            tl.store(prep + v_channels, v, mask=mask_v)
            tl.store(prep + 2 * key_dim + value_dim + head, beta)
            tl.store(prep + 2 * key_dim + value_dim + value_heads + head, alpha)

    @triton.jit
    def _gdn_verify_walk_kernel(
        prep_ptr,  # _gdn_verify_prep_kernel's rows
        state_ptr,  # [slots, value heads, KD, VD] fp32
        slots_ptr,
        out_ptr,  # [rows * BLOCK, value dim]: the outputs before the gated norm
        stride_prep,
        stride_state,
        stride_out,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COLUMNS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        part = tl.program_id(2)
        key_head = head // REPEAT
        slot = tl.load(slots_ptr + row)
        first = row * BLOCK
        out_type = out_ptr.dtype.element_ty

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = part * COLUMNS + tl.arange(0, COLUMNS)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        gates = 2 * key_dim + value_dim

        cells = state_ptr + slot * stride_state + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
        state = tl.load(cells, mask=mask_k[:, None] & mask_v[None, :], other=0.0)
        for token in range(BLOCK):
            prep = prep_ptr + (first + token) * stride_prep
            q = tl.load(prep + key_head * KD + offs_k, mask=mask_k, other=0.0)
            k = tl.load(prep + key_dim + key_head * KD + offs_k, mask=mask_k, other=0.0)
            v = tl.load(prep + 2 * key_dim + head * VD + offs_v, mask=mask_v, other=0.0)
            beta = tl.load(prep + gates + head)
            alpha = tl.load(prep + gates + value_heads + head)
            qk = tl.load(prep + gates + 2 * value_heads + key_head)

            predicted = tl.sum(state * k[:, None], axis=0)
            read = tl.sum(state * q[:, None], axis=0)
            delta = beta * (v - alpha * predicted)
            state = alpha * state + k[:, None] * delta[None, :]
            out = alpha * read + qk * delta
            tl.store(out_ptr + (first + token) * stride_out + head * VD + offs_v, out.to(out_type), mask=mask_v)

    @triton.jit
    def _gdn_commit_prep_kernel(
        saved_ptr,  # [rows * BLOCK, conv dim + 2 * value heads]
        counts_ptr,  # [rows] int64
        conv_ptr,
        slots_ptr,
        weight_ptr,
        a_log_ptr,
        dt_bias_ptr,
        prep_ptr,  # [rows * BLOCK, key dim + value dim + 2 * value heads] fp32
        stride_saved,
        stride_conv,
        stride_prep,
        l2_eps,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        TAPS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """A committed token's inputs for key head program_id(1) and its
        value heads; nothing for the tokens past its row's count."""
        index = tl.program_id(0).to(tl.int64)
        key_head = tl.program_id(1)
        row = index // BLOCK
        token = index - row * BLOCK
        count = tl.minimum(tl.maximum(tl.load(counts_ptr + row), 1), BLOCK)
        if token < count:
            first = row * BLOCK
            slot = tl.load(slots_ptr + row)
            row_conv_ptr = conv_ptr + slot * stride_conv
            in_type = saved_ptr.dtype.element_ty

            key_dim = KEY_HEADS * KD
            value_heads = KEY_HEADS * REPEAT
            value_dim = value_heads * VD
            conv_dim = 2 * key_dim + value_dim
            offs_k = tl.arange(0, BLOCK_K)
            offs_v = tl.arange(0, BLOCK_V)
            mask_k = offs_k < KD
            mask_v = offs_v < VD
            k_channels = key_dim + key_head * KD + offs_k
            src = saved_ptr + index * stride_saved
            prep = prep_ptr + index * stride_prep

            k = _window_conv(saved_ptr, stride_saved, first, row_conv_ptr, weight_ptr, k_channels, mask_k, token, TAPS)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + l2_eps)
            tl.store(prep + key_head * KD + offs_k, k, mask=mask_k)
            for j in tl.static_range(REPEAT):
                head = key_head * REPEAT + j
                v_channels = 2 * key_dim + head * VD + offs_v
                v = _window_conv(
                    saved_ptr, stride_saved, first, row_conv_ptr, weight_ptr, v_channels, mask_v, token, TAPS
                )
                beta, alpha = _gates(src + conv_dim, head, value_heads, dt_bias_ptr, a_log_ptr, in_type)
                tl.store(prep + key_dim + head * VD + offs_v, v, mask=mask_v)
                tl.store(prep + key_dim + value_dim + head, beta)
                tl.store(prep + key_dim + value_dim + value_heads + head, alpha)

    @triton.jit
    def _gdn_commit_walk_kernel(
        prep_ptr,  # _gdn_commit_prep_kernel's rows
        counts_ptr,
        state_ptr,
        slots_ptr,
        stride_prep,
        stride_state,
        KEY_HEADS: tl.constexpr,
        REPEAT: tl.constexpr,
        KD: tl.constexpr,
        VD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COLUMNS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """The recurrent state after the first counts[row] tokens; the
        convolution states are _gdn_conv_shift_kernel's."""
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        part = tl.program_id(2)
        key_head = head // REPEAT
        slot = tl.load(slots_ptr + row)
        count = tl.minimum(tl.maximum(tl.load(counts_ptr + row), 1), BLOCK)
        first = row * BLOCK

        key_dim = KEY_HEADS * KD
        value_heads = KEY_HEADS * REPEAT
        value_dim = value_heads * VD
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = part * COLUMNS + tl.arange(0, COLUMNS)
        mask_k = offs_k < KD
        mask_v = offs_v < VD
        mask = mask_k[:, None] & mask_v[None, :]
        gates = key_dim + value_dim

        cells = state_ptr + slot * stride_state + head * (KD * VD) + offs_k[:, None] * VD + offs_v[None, :]
        state = tl.load(cells, mask=mask, other=0.0)
        for token in range(count):
            prep = prep_ptr + (first + token) * stride_prep
            k = tl.load(prep + key_head * KD + offs_k, mask=mask_k, other=0.0)
            v = tl.load(prep + key_dim + head * VD + offs_v, mask=mask_v, other=0.0)
            beta = tl.load(prep + gates + head)
            alpha = tl.load(prep + gates + value_heads + head)
            predicted = tl.sum(state * k[:, None], axis=0)
            delta = beta * (v - alpha * predicted)
            state = alpha * state + k[:, None] * delta[None, :]
        tl.store(cells, state, mask=mask)

    # Launched through kernels/fast_launch.py (every parameter positionally):
    # a mixed step's verify rows launch these eagerly, outside a graph.
    _VERIFY = CachedLaunch(_gdn_verify_kernel)
    _COMMIT = CachedLaunch(_gdn_commit_kernel)
    _VERIFY_SPLIT = CachedLaunch(_gdn_verify_split_kernel)
    _COMMIT_SPLIT = CachedLaunch(_gdn_commit_split_kernel)
    _GATED_NORM = CachedLaunch(_gdn_gated_norm_kernel)
    _CONV_SHIFT = CachedLaunch(_gdn_conv_shift_kernel)
    _VERIFY_CHUNK = CachedLaunch(_gdn_verify_chunk_kernel)
    _COMMIT_CHUNK = CachedLaunch(_gdn_commit_chunk_kernel)
    _VERIFY_PREP = CachedLaunch(_gdn_verify_prep_kernel)
    _VERIFY_WALK = CachedLaunch(_gdn_verify_walk_kernel)
    _COMMIT_PREP = CachedLaunch(_gdn_commit_prep_kernel)
    _COMMIT_WALK = CachedLaunch(_gdn_commit_walk_kernel)


# Channels a program of the split commit's convolution shift takes.
CONV_SHIFT_CHANNELS = 256
# Warps of the split verify's gated norm (one token's value head a program).
GATED_NORM_WARPS = 2
# Warps of the prep kernels (one token's key head a program: its 128 query
# and key channels and two value heads of 128): one warp keeps the norms'
# sums in its shuffles.
PREP_WARPS = 1
# The chunk kernels' tl.dot input precision, NANO_GDN_CHUNK_DOT to override
# it. Compiled for sm_80 at the 9B sizes, blocks of 16 (interp/smem_spec.py,
# registers / bytes spilled a thread at 32 columns, 4 warps): "ieee" (fp32
# FMA, each thread holding whole 128-long operand rows) 255 / 2084, "tf32x3"
# 255 / 528-720, "bf16x6" 255 / 548-1788, "bf16x3" 255 / 0-16, "tf32" 220 /
# 0. Their error against the fp32 sequential rule, emulated over 400 cycles
# of one head (largest state error / largest state): ieee 1.4e-7, tf32x3
# 2.8e-7, bf16x6 2.1e-7, bf16x3 1.3e-5, tf32 4.7e-4 (outputs 1.1e-3; a bf16
# output's rounding is 3.9e-3), none growing with the cycles. "bf16x3"
# (each fp32 operand as two bf16 parts, three products a pair).
CHUNK_DOTS = ("ieee", "tf32", "tf32x3", "bf16x3", "bf16x6")
CHUNK_DOT = os.environ.get("NANO_GDN_CHUNK_DOT", "bf16x3")
if CHUNK_DOT not in CHUNK_DOTS:
    raise ValueError(f"NANO_GDN_CHUNK_DOT must be one of {CHUNK_DOTS}, got {CHUNK_DOT!r}")


def _chunk_dot() -> str:
    """CHUNK_DOT, or "ieee" under TRITON_INTERPRET: the interpreter takes
    only tf32, tf32x3 and ieee, and multiplies fp32 tiles in fp32 whatever
    it is given."""
    return "ieee" if os.environ.get("TRITON_INTERPRET") == "1" else CHUNK_DOT


def _check_split(split: int, value_head_dim: int) -> bool:
    """Whether ``split`` asks for the split kernels: a power of two below
    the value head's width (0, or the width or more: the whole head)."""
    if split <= 0 or split >= value_head_dim:
        return False
    if split & (split - 1):
        raise ValueError(f"split must be a power of two, got {split}")
    return True


def _chunk_layout(split: int, key_head_dim: int, value_head_dim: int, block: int) -> tuple[int, int, int]:
    """(value columns a program, PAD, squarings) of the chunk kernels: the
    whole value head when ``split`` is 0 or at least its width. tl.dot needs
    16 or more along every side."""
    columns = pow2(value_head_dim) if split <= 0 or split >= value_head_dim else split
    if split > 0 and split & (split - 1):
        raise ValueError(f"split must be a power of two, got {split}")
    if columns < 16 or pow2(key_head_dim) < 16:
        raise ValueError("the chunk kernels need 16 or more value columns a program and key heads of 16 or more")
    pad = max(16, pow2(block))
    return columns, pad, pad.bit_length() - 2


def _prep_columns(split: int, value_head_dim: int) -> int:
    """Value columns a program of the prep kernels' walk takes: ``split``
    (a power of two below the value head's width), else the whole head."""
    if split > 0 and split & (split - 1):
        raise ValueError(f"split must be a power of two, got {split}")
    return split if 0 < split < value_head_dim else pow2(value_head_dim)


def _sizes(conv_states: torch.Tensor, recurrent_states: torch.Tensor, conv_weight: torch.Tensor):
    _, value_heads, key_head_dim, value_head_dim = recurrent_states.shape
    conv_dim, taps = conv_weight.shape
    value_dim = value_heads * value_head_dim
    key_dim = (conv_dim - value_dim) // 2
    key_heads = key_dim // key_head_dim
    if key_heads * key_head_dim * 2 + value_dim != conv_dim or value_heads % key_heads:
        raise ValueError("the convolution's channels do not match the state's heads")
    if taps < 2 or conv_states.shape[1:] != (conv_dim, taps - 1):
        raise ValueError("conv_states must be [slots, conv dim, kernel - 1] with a kernel of 2 or more")
    if recurrent_states.dtype != torch.float32:
        raise ValueError("the recurrent state is fp32")
    if not conv_states.is_contiguous() or not recurrent_states.is_contiguous():
        raise ValueError("the state pools must be contiguous")
    return value_heads, key_head_dim, value_head_dim, conv_dim, taps, value_dim, key_heads


def gdn_verify(
    proj: torch.Tensor,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
    slots: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    saved: torch.Tensor,
    num_warps: int | None = None,
    split: int = 0,
    chunk: bool = False,
    prep: bool = False,
) -> torch.Tensor:
    """Verify rows through a Gated DeltaNet layer's mixer, from in_proj's
    output to out_proj's input [rows * Q, value dim], leaving both states as
    they are.

    ``proj`` [rows * Q, conv dim + value dim + 2 * value heads]: in_proj's
    output, sequence i's block in rows i * Q .. i * Q + Q - 1; ``slots``
    [rows]: their state slots (none at position 0). ``saved`` [rows * Q,
    conv dim + 2 * value heads] gets every token's convolution input and
    gate logits, for :func:`gdn_commit`. ``split``: value columns a program
    takes (a power of two below the value head's width), the split kernels;
    0, the whole head. ``chunk``: the chunk kernels (the block's tokens at
    once), a program per sequence, value head and ``split`` columns (the
    whole head at 0). ``prep`` (without ``chunk``): the prep kernels, each
    token's inputs worked out once, then a program per sequence, value head
    and ``split`` columns (the whole head at 0) walks the block.
    """
    value_heads, key_head_dim, value_head_dim, conv_dim, taps, value_dim, key_heads = _sizes(
        conv_states, recurrent_states, conv_weight
    )
    rows = slots.shape[0]
    if rows == 0:
        return torch.empty(0, value_dim, dtype=proj.dtype, device=proj.device)
    block = proj.shape[0] // rows
    if block * rows != proj.shape[0] or proj.shape[1] != conv_dim + value_dim + 2 * value_heads:
        raise ValueError("proj must hold Q rows per sequence of convolution input, z and the gates' logits")
    if saved.shape != (proj.shape[0], conv_dim + 2 * value_heads) or saved.dtype != proj.dtype:
        raise ValueError("saved must be [rows * Q, conv dim + 2 * value heads] of proj's dtype")
    if proj.stride(1) != 1 or saved.stride(1) != 1 or slots.dtype != torch.long:
        raise ValueError("proj and saved rows must be contiguous, slots int64")
    out = torch.empty(proj.shape[0], value_dim, dtype=proj.dtype, device=proj.device)
    warps = num_warps or GDN_DECODE_WARPS[0]
    repeat, block_k, block_v = value_heads // key_heads, pow2(key_head_dim), pow2(value_head_dim)
    query_scale = key_head_dim**-0.5
    if prep and not chunk:
        columns = _prep_columns(split, value_head_dim)
        key_dim = key_heads * key_head_dim
        inputs = torch.empty(
            proj.shape[0], 2 * key_dim + value_dim + 2 * value_heads + key_heads, dtype=torch.float32,
            device=proj.device,
        )
        _VERIFY_PREP(
            (proj.shape[0], key_heads),
            proj, conv_states, slots, conv_weight, a_log, dt_bias, saved, inputs,
            proj.stride(0), conv_states.stride(0), saved.stride(0), inputs.stride(0), L2_EPS, query_scale,
            key_heads, repeat, key_head_dim, value_head_dim, block_k, block_v, taps, block,
            num_warps=PREP_WARPS,
        )
        _VERIFY_WALK(
            (rows, value_heads, cdiv(value_head_dim, columns)),
            inputs, recurrent_states, slots, out, inputs.stride(0), recurrent_states.stride(0), out.stride(0),
            key_heads, repeat, key_head_dim, value_head_dim, block_k, columns, block,
            num_warps=warps,
        )
    elif chunk:
        columns, pad, squarings = _chunk_layout(split, key_head_dim, value_head_dim, block)
        _VERIFY_CHUNK(
            (rows, value_heads, cdiv(value_head_dim, columns)),
            proj, conv_states, recurrent_states, slots, conv_weight, a_log, dt_bias, out, saved,
            proj.stride(0), conv_states.stride(0), recurrent_states.stride(0), out.stride(0), saved.stride(0),
            L2_EPS, query_scale,
            key_heads, repeat, key_head_dim, value_head_dim, block_k, columns, taps, block, pad, squarings,
            _chunk_dot(),
            num_warps=warps,
        )
    elif _check_split(split, value_head_dim):
        _VERIFY_SPLIT(
            (rows, value_heads, cdiv(value_head_dim, split)),
            proj, conv_states, recurrent_states, slots, conv_weight, a_log, dt_bias, out, saved,
            proj.stride(0), conv_states.stride(0), recurrent_states.stride(0), out.stride(0), saved.stride(0),
            L2_EPS, query_scale,
            key_heads, repeat, key_head_dim, value_head_dim, block_k, split, taps, block,
            num_warps=warps,
        )
    else:
        _VERIFY(
            (rows, key_heads),
            proj, conv_states, recurrent_states, slots, conv_weight, a_log, dt_bias, norm_weight, out, saved,
            proj.stride(0), conv_states.stride(0), recurrent_states.stride(0), out.stride(0), saved.stride(0),
            eps, L2_EPS, query_scale,
            key_heads, repeat, key_head_dim, value_head_dim, block_k, block_v, taps, block,
            num_warps=warps,
        )
        return out
    _GATED_NORM(
        (proj.shape[0], value_heads),
        out, proj, norm_weight, out.stride(0), proj.stride(0), conv_dim, eps, value_head_dim, block_v,
        num_warps=GATED_NORM_WARPS,
    )
    return out


def gdn_commit(
    saved: torch.Tensor,
    counts: torch.Tensor,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
    slots: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_warps: int | None = None,
    split: int = 0,
    chunk: bool = False,
    prep: bool = False,
) -> None:
    """Advance the states of the sequences in ``slots`` [rows] by the first
    ``counts`` [rows] (1 .. Q) tokens of their blocks, from what
    :func:`gdn_verify` saved. Rows must name different slots, except rows
    whose states nobody reads (padding on the null slot). ``split``,
    ``chunk`` and ``prep`` as :func:`gdn_verify`'s."""
    value_heads, key_head_dim, value_head_dim, conv_dim, taps, value_dim, key_heads = _sizes(
        conv_states, recurrent_states, conv_weight
    )
    rows = slots.shape[0]
    if rows == 0:
        return
    block = saved.shape[0] // rows
    if block * rows != saved.shape[0] or saved.shape[1] != conv_dim + 2 * value_heads or saved.stride(1) != 1:
        raise ValueError("saved must be [rows * Q, conv dim + 2 * value heads] with contiguous rows")
    if counts.shape != (rows,) or counts.dtype != torch.long or slots.dtype != torch.long:
        raise ValueError("counts and slots are int64, one per row")
    warps = num_warps or GDN_DECODE_WARPS[0]
    repeat, block_k, block_v = value_heads // key_heads, pow2(key_head_dim), pow2(value_head_dim)
    if prep and not chunk:
        columns = _prep_columns(split, value_head_dim)
        key_dim = key_heads * key_head_dim
        inputs = torch.empty(
            saved.shape[0], key_dim + value_dim + 2 * value_heads, dtype=torch.float32, device=saved.device
        )
        _COMMIT_PREP(
            (saved.shape[0], key_heads),
            saved, counts, conv_states, slots, conv_weight, a_log, dt_bias, inputs,
            saved.stride(0), conv_states.stride(0), inputs.stride(0), L2_EPS,
            key_heads, repeat, key_head_dim, value_head_dim, block_k, block_v, taps, block,
            num_warps=PREP_WARPS,
        )
        _COMMIT_WALK(
            (rows, value_heads, cdiv(value_head_dim, columns)),
            inputs, counts, recurrent_states, slots, inputs.stride(0), recurrent_states.stride(0),
            key_heads, repeat, key_head_dim, value_head_dim, block_k, columns, block,
            num_warps=warps,
        )
    elif chunk:
        columns, pad, squarings = _chunk_layout(split, key_head_dim, value_head_dim, block)
        _COMMIT_CHUNK(
            (rows, value_heads, cdiv(value_head_dim, columns)),
            saved, counts, conv_states, recurrent_states, slots, conv_weight, a_log, dt_bias,
            saved.stride(0), conv_states.stride(0), recurrent_states.stride(0), L2_EPS,
            key_heads, repeat, key_head_dim, value_head_dim, block_k, columns, taps, block, pad, squarings,
            _chunk_dot(),
            num_warps=warps,
        )
    elif _check_split(split, value_head_dim):
        _COMMIT_SPLIT(
            (rows, value_heads, cdiv(value_head_dim, split)),
            saved, counts, conv_states, recurrent_states, slots, conv_weight, a_log, dt_bias,
            saved.stride(0), conv_states.stride(0), recurrent_states.stride(0), L2_EPS,
            key_heads, repeat, key_head_dim, value_head_dim, block_k, split, taps, block,
            num_warps=warps,
        )
    else:
        _COMMIT(
            (rows, key_heads),
            saved, counts, conv_states, recurrent_states, slots, conv_weight, a_log, dt_bias,
            saved.stride(0), conv_states.stride(0), recurrent_states.stride(0), L2_EPS,
            key_heads, repeat, key_head_dim, value_head_dim, block_k, block_v, taps, block,
            num_warps=warps,
        )
        return
    # Stream order: every program above has read the old convolution states.
    _CONV_SHIFT(
        (rows, cdiv(conv_dim, CONV_SHIFT_CHANNELS)),
        saved, counts, conv_states, slots, saved.stride(0), conv_states.stride(0), conv_dim,
        CONV_SHIFT_CHANNELS, taps, block,
        num_warps=GATED_NORM_WARPS,
    )
