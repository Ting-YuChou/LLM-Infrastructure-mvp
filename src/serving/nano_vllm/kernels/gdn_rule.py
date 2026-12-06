"""The delta rule of a Gated DeltaNet prefill step as a CUDA kernel (Qwen3.5).

kernels/gdn_prefill.py's third launch walks every sequence's tokens in order.
Its Triton kernel loads a token's q, k, gates and v from global memory when it
reaches the token, and on the A100 a program takes 0.9 to 1.15 us a token
whatever its width (0.4 when sixteen sequences hide each other's waits).
csrc/gdn_rule.cu's kernel computes the same rule with the token's inputs
already in shared memory: some warps of a block only move data, a chunk of
tokens ahead of the ones that compute. Measured on the A100 (run s5k) it takes
about 0.68 us a token for one sequence (a quarter less than the Triton
kernel), is a fifth faster for two long sequences and no faster from eight on,
so qwen35.GDN_RULE_TIERS names it for steps of up to three sequences.

A build is (state rows a thread, computing warps, moving warps, tokens a
shared memory slot):
- rows: a thread keeps that many rows of one value column of the state in
  registers, so key head dim / rows threads share a column (their dot products
  meet through shuffles) and a warp takes 32 * rows / key head dim columns;
- computing warps: a block takes that many warps' columns of one value head
  of one sequence, and stages the head's q and k once for all of them;
- moving warps: the threads that copy q, k, gates and v in and the outputs out;
- tokens: how far ahead they work. Two slots of that many tokens are a block's
  shared memory; gdn_rule_tokens takes fewer when that lets every block of a
  small grid run at once.

A sequence's state after its tokens does not depend on where chunks or steps
end. Its bits are not the Triton kernel's (the sums go in another order).
benchmarks/qwen35/emu/ runs the kernel's source on the CPU against the rule
written out token by token.
"""

from __future__ import annotations

import torch

from .cuda_ext import load_cuda_extension
from .w4a16 import _max_smem, _sm_count

GDN_RULE_EXTENSION = "gdn_rule"
GDN_RULE_ROWS = (16, 32, 64)  # state rows a thread the kernel is built for
GDN_RULE_MAX_WARPS = 8  # computing and moving warps of a block (csrc/gdn_rule.cu's kMaxThreads)
# A launch gives up tokens a slot to fit its grid on the device at once only
# down to this many: under it the moving warps' round trips are the time.
GDN_RULE_MIN_TOKENS = 4
# (rows, computing warps, moving warps, tokens a slot), the builds a sweep starts from.
GDN_RULE_BUILDS = (
    (32, 1, 1, 8), (32, 2, 1, 16), (32, 4, 1, 16), (32, 2, 2, 16),
    (16, 1, 1, 8), (16, 2, 1, 16), (64, 1, 1, 16), (64, 2, 1, 16),
)


def gdn_rule_supported(key_head_dim: int, build: tuple[int, int, int, int]) -> bool:
    """Whether csrc/gdn_rule.cu has a kernel for ``build`` at this key head dim."""
    rows, warps, movers, tokens = build
    return (
        rows in GDN_RULE_ROWS
        and key_head_dim > 0 and key_head_dim & (key_head_dim - 1) == 0
        and key_head_dim % rows == 0 and key_head_dim // rows <= 32
        and warps > 0 and warps & (warps - 1) == 0
        and movers >= 1 and warps + movers <= GDN_RULE_MAX_WARPS
        and tokens >= 1
    )


def gdn_rule_columns(key_head_dim: int, rows: int, warps: int) -> int:
    """Value columns a block of ``warps`` computing warps takes."""
    return warps * 32 * rows // key_head_dim


def gdn_rule_smem_bytes(key_head_dim: int, columns: int, tokens: int) -> int:
    """A block's shared memory: two slots of ``tokens`` tokens' q, k, gates and v."""
    slot_floats = -(-tokens * (2 * key_head_dim + 4 + columns) // 4) * 4
    return 2 * 4 * slot_floats


def gdn_rule_tokens(
    build: tuple[int, int, int, int],
    key_head_dim: int,
    value_head_dim: int,
    value_heads: int,
    sequences: int,
    sm_count: int,
    smem: int,
) -> int:
    """Tokens a slot of one launch: the build's, capped by what a block may
    ask for (``smem`` bytes) and, when the grid is small enough for every block
    to run at once, by what lets them: an SM's blocks share ``smem`` bytes, and
    a block that waits for another's shared memory makes a sequence's columns
    finish in two rounds instead of one."""
    rows, warps, _, tokens = build
    columns = gdn_rule_columns(key_head_dim, rows, warps)
    token_bytes = gdn_rule_smem_bytes(key_head_dim, columns, 1)
    tokens = max(1, min(tokens, smem // token_bytes))
    blocks = sequences * value_heads * -(-value_head_dim // columns)
    together = smem // (-(-blocks // sm_count) * token_bytes)
    return min(tokens, together) if together >= GDN_RULE_MIN_TOKENS else tokens


def gdn_rule(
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
    build: tuple[int, int, int, int],
) -> None:  # pragma: no cover - depends on CUDA
    """The delta rule over ``lens`` tokens from rows ``starts`` of every
    sequence, into those rows of ``raw``; ``recurrent_states[slots]`` advanced
    in place. The arguments are kernels/gdn_prefill.py's third launch's."""
    extension = load_cuda_extension(GDN_RULE_EXTENSION)
    if extension is None:
        raise RuntimeError("csrc/gdn_rule.cu could not be built")
    _, value_heads, key_head_dim, value_head_dim = recurrent_states.shape
    if not gdn_rule_supported(key_head_dim, build):
        raise ValueError(f"no build {build} of the delta rule's CUDA kernel for a key head dim of {key_head_dim}")
    rows, warps, movers, _ = build
    tokens = gdn_rule_tokens(
        build, key_head_dim, value_head_dim, value_heads, starts.shape[0], _sm_count(keys.device),
        _max_smem(keys.device),
    )
    extension.gdn_rule(
        keys, gates, values, recurrent_states, starts, lens, slots, keep, raw, key_heads, rows, warps, movers, tokens
    )
