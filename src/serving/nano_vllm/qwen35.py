"""Qwen3.5 text decoder for the nano-vLLM backend (Q1: the reference path).

A hybrid stack: most layers mix tokens with a Gated DeltaNet (a linear
attention whose whole past is one fixed-size state per sequence), every
``full_attention_interval``-th layer with a gated softmax attention over a KV
cache; a SwiGLU MLP follows either one. What differs from model.py's Llama:

- Gated DeltaNet layers keep, per sequence, a recurrent state
  [value heads, key head dim, value head dim] in fp32 and the last
  ``conv kernel - 1`` inputs of a depthwise causal convolution. A step reads
  and rewrites both, so a sequence owns a state slot (state_pool.py) next to
  its KV blocks, and a token cannot be computed twice the way a KV write can.
- Attention layers: head_dim comes from the config (not hidden / heads),
  queries and keys go through a per-head RMSNorm, RoPE turns only the first
  ``head_dim * partial_rotary_factor`` dimensions, and q_proj also makes a
  gate whose sigmoid scales the attention output.
- Every RMSNorm weight is zero-centered: the scale is 1 + weight.

This file is the PyTorch reference, correct against transformers first; the
kernels replace pieces of it on the paged path where
``gdn_backend``, ``norm_backend`` and the other backends say so
(kernels/gdn.py: a Gated DeltaNet layer's decode step; kernels/gdn_prefill.py:
its prefill step; kernels/scaled_rmsnorm.py: the norms, fused with the residual
adds; ``fuse_backend``: kernels/gated_attention.py, an attention layer's
query and key norms, rotation, cache write and output gate, and
kernels/dense_rows.py, the BF16 rows of a 4-bit projection). The static path
stays the reference.
Only the text model is loaded; the checkpoint's vision tower and MTP head are
left on disk.

Checkpoints: BF16, or compressed-tensors' pack-quantized W4A16 (4 bits,
symmetric, a scale per 32 inputs: llm-compressor's AWQ). A quantized linear
stays in 4 bits on the device (kernels/w4a16_g32.py) and both paths multiply
by it; the tensors such a checkpoint keeps in BF16 (in_proj_b, in_proj_a, the
embedding, lm_head, the norms) load as they are.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, NamedTuple, Optional, Union

import torch
import torch.nn.functional as F

from .kernels import (
    causal_attention,
    linear,
    paged_block_attention,
    paged_decode_attention,
    paged_prefill_attention,
    rope_cos_sin,
    silu_and_mul,
)
from .kernels.cuda_ext import load_cuda_extension
from .kernels.dense_rows import DENSE_ROWS_MAX_ROWS, dense_rows
from .kernels.device import DEFAULT_PROFILE, device_profile
from .kernels.fast_launch import CachedLaunch, cdiv
from .kernels.fp8 import KV_CACHE_DTYPES
from .kernels.gated_attention import (
    apply_partial_rope,
    qk_norm_rope,
    qk_norm_rope_reference,
    sigmoid_gate,
    sigmoid_gate_reference,
)
from .kernels.gdn import GDN_DECODE_WARPS, gdn_decode
from .kernels.gdn import TRITON_AVAILABLE as GDN_KERNEL_AVAILABLE
from .kernels.fla_gdn import GDN_FLA, fla_chunk_plan, fla_warm_up
from .kernels.gdn_chunk import chunk_phases
from .kernels.gdn_verify import gdn_commit, gdn_verify
from .kernels.gdn_prefill import GDN_PREFILL_BUILDS, copy_slots, gdn_prefill
from .kernels.gdn_rule import GDN_RULE_EXTENSION, gdn_rule_supported
from .kernels.kv_pairs import (
    KV_CODECS,
    PAIRS_DECODE_CONFIGS,
    PAIRS_VERIFY_CONFIGS,
    kv_pairs_dequantize_reference,
    kv_pairs_quantize_reference,
    paged_block_attention_pairs,
    paged_decode_attention_pairs,
    paged_prefill_attention_pairs,
    pairs_verify_config,
    qk_norm_rope_pairs,
)
from .kernels.block_attention import block_config
from .kernels.paged_attention import TRITON_AVAILABLE as ATTENTION_KERNEL_AVAILABLE
from .kernels.paged_attention import launch_env
from .kernels.paged_attention import paged_prefill_attention_reference
from .kernels.scaled_rmsnorm import add_scaled_rms_norm, scaled_rms_norm
from .kernels.silu_mul import TRITON_AVAILABLE as SILU_KERNEL_AVAILABLE
from .kernels.two_stage_head import MAX_ROWS as TWO_STAGE_MAX_ROWS
from .kernels.two_stage_head import TRITON_AVAILABLE as TWO_STAGE_KERNELS
from .kernels.two_stage_head import TwoStageHead, check_two_stage_head
from .kernels.w4a16 import w4a16_workspace
from .kernels.w4a16_g32 import (
    W4G32_CONFIG,
    W4G32_EXTENSION,
    W4G32_LARGE_EXTENSION,
    W4G32Prefetch,
    W4G32Weight,
    compressed_unpack,
    pack_w4g32,
    w4g32_linear,
    w4g32_supported,
)
from .kv_cache import PagedKVCache, StaticKVCache
from .metadata import BatchMetadata, _pack, build_batch
from .model import resolve_device, torch_dtype_from_string

MODEL_TYPES = ("qwen3_5", "qwen3_5_text")
LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"
# The chunk of the parallel form of the delta rule (transformers' and FLA's).
GDN_CHUNK = 64
L2_EPS = 1e-6
# Prefill sequences of a step go through the chunked rule together, the
# shorter ones padded to the longest of their group; a group takes another
# sequence only while its padding stays within this share of its token slots.
GDN_PREFILL_WASTE = 0.125
# Launch settings of kernels/paged_attention.py's prefill kernel by (device
# profile, head_dim), for half-precision models: that kernel's own table is
# tuned on Llama's 128-wide heads, and its 128 query rows a program are, at
# 256 wide, 64 KB of a block's shared memory (90 KB with the keys and values:
# one block of four warps an SM on the A100, and 3.8 KB of every thread's
# values spilled to its stack). A layout without an entry takes the kernel's.
# A100, the 9B heads, ms for a step's 8 layers (run s4a), the kernel's own /
# 32 x 32 on 4 warps / 64 x 64 on 8: 6.9 / 1.7 / 1.8 for one 1,024-token prompt,
# 33.2 / 7.6 / 8.0 for eight, 63.7 / 16.7 / 16.1 for one of 4,352 tokens, 16.6 /
# 3.2 / 3.0 for 272 tokens after 4,096 cached ones.
ATTENTION_PREFILL_CONFIGS: dict[tuple[str, int], dict] = {
    (DEFAULT_PROFILE, 256): {"block_m": 32, "block_n": 32, "num_warps": 4, "num_stages": 2},
}
# The delta rule's build (value columns a program, warps) by the prefill
# sequences of a step, (fewest sequences, build): one sequence is bound by
# the time a program takes a token, many by the work. A100, ms a layer (run
# s4a), 4 / 8 / 16 columns: 5.08 / 5.63 / 6.83 for one sequence of 4,352
# tokens, 6.70 / 6.07 / 6.89 for two, 5.63 / 4.03 / 3.61 for eight of 1,024,
# 3.31 / 2.03 / 1.77 for sixteen of 272. A tier is used once its build passes
# the check at load; the others take the model's first checked build.
GDN_PREFILL_TIERS = ((1, (4, 1)), (2, (8, 1)), (8, (16, 1)))
# The delta rule as kernels/gdn_rule.py's CUDA kernel, by the prefill
# sequences of a step like the table above: (fewest sequences, build (state
# rows a thread, computing warps, moving warps, tokens a slot) or None for the
# Triton kernel from there on). A build is used once it passes the check at
# load. Empty: every step takes the Triton kernel, and csrc/gdn_rule.cu is not
# built. A100, ms a layer with the output norm (run s5k), the fastest Triton
# build / (16, 2, 1, 16) / (32, 4, 1, 16): 1.18 / 0.91 / 1.04 for one sequence
# of 1,024 tokens, 3.91 / 2.96 / 3.37 for one of 4,352, 6.07 / 6.32 / 4.74 for
# two of 4,352, 3.60 / 5.13 / 3.73 for eight of 1,024, 1.77 / 2.79 / 1.78 for
# sixteen of 272. Four to seven sequences were not measured with these builds
# and stay on the Triton kernel.
GDN_RULE_TIERS: tuple[tuple[int, Optional[tuple[int, int, int, int]]], ...] = (
    (1, (16, 2, 1, 16)), (2, (32, 4, 1, 16)), (4, None),
)

# The delta rule of prefill steps in chunks on the tensor cores for steps
# with at least this many prompt tokens, once a build of it has passed the
# check at load (GDN_CHUNK_CANDIDATES); "off": never, and the steps keep the
# token-by-token kernels (GDN_RULE_TIERS); unset: GDN_CHUNK_DEFAULT_TOKENS.
GDN_CHUNK_ENV = "NANO_GDN_CHUNK"
# A100, serving the 4-bit 9B model (runs s16c, s16d): from 1,024 prompt tokens
# FLA's kernels take 12% off a 2,048-token step's GPU time, while a smaller
# step is bound by the host, which their five launches a layer only slow
# down (16-token prompt tails 36 -> 45 ms). Against vLLM on one VM, from 1,024
# on: more tokens/s at every load, TTFT p50 ahead everywhere but W2b (280 ms
# against 273), W1 c16 137 against 507.
GDN_CHUNK_DEFAULT_TOKENS = 1024
GDN_CHUNK_OFF = ("off", "none", "no", "false")
# The chunked rule's builds a model tries at load, in order: kernels/fla_gdn.py
# (FLA's kernels, bf16 and fp16 models). kernels/gdn_chunk.py's builds
# (GDN_CHUNK_BUILDS) are slower than the token-by-token kernels on the A100
# (S15a) and stay for the benchmarks and tests that name them.
GDN_CHUNK_CANDIDATES: tuple = (GDN_FLA,)
# "1": a 4-bit model's prefill-sized products dequantize the next weight on a
# side stream while the current product runs (kernels/w4a16_g32.py's
# W4G32Prefetch, two bf16 buffers of the largest weight: 0.4 GB on the 9B
# model); unset or anything else: each weight is dequantized right before its
# product, on the step's stream.
W4_PREFETCH_ENV = "NANO_W4_PREFETCH"

# kv_cache_dtype "fp8": an 8-bit KV cache of the attention layers in code
# pairs (kernels/kv_pairs.py); this names its codec, "int8" (sign and 7-bit
# magnitude) when unset or "fp8" (e4m3). On the A100 int8 came closer to the
# bf16 cache on every quality measure and ran faster (run q5b), and
# served long outputs 18-19% faster than bf16 (run q5c).
KV_CODEC_ENV = "NANO_KV_CODEC"
DEFAULT_KV_CODEC = "int8"

logger = logging.getLogger(__name__)


# The block attention of a speculative step's verify rows (kernels/block_attention.py)
# with heads wider than this: at most BLOCK_ATTENTION_WIDE_ROWS query rows a
# program. The A100 tiers give a program all of a kv head's rows from 64
# sequences on (64 for a block of 16 and four query heads per kv head), which
# with heads of 256 spills 15 KB a thread against 0.3 KB at 16 rows (compiled
# for sm_80: benchmarks/qwen35/interp/smem_spec.py). The tuned launch's tile
# (VERIFY_BLOCK_TILES_BY_PROFILE) takes 32 rows with 32 context tokens a tile:
# 180 registers, nothing spilled (ncu, run q7j).
BLOCK_ATTENTION_WIDE_HEAD = 128
BLOCK_ATTENTION_WIDE_ROWS = 16
# speculative_block_launch (measured on the A100): the verify rows' grid
# takes the row tiles first (block_attention's rows_first), so the tiles
# that read one slice of a sequence's KV run together and share it in the
# L2 cache, and the decode split count is halved at most
# BLOCK_ATTENTION_TUNED_SHIFT times (the A100 tiers halve it twice from 4
# sequences). 16 sequences verifying 16 at about 7k tokens of context: the
# 8 layers 9.48 -> 5.65 ms a step. The DFlash drafter's block attention
# takes DRAFTER_BLOCK_LAUNCH over the kernel's tiers, a block's rows in one
# program: its 6 layers 3.76 -> 2.73 ms there. Both skip the splits past a
# sequence's context (block_attention's skip_empty, the same bits): with
# short contexts most of the splits are empty, and each wrote a whole partial
# result that the reduce read back.
BLOCK_ATTENTION_TUNED_SHIFT = 1
DRAFTER_BLOCK_LAUNCH = {"block_r": 64, "skip_empty": True}
# The tuned verify launch's tile by batch size on a profile (Q7j, measured
# on the A100), over the tier's; the split count stays the tier's
# halved as above. The tier's 64 context tokens a tile take 74 KB of shared
# memory a program, 2 programs an SM; 32 tokens take 41 KB at 16 rows and
# 50 KB at 32. 16 rows a program up to 3 sequences: an SM holds 3 by
# registers (occupancy 12.5% -> 18.8%). 32 rows from 4: a block of 16 has 64
# rows a kv head, in 2 row tiles instead of 4, and the SMs read the KV from
# the L2 cache twice over instead of 4 times. 16 sequences verifying 16 at
# about 7k tokens of context: the 8 layers 5.70 -> 5.14 ms a step; 4 at 256
# tokens 0.275 -> 0.200 ms; 64 at 2,048 tokens (the tier's splits, not
# halved) 6.34 -> 4.92 ms (run q7k).
VERIFY_BLOCK_TILES_BY_PROFILE: dict[str, tuple] = {
    DEFAULT_PROFILE: (  # (smallest batch, tile)
        (1, {"block_r": 16, "block_n": 32, "num_warps": 4, "num_stages": 2}),
        (4, {"block_r": 32, "block_n": 32, "num_warps": 4, "num_stages": 2}),
    ),
}


def verify_block_launch(batch: int, profile: str, narrow: bool, tuned: bool = False) -> dict:
    """The block kernel's launch settings for ``batch`` sequences' verify rows
    with heads wider than BLOCK_ATTENTION_WIDE_HEAD: the tier's, at most
    BLOCK_ATTENTION_WIDE_ROWS query rows a program; ``tuned``
    (speculative_block_launch) adds rows_first, BLOCK_ATTENTION_TUNED_SHIFT
    and skip_empty, and the tile of VERIFY_BLOCK_TILES_BY_PROFILE for the
    profile (none when narrow)."""
    launch = dict(block_config(batch, profile, narrow))
    launch["block_r"] = min(launch.get("block_r", BLOCK_ATTENTION_WIDE_ROWS), BLOCK_ATTENTION_WIDE_ROWS)
    if tuned:
        launch["rows_first"] = True
        launch["splits_shift"] = min(launch.get("splits_shift", 0), BLOCK_ATTENTION_TUNED_SHIFT)
        launch["skip_empty"] = True
        tiles = None if narrow else VERIFY_BLOCK_TILES_BY_PROFILE.get(profile)
        if tiles:
            launch.update(next(tile for smallest, tile in reversed(tiles) if batch >= smallest))
    return launch

# kernels/silu_mul.py's silu_and_mul kernel (that module is Llama's too and
# stays as it is), launched through kernels/fast_launch.py: a prompt step's 32
# MLPs paid Triton's launch work each time (run q4p).
_SILU_AND_MUL = None
if SILU_KERNEL_AVAILABLE:  # pragma: no cover - depends on Triton
    from .kernels.silu_mul import _silu_and_mul_kernel

    _SILU_AND_MUL = CachedLaunch(_silu_and_mul_kernel)
SILU_AND_MUL_BLOCK = 1024  # silu_and_mul's


def qwen_silu_and_mul(gate_up: torch.Tensor, use_triton: bool) -> torch.Tensor:
    """kernels/silu_mul.py's silu_and_mul (the same kernel, grid and block),
    its launch through kernels/fast_launch.py."""
    if not (use_triton and _SILU_AND_MUL is not None and gate_up.is_cuda):
        return silu_and_mul(gate_up, use_triton=use_triton)
    inter = gate_up.shape[-1] // 2
    flat = gate_up.reshape(-1, 2 * inter)
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    out = torch.empty(flat.shape[0], inter, dtype=gate_up.dtype, device=gate_up.device)
    _SILU_AND_MUL(
        (flat.shape[0], cdiv(inter, SILU_AND_MUL_BLOCK)), flat, out, flat.stride(0), out.stride(0), inter,
        SILU_AND_MUL_BLOCK,
    )
    return out.view(*gate_up.shape[:-1], inter)


def w4_prefetch_enabled() -> bool:
    return os.environ.get(W4_PREFETCH_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def kv_codec() -> str:
    """NANO_KV_CODEC: the codec of an 8-bit KV cache, DEFAULT_KV_CODEC when unset."""
    codec = os.environ.get(KV_CODEC_ENV, "").strip().lower() or DEFAULT_KV_CODEC
    if codec not in KV_CODECS:
        raise ValueError(f"{KV_CODEC_ENV} must be one of: {', '.join(KV_CODECS)}")
    return codec


def gdn_chunk_min_tokens() -> Optional[int]:
    """NANO_GDN_CHUNK as a number of prompt tokens: GDN_CHUNK_DEFAULT_TOKENS
    when unset or empty, None when "off" (GDN_CHUNK_OFF)."""
    value = os.environ.get(GDN_CHUNK_ENV, "").strip().lower()
    if not value:
        return GDN_CHUNK_DEFAULT_TOKENS
    if value in GDN_CHUNK_OFF:
        return None
    return int(value)


@dataclass(frozen=True)
class Qwen35Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: tuple[str, ...]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    tie_word_embeddings: bool = False
    torch_dtype: Optional[str] = None
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int | list[int]] = None
    pad_token_id: Optional[int] = None
    quantization_config: Optional[dict] = None

    def __post_init__(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must name every layer")
        unknown = set(self.layer_types) - {LINEAR_ATTENTION, FULL_ATTENTION}
        if unknown:
            raise ValueError(f"unknown layer types: {sorted(unknown)}")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.rotary_dim % 2 or not 0 < self.rotary_dim <= self.head_dim:
            raise ValueError(f"rotary dimension {self.rotary_dim} must be even and at most head_dim")

    @property
    def key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def conv_dim(self) -> int:
        """Channels of the depthwise convolution: queries, keys and values."""
        return 2 * self.key_dim + self.value_dim

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def attention_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == FULL_ATTENTION)

    @property
    def linear_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == LINEAR_ATTENTION)

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> "Qwen35Config":
        data = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        model_type = str(data.get("model_type", "")).lower()
        if model_type not in MODEL_TYPES:
            raise ValueError(f"not a Qwen3.5 config: model_type={model_type!r}")
        # The multimodal checkpoint nests the decoder under text_config.
        text = dict(data.get("text_config") or data)
        if text.get("hidden_act", "silu") != "silu":
            raise ValueError(f"hidden_act {text['hidden_act']!r} is not supported")
        layers = int(text["num_hidden_layers"])
        layer_types = text.get("layer_types")
        if not layer_types:
            interval = int(text.get("full_attention_interval", 4))
            layer_types = [
                FULL_ATTENTION if (i + 1) % interval == 0 else LINEAR_ATTENTION for i in range(layers)
            ]
        heads = int(text["num_attention_heads"])
        rope = dict(text.get("rope_parameters") or {})
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"rope_type {rope['rope_type']!r} is not supported")
        return cls(
            vocab_size=int(text["vocab_size"]),
            hidden_size=int(text["hidden_size"]),
            intermediate_size=int(text["intermediate_size"]),
            num_hidden_layers=layers,
            num_attention_heads=heads,
            num_key_value_heads=int(text.get("num_key_value_heads", heads)),
            head_dim=int(text.get("head_dim") or int(text["hidden_size"]) // heads),
            layer_types=tuple(layer_types),
            linear_num_key_heads=int(text["linear_num_key_heads"]),
            linear_num_value_heads=int(text["linear_num_value_heads"]),
            linear_key_head_dim=int(text["linear_key_head_dim"]),
            linear_value_head_dim=int(text["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(text["linear_conv_kernel_dim"]),
            max_position_embeddings=int(text.get("max_position_embeddings", 262144)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope.get("rope_theta", text.get("rope_theta", 10000000.0))),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 0.25))),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", text.get("tie_word_embeddings", False))),
            torch_dtype=text.get("dtype") or text.get("torch_dtype") or data.get("dtype") or data.get("torch_dtype"),
            bos_token_id=text.get("bos_token_id"),
            eos_token_id=text.get("eos_token_id"),
            pad_token_id=text.get("pad_token_id"),
            quantization_config=dict(data["quantization_config"]) if data.get("quantization_config") else None,
        )


def is_qwen35_checkpoint(model_path: str | Path) -> bool:
    """True when ``model_path``'s config.json names a Qwen3.5 model."""
    path = Path(model_path) / "config.json"
    if not path.is_file():
        return False
    try:
        model_type = json.loads(path.read_text(encoding="utf-8")).get("model_type", "")
    except ValueError:
        return False
    return str(model_type).lower() in MODEL_TYPES


def _text_weight_name(name: str) -> Optional[str]:
    """The decoder's name for a checkpoint tensor, None for the rest (the
    vision tower, the MTP head). The multimodal checkpoint keeps the decoder
    under model.language_model., a text-only one under model."""
    if name == "lm_head.weight":
        return name
    for prefix in ("model.language_model.", "model."):
        if name.startswith(prefix):
            rest = name[len(prefix) :]
            if rest.startswith(("layers.", "embed_tokens.", "norm.")):
                return "model." + rest
            return None
    return None


def load_text_weights(model_path: Path) -> Dict[str, torch.Tensor]:
    """The decoder's tensors by their text-model names, on the CPU."""
    files = sorted(model_path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors weights found in {model_path}")
    from safetensors import safe_open

    weights: Dict[str, torch.Tensor] = {}
    for file_path in files:
        with safe_open(str(file_path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                name = _text_weight_name(key)
                if name is not None:
                    weights[name] = handle.get_tensor(key)
    return weights


# What nano reads of a quantized checkpoint: compressed-tensors' pack-quantized
# format with one scheme for every quantized linear, these weights.
PACKED_WEIGHTS = {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 32}
PACKED_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point")


@dataclass(frozen=True)
class PackedTensors:
    """One linear of a pack-quantized checkpoint, as stored (kernels/w4a16_g32.py)."""

    packed: torch.Tensor  # int32 [N, K / 8]
    scale: torch.Tensor  # [N, K / 32]
    shape: tuple[int, int]


Linear = Union[torch.Tensor, W4G32Weight]


LM_HEAD_QUANTS = ("none", "auto", "two_stage")


def resolve_lm_head_quant(requested: str, device: torch.device, linear_backend: str, dtype: torch.dtype) -> str:
    """The lm_head a model loads with: "auto" is "two_stage" (K5; run q4h:
    the c=1 cycle 7% shorter, the bf16 head's tokens) where its kernels can
    match the bf16 head (CUDA with Triton, linear_backend "triton", a 16-bit
    model), "none" (the bf16 head) elsewhere; an explicit setting stays."""
    if requested not in LM_HEAD_QUANTS:
        raise NotImplementedError(f"Qwen3.5's lm_head_quant is one of {', '.join(LM_HEAD_QUANTS)}, not {requested!r}")
    if requested != "auto":
        return requested
    eligible = (
        device.type == "cuda" and TWO_STAGE_KERNELS and linear_backend == "triton"
        and dtype in (torch.bfloat16, torch.float16)
    )
    return "two_stage" if eligible else "none"


def packed_weight_quant(config: Qwen35Config, requested: str) -> str:
    """The weight_quant a checkpoint loads as: "none" (BF16) or "awq" (its
    4-bit weights, whether "awq", "none" or "auto" was asked for: they exist
    in no other form). Anything this model cannot load raises."""
    quant = config.quantization_config
    if not quant:
        if requested not in ("none", "auto"):
            raise NotImplementedError(
                f"Qwen3.5: weight_quant={requested!r} needs a quantized checkpoint (compressed-tensors, "
                "pack-quantized); quantizing a BF16 one at load is not implemented"
            )
        return "none"
    groups = list((quant.get("config_groups") or {}).values())
    scheme = groups[0] if len(groups) == 1 else {}
    weights = dict(scheme.get("weights") or {})
    found = {key: weights.get(key) for key in PACKED_WEIGHTS}
    if (
        str(quant.get("quant_method", "")).lower() != "compressed-tensors"
        or quant.get("format") != "pack-quantized"
        or found != PACKED_WEIGHTS
        or scheme.get("input_activations")
        or scheme.get("output_activations")
    ):
        raise NotImplementedError(
            "Qwen3.5 loads BF16 checkpoints and compressed-tensors pack-quantized ones with one weight "
            f"scheme, {PACKED_WEIGHTS}; config.json has quantization_config "
            f"{ {key: value for key, value in quant.items() if key != 'ignore'} }"
        )
    if requested == "w4a16":
        raise ValueError(
            "weight_quant='w4a16' quantizes a full-precision checkpoint at load; this one is already "
            "quantized (use 'awq' or 'none')"
        )
    return "awq"


def group_packed(weights: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor | PackedTensors]:
    """Each quantized linear's tensors -> one PackedTensors under ``<name>.weight``."""
    grouped: Dict[str, torch.Tensor | PackedTensors] = {}
    for name, tensor in weights.items():
        base, _, suffix = name.rpartition(".")
        if suffix not in PACKED_SUFFIXES or f"{base}.weight_packed" not in weights:
            grouped[name] = tensor
        elif suffix == "weight_zero_point" and bool(tensor.count_nonzero()):
            raise NotImplementedError(f"{base}: a quantized weight with zero points (symmetric ones only)")
        elif suffix == "weight_packed":
            missing = [s for s in ("weight_scale", "weight_shape") if f"{base}.{s}" not in weights]
            if missing:
                raise ValueError(f"{base}: a quantized weight without its {' and '.join(missing)}")
            n, k = (int(v) for v in weights[f"{base}.weight_shape"].tolist())
            grouped[f"{base}.weight"] = PackedTensors(tensor, weights[f"{base}.weight_scale"], (n, k))
    return grouped


# --- the pieces of a layer ------------------------------------------------


def zero_centered_rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm with ``scale`` = 1 + weight (fp32): normalized and scaled in
    fp32, then cast back, as transformers' Qwen3_5RMSNorm does."""
    x_fp32 = x.float()
    normalized = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normalized * scale).to(dtype=x.dtype)


def gated_rms_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The Gated DeltaNet's output norm: weight * rmsnorm(x) * silu(gate),
    over the last dimension (one value head)."""
    x_fp32 = x.float()
    normalized = (x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)).to(dtype=x.dtype)
    return (weight * normalized * F.silu(gate.float())).to(dtype=x.dtype)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + L2_EPS)


def gdn_inputs(
    config: Qwen35Config,
    conv_out: torch.Tensor,
    beta_logits: torch.Tensor,
    decay_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """What the delta rule takes, in fp32, from the convolution's output
    [..., conv_dim] and the two gate projections [..., value heads]:

    q, k [..., value heads, key head dim] (each key head serves
    value heads / key heads consecutive value heads; both L2-normalized, q
    also scaled by key head dim ** -0.5), v [..., value heads, value head dim],
    beta (the write strength) and g (the log of the state's decay, <= 0).
    """
    lead = conv_out.shape[:-1]
    query, key, value = conv_out.split([config.key_dim, config.key_dim, config.value_dim], dim=-1)
    repeat = config.linear_num_value_heads // config.linear_num_key_heads

    def key_heads(x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(*lead, config.linear_num_key_heads, 1, config.linear_key_head_dim)
        # Each key head ``repeat`` times in a row (an expand: nothing here may
        # wait for the GPU, the decode step is captured in a CUDA graph).
        x = x.expand(*lead, config.linear_num_key_heads, repeat, config.linear_key_head_dim)
        return l2_normalize(x.reshape(*lead, config.linear_num_value_heads, config.linear_key_head_dim).float())

    query = key_heads(query) * config.linear_key_head_dim**-0.5
    key = key_heads(key)
    value = value.reshape(*lead, config.linear_num_value_heads, config.linear_value_head_dim).float()
    beta = beta_logits.sigmoid().float()
    g = -a_log.float().exp() * F.softplus(decay_logits.float() + dt_bias)
    return query, key, value, beta, g


def gdn_step(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One token of the gated delta rule for rows [n, heads, ...]: the state
    [n, heads, key dim, value dim] decays, then is corrected along the key by
    what it gets wrong about the value; the output reads the new state."""
    state = state * g.exp()[..., None, None]
    predicted = (key.unsqueeze(-2) @ state).squeeze(-2)
    delta = (value - predicted) * beta.unsqueeze(-1)
    state = state + key.unsqueeze(-1) * delta.unsqueeze(-2)
    out = (query.unsqueeze(-2) @ state).squeeze(-2)
    return out, state


def verify_conv(
    config: Qwen35Config, mixed: torch.Tensor, conv: torch.Tensor, conv_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The causal convolution of a block of tokens per sequence after their
    convolution states, as the decode rows compute it (the window times the
    weights, summed over the taps, in the model dtype): ``mixed`` [n, Q,
    conv dim] the block's convolution inputs, ``conv`` [n, conv dim, taps -
    1] the states they follow. Returns (SiLU of the convolution [n, Q, conv
    dim], the window [n, conv dim, taps - 1 + Q])."""
    window = torch.cat((conv, mixed.transpose(1, 2).to(conv.dtype)), dim=-1)
    taps = conv_weight.shape[-1]
    # [n, conv dim, Q, taps]: token t's taps are window[..., t : t + taps].
    conv_out = F.silu((window.unfold(2, taps, 1) * conv_weight[:, None, :]).sum(dim=-1))
    return conv_out.transpose(1, 2), window


def gdn_verify_reference(
    config: Qwen35Config,
    proj: torch.Tensor,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
    slots: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> torch.Tensor:
    """The delta rule over a speculative step's verify rows, leaving both
    states as they are: ``proj`` [n * Q, ...] is in_proj's output for ``n``
    sequences of ``Q`` tokens (each sequence's tokens in a row), ``slots``
    [n] their state slots. Token t's output reads the state after tokens 0
    to t, as Q decode steps would (token by token, each the decode rows'
    :func:`gdn_step`). Returns the outputs [n * Q, value heads, value head
    dim] (fp32); :func:`gdn_commit_reference` advances the states once the
    accepted tokens are known."""
    heads = config.linear_num_value_heads
    n = slots.shape[0]
    mixed, _, beta_logits, decay_logits = proj.view(n, -1, proj.shape[-1]).split(
        [config.conv_dim, config.value_dim, heads, heads], dim=-1
    )
    conv_out, _ = verify_conv(config, mixed, conv_states[slots], conv_weight)
    query, key, value, beta, g = gdn_inputs(config, conv_out, beta_logits, decay_logits, a_log, dt_bias)
    state = recurrent_states[slots]
    outputs = []
    for token in range(conv_out.shape[1]):
        out, state = gdn_step(
            query[:, token], key[:, token], value[:, token], beta[:, token], g[:, token], state
        )
        outputs.append(out)
    return torch.stack(outputs, dim=1).reshape(-1, heads, config.linear_value_head_dim)


def gdn_commit_reference(
    config: Qwen35Config,
    saved: torch.Tensor,
    counts: torch.Tensor,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
    slots: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> None:
    """Advance the states of the sequences a verify pass ran by their first
    ``counts`` [n] tokens (the accepted drafts and the anchor before them, 1
    to Q): ``saved`` [n * Q, conv dim + 2 * value heads] holds the verify
    rows' convolution inputs and gate logits (in_proj's output without z).
    Token t >= counts[i] is taken with beta 0 and g 0, which leaves the
    state as it is (:func:`gdn_chunks`), so the shapes do not depend on the
    counts. The convolution state becomes the last taps - 1 inputs of the
    window up to the counted tokens."""
    heads = config.linear_num_value_heads
    n = slots.shape[0]
    mixed, beta_logits, decay_logits = saved.view(n, -1, saved.shape[-1]).split(
        [config.conv_dim, heads, heads], dim=-1
    )
    block = mixed.shape[1]
    conv_out, window = verify_conv(config, mixed, conv_states[slots], conv_weight)
    _, key, value, beta, g = gdn_inputs(config, conv_out, beta_logits, decay_logits, a_log, dt_bias)
    kept = (torch.arange(block, device=saved.device) < counts[:, None]).unsqueeze(-1)  # [n, Q, 1]
    beta, g = beta * kept, g * kept
    state = recurrent_states[slots]
    for token in range(block):
        state = state * g[:, token].exp()[..., None, None]
        predicted = (key[:, token].unsqueeze(-2) @ state).squeeze(-2)
        delta = (value[:, token] - predicted) * beta[:, token].unsqueeze(-1)
        state = state + key[:, token].unsqueeze(-1) * delta.unsqueeze(-2)
    taps = conv_states.shape[-1]
    index = counts[:, None, None] + torch.arange(taps, device=saved.device)
    conv = window.gather(2, index.expand(n, config.conv_dim, taps))
    recurrent_states.index_copy_(0, slots, state)
    conv_states.index_copy_(0, slots, conv)


def gdn_chunks(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor,
    chunk: int = GDN_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`gdn_step` over the tokens of sequences [n, tokens, heads, ...]
    at once, ``chunk`` tokens at a time.

    Inside a chunk, token i's correction depends on the corrections of the
    tokens before it through a unit lower-triangular system
    (beta_i k_i.k_j decay_ij), solved once for the values and once for the
    keys' read of the incoming state; the chunks then run in order, each one
    reading the state the previous one left. Equal to the token-by-token rule
    up to rounding.

    A token with beta 0 and g 0 writes nothing and leaves the state as it is:
    that is how the last chunk is filled here, and how a caller pads the
    shorter sequences of a batch.
    """
    n, tokens, heads = beta.shape
    pad = -tokens % chunk
    chunks = (tokens + pad) // chunk

    # [chunks, n * heads, chunk, ...]: the chunk first, so that the loop below
    # reads and writes whole contiguous slices.
    def chunked(x: torch.Tensor) -> torch.Tensor:
        if pad:
            x = F.pad(x, (0, 0) * (x.ndim - 2) + (0, pad))
        x = x.reshape(n, chunks, chunk, heads, *x.shape[3:])
        return x.permute(1, 0, 3, 2, *range(4, x.ndim)).reshape(chunks, n * heads, chunk, *x.shape[4:])

    query, key, value, beta, g = (chunked(x) for x in (query, key, value, beta, g))
    cum = g.cumsum(dim=-1)  # log decay from the chunk's start through each token
    later = torch.ones(chunk, chunk, dtype=torch.bool, device=query.device).triu(1)
    decay = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(later, float("-inf")).exp()
    key_beta = key * beta.unsqueeze(-1)
    key_t = key.transpose(-1, -2)
    system = (key_beta @ key_t) * decay
    writes = torch.linalg.solve_triangular(
        system, value * beta.unsqueeze(-1), upper=False, unitriangular=True
    )
    reads = torch.linalg.solve_triangular(
        system, key_beta * cum.exp().unsqueeze(-1), upper=False, unitriangular=True
    )
    within = (query @ key_t) * decay
    query = query * cum.exp().unsqueeze(-1)
    carry = (key * (cum[..., -1:] - cum).exp().unsqueeze(-1)).transpose(-1, -2).contiguous()
    chunk_decay = cum[..., -1].exp()[..., None, None]
    # The chunks in order: three operations each, on the state alone. The
    # state every chunk starts from and its corrections are kept, and all the
    # outputs are read from them afterwards at once.
    states = state.new_empty(chunks + 1, n * heads, *state.shape[2:])
    states[0] = state.reshape(n * heads, *state.shape[2:])
    corrections = torch.empty_like(writes)
    for index in range(chunks):
        torch.baddbmm(writes[index], reads[index], states[index], alpha=-1, out=corrections[index])
        torch.mul(states[index], chunk_decay[index], out=states[index + 1])
        states[index + 1].baddbmm_(carry[index], corrections[index])
    out = query @ states[:-1] + within @ corrections
    out = out.reshape(chunks, n, heads, chunk, -1).permute(1, 0, 3, 2, 4).reshape(n, chunks * chunk, heads, -1)
    return out[:, :tokens], states[-1].reshape(state.shape)


@dataclass(frozen=True)
class PrefillGroup:
    """Sequences of a batch whose tokens go through the chunked rule as one
    [sequences, length] block."""

    seqs: torch.Tensor  # [m]: the sequences' numbers in the batch
    length: int  # tokens of the longest
    # Equally long, adjacent sequences: their tokens are rows span[0]:span[1]
    # of the batch, in the block's order.
    span: Optional[tuple[int, int]] = None
    # Otherwise the block is padded: every token's row in the batch, its cell
    # in the flattened block, and the sequences' lengths [m].
    rows: Optional[torch.Tensor] = None
    cells: Optional[torch.Tensor] = None
    lens: Optional[torch.Tensor] = None


def prefill_groups(
    query_lens: list[int],
    first: int,
    device: torch.device,
    together: bool = True,
    waste: float = GDN_PREFILL_WASTE,
    starts: Optional[list[int]] = None,
) -> list[PrefillGroup]:
    """Sequences ``first`` onwards of a batch (the ones after its decode
    rows) in groups of similar length, longest first. A group pads its
    sequences to its longest one and takes the next sequence while the padding
    is at most ``waste`` of its token slots, so the blocks of a batch hold at
    most 1 / (1 - waste) times its tokens. ``together`` false: a group per
    sequence.

    ``starts``: each sequence's first row, when a sequence is not the rows
    after the one before it (stretches of sequences, :func:`prefill_waves`)."""
    if starts is None:
        starts = [0]
        for query_len in query_lens:
            starts.append(starts[-1] + query_len)
    members: list[list[int]] = []
    real = 0
    for seq in sorted(range(first, len(query_lens)), key=lambda s: -query_lens[s]):
        if members and together:
            slots = (len(members[-1]) + 1) * query_lens[members[-1][0]]
            if slots - (real + query_lens[seq]) <= waste * slots:
                members[-1].append(seq)
                real += query_lens[seq]
                continue
        members.append([seq])
        real = query_lens[seq]
    # Every group's indices go to the device in one copy from pinned memory
    # (metadata._pack): a copy from pageable memory would wait for the GPU to
    # finish everything queued before it.
    plans: list[tuple[int, Optional[tuple[int, int]]]] = []
    parts: list[list[int]] = []
    for group in members:
        group.sort()
        length = max(query_lens[seq] for seq in group)
        parts.append(group)
        # Equally long and one after the other in the batch: its rows as they are.
        adjacent = all(starts[b] == starts[a] + length for a, b in zip(group, group[1:]))
        if adjacent and all(query_lens[seq] == length for seq in group):
            plans.append((length, (starts[group[0]], starts[group[-1]] + length)))
            continue
        parts.append([row for seq in group for row in range(starts[seq], starts[seq] + query_lens[seq])])
        parts.append([index * length + cell for index, seq in enumerate(group) for cell in range(query_lens[seq])])
        parts.append([query_lens[seq] for seq in group])
        plans.append((length, None))
    fields = iter(_pack(parts, torch.long, device.type == "cuda", device)) if parts else iter(())
    groups = []
    for length, span in plans:
        seqs = next(fields)
        if span is not None:
            groups.append(PrefillGroup(seqs, length, span=span))
        else:
            groups.append(PrefillGroup(seqs, length, rows=next(fields), cells=next(fields), lens=next(fields)))
    return groups


def gdn_prefill_group(
    config: Qwen35Config,
    group: PrefillGroup,
    proj: torch.Tensor,
    conv_states: torch.Tensor,
    recurrent_states: torch.Tensor,
    slots: torch.Tensor,
    fresh: torch.Tensor,
    conv_weight: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """The delta rule over the tokens of a group of sequences at once, as
    PyTorch operations: ``proj`` is in_proj's output for a whole batch,
    ``out`` [tokens, value heads, value head dim] (fp32) gets the group's
    rows, and the group's state slots (``slots`` and ``fresh`` are per
    sequence of the batch) are advanced."""
    heads = config.linear_num_value_heads
    count, length = group.seqs.shape[0], group.length
    if group.span is not None:
        block = proj[group.span[0] : group.span[1]]
    else:  # the shorter sequences end in rows of zeros
        block = proj.new_zeros(count * length, proj.shape[1])
        block.index_copy_(0, group.cells, proj.index_select(0, group.rows))
    mixed, _, beta_logits, decay_logits = block.view(count, length, -1).split(
        [config.conv_dim, config.value_dim, heads, heads], dim=-1
    )
    group_slots = slots[group.seqs]
    keep = ~fresh[group.seqs]
    taps = conv_states.shape[-1]
    window = torch.cat(
        (conv_states[group_slots] * keep[:, None, None], mixed.transpose(1, 2).to(conv_states.dtype)), dim=-1
    )
    if group.lens is None:
        last = window[:, :, -taps:]
    else:  # a sequence's last inputs end where its padding starts
        index = group.lens[:, None, None] + torch.arange(taps, device=proj.device)
        last = window.gather(2, index.expand(count, config.conv_dim, taps))
    conv_states.index_copy_(0, group_slots, last)
    conv_out = F.silu(F.conv1d(window, conv_weight.unsqueeze(1), groups=config.conv_dim))
    query, key, value, beta, g = gdn_inputs(
        config, conv_out.transpose(1, 2), beta_logits, decay_logits, a_log, dt_bias
    )
    if group.lens is not None:
        # Padding writes nothing and does not decay the state.
        real = (torch.arange(length, device=proj.device) < group.lens[:, None]).unsqueeze(-1)
        beta, g = beta * real, g * real
    state = recurrent_states[group_slots].mul_(keep[:, None, None, None])  # the gathered copy, in place
    # Chunks of one size, GDN_CHUNK at most: a short group is not padded
    # to a whole chunk.
    chunk = -(-length // -(-length // GDN_CHUNK))
    group_out, state = gdn_chunks(query, key, value, beta, g, state, chunk=chunk)
    recurrent_states.index_copy_(0, group_slots, state)
    group_out = group_out.reshape(count * length, *out.shape[1:])
    if group.span is not None:
        out[group.span[0] : group.span[1]] = group_out
    else:
        out.index_copy_(0, group.rows, group_out.index_select(0, group.cells))


@dataclass(frozen=True)
class PrefillRows:
    """The prefill sequences of a batch as kernels/gdn_prefill.py takes
    them: rows are counted from the batch's first prefill row."""

    token_seqs: torch.Tensor  # [tokens]: each row's sequence
    starts: torch.Tensor  # [sequences]: its first row
    lens: torch.Tensor  # [sequences]: its tokens
    slots: torch.Tensor  # [sequences]: its state slot
    keep: torch.Tensor  # [sequences]: 0 when it starts in this batch
    # For the chunked rule (kernels/gdn_chunk.py), when the caller gave the
    # sequences' positions: its first token's position mod the chunk, and the
    # most chunks a sequence spans.
    phases: Optional[torch.Tensor] = None
    max_chunks: int = 0
    # For kernels/fla_gdn.py, with the positions too: fla_chunk_plan of the
    # sequences' tokens (chunk index, chunk offsets) and its number of chunks.
    fla_plan: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None


def prefill_rows(
    query_lens: list[int], first: int, slots: torch.Tensor, fresh: torch.Tensor, device: torch.device,
    positions: Optional[list[int]] = None,
) -> PrefillRows:
    """Sequences ``first`` onwards of a batch; ``slots`` and ``fresh`` are
    per sequence of the whole batch. ``positions``: each of those sequences'
    first token's position, for the chunked rule's phases."""
    lens = query_lens[first:]
    starts = [0]
    for query_len in lens[:-1]:
        starts.append(starts[-1] + query_len)
    token_seqs = [seq for seq, query_len in enumerate(lens) for _ in range(query_len)]
    parts = [token_seqs, starts, lens]
    most = chunks = 0
    if positions is not None:
        phases, most = chunk_phases(positions, lens)
        pairs, offsets, chunks = fla_chunk_plan(lens)
        parts += [phases, pairs, offsets]
    # One copy from pinned memory (metadata._pack): from pageable memory the
    # copy would wait for the GPU to finish the step before this one.
    fields = _pack(parts, torch.long, device.type == "cuda", device)
    own = aligned_rows(slots[first:])
    if positions is None:
        return PrefillRows(fields[0], fields[1], fields[2], own, (~fresh[first:]).long())
    return PrefillRows(
        fields[0], fields[1], fields[2], own, (~fresh[first:]).long(), fields[3], most, (fields[4], fields[5], chunks),
    )


def aligned_rows(rows: torch.Tensor) -> torch.Tensor:
    """``rows`` on a 16-byte boundary: itself, or a copy when it starts inside
    a field (the slots after a mixed batch's decode rows, with an odd number
    of them). Triton specializes a kernel on whether each pointer argument is
    16-byte aligned (metadata.build_batch), so the prefill kernels of every
    step with an odd number of decode rows would be other variants than the
    ones built at load and in the warm-up: compiled mid-serving, hundreds of
    milliseconds each (run s16c: a 5- and a 9-sequence prompt step after 1
    and 7 decode rows, an FLA step after 1)."""
    return rows if rows.data_ptr() % 16 == 0 else rows.clone()


@dataclass(frozen=True)
class PrefillWave:
    """A stretch of the tokens of some of a step's prefill sequences. Wave 0
    takes every sequence up to its first snapshot (its end without one), wave
    j the sequences with j snapshots or more, from their j-th one to the next
    or the end. Rows are counted from the batch's first prefill row."""

    starts: torch.Tensor  # [stretches]: its first row
    lens: torch.Tensor  # [stretches]: its tokens
    slots: torch.Tensor  # [stretches]: its sequence's state slot
    keep: torch.Tensor  # [stretches]: 0 when the sequence starts here
    # Once the wave is done, the states of ``copy_src`` are copied to
    # ``copy_dst``: the snapshots that end its stretches. None without any.
    copy_src: Optional[torch.Tensor]
    copy_dst: Optional[torch.Tensor]
    # The stretches in groups for the chunked rule (rows of the whole batch,
    # sequences numbered as above); empty when the kernels take them.
    groups: tuple[PrefillGroup, ...] = ()
    # As PrefillRows': the stretches' phases for kernels/gdn_chunk.py and
    # their fla_chunk_plan for kernels/fla_gdn.py, when the caller gave the
    # sequences' positions.
    phases: Optional[torch.Tensor] = None
    max_chunks: int = 0
    fla_plan: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None


@dataclass(frozen=True)
class PrefillSnapshots:
    """A step's prefill sequences cut where their states are copied to
    other slots (state checkpoints, state_pool.py): the delta rule runs wave
    by wave, with the copies in between. ``conv_*``: a snapshot's convolution
    state is its sequence's after the tokens before it, as a sequence of that
    many tokens that writes the snapshot's slot."""

    waves: tuple[PrefillWave, ...]
    conv_starts: torch.Tensor  # [snapshots]: the sequence's first row
    conv_lens: torch.Tensor  # [snapshots]: its tokens before the snapshot
    conv_slots: torch.Tensor  # [snapshots]: the slot the copy goes to
    conv_keep: torch.Tensor  # [snapshots]: the sequence's keep
    conv_src: torch.Tensor  # [snapshots]: the sequence's slot


def prefill_waves(
    query_lens: list[int],
    first: int,
    slots: torch.Tensor,
    fresh: list[bool],
    snapshots: list[tuple[int, int, int]],
    device: torch.device,
    grouped: bool = False,
    together: bool = True,
    positions: Optional[list[int]] = None,
    lead: Optional[int] = None,
) -> PrefillSnapshots:
    """Sequences ``first`` onwards of a batch with ``snapshots``: (sequence
    of the batch, its tokens in this step before the copy, the slot its
    states go to). ``slots`` is per sequence of the whole batch, ``fresh``
    per sequence from ``first`` on. ``grouped``: the waves carry their
    stretches in groups, for the chunked rule. ``positions``: each of those
    sequences' first token's position; the waves then carry their stretches'
    phases for kernels/gdn_chunk.py. ``lead``: the batch's rows before
    sequence ``first`` (default ``first``: decode rows, a token each; a
    speculative step's verify rows have a block each)."""
    lead = first if lead is None else lead
    count = len(query_lens) - first
    cuts: list[list[tuple[int, int]]] = [[] for _ in range(count)]
    for seq, tokens, slot in snapshots:
        if not first <= seq < len(query_lens) or not 0 < tokens < query_lens[seq]:
            raise ValueError("a snapshot lies inside a prefill sequence's tokens of the step")
        cuts[seq - first].append((tokens, slot))
    base = [0]
    for query_len in query_lens[first:]:
        base.append(base[-1] + query_len)
    for cut in cuts:
        cut.sort()
        if any(a[0] == b[0] for a, b in zip(cut, cut[1:])):
            raise ValueError("two snapshots of a sequence after the same token")
    # Every index of every wave in one buffer (metadata._pack: one copy to the
    # device, each field on a 16-byte boundary, as the kernels were built for).
    parts: list[list[int]] = []
    wave_groups: list[tuple[PrefillGroup, ...]] = []
    wave_chunks: list[int] = []
    wave_fla: list[int] = []
    for wave in range(1 + max(len(cut) for cut in cuts)):
        members = [i for i in range(count) if len(cuts[i]) >= wave]
        starts = [base[i] + (cuts[i][wave - 1][0] if wave else 0) for i in members]
        ends = [base[i] + (cuts[i][wave][0] if len(cuts[i]) > wave else query_lens[first + i]) for i in members]
        lens = [end - start for start, end in zip(starts, ends)]
        copies = [i for i in members if len(cuts[i]) > wave]
        phases, most = chunk_phases(
            [(positions[i] if positions is not None else 0) + start - base[i] for i, start in zip(members, starts)],
            lens,
        )
        wave_chunks.append(most)
        pairs, offsets, chunks = fla_chunk_plan(lens)
        wave_fla.append(chunks)
        parts += [
            starts, lens, members, [1 if wave else int(not fresh[i]) for i in members],
            copies, [cuts[i][wave][1] for i in copies], phases, pairs, offsets,
        ]
        wave_groups.append(
            tuple(prefill_groups(lens, 0, device, together=together, starts=[lead + start for start in starts]))
            if grouped else ()
        )
    flat = [(i, tokens, slot) for i, cut in enumerate(cuts) for tokens, slot in cut]
    parts += [
        [base[i] for i, _, _ in flat], [tokens for _, tokens, _ in flat], [slot for _, _, slot in flat],
        [int(not fresh[i]) for i, _, _ in flat], [i for i, _, _ in flat],
    ]
    fields = _pack(parts, torch.long, device.type == "cuda", device)
    own = slots[first:]
    waves = []
    for index, groups in enumerate(wave_groups):
        starts_t, lens_t, members_t, keep_t, copies_t, dst_t, phases_t, pairs_t, offsets_t = (
            fields[9 * index : 9 * index + 9]
        )
        waves.append(PrefillWave(
            starts_t, lens_t, own.index_select(0, members_t), keep_t,
            own.index_select(0, copies_t) if copies_t.numel() else None, dst_t if copies_t.numel() else None,
            groups, phases_t if positions is not None else None, wave_chunks[index],
            (pairs_t, offsets_t, wave_fla[index]) if positions is not None else None,
        ))
    conv_starts, conv_lens, conv_slots, conv_keep, conv_seqs = fields[-5:]
    return PrefillSnapshots(
        tuple(waves), conv_starts, conv_lens, conv_slots, conv_keep, own.index_select(0, conv_seqs)
    )


def gdn_prefill_reference(
    config: Qwen35Config,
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
) -> torch.Tensor:
    """What kernels/gdn_prefill.py's gdn_prefill computes, as the reference
    operations (the chunked rule, sequences in groups): the tokens of several
    sequences from in_proj's output to out_proj's input [tokens, value dim],
    both state pools advanced in place. Sequence i's tokens are rows
    ``starts[i]`` onwards, the sequences one after the other."""
    heads = config.linear_num_value_heads
    out = torch.empty(
        proj.shape[0], heads, config.linear_value_head_dim, dtype=torch.float32, device=proj.device
    )
    for group in prefill_groups(lens.tolist(), 0, proj.device):
        gdn_prefill_group(
            config, group, proj, conv_states, recurrent_states, slots, keep == 0, conv_weight, a_log, dt_bias, out
        )
    z = proj[:, config.conv_dim : config.conv_dim + config.value_dim].reshape(-1, heads, config.linear_value_head_dim)
    return gated_rms_norm(out.to(proj.dtype), z, norm_weight, eps).reshape(-1, config.value_dim)


def gdn_prefill_matches(
    config: Qwen35Config,
    dtype: torch.dtype,
    device: torch.device,
    block_v: int,
    num_warps: int,
    rule: Optional[tuple[int, int, int, int]] = None,
    chunk: Optional[Union[str, tuple[int, int, int, str, int]]] = None,
) -> bool:
    """Two steps of three sequences (short ones, one longer than a chunk, one
    that starts on a slot another sequence left) on random weights and states of
    ``config``'s sizes: do the prefill kernels, the delta rule's built with
    ``block_v`` columns a program and ``num_warps`` (or kernels/gdn_rule.py's,
    built as ``rule``, or kernels/gdn_chunk.py's, built as ``chunk``: its
    sequences start mid-chunk, or kernels/fla_gdn.py's, ``chunk`` "fla"),
    give the reference's output and states? A chunk build whose products are
    "tf32" (10 bits of mantissa) is held to 1e-3 in fp32 rather than 1e-4 (on
    the A100 they miss even that at these sizes, S15a, and an fp32 model gets
    a tf32x3 or ieee build; in bf16 they pass). FLA's kernels keep their
    intermediates in the model's dtype by design and their states drift more
    than the token-by-token kernels' (here in bf16: 0.9% and 1.3% of the
    mean size after the two steps, against 0.4% and 0.5%; their outputs 1.1%
    against 1.0%): their states are held to the mean difference, 3e-2 of the
    mean size, rather than the largest; their output as every other
    kernel's. A wrong index or formula is off by the size itself."""
    generator = torch.Generator().manual_seed(0)

    def rand(*shape: int, scale: float = 1.0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    heads, taps = config.linear_num_value_heads, config.linear_conv_kernel_dim
    conv_weight = rand(config.conv_dim, taps, scale=0.5, dtype=dtype)
    a_log, dt_bias = rand(heads, scale=0.5), rand(heads)
    norm_weight = rand(config.linear_value_head_dim, scale=0.2, dtype=dtype) + 1
    conv = rand(6, config.conv_dim, taps - 1, scale=0.5, dtype=dtype)
    state = rand(6, heads, config.linear_key_head_dim, config.linear_value_head_dim, scale=0.3)
    slots = torch.tensor([3, 0, 5], device=device)
    # Slot 0's sequence starts in the first step: what the slot holds must
    # not count (large values for the kernels, nothing for the reference).
    conv[0], state[0] = 0, 0
    kernel_conv, kernel_state = conv.clone(), state.clone()
    kernel_conv[0], kernel_state[0] = 1e3, 1e3
    state_tol, out_tol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 3e-2)
    fla = chunk == GDN_FLA
    if isinstance(chunk, tuple) and chunk[3] == "tf32" and dtype == torch.float32:
        state_tol, out_tol = 1e-3, 1e-3
    positions = [17, 0, 40]
    for query_lens, keep in (([5, 70, 2], [1, 0, 1]), ([1, 3, 66], [1, 1, 1])):
        rows = prefill_rows(
            query_lens, 0, slots, torch.tensor(keep, device=device) == 0, device,
            positions=positions if chunk is not None else None,
        )
        positions = [position + query_len for position, query_len in zip(positions, query_lens)]
        proj = rand(sum(query_lens), config.conv_dim + config.value_dim + 2 * heads, dtype=dtype)
        weights = (conv_weight, a_log, dt_bias, norm_weight, 1e-6)
        index = (rows.token_seqs, rows.starts, rows.lens, rows.slots, rows.keep)
        want = gdn_prefill_reference(config, proj, conv, state, *index, *weights).float()
        got = gdn_prefill(
            proj, kernel_conv, kernel_state, *index, *weights, block_v=block_v, num_warps=num_warps,
            **({} if rule is None else {"rule": rule}),
            **({} if chunk is None else {
                "chunk": chunk, "phases": rows.phases, "max_chunks": rows.max_chunks, "fla_plan": rows.fla_plan,
            }),
        ).float()
        if not torch.equal(kernel_conv[slots], conv[slots]):
            return False
        diff = (kernel_state[slots] - state[slots]).abs()
        if fla:
            if not diff.mean() <= 3e-2 * state[slots].abs().mean():
                return False
        elif not diff.max() <= state_tol * state[slots].abs().max():
            return False
        if not (got - want).abs().mean() <= out_tol * want.abs().mean():
            return False
    return True


_VERIFIED_GDN_PREFILL: Dict[tuple, Optional[tuple[int, int]]] = {}


@torch.inference_mode()
def verified_gdn_prefill_build(
    config: Qwen35Config,
    dtype: torch.dtype,
    device: torch.device,
    candidates: tuple[tuple[int, int], ...] = GDN_PREFILL_BUILDS,
) -> Optional[tuple[int, int]]:
    """The first of ``candidates`` (value columns a program, warps) with which
    kernels/gdn_prefill.py's kernels reproduce :func:`gdn_prefill_reference`
    at ``config``'s sizes, in ``dtype``, on ``device``; None when none does
    (the caller then keeps the reference operations). Checked once per
    process and combination, as :func:`verified_gdn_warps` and for its
    reason."""
    key = (
        str(device), dtype, config.linear_num_key_heads, config.linear_num_value_heads,
        config.linear_key_head_dim, config.linear_value_head_dim, config.linear_conv_kernel_dim, tuple(candidates),
    )
    if key not in _VERIFIED_GDN_PREFILL:
        chosen = None
        for block_v, num_warps in candidates:
            try:
                if gdn_prefill_matches(config, dtype, device, block_v, num_warps):
                    chosen = (block_v, num_warps)
                    break
                logger.warning(
                    "nano-vLLM: the Gated DeltaNet prefill kernels with %d columns and %d warps do not match "
                    "the reference at heads %d x %d (%s); not used",
                    block_v, num_warps, config.linear_key_head_dim, config.linear_value_head_dim, dtype,
                )
            except Exception as exc:  # a build the compiler refuses is one more that cannot be used
                logger.warning(
                    "nano-vLLM: the Gated DeltaNet prefill kernels with %d columns and %d warps failed: %s",
                    block_v, num_warps, exc,
                )
        if chosen is None:
            logger.warning("nano-vLLM: no checked build of the Gated DeltaNet prefill kernels; using the reference path")
        else:
            logger.info(
                "nano-vLLM: Gated DeltaNet prefill kernels checked against the reference, %d columns and %d warps",
                *chosen,
            )
        _VERIFIED_GDN_PREFILL[key] = chosen
    return _VERIFIED_GDN_PREFILL[key]


_VERIFIED_GDN_RULE: Dict[tuple, bool] = {}


@torch.inference_mode()
def verified_gdn_rule_build(
    config: Qwen35Config, dtype: torch.dtype, device: torch.device, build: tuple[int, int, int, int]
) -> bool:
    """Whether the prefill kernels with the delta rule as kernels/gdn_rule.py's
    CUDA kernel, built as ``build`` (state rows a thread, computing warps,
    moving warps, tokens a slot), reproduce :func:`gdn_prefill_reference` at
    ``config``'s sizes, in ``dtype``, on ``device``. False as well where the
    kernel has no such build or cannot be compiled. Checked once per process
    and combination; the first check compiles csrc/gdn_rule.cu, so it belongs
    before any CUDA graph is captured."""
    key = (
        str(device), dtype, config.linear_num_key_heads, config.linear_num_value_heads,
        config.linear_key_head_dim, config.linear_value_head_dim, config.linear_conv_kernel_dim, tuple(build),
    )
    if key not in _VERIFIED_GDN_RULE:
        usable = False
        try:
            if not gdn_rule_supported(config.linear_key_head_dim, build):
                logger.warning(
                    "nano-vLLM: no build %s of the delta rule's CUDA kernel for key heads of %d; not used",
                    build, config.linear_key_head_dim,
                )
            elif load_cuda_extension(GDN_RULE_EXTENSION) is None:
                logger.warning("nano-vLLM: the delta rule's CUDA kernel could not be built; not used")
            elif not gdn_prefill_matches(config, dtype, device, *GDN_PREFILL_BUILDS[0], rule=build):
                logger.warning(
                    "nano-vLLM: the delta rule's CUDA kernel built as %s does not match the reference at heads "
                    "%d x %d (%s); not used",
                    build, config.linear_key_head_dim, config.linear_value_head_dim, dtype,
                )
            else:
                usable = True
                logger.info("nano-vLLM: the delta rule's CUDA kernel built as %s checked against the reference", build)
        except Exception as exc:  # a launch the device refuses is one more build that cannot be used
            logger.warning("nano-vLLM: the delta rule's CUDA kernel built as %s failed: %s", build, exc)
        _VERIFIED_GDN_RULE[key] = usable
    return _VERIFIED_GDN_RULE[key]


_VERIFIED_GDN_CHUNK: Dict[tuple, Optional[Union[str, tuple[int, int, int, str, int]]]] = {}


@torch.inference_mode()
def verified_gdn_chunk_build(
    config: Qwen35Config,
    dtype: torch.dtype,
    device: torch.device,
    candidates: tuple = GDN_CHUNK_CANDIDATES,
) -> Optional[Union[str, tuple[int, int, int, str, int]]]:
    """The first of ``candidates`` ("fla" for kernels/fla_gdn.py, or
    kernels/gdn_chunk.py's builds) with which the prefill kernels, the delta
    rule in chunks, reproduce :func:`gdn_prefill_reference` at ``config``'s
    sizes, in ``dtype``, on ``device``; None when none does. FLA's kernels
    are skipped for an fp32 model (they take bf16 or fp16). Checked once per
    process and combination, as the other kernels."""
    key = (
        str(device), dtype, config.linear_num_key_heads, config.linear_num_value_heads,
        config.linear_key_head_dim, config.linear_value_head_dim, config.linear_conv_kernel_dim, tuple(candidates),
    )
    if key not in _VERIFIED_GDN_CHUNK:
        chosen = None
        for build in candidates:
            if build == GDN_FLA and dtype not in (torch.bfloat16, torch.float16):
                continue
            try:
                if build == GDN_FLA and device.type == "cuda":
                    # The autotuner picks each kernel's candidate on the first launch: a large step's.
                    fla_warm_up(
                        config.linear_num_key_heads, config.linear_num_value_heads, config.linear_key_head_dim,
                        config.linear_value_head_dim, dtype, device,
                    )
                if gdn_prefill_matches(config, dtype, device, *GDN_PREFILL_BUILDS[0], chunk=build):
                    chosen = build
                    break
                logger.warning(
                    "nano-vLLM: the chunked delta rule built as %s does not match the reference at heads %d x %d "
                    "(%s); trying the next build", build, config.linear_key_head_dim, config.linear_value_head_dim,
                    dtype,
                )
            except Exception as exc:  # a launch the device refuses is one more build that cannot be used
                logger.warning("nano-vLLM: the chunked delta rule built as %s failed: %s", build, exc)
        if chosen is not None:
            logger.info("nano-vLLM: the chunked delta rule built as %s checked against the reference", chosen)
        _VERIFIED_GDN_CHUNK[key] = chosen
    return _VERIFIED_GDN_CHUNK[key]


def gdn_decode_reference(
    config: Qwen35Config,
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
) -> torch.Tensor:
    """What kernels/gdn.py's gdn_decode computes, as the reference
    operations: one token of each row from in_proj's output to out_proj's
    input [rows, value dim], both state pools advanced in place. Rows must
    name different slots."""
    heads = config.linear_num_value_heads
    mixed, z, beta_logits, decay_logits = proj.split([config.conv_dim, config.value_dim, heads, heads], dim=-1)
    fresh = positions == 0
    window = torch.cat((conv_states[slots] * ~fresh[:, None, None], mixed.unsqueeze(-1)), dim=-1)
    conv_states.index_copy_(0, slots, window[:, :, 1:])
    conv_out = F.silu((window * conv_weight).sum(dim=-1))
    query, key, value, beta, g = gdn_inputs(config, conv_out, beta_logits, decay_logits, a_log, dt_bias)
    g = g.masked_fill(fresh[:, None], float("-inf"))
    out, state = gdn_step(query, key, value, beta, g, recurrent_states[slots])
    recurrent_states.index_copy_(0, slots, state)
    z = z.reshape(-1, heads, config.linear_value_head_dim)
    return gated_rms_norm(out.to(proj.dtype), z, norm_weight, eps).reshape(-1, config.value_dim)


def gdn_kernel_matches(config: Qwen35Config, dtype: torch.dtype, device: torch.device, num_warps: int) -> bool:
    """Three steps of four rows (and two padding rows on the null slot) on
    random weights and states of ``config``'s sizes: does the kernel built
    with ``num_warps`` give the reference's output and states?"""
    generator = torch.Generator().manual_seed(0)

    def rand(*shape: int, scale: float = 1.0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    rows, padding = 4, 2
    heads, taps = config.linear_num_value_heads, config.linear_conv_kernel_dim
    conv_weight = rand(config.conv_dim, taps, scale=0.5, dtype=dtype)
    a_log, dt_bias = rand(heads, scale=0.5), rand(heads)
    norm_weight = rand(config.linear_value_head_dim, scale=0.2, dtype=dtype) + 1
    conv = rand(rows + 3, config.conv_dim, taps - 1, scale=0.5, dtype=dtype)
    state = rand(rows + 3, heads, config.linear_key_head_dim, config.linear_value_head_dim, scale=0.3)
    kernel_conv, kernel_state = conv.clone(), state.clone()
    slots = torch.tensor([3, 0, 5, 1], device=device)
    kernel_slots = torch.cat((slots, torch.full((padding,), rows + 2, device=device)))
    # Bit-level equality of the convolution state; the rest within rounding:
    # fp32 sums in another order, or bf16 values rounded at other points (a
    # wrong build is off by the size of the values themselves).
    state_tol, out_tol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 3e-2)
    for step in range(3):
        positions = torch.full((rows,), 40 + step, device=device)
        proj = rand(rows + padding, config.conv_dim + config.value_dim + 2 * heads, dtype=dtype)
        want = gdn_decode_reference(
            config, proj[:rows], conv, state, slots, positions, conv_weight, a_log, dt_bias, norm_weight, 1e-6
        ).float()
        got = gdn_decode(
            proj, kernel_conv, kernel_state, kernel_slots,
            torch.cat((positions, torch.zeros(padding, dtype=torch.long, device=device))),
            conv_weight, a_log, dt_bias, norm_weight, 1e-6, num_warps=num_warps,
        )[:rows].float()
        if not torch.equal(kernel_conv[slots], conv[slots]):
            return False
        if not (kernel_state[slots] - state[slots]).abs().max() <= state_tol * state[slots].abs().max():
            return False
        if not (got - want).abs().mean() <= out_tol * want.abs().mean():
            return False
    return True


_VERIFIED_GDN_WARPS: Dict[tuple, Optional[int]] = {}


@torch.inference_mode()
def verified_gdn_warps(
    config: Qwen35Config,
    dtype: torch.dtype,
    device: torch.device,
    candidates: tuple[int, ...] = GDN_DECODE_WARPS,
) -> Optional[int]:
    """The first of ``candidates`` with which kernels/gdn.py's decode kernel
    reproduces :func:`gdn_decode_reference` at ``config``'s sizes, in
    ``dtype``, on ``device``; None when none does (the caller then keeps the
    reference operations). Checked once per process and combination: the
    compiled kernel is wrong for some head sizes and warp counts
    (GDN_DECODE_WARPS), so it is never used unchecked."""
    key = (
        str(device), dtype, config.linear_num_key_heads, config.linear_num_value_heads,
        config.linear_key_head_dim, config.linear_value_head_dim, config.linear_conv_kernel_dim, tuple(candidates),
    )
    if key not in _VERIFIED_GDN_WARPS:
        chosen = None
        for num_warps in candidates:
            try:
                if gdn_kernel_matches(config, dtype, device, num_warps):
                    chosen = num_warps
                    break
                logger.warning(
                    "nano-vLLM: the Gated DeltaNet decode kernel with %d warps does not match the reference "
                    "at heads %d x %d (%s); not used",
                    num_warps, config.linear_key_head_dim, config.linear_value_head_dim, dtype,
                )
            except Exception as exc:  # a build the compiler refuses is one more that cannot be used
                logger.warning("nano-vLLM: the Gated DeltaNet decode kernel with %d warps failed: %s", num_warps, exc)
        if chosen is None:
            logger.warning("nano-vLLM: no checked build of the Gated DeltaNet decode kernel; using the reference path")
        else:
            logger.info("nano-vLLM: Gated DeltaNet decode kernel checked against the reference, %d warps", chosen)
        _VERIFIED_GDN_WARPS[key] = chosen
    return _VERIFIED_GDN_WARPS[key]


def gdn_verify_kernels_match(
    config: Qwen35Config, dtype: torch.dtype, device: torch.device, num_warps: int, split: int = 0,
    chunk: bool = False, prep: bool = False,
) -> bool:
    """Two speculative steps of three sequences (blocks of five tokens) and
    a padding row on the null slot, on random weights and states of
    ``config``'s sizes: do kernels/gdn_verify.py's kernels built with
    ``num_warps`` (and ``split`` value columns a program, the chunk
    kernels when ``chunk``, the prep kernels when ``prep``) give the
    references' outputs and saved inputs (:func:`gdn_verify_reference`,
    which leaves the states), and after the commit of 1, 3 and 5 tokens the
    states :func:`gdn_commit_reference` leaves?"""
    generator = torch.Generator().manual_seed(1)

    def rand(*shape: int, scale: float = 1.0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    rows, block = 3, 5
    heads, taps = config.linear_num_value_heads, config.linear_conv_kernel_dim
    conv_weight = rand(config.conv_dim, taps, scale=0.5, dtype=dtype)
    a_log, dt_bias = rand(heads, scale=0.5), rand(heads)
    norm_weight = rand(config.linear_value_head_dim, scale=0.2, dtype=dtype) + 1
    conv = rand(rows + 2, config.conv_dim, taps - 1, scale=0.5, dtype=dtype)
    state = rand(rows + 2, heads, config.linear_key_head_dim, config.linear_value_head_dim, scale=0.3)
    kernel_conv, kernel_state = conv.clone(), state.clone()
    slots = torch.tensor([2, 0, 3], device=device)
    kernel_slots = torch.cat((slots, torch.tensor([rows + 1], device=device)))  # the null slot pads
    counts = torch.tensor([1, 3, 5], device=device)
    kernel_counts = torch.cat((counts, torch.tensor([2], device=device)))
    state_tol, out_tol = (1e-4, 1e-4) if dtype == torch.float32 else (2e-2, 3e-2)
    width = config.conv_dim + config.value_dim + 2 * heads
    for _ in range(2):
        proj = rand((rows + 1) * block, width, dtype=dtype)
        proj[:, -heads:] *= 3  # decay logits on both sides of the softplus
        want = gdn_verify_reference(config, proj[: rows * block], conv, state, slots, conv_weight, a_log, dt_bias)
        z = proj[: rows * block, config.conv_dim : config.conv_dim + config.value_dim]
        want = gated_rms_norm(
            want.to(dtype), z.reshape(-1, heads, config.linear_value_head_dim), norm_weight, 1e-6
        ).reshape(-1, config.value_dim).float()
        saved = torch.empty((rows + 1) * block, config.conv_dim + 2 * heads, dtype=dtype, device=device)
        before = (kernel_conv.clone(), kernel_state.clone())
        got = gdn_verify(
            proj, kernel_conv, kernel_state, kernel_slots, conv_weight, a_log, dt_bias, norm_weight, 1e-6, saved,
            num_warps=num_warps, split=split, chunk=chunk, prep=prep,
        )[: rows * block].float()
        if not (torch.equal(kernel_conv, before[0]) and torch.equal(kernel_state, before[1])):
            return False
        expected_saved = torch.cat((proj[:, : config.conv_dim], proj[:, config.conv_dim + config.value_dim :]), dim=1)
        if not torch.equal(saved, expected_saved):
            return False
        if not (got - want).abs().mean() <= out_tol * want.abs().mean():
            return False
        gdn_commit_reference(
            config, saved[: rows * block], counts, conv, state, slots, conv_weight, a_log, dt_bias
        )
        gdn_commit(
            saved, kernel_counts, kernel_conv, kernel_state, kernel_slots, conv_weight, a_log, dt_bias,
            num_warps=num_warps, split=split, chunk=chunk, prep=prep,
        )
        if not torch.equal(kernel_conv[slots], conv[slots]):
            return False
        if not (kernel_state[slots] - state[slots]).abs().max() <= state_tol * state[slots].abs().max():
            return False
    return True


_VERIFIED_GDN_VERIFY: Dict[tuple, bool] = {}


@torch.inference_mode()
def verified_gdn_verify(
    config: Qwen35Config, dtype: torch.dtype, device: torch.device, num_warps: int, split: int = 0,
    chunk: bool = False, prep: bool = False,
) -> bool:
    """Whether kernels/gdn_verify.py's kernels built with ``num_warps`` (and
    ``split``, ``chunk``, ``prep``) reproduce the references at ``config``'s sizes, in ``dtype``,
    on ``device`` (:func:`gdn_verify_kernels_match`); checked once per
    process and combination, as the decode kernel is (verified_gdn_warps)."""
    key = (
        str(device), dtype, config.linear_num_key_heads, config.linear_num_value_heads,
        config.linear_key_head_dim, config.linear_value_head_dim, config.linear_conv_kernel_dim, num_warps, split,
        chunk, prep,
    )
    if key not in _VERIFIED_GDN_VERIFY:
        what = f"split {split}" if split else "whole heads"
        what = f"chunk, {what}, {num_warps} warps" if chunk else f"prep, {what}, {num_warps} warps" if prep else what
        try:
            ok = gdn_verify_kernels_match(config, dtype, device, num_warps, split, chunk, prep)
        except Exception as exc:  # a build the compiler refuses cannot be used either
            logger.warning("nano-vLLM: the Gated DeltaNet verify kernels (%s) failed: %s", what, exc)
            ok = False
        if ok:
            logger.info("nano-vLLM: Gated DeltaNet verify and commit kernels (%s) checked against the reference", what)
        else:
            logger.warning("nano-vLLM: the Gated DeltaNet verify kernels (%s) do not match the reference; not used", what)
        _VERIFIED_GDN_VERIFY[key] = ok
    return _VERIFIED_GDN_VERIFY[key]


class VerifySplit(NamedTuple):
    """An entry of the verify and commit kernels' table: steps of at most
    ``rows`` sequences whose blocks are ``min_block`` tokens or longer take
    ``columns`` value columns a program, in the chunk kernels when
    ``chunk``, in the prep kernels when ``prep``, built with ``warps`` warps
    (0: the decode kernel's)."""

    rows: int
    columns: int
    chunk: bool = False
    warps: int = 0
    min_block: int = 0
    prep: bool = False


# Value columns a program of the verify and commit kernels takes, by the
# sequences a step verifies (kernels/gdn_verify.py's split): (most
# sequences, columns), the first entry that holds the step's sequences;
# past every entry, a program per key head with its value heads whole. Run
# q4c (nsys, one sequence, blocks of 16): the whole-head kernels took 113
# and 51 us a layer, 16 programs on 108 SMs; compiled for sm_80 at 4 warps
# they use 255 registers and spill ~700 B a thread (interp/smem_spec.py),
# 32 columns 163 and none. kbench verify (run q4d, us a layer, verify /
# commit of every token, whole against 32 columns): 1 x 16 tokens 170 / 88
# against 76 / 53, 2 x 16 171 / 90 against 69 / 48, 4 x 16 141 / 78 against
# 125 / 85; from 8 sequences the split is slower (8 x 16 172 / 107 against
# 221 / 133, 64 x 3 227 / 242 against 294 / 262): every program of a key
# head recomputes its q and k. An entry may instead name the chunk kernels
# (Q4e: the block's tokens at once, no walk), with warps of its own, and
# hold only blocks of min_block tokens or more: a chunk program's cost does
# not shrink with the block (it pads to 16 rows). kbench verify (run q4e, us
# a layer, verify / commit, whole : split 32 : chunk 32 columns 4 warps):
# 1 x 16 169 / 88 : 76 / 53 : 24 / 25; 1 x 2 25 / 21 : 16 / 14 : 22 / 24;
# 4 x 16 140 / 78 : 125 / 85 : 46 / 46; 16 x 16 338 / 183 : 395 / 224 :
# 148 / 147; 16 x 4 109 / 94 : 145 / 107 : 170 / 179; 64 x 6 411 / 277 :
# 637 / 389 : 551 / 556. From 16 sequences the chunk kernels cost ~17 us a
# sequence whatever the block, whole heads ~2 us a sequence and token; 8
# warps were ~2x slower, tf32 ~10% faster than bf16x3. Serving (run q4e,
# tok/s, chunk up to 64 sequences at every block against split up to 4):
# blocks of 16 gained (humaneval c1 +11%, c4 +8%, c16 +6.5%; gsm8k c1 +9%),
# blocks of 3-6 lost from 16 sequences (alpaca c16 -15%, gsm8k c16 -6%) and
# alpaca c4 (blocks of 6) -3%; the c1 cycle went from 10.02 to 8.72 ms
# (verify and commit 1.92 -> 0.79 ms). Entries apply in order of rows, then
# the longest min_block first.
# An entry may also name the prep kernels (Q4r, B1: each token's inputs once,
# then the walk in programs of COLUMNS value columns; 96 registers at 32
# columns and 4 warps). kbench verify (run q4r, us a layer, verify + commit
# of every token, the pick before : prep 32 columns 4 warps): 4 x 6 117 : 65,
# 16 x 6 263 : 150, 64 x 6 653 : 504, 64 x 10 1307 : 682 (chunk), 1 x 6 48 :
# 51 (chunk); run q4s: 1 x 2 31 : 36 (split), 2 x 16 77 : 73 (chunk). In
# serving (run q4s: prep wherever chunk did not hold, in every step) tok/s
# gained 1.3% (geomean, 0.992-1.054) and the cycles 2-7% at the same blocks,
# about half what kbench said, while the prep path's 96 more launches cost
# the eager steps with prompt rows host time (c16's policy moved those
# steps' decode rows from verify to plain steps; humaneval c64's took 25.8 ->
# 34.4 ms of host launches at p50). So the speculative cycles captured as
# CUDA graphs take GDN_VERIFY_SPLITS (chunk for one sequence's blocks of 6
# or more and up to four sequences' of 10 or more, split for one or two
# sequences' shorter blocks, prep for the rest) and eager steps
# GDN_VERIFY_SPLITS_EAGER, the table before Q4t (graph_verify_kernels).
# NANO_GDN_VERIFY_SPLITS overrides both (one table for every step): "off",
# or entries "rows:columns" (split), "rows:cCOLUMNS" (chunk; columns at least
# the head's width: whole heads), "rows:pCOLUMNS" (prep), each with an
# optional ":warps" and then an optional "@min_block", e.g.
# "4:c32@6,4:32,64:c32:8@10,64:p32"; NANO_GDN_VERIFY_SPLITS_EAGER, in the
# same form, the eager steps' table alone.
GDN_VERIFY_SPLITS: tuple[VerifySplit, ...] = (
    VerifySplit(1, 32, chunk=True, min_block=6),
    VerifySplit(2, 32, chunk=True, min_block=10),
    VerifySplit(2, 32),
    VerifySplit(4, 32, chunk=True, min_block=10),
    VerifySplit(64, 32, prep=True),
)
GDN_VERIFY_SPLITS_EAGER: tuple[VerifySplit, ...] = (
    VerifySplit(1, 32, chunk=True, min_block=6),
    VerifySplit(4, 32, chunk=True, min_block=10),
    VerifySplit(4, 32),
    VerifySplit(64, 32, chunk=True, min_block=10),
)
GDN_VERIFY_SPLITS_ENV = "NANO_GDN_VERIFY_SPLITS"
GDN_VERIFY_SPLITS_EAGER_ENV = "NANO_GDN_VERIFY_SPLITS_EAGER"


def parse_gdn_verify_splits(setting: str, name: str = GDN_VERIFY_SPLITS_ENV) -> tuple[VerifySplit, ...]:
    """A table from its setting ("off", or the entries above), by rows and
    then the longest min_block; ``name``: the setting's, for the errors."""
    if setting == "off":
        return ()
    splits = []
    for item in setting.split(","):
        item, _, min_block = item.strip().partition("@")
        fields = item.split(":")
        try:
            min_block = int(min_block) if min_block else 0
            kind = fields[1][:1] if len(fields) > 1 and fields[1][:1] in ("c", "p") else ""
            numbers = [int(fields[0]), int(fields[1][len(kind):])] + [int(field) for field in fields[2:]]
        except (ValueError, IndexError):
            numbers = []
        if not 2 <= len(numbers) <= 3:
            raise ValueError(f"{name}: {item!r} is not rows:[c|p]columns[:warps][@min_block]")
        rows, columns, warps = numbers[0], numbers[1], numbers[2] if len(numbers) == 3 else 0
        if rows < 1 or columns < 1 or columns & (columns - 1) or warps < 0 or warps & (warps - 1) or min_block < 0:
            raise ValueError(f"{name}: {item!r}: columns and warps are powers of two")
        splits.append(VerifySplit(rows, columns, kind == "c", warps, min_block, kind == "p"))
    return tuple(sorted(splits, key=lambda entry: (entry.rows, -entry.min_block)))


def gdn_verify_splits() -> tuple[VerifySplit, ...]:
    """The CUDA-graph cycles' table: GDN_VERIFY_SPLITS, or
    NANO_GDN_VERIFY_SPLITS's, by rows."""
    setting = os.environ.get(GDN_VERIFY_SPLITS_ENV, "").strip()
    return parse_gdn_verify_splits(setting) if setting else GDN_VERIFY_SPLITS


def gdn_verify_splits_eager() -> tuple[VerifySplit, ...]:
    """The eager steps' table: NANO_GDN_VERIFY_SPLITS_EAGER's, else
    NANO_GDN_VERIFY_SPLITS's (one table for every step), else
    GDN_VERIFY_SPLITS_EAGER."""
    for name in (GDN_VERIFY_SPLITS_EAGER_ENV, GDN_VERIFY_SPLITS_ENV):
        setting = os.environ.get(name, "").strip()
        if setting:
            return parse_gdn_verify_splits(setting, name)
    return GDN_VERIFY_SPLITS_EAGER


def attention_kernels_match(config: Qwen35Config, dtype: torch.dtype, device: torch.device) -> bool:
    """kernels/gated_attention.py's two kernels against their references on
    random tokens of ``config``'s attention sizes: the queries, the cache
    after the write and the gated output."""
    generator = torch.Generator().manual_seed(0)

    def rand(*shape: int, scale: float = 1.0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(dtype).to(device)

    heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    tokens, block_size = 5, 4
    proj = rand(tokens, (2 * heads + 2 * kv_heads) * head_dim + 3, scale=2.0, dtype=dtype)
    scales = (rand(2, head_dim, scale=0.2) + 1).contiguous()
    inv_freq = 1.0 / (
        config.rope_theta ** (torch.arange(0, config.rotary_dim, 2, dtype=torch.float32, device=device) / config.rotary_dim)
    )
    cos, sin = rope_cos_sin(inv_freq, 64, dtype)
    positions = torch.tensor([0, 1, 17, 40, 63], device=device)
    slots = torch.tensor([9, 2, 0, 7, 12], device=device)
    caches = [torch.zeros(4, block_size, kv_heads, head_dim, dtype=dtype, device=device) for _ in range(4)]
    want = qk_norm_rope_reference(proj, scales, cos, sin, positions, slots, caches[0], caches[1], heads, 1e-6)
    got = qk_norm_rope(proj, scales, cos, sin, positions, slots, caches[2], caches[3], heads, 1e-6, use_triton=True)
    attn = rand(tokens, heads, head_dim, dtype=dtype)
    pairs = [
        (got, want),
        (caches[2], caches[0]),
        (sigmoid_gate(attn, proj, use_triton=True), sigmoid_gate_reference(attn, proj)),
    ]
    # Within rounding (a wrong build is off by the size of the values); the values are a copy.
    tolerance = 1e-4 if dtype == torch.float32 else 2e-2
    return torch.equal(caches[3], caches[1]) and all(
        bool((a.float() - b.float()).abs().mean() <= tolerance * b.float().abs().mean()) for a, b in pairs
    )


def dense_rows_match(shape: tuple[int, int], dtype: torch.dtype, device: torch.device) -> bool:
    """kernels/dense_rows.py's kernel against F.linear on a random weight of
    ``shape``, written into the last columns of a wider output: a few rows and
    as many as it takes (its two builds)."""
    generator = torch.Generator().manual_seed(0)
    n, k = shape
    weight = (torch.randn(n, k, generator=generator) * 0.05).to(dtype).to(device)
    tolerance = 1e-4 if dtype == torch.float32 else 2e-2
    for rows in (3, DENSE_ROWS_MAX_ROWS):
        x = torch.randn(rows, k, generator=generator).to(dtype).to(device)
        out = torch.zeros(rows, n + 5, dtype=dtype, device=device)
        dense_rows(x, weight, out[:, 5:], use_triton=True)
        want = F.linear(x.float(), weight.float())
        if not bool((out[:, :5] == 0).all()):
            return False
        if not bool((out[:, 5:].float() - want).abs().mean() <= tolerance * want.abs().mean()):
            return False
    return True


def attention_prefill_matches(
    config: Qwen35Config, dtype: torch.dtype, device: torch.device, launch: Optional[dict] = None
) -> bool:
    """kernels/paged_attention.py's prefill kernel built with ``launch``
    (None: its own settings) against the reference at ``config``'s head
    sizes: three sequences in one launch over shuffled blocks, with lengths
    off the kernel's tiles, two of them after tokens already in the cache."""
    generator = torch.Generator().manual_seed(0)
    heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    block_size = 16
    lens = ((150, 70), (97, 0), (1, 300))  # (new tokens, cached ones before them)
    contexts = [new + cached for new, cached in lens]
    counts = [-(-context // block_size) for context in contexts]
    order = torch.randperm(sum(counts) + 3, generator=generator).tolist()
    tables = torch.zeros(len(lens), max(counts), dtype=torch.int32)
    for row, count in enumerate(counts):
        tables[row, :count] = torch.tensor(order[sum(counts[:row]) : sum(counts[:row]) + count])
    shape = (sum(counts) + 3, block_size, kv_heads, head_dim)
    keys = torch.randn(*shape, generator=generator).to(dtype).to(device)
    values = torch.randn(*shape, generator=generator).to(dtype).to(device)
    query = torch.randn(sum(new for new, _ in lens), heads, head_dim, generator=generator).to(dtype).to(device)
    query_lens = [new for new, _ in lens]
    cu_seqlens = torch.tensor([sum(query_lens[:row]) for row in range(len(lens) + 1)], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(head_dim)
    tables = tables.to(device)
    got = paged_prefill_attention(
        query, keys, values, tables, cu_seqlens, torch.tensor(contexts, dtype=torch.int32, device=device),
        query_lens, contexts, scale, use_triton=True, config=launch,
    )
    want = paged_prefill_attention_reference(query, keys, values, tables, query_lens, contexts, scale).float()
    # Within rounding; a wrong build is off by the size of the values.
    tolerance = 1e-4 if dtype == torch.float32 else 2e-2
    return bool((got.float() - want).abs().mean() <= tolerance * want.abs().mean())


_VERIFIED_ATTENTION_PREFILL: Dict[tuple, Optional[dict]] = {}


@torch.inference_mode()
def verified_attention_prefill_config(
    config: Qwen35Config, dtype: torch.dtype, device: torch.device, profile: Optional[str] = None
) -> Optional[dict]:
    """ATTENTION_PREFILL_CONFIGS' entry for ``config``'s heads on ``device``
    (``profile``: its profile, as kernels/device.py names it) once the kernel
    built that way reproduces the reference there, in ``dtype``; None (the
    kernel's own settings) for a layout without an entry, in fp32 (the tiles
    are sized for two-byte operands) and for an entry that fails. Checked
    once per process and combination."""
    if device.type != "cuda" or dtype == torch.float32 or FULL_ATTENTION not in config.layer_types:
        return None
    if profile is None:  # pragma: no cover - depends on CUDA
        profile = device_profile(device.index if device.index is not None else torch.cuda.current_device())
    launch = ATTENTION_PREFILL_CONFIGS.get((profile, config.head_dim))
    if launch is None:
        return None
    key = (str(device), dtype, config.num_attention_heads, config.num_key_value_heads, config.head_dim, profile)
    if key not in _VERIFIED_ATTENTION_PREFILL:
        chosen = None
        try:
            if attention_prefill_matches(config, dtype, device, launch):
                chosen = dict(launch)
                logger.info("nano-vLLM: prefill attention kernel checked against the reference, %s", launch)
            else:
                logger.warning("nano-vLLM: the prefill attention kernel built with %s does not match its reference; not used", launch)
        except Exception as exc:  # a build the compiler or the device refuses
            logger.warning("nano-vLLM: the prefill attention kernel built with %s failed: %s", launch, exc)
        _VERIFIED_ATTENTION_PREFILL[key] = chosen
    return _VERIFIED_ATTENTION_PREFILL[key]


def kv_pairs_failures(config: Qwen35Config, dtype: torch.dtype, device: torch.device, codec: str) -> list[str]:
    """The kernels of kernels/kv_pairs.py (the cache write; decode attention
    as a batch of each launch tier, verify attention as a batch of each entry
    of PAIRS_VERIFY_CONFIGS; prefill attention) that do not
    reproduce their references at ``config``'s sizes: random vectors through
    the write, and random caches with shuffled blocks and lengths off the
    kernels' tiles. The launches are the ones serving makes at those batch
    sizes, so their builds are not extra ones."""
    generator = torch.Generator().manual_seed(0)
    heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    page, scale = 16, 1.0 / math.sqrt(config.head_dim)
    # Within rounding; a wrong build is off by the size of the values.
    tolerance = 1e-4 if dtype == torch.float32 else 2e-2

    def rand(*shape: int, factor: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * factor).to(dtype).to(device)

    def close(got: torch.Tensor, want: torch.Tensor) -> bool:
        return bool((got.float() - want.float()).abs().mean() <= tolerance * want.float().abs().mean())

    def filled(contexts: list[int]) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """A cache of ``contexts`` tokens a sequence (K, V and their scales), the block tables, the lengths."""
        counts = [-(-context // page) for context in contexts]
        width = -(-max(counts) // 16) * 16
        order = torch.randperm(sum(counts) + 1, generator=generator)
        table = torch.full((len(contexts), width), int(order[-1]), dtype=torch.int32)
        for row, count in enumerate(counts):
            table[row, :count] = order[sum(counts[:row]) : sum(counts[:row]) + count]
        shape = (sum(counts) + 1, page, kv_heads, head_dim)
        (keys, key_scales), (values, value_scales) = (
            kv_pairs_quantize_reference(rand(*shape, factor=factor), codec) for factor in (1.0, 3.0)
        )
        lens = torch.tensor(contexts, dtype=torch.int32, device=device)
        return [keys, values, key_scales, value_scales], table.to(device), lens

    def write() -> bool:
        tokens = 5
        proj = rand(tokens, (2 * heads + 2 * kv_heads) * head_dim, factor=2.0)
        norm = (torch.randn(2, head_dim, generator=generator) * 0.2 + 1).to(device).contiguous()
        rotary = config.rotary_dim
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, rotary, 2, dtype=torch.float32, device=device) / rotary)
        )
        cos, sin = rope_cos_sin(inv_freq, 64, dtype)
        positions = torch.tensor([0, 1, 17, 40, 63], device=device)
        slots = torch.tensor([9, 2, 0, 7, 12], device=device)
        outputs = []
        for use_triton in (True, False):
            kv = [torch.zeros(4, 4, kv_heads, head_dim, dtype=torch.uint8, device=device) for _ in range(2)]
            kv += [torch.zeros(4, 4, kv_heads, device=device) for _ in range(2)]
            query = qk_norm_rope_pairs(
                proj, norm, cos, sin, positions, slots, *kv, heads, 1e-6, codec, use_triton=use_triton
            )
            outputs.append((query, *(kv_pairs_dequantize_reference(kv[i], kv[i + 2], codec) for i in (0, 1))))
        return all(close(got, want) for got, want in zip(*outputs))

    def split(batch: int, q_max: int) -> bool:
        kv, table, lens = filled([max(q_max, 7 + (batch - i) * 290 // batch) for i in range(batch)])
        query = rand(batch * q_max, heads, head_dim)
        if q_max == 1:
            runs = [paged_decode_attention_pairs(query, *kv, table, lens, scale, codec, use_triton=t) for t in (True, False)]
        else:
            runs = [
                paged_block_attention_pairs(query, *kv, table, lens, q_max, scale, codec, use_triton=t)
                for t in (True, False)
            ]
        return close(*runs)

    def prefill() -> bool:
        news, contexts = [150, 97, 1], [220, 97, 301]
        kv, table, lens = filled(contexts)
        starts = [sum(news[:row]) for row in range(len(news) + 1)]
        cu_seqlens = torch.tensor(starts, dtype=torch.int32, device=device)
        query = rand(sum(news), heads, head_dim)
        return close(*(
            paged_prefill_attention_pairs(
                query, *kv, table, cu_seqlens, lens, news, contexts, scale, codec, use_triton=use_triton
            )
            for use_triton in (True, False)
        ))

    checks = {"cache write": write, "prefill": prefill}
    for batch, _ in PAIRS_DECODE_CONFIGS:
        checks[f"decode, {batch} sequences"] = lambda batch=batch: split(batch, 1)
    group = heads // kv_heads
    for batch, _, launch in PAIRS_VERIFY_CONFIGS:
        # A block of 16 if it takes this entry's launch, else of 6 (one row tile at 4 query heads a kv head), else
        # the shortest that does.
        q_max = next(q for q in (16, 6, *range(2, 65)) if pairs_verify_config(batch, q * group) is launch)
        checks[f"verify {q_max}, {batch} sequences"] = lambda batch=batch, q_max=q_max: split(batch, q_max)
    failures = []
    for name, check in checks.items():
        try:
            if not check():
                failures.append(f"{name}: does not match the reference")
        except Exception as exc:  # a build the compiler or the device refuses
            failures.append(f"{name}: {exc}")
    return failures


_VERIFIED_KV_PAIRS: set = set()


@torch.inference_mode()
def check_kv_pairs(config: Qwen35Config, dtype: torch.dtype, device: torch.device, codec: str) -> None:
    """RuntimeError unless every kernel over an 8-bit KV cache reproduces its
    reference on ``device`` (:func:`kv_pairs_failures`): a model asked for one
    has nothing else to run. Checked once per process and combination."""
    key = (
        str(device), dtype, codec, config.num_attention_heads, config.num_key_value_heads, config.head_dim,
        config.rotary_dim,
    )
    if key in _VERIFIED_KV_PAIRS:
        return
    failures = kv_pairs_failures(config, dtype, device, codec)
    if failures:
        raise RuntimeError(
            f"the {codec} KV cache's kernels failed their checks ({'; '.join(failures)}): use kv_cache_dtype auto"
        )
    logger.info("nano-vLLM: the %s KV cache's kernels checked against their references", codec)
    _VERIFIED_KV_PAIRS.add(key)


_VERIFIED_FUSIONS: Dict[tuple, frozenset] = {}


@torch.inference_mode()
def verified_fusions(
    config: Qwen35Config, dtype: torch.dtype, device: torch.device, dense_shapes: tuple[tuple[int, int], ...] = ()
) -> frozenset:
    """The small kernels of ``fuse_backend`` that reproduce their references
    at ``config``'s sizes, in ``dtype``, on ``device``: "attention" when the
    model has attention layers, "dense" when ``dense_shapes`` (the BF16 rows
    stacked under 4-bit projections) is not empty. Checked once per process
    and combination, for the reason the Gated DeltaNet kernels are; the ones
    that fail or do not build are left to the reference operations."""
    key = (
        str(device), dtype, config.num_attention_heads, config.num_key_value_heads, config.head_dim,
        config.rotary_dim, FULL_ATTENTION in config.layer_types, tuple(dense_shapes),
    )
    if key not in _VERIFIED_FUSIONS:
        checks = {}
        if FULL_ATTENTION in config.layer_types:
            checks["attention"] = lambda: attention_kernels_match(config, dtype, device)
        if dense_shapes:
            checks["dense"] = lambda: all(dense_rows_match(shape, dtype, device) for shape in dense_shapes)
        passed = set()
        for name, check in checks.items():
            try:
                if check():
                    passed.add(name)
                else:
                    logger.warning("nano-vLLM: the %s kernels do not match their reference (%s); not used", name, dtype)
            except Exception as exc:  # a build the compiler refuses cannot be used either
                logger.warning("nano-vLLM: the %s kernels failed: %s", name, exc)
        if passed:
            logger.info("nano-vLLM: small kernels checked against their references: %s", ", ".join(sorted(passed)))
        _VERIFIED_FUSIONS[key] = frozenset(passed)
    return _VERIFIED_FUSIONS[key]


# --- caches ---------------------------------------------------------------


class Qwen35StaticCache:
    """The static path's cache: KV of the attention layers, and for every
    Gated DeltaNet layer the recurrent and the convolution state of each of
    ``batch_size`` sequences."""

    def __init__(self, config: Qwen35Config, batch_size: int, max_seq_len: int, dtype, device) -> None:
        self.batch_size = batch_size
        self.kv = StaticKVCache(
            num_layers=len(config.attention_layers),
            batch_size=batch_size,
            num_key_value_heads=config.num_key_value_heads,
            max_seq_len=max_seq_len,
            head_dim=config.head_dim,
            dtype=dtype,
            device=device,
        )
        self.recurrent = [
            torch.zeros(
                batch_size, config.linear_num_value_heads, config.linear_key_head_dim,
                config.linear_value_head_dim, dtype=torch.float32, device=device,
            )
            for _ in config.linear_layers
        ]
        self.conv = [
            torch.zeros(batch_size, config.conv_dim, config.linear_conv_kernel_dim - 1, dtype=dtype, device=device)
            for _ in config.linear_layers
        ]


def _itemsize(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


class HybridPagedCache(PagedKVCache):
    """A paged KV cache for the attention layers plus the state pool of the
    Gated DeltaNet layers: ``num_state_slots`` sequences' recurrent states
    (fp32) and convolution states, and one more slot (``null_state_slot``)
    that padded rows may read and write.

    ``keys[i]`` / ``values[i]`` belong to the i-th attention layer,
    ``recurrent_states[i]`` / ``conv_states[i]`` to the i-th Gated DeltaNet
    layer.

    State checkpoints in KV blocks (state_pool.py, memory "kv"): a slot's
    states can be stored in a few KV blocks of this cache and of the caches
    given to :meth:`keep_checkpoints_in_blocks` (a drafter's), and back. That
    takes ``single_tensor`` keys and values, so a block of every layer is one
    index of them.

    ``kv_cache_dtype="fp8"``: the KV in code pairs of ``kv_codec``
    (kernels/kv_pairs.py), the bytes and scales PagedKVCache's "fp8" has in
    another order.
    """

    def __init__(
        self,
        config: Qwen35Config,
        num_blocks: int,
        block_size: int,
        num_state_slots: int,
        dtype: torch.dtype,
        device: torch.device,
        kv_cache_dtype: str = "auto",
        single_tensor: bool = False,
        kv_codec: str = DEFAULT_KV_CODEC,
    ) -> None:
        self.kv_codec = kv_codec
        super().__init__(
            num_layers=len(config.attention_layers),
            num_blocks=num_blocks,
            block_size=block_size,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=dtype,
            device=device,
            kv_cache_dtype=kv_cache_dtype,
            single_tensor=single_tensor,
        )
        # keep_checkpoints_in_blocks: [K and V of every layer, blocks + 1,
        # words of a block's K or V] views, and the buffer a checkpoint passes
        # through on its way between the slots and the blocks.
        self._block_pages: list[torch.Tensor] = []
        self._checkpoint_buffer: Optional[torch.Tensor] = None
        self.blocks_per_checkpoint = 0
        if num_state_slots <= 0:
            raise ValueError("num_state_slots must be positive")
        self.num_state_slots = num_state_slots
        # One tensor for all layers' states of a kind, a layer's being its
        # row: a slot is copied to another (a state checkpoint) in two
        # operations whatever the number of layers.
        layers = len(config.linear_layers)
        self._recurrent = torch.zeros(
            layers, num_state_slots + 1, config.linear_num_value_heads, config.linear_key_head_dim,
            config.linear_value_head_dim, dtype=torch.float32, device=self.device,
        )
        self._conv = torch.zeros(
            layers, num_state_slots + 1, config.conv_dim, config.linear_conv_kernel_dim - 1,
            dtype=dtype, device=self.device,
        )
        self.recurrent_states = list(self._recurrent.unbind(0))
        self.conv_states = list(self._conv.unbind(0))
        # A speculative step's verify rows' convolution inputs and gate logits
        # [Gated DeltaNet layers, verify tokens, conv dim + 2 * value heads],
        # left by its forward pass for the model's commit_verify after it.
        self.verify_inputs: Optional[torch.Tensor] = None

    @property
    def null_state_slot(self) -> int:
        return self.num_state_slots

    def _quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return kv_pairs_quantize_reference(x, self.kv_codec)

    def _dequantize(self, codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return kv_pairs_dequantize_reference(codes, scale, self.kv_codec)

    @torch.inference_mode()
    def copy_states(self, src: list[int], dst: list[int]) -> None:
        """Every layer's states of slots ``src`` into slots ``dst`` (which
        are not among ``src``): a sequence starting from a state checkpoint,
        or a checkpoint of the states a step has just left."""
        if len(src) != len(dst) or set(src) & set(dst):
            raise ValueError("src and dst name as many state slots, none in both")
        if not src:
            return
        # From pinned memory without waiting: a copy from pageable memory makes
        # PyTorch synchronize the stream, and this runs after a step's forward
        # pass (a checkpoint where a prompt's chunk ends) or while the step
        # before is on the GPU (a sequence starting from a checkpoint), so the
        # host would wait for that step and leave the GPU idle after it (s10).
        source, target = _pack([src, dst], torch.long, self.device.type == "cuda", self.device)
        self._recurrent.index_copy_(1, target, self._recurrent.index_select(1, source))
        self._conv.index_copy_(1, target, self._conv.index_select(1, source))

    # --- state checkpoints in KV blocks ---------------------------------------

    def keep_checkpoints_in_blocks(self, others: tuple[PagedKVCache, ...] = ()) -> int:
        """Get ready to store a slot's states in KV blocks: this cache's and
        those of ``others`` (pools over the same block ids, made with
        ``single_tensor``). Returns the blocks one checkpoint takes."""
        pages = []
        for cache in (self, *others):
            if cache.kv is None or cache.num_blocks != self.num_blocks:
                raise ValueError("a cache that holds state checkpoints is one tensor over the same blocks")
            pages.append(cache.kv)
        state = (self._recurrent[:, 0].numel() * self._recurrent.element_size(),
                 self._conv[:, 0].numel() * self._conv.element_size())
        # Words of 4 bytes where everything is whole words (the GPU's bf16 and fp8 pools), else bytes.
        page_bytes = [kv[0, 0, 0].numel() * kv.element_size() for kv in pages]
        word = torch.int32 if all(size % 4 == 0 for size in (*page_bytes, *state)) else torch.uint8
        self._block_pages = [kv.view(word).view(kv.shape[0] * kv.shape[1], self.num_blocks + 1, -1) for kv in pages]
        block_bytes = sum(view.shape[0] * view.shape[2] for view in self._block_pages) * _itemsize(word)
        self.blocks_per_checkpoint = -(-sum(state) // block_bytes)
        self._checkpoint_buffer = torch.empty(
            self.blocks_per_checkpoint * block_bytes // _itemsize(word), dtype=word, device=self.device
        )
        return self.blocks_per_checkpoint

    def _checkpoint_views(self) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """The buffer as the states of a slot ([layers, ...] each) and as each
        page view's part of the blocks ([K and V of every layer, blocks, words])."""
        buffer = self._checkpoint_buffer
        raw = buffer.view(torch.uint8)
        recurrent_bytes = self._recurrent[:, 0].numel() * self._recurrent.element_size()
        conv_bytes = self._conv[:, 0].numel() * self._conv.element_size()
        recurrent = raw[:recurrent_bytes].view(torch.float32).view(self._recurrent[:, 0].shape)
        conv = raw[recurrent_bytes : recurrent_bytes + conv_bytes].view(self._conv.dtype).view(self._conv[:, 0].shape)
        parts, offset = [], 0
        for view in self._block_pages:
            size = view.shape[0] * self.blocks_per_checkpoint * view.shape[2]
            parts.append(buffer[offset : offset + size].view(view.shape[0], self.blocks_per_checkpoint, view.shape[2]))
            offset += size
        return recurrent, conv, parts

    def _block_index(self, blocks: list[int]) -> torch.Tensor:
        if len(blocks) != self.blocks_per_checkpoint:
            raise ValueError(f"a state checkpoint takes {self.blocks_per_checkpoint} blocks, got {len(blocks)}")
        return _pack([blocks], torch.long, self.device.type == "cuda", self.device)[0]

    @torch.inference_mode()
    def store_states(self, slot: int, blocks: list[int]) -> None:
        """Every layer's states of ``slot`` into KV ``blocks`` (a state checkpoint)."""
        index = self._block_index(blocks)
        recurrent, conv, parts = self._checkpoint_views()
        recurrent.copy_(self._recurrent[:, slot])
        conv.copy_(self._conv[:, slot])
        for view, part in zip(self._block_pages, parts):
            view.index_copy_(1, index, part)

    @torch.inference_mode()
    def load_states(self, blocks: list[int], slot: int) -> None:
        """The states :meth:`store_states` put in ``blocks``, into ``slot``."""
        index = self._block_index(blocks)
        recurrent, conv, parts = self._checkpoint_views()
        for view, part in zip(self._block_pages, parts):
            torch.index_select(view, 1, index, out=part)
        self._recurrent[:, slot].copy_(recurrent)
        self._conv[:, slot].copy_(conv)

    @torch.inference_mode()
    def zero_blocks(self, blocks: list[int]) -> None:
        """Zero ``blocks`` for KV again: a checkpoint's bytes read as K/V could be NaN."""
        index = self._block_index(blocks)
        for view in self._block_pages:
            view.index_fill_(1, index, 0)

    @staticmethod
    def state_bytes_per_slot(config: Qwen35Config, dtype: torch.dtype) -> int:
        recurrent = config.linear_num_value_heads * config.linear_key_head_dim * config.linear_value_head_dim * 4
        conv = config.conv_dim * (config.linear_conv_kernel_dim - 1) * torch.empty((), dtype=dtype).element_size()
        return len(config.linear_layers) * (recurrent + conv)


# --- the model ------------------------------------------------------------


@dataclass(frozen=True)
class _MixerWeights:
    """A layer's token mixer. Gated DeltaNet: ``in_proj`` is in_proj_qkv,
    in_proj_z, in_proj_b and in_proj_a stacked (one GEMM), ``out_proj`` its
    out_proj. Attention: ``in_proj`` is q_proj (queries and gates), k_proj and
    v_proj stacked, ``out_proj`` o_proj."""

    in_proj: Linear
    out_proj: Linear
    # Gated DeltaNet only.
    conv: Optional[torch.Tensor] = None  # [conv_dim, kernel]
    a_log: Optional[torch.Tensor] = None  # [value heads] fp32
    dt_bias: Optional[torch.Tensor] = None  # [value heads] fp32
    out_norm: Optional[torch.Tensor] = None  # [value head dim]
    # Attention only: 1 + weight of the per-head norms, fp32, and the two
    # stacked [2, head_dim] as kernels/gated_attention.py takes them.
    q_norm: Optional[torch.Tensor] = None
    k_norm: Optional[torch.Tensor] = None
    qk_norm: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class _LayerWeights:
    kind: str
    index: int  # among the layers of its kind: the cache's list index
    input_norm: torch.Tensor  # 1 + weight, fp32
    mixer: _MixerWeights
    post_norm: torch.Tensor  # 1 + weight, fp32
    gate_up: Linear  # gate_proj and up_proj stacked
    down: Linear


class NanoQwen35ForCausalLM:
    """Qwen3.5's decoder with the forward interface of NanoLlamaForCausalLM:
    :meth:`forward` on a static cache, :meth:`forward_batch` on a packed
    scheduler batch."""

    # The engine gives each sequence a state slot and never reuses a prefix's
    # KV without its state (core.py).
    is_hybrid = True
    # The token slots a prefill step's Gated DeltaNet blocks can hold, as a
    # multiple of its tokens (prefill_groups); core.py sizes the caches by it.
    prefill_padding = 1 / (1 - GDN_PREFILL_WASTE)
    # config.speculative_prompt_weight when it is None: with a drafter, each
    # prompt waiting on a step with prompt rows counts as 4 decode rows
    # (spec.SpecPolicy). Measured in Q4m:
    # fewshot c64's TTFT p50 238 -> 206 ms, tokens per second within 2%.
    speculative_prompt_weight = 4.0
    # config.first_tokens_first, send_collected_early and drain_after_collect
    # when they are None (core.py): on. Measured in Q4n: with the
    # drafter, fewshot c64's TTFT p50 215 -> 147 ms, every spec cell's TTFT
    # p50 lower and tokens per second the same or higher.
    first_tokens_first = True
    send_collected_early = True
    drain_after_collect = True
    # config.speculative_layer_attention when it is None: on, the drafter's
    # layers attend as its checkpoint was trained (dflash.py: causal within
    # the 4,096 sliding window in its sliding layers). Measured in Q7c: long
    # reasoning c1 +67% and c16 +35% tokens per second (accept
    # length 4.98 -> 8.38 and 3.96 -> 7.18, past 6k output tokens it no longer
    # falls), the short spec workloads within 2.4% (geometric mean +1.0%).
    speculative_layer_attention = True
    # config.state_checkpoint_memory when it is None: "kv", the prefix
    # cache's state checkpoints in KV blocks, given up for KV before a
    # sequence is preempted (state_pool.py; with the C++ block manager
    # "slots"). Measured in Q7e, one VM against checkpoint slots
    # (half the memory): KV 365,232 -> 701,632 tokens; W4 c64 2,401 -> 2,939
    # tokens per second, 25 preemptions -> 0, ITL p99 55.6 -> 27.5 ms; W2b the
    # same 143 checkpoint hits, tokens per second +0.1%.
    state_checkpoint_memory = "kv"
    # config.speculative_block_launch when it is None: on since Q7h (one VM,
    # on against off with the DFlash drafter): long reasoning at 16
    # requests 2,986 -> 3,058 tokens per second, ITL p99 49.7 -> 46.7 ms, a
    # step of 16 sequences verifying 16 45.6 -> 42.6 ms; the short spec
    # workloads within noise (tokens per second 0.996 on geometric mean).
    speculative_block_launch = True
    # What the DFlash drafter's block attention takes over the kernel's tiers
    # with speculative_block_launch (core.load_drafter).
    drafter_block_launch = DRAFTER_BLOCK_LAUNCH
    # config.fast_stream_output when it is None: off. On (engine.py, server.py;
    # the same streamed bytes), Q7l on the A100: the frontend's
    # work a streamed token fell 31-46% and no longer grew with the output's
    # length, but the new requests it let in sooner waited as much longer for
    # the core to take them in: TTFT p50 at humaneval c16 rose 5.8 ms, c64 and
    # tok/s did not change. FAST_STREAM_OUTPUT=true (variant fso) turns it on.
    fast_stream_output = False
    # A DFlash drafter's KV stays in the model dtype next to an 8-bit target
    # cache: its kernels are the bf16 ones (kernels/kv_pairs.py has none for
    # a block that attends both ways).
    drafter_kv_cache_dtype = "auto"

    def __init__(
        self,
        config: Qwen35Config,
        weights: Dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
        use_triton: bool = True,
        attention_backend: str = "torch",
        max_model_len: Optional[int] = None,
        linear_backend: str = "torch",
        weight_quant: str = "none",
        kv_cache_dtype: str = "auto",
        lm_head_quant: str = "none",
    ) -> None:
        resolved_quant = packed_weight_quant(config, weight_quant)
        lm_head_quant = resolve_lm_head_quant(
            lm_head_quant, device, linear_backend, dtype if device.type == "cuda" else torch.float32
        )
        if kv_cache_dtype not in KV_CACHE_DTYPES:
            raise ValueError(f"kv_cache_dtype must be one of: {', '.join(KV_CACHE_DTYPES)}")
        if attention_backend not in ("torch", "triton"):
            raise NotImplementedError("Qwen3.5 supports the torch and triton attention backends")
        if kv_cache_dtype != "auto" and dtype == torch.float16:
            raise NotImplementedError("Qwen3.5's fp8 KV cache takes a bf16 or fp32 model")
        self.config = config
        self.device = device
        self.dtype = dtype if device.type == "cuda" else torch.float32
        self.use_triton = use_triton
        # "triton": decode rows of a Gated DeltaNet layer go through the fused
        # kernel, built with ``gdn_warps`` warps; "torch", or no build that
        # passed the check below: the reference operations.
        self.gdn_backend = "triton" if use_triton else "torch"
        self.gdn_warps: Optional[int] = None
        # Warps of kernels/gdn_verify.py's kernels once prepare_speculation
        # has checked them (the decode kernel's count); None: a speculative
        # step's verify rows and commit take the reference operations.
        self.gdn_verify_warps: Optional[int] = None
        # The checked entries of gdn_verify_splits() (VerifySplit: most sequences,
        # columns) of the split kernels (empty: whole heads always): the
        # table of the cycles captured as CUDA graphs; gdn_verify_splits_eager,
        # gdn_verify_splits_eager()'s: the eager steps' table.
        self.gdn_verify_splits: tuple[VerifySplit, ...] = ()
        self.gdn_verify_splits_eager: tuple[VerifySplit, ...] = ()
        # True inside graph_verify_kernels(): speculative steps take
        # gdn_verify_splits rather than gdn_verify_splits_eager.
        self.graph_verify = False
        # "triton": the paged path's norms (and the residual adds before
        # them) are kernels/scaled_rmsnorm.py's on CUDA; "torch": operations.
        self.norm_backend = "triton" if use_triton else "torch"
        # "triton": the prefill sequences of a step go through
        # kernels/gdn_prefill.py, the delta rule's kernel built as
        # ``gdn_prefill_build`` (value columns a program, warps); "torch", or
        # no build that passed the check below: the chunked rule as PyTorch
        # operations, the sequences in groups (prefill_groups) or, with
        # ``gdn_prefill_together`` False, one at a time.
        self.gdn_prefill_backend = "triton" if use_triton else "torch"
        self.gdn_prefill_build: Optional[tuple[int, int]] = None
        self.gdn_prefill_together = True
        # GDN_PREFILL_TIERS' checked entries; empty: every step takes gdn_prefill_build.
        self.gdn_prefill_tiers: tuple[tuple[int, tuple[int, int]], ...] = ()
        # GDN_RULE_TIERS' checked entries: where the delta rule of a step goes
        # through kernels/gdn_rule.py's CUDA kernel instead; empty: nowhere.
        self.gdn_rule_tiers: tuple[tuple[int, Optional[tuple[int, int, int, int]]], ...] = ()
        # The chunked rule's build that passed the check at load
        # (GDN_CHUNK_CANDIDATES: "fla", or a kernels/gdn_chunk.py build), for
        # steps with gdn_chunk_min_tokens prompt tokens or more
        # (NANO_GDN_CHUNK); None: no step takes it.
        self.gdn_chunk_min_tokens: Optional[int] = gdn_chunk_min_tokens()
        self.gdn_chunk_build: Optional[Union[str, tuple[int, int, int, str, int]]] = None
        # "triton": the paged path's small steps are kernels where ``fused``
        # names them, each checked against its reference at load like the
        # Gated DeltaNet kernels: "attention" (kernels/gated_attention.py: an
        # attention layer's query and key norms, rotation and cache write in
        # one launch, its output gate in another) and "dense" (the BF16 rows
        # stacked under a 4-bit projection, kernels/dense_rows.py). "torch":
        # the reference operations.
        self.fuse_backend = "triton" if use_triton else "torch"
        self.fused: frozenset[str] = frozenset()
        self.attention_backend = attention_backend
        # The prefill attention kernel's launch settings: a dict, None (the
        # kernel's own) or "auto": ATTENTION_PREFILL_CONFIGS' entry for this
        # model once it is checked, at load or at the first prefill after the
        # backend is switched to the kernels.
        self.attention_prefill_config: Union[dict, str, None] = "auto"
        # The verify rows' block attention with speculative_block_launch's
        # settings (verify_block_launch): set by the engine before it runs or
        # captures any cycle.
        self.verify_launch_tuned = False
        self.linear_backend = linear_backend
        # "awq": the checkpoint's quantized linears are W4G32Weights (packed_weight_quant).
        self.weight_quant = resolved_quant
        self.lm_head_quant = "none"
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_codec = kv_codec()
        weights = group_packed(weights)
        if resolved_quant != "none" and device.type == "cuda":
            # Built before a CUDA graph can be captured; without it the 4-bit
            # weights are dequantized at every call.
            load_cuda_extension(W4G32_EXTENSION)
            if W4G32_CONFIG["large"]:  # the kernel of prefill-sized steps, where it is on
                load_cuda_extension(W4G32_LARGE_EXTENSION)
        self._validate(weights)
        self.embed_tokens = self._move(weights["model.embed_tokens.weight"])
        self.final_norm = self._scale(weights["model.norm.weight"])
        self.lm_head_weight = (
            self.embed_tokens if config.tie_word_embeddings and "lm_head.weight" not in weights
            else self._move(weights["lm_head.weight"])
        )
        # lm_head_quant "two_stage" (K5; what "auto" is where it can run,
        # resolve_lm_head_quant): kernels/two_stage_head.py's head in calls
        # of at most TWO_STAGE_MAX_ROWS rows once a ModelRunner has bound its
        # sampler's temperatures (bind_sampling); the bf16 head otherwise.
        # Its greedy tokens are the bf16 head's (the GEMV's).
        self.head2: Optional[TwoStageHead] = None
        self.head_temperature: Optional[torch.Tensor] = None
        if lm_head_quant == "two_stage":
            self.lm_head_quant = "two_stage"
            self.head2 = self._two_stage_head()
        counts = {LINEAR_ATTENTION: 0, FULL_ATTENTION: 0}
        self.layers: list[_LayerWeights] = []
        for layer_idx, kind in enumerate(config.layer_types):
            self.layers.append(self._layer(weights, layer_idx, kind, counts[kind]))
            counts[kind] += 1
        self.num_kv_layers = counts[FULL_ATTENTION]
        quantized = [w for w in self.linears() if isinstance(w, W4G32Weight)]
        if quantized and device.type == "cuda":
            # The kernel's counters, reserved before any CUDA graph is captured
            # (under the device its tensors name, which carries the index).
            w4a16_workspace(quantized[0].device, max(w.quantized_rows for w in quantized))
        # NANO_W4_PREFETCH: the products of prefill-sized steps in the order a
        # forward pass runs them (every layer's in_proj, out_proj, gate_up, down).
        self.w4_prefetch: Optional[W4G32Prefetch] = None
        if quantized and len(quantized) == len(self.linears()) and device.type == "cuda" and w4_prefetch_enabled():
            self.w4_prefetch = W4G32Prefetch(quantized, device)
        self.state_bytes_per_slot = HybridPagedCache.state_bytes_per_slot(config, self.dtype)
        rotary = config.rotary_dim
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, rotary, 2, dtype=torch.float32, device=device) / rotary)
        )
        self.inv_freq = inv_freq
        self.rope_cos, self.rope_sin = rope_cos_sin(
            inv_freq, max_model_len or config.max_position_embeddings, self.dtype
        )
        if use_triton and GDN_KERNEL_AVAILABLE and device.type == "cuda" and LINEAR_ATTENTION in config.layer_types:
            self.gdn_warps = verified_gdn_warps(config, self.dtype, device)
            self.gdn_prefill_build = verified_gdn_prefill_build(config, self.dtype, device)
            if self.gdn_prefill_build is not None:
                self.gdn_prefill_tiers = tuple(
                    (fewest, build) for fewest, build in GDN_PREFILL_TIERS
                    if verified_gdn_prefill_build(config, self.dtype, device, candidates=(build,)) == build
                )
                self.gdn_rule_tiers = tuple(
                    (fewest, build) for fewest, build in GDN_RULE_TIERS
                    if build is None or verified_gdn_rule_build(config, self.dtype, device, build)
                )
                if self.gdn_chunk_min_tokens is not None:
                    self.gdn_chunk_build = verified_gdn_chunk_build(config, self.dtype, device)
        if use_triton and GDN_KERNEL_AVAILABLE and device.type == "cuda":
            dense = {w.dense.shape for w in quantized if w.dense is not None}
            self.fused = verified_fusions(config, self.dtype, device, tuple(sorted(dense)))
        if attention_backend == "triton" and kv_cache_dtype == "auto":
            self._attention_prefill_launch()
        elif attention_backend == "triton" and ATTENTION_KERNEL_AVAILABLE and device.type == "cuda":
            if FULL_ATTENTION in config.layer_types:
                check_kv_pairs(config, self.dtype, device, self.kv_codec)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        dtype: str = "auto",
        device: str = "auto",
        use_triton: bool = True,
        attention_backend: str = "torch",
        max_model_len: Optional[int] = None,
        linear_backend: str = "torch",
        weight_quant: str = "none",
        kv_cache_dtype: str = "auto",
        lm_head_quant: str = "none",
    ) -> "NanoQwen35ForCausalLM":
        path = Path(model_path)
        if not path.is_dir():
            raise FileNotFoundError(f"nano-vLLM model path does not exist: {path}")
        config = Qwen35Config.from_pretrained(path)
        weights = load_text_weights(path)
        checkpoint_dtype = config.torch_dtype or next(
            (t.dtype for name, t in weights.items() if name.endswith("embed_tokens.weight")), None
        )
        return cls(
            config=config,
            weights=weights,
            device=resolve_device(device),
            dtype=torch_dtype_from_string(dtype, checkpoint_dtype),
            use_triton=use_triton,
            attention_backend=attention_backend,
            max_model_len=max_model_len,
            linear_backend=linear_backend,
            weight_quant=weight_quant,
            kv_cache_dtype=kv_cache_dtype,
            lm_head_quant=lm_head_quant,
        )

    # --- loading ----------------------------------------------------------

    def _move(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=self.device, dtype=self.dtype).contiguous()

    def _scale(self, weight: torch.Tensor) -> torch.Tensor:
        """A zero-centered norm's scale, 1 + weight, in fp32."""
        return (1.0 + weight.to(device=self.device, dtype=torch.float32)).contiguous()

    def _weight(self, *parts: torch.Tensor | PackedTensors) -> Linear:
        """Checkpoint weights stacked along their output rows, on the device.
        Quantized ones become one W4G32Weight: they come first, and rows the
        checkpoint keeps in full precision ride along as its dense rows."""
        packed = [part for part in parts if isinstance(part, PackedTensors)]
        dense = [part for part in parts if not isinstance(part, PackedTensors)]
        if not packed:
            return self._move(torch.cat(dense, dim=0))
        if any(isinstance(part, PackedTensors) for part in parts[len(packed) :]):
            raise NotImplementedError("a quantized projection stacked after a full-precision one")
        unpacked = [
            compressed_unpack(part.packed.to(self.device), part.scale.to(self.device), part.shape) for part in packed
        ]
        codes = torch.cat([codes for codes, _ in unpacked], dim=0)
        scales = torch.cat([scales for _, scales in unpacked], dim=0).to(self.dtype)
        if not w4g32_supported(*codes.shape):
            raise NotImplementedError(
                f"a quantized {codes.shape[0]} x {codes.shape[1]} projection does not fit kernels/w4a16_g32.py's layout"
            )
        return pack_w4g32(codes, scales, self._move(torch.cat(dense, dim=0)) if dense else None)

    def linears(self) -> list[Linear]:
        """Every layer's projections (the lm_head is not one of them)."""
        return [
            weight
            for layer in self.layers
            for weight in (layer.mixer.in_proj, layer.mixer.out_proj, layer.gate_up, layer.down)
        ]

    def _validate(self, weights: Dict[str, torch.Tensor]) -> None:
        required = ["model.embed_tokens.weight", "model.norm.weight"]
        if not self.config.tie_word_embeddings:
            required.append("lm_head.weight")
        for layer_idx, kind in enumerate(self.config.layer_types):
            prefix = f"model.layers.{layer_idx}."
            names = ["input_layernorm", "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
            if kind == LINEAR_ATTENTION:
                names += [
                    f"linear_attn.{n}" for n in
                    ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "conv1d", "norm")
                ]
                required += [prefix + "linear_attn.A_log", prefix + "linear_attn.dt_bias"]
            else:
                names += [f"self_attn.{n}" for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")]
            required += [prefix + name + ".weight" for name in names]
        missing = [name for name in required if name not in weights]
        if missing:
            raise ValueError(f"checkpoint is missing {len(missing)} tensors, e.g. {missing[:4]}")

    def _layer(self, weights: Dict[str, torch.Tensor], layer_idx: int, kind: str, index: int) -> _LayerWeights:
        config = self.config
        prefix = f"model.layers.{layer_idx}."

        def stacked(*names: str) -> Linear:
            return self._weight(*(weights[prefix + name + ".weight"] for name in names))

        if kind == LINEAR_ATTENTION:
            attn = "linear_attn."
            mixer = _MixerWeights(
                in_proj=stacked(attn + "in_proj_qkv", attn + "in_proj_z", attn + "in_proj_b", attn + "in_proj_a"),
                out_proj=stacked(attn + "out_proj"),
                conv=self._move(weights[prefix + attn + "conv1d.weight"].reshape(config.conv_dim, -1)),
                a_log=weights[prefix + attn + "A_log"].to(device=self.device, dtype=torch.float32),
                dt_bias=weights[prefix + attn + "dt_bias"].to(device=self.device, dtype=torch.float32),
                out_norm=self._move(weights[prefix + attn + "norm.weight"]),
            )
        else:
            attn = "self_attn."
            q_norm = self._scale(weights[prefix + attn + "q_norm.weight"])
            k_norm = self._scale(weights[prefix + attn + "k_norm.weight"])
            mixer = _MixerWeights(
                in_proj=stacked(attn + "q_proj", attn + "k_proj", attn + "v_proj"),
                out_proj=stacked(attn + "o_proj"),
                q_norm=q_norm,
                k_norm=k_norm,
                qk_norm=torch.stack((q_norm, k_norm)).contiguous(),
            )
        return _LayerWeights(
            kind=kind,
            index=index,
            input_norm=self._scale(weights[prefix + "input_layernorm.weight"]),
            mixer=mixer,
            post_norm=self._scale(weights[prefix + "post_attention_layernorm.weight"]),
            gate_up=stacked("mlp.gate_proj", "mlp.up_proj"),
            down=stacked("mlp.down_proj"),
        )

    # --- caches -----------------------------------------------------------

    def new_cache(self, batch_size: int, max_seq_len: int) -> Qwen35StaticCache:
        return Qwen35StaticCache(self.config, batch_size, max_seq_len, self.dtype, self.device)

    def warm_up_batches(self, max_seqs: int, max_tokens: Optional[int] = None) -> list[list[int]]:
        """Batches for ModelRunner.warm_up_eager on top of its own (query
        lengths: decode rows of one token, then prompts), whose prompt steps
        have one prompt of two tokens: a step of as many prompts as each
        delta rule build starts from (gdn_prefill_tiers, gdn_rule_tiers),
        and with the chunked rule on (gdn_chunk_min_tokens) a step of that
        many prompt tokens as one prompt and as two; each after no decode row
        and after one. At load those builds run only on the checks' batches;
        a variant those miss would compile in the first serving step that
        needs it, hundreds of milliseconds to seconds (run s16c, with the
        chunked rule from 1,024 tokens on). ``max_tokens``: the step budget."""
        budget =max_tokens if max_tokens is not None else float("inf")
        counts = sorted(
            {1} | {fewest for fewest, _ in self.gdn_prefill_tiers} | {fewest for fewest, _ in self.gdn_rule_tiers}
        )
        batches = []
        for rows in (0, 1):
            for count in counts:
                if rows + count <= max_seqs and rows + 2 * count <= budget:
                    batches.append([1] * rows + [2] * count)
        if self.gdn_chunk_build is not None and self.gdn_chunk_min_tokens is not None:
            tokens = max(self.gdn_chunk_min_tokens, 4)
            for rows in (0, 1):
                for count in (1, 2):
                    if rows + count <= max_seqs and rows + tokens <= budget:
                        batches.append([1] * rows + [tokens // count + (i < tokens % count) for i in range(count)])
        return batches

    def new_paged_cache(
        self, num_blocks: int, block_size: int, num_state_slots: int = 1, single_tensor: bool = False
    ) -> HybridPagedCache:
        """``single_tensor``: the KV as one tensor (PagedKVCache's), so state
        checkpoints can live in its blocks (HybridPagedCache)."""
        cache = HybridPagedCache(
            self.config, num_blocks, block_size, num_state_slots, self.dtype, self.device, self.kv_cache_dtype,
            single_tensor=single_tensor, kv_codec=self.kv_codec,
        )
        if self.device.type == "cuda" and self.gdn_prefill_backend == "triton" and self.gdn_prefill_build is not None:
            # State checkpoints inside a step's prompts are copied with
            # kernels/gdn_prefill.py's copy_slots, which no warm-up batch runs
            # (they take no snapshots): its kernel is built here, for this
            # pool and indices packed as prefill_waves packs them, by copying
            # slot 0 to the null slot (both zero). Run q4q: it compiled in the
            # first serving step that took a checkpoint.
            src, dst = _pack([[0], [cache.null_state_slot]], torch.long, True, self.device)
            copy_slots(cache.recurrent_states[0], src, dst)
        return cache

    # --- shared pieces ----------------------------------------------------

    def _linear(self, x: torch.Tensor, weight: Linear) -> torch.Tensor:
        if isinstance(weight, W4G32Weight):
            dense_kernel = weight.dense is not None and self.fuse_backend == "triton" and "dense" in self.fused
            if self.w4_prefetch is not None:
                return self.w4_prefetch.linear(x, weight, dense_kernel=dense_kernel)
            if dense_kernel:
                return w4g32_linear(x, weight, dense_kernel=True)
            return w4g32_linear(x, weight)
        return linear(x, weight, backend=self.linear_backend)

    def _norm(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return zero_centered_rms_norm(x, scale, self.config.rms_norm_eps)

    def _full_head(self, x: torch.Tensor) -> torch.Tensor:
        return self._linear(x, self.lm_head_weight)

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        """Logits of the paged path's rows [rows, hidden]: the two-stage head
        when it is on, bound and takes this many rows, else the bf16 head."""
        head = self.head2
        if head is not None and self.head_temperature is not None and 0 < x.shape[0] <= TWO_STAGE_MAX_ROWS:
            return head(x, self.head_temperature, self._full_head)
        return self._full_head(x)

    def bind_sampling(self, temperature: torch.Tensor) -> bool:
        """For ModelRunner: its sampler's per-row temperatures (float32 on the
        device, staged before each forward pass), from which the two-stage
        head tells the rows that need every logit. False (nothing bound)
        without a two-stage head."""
        if self.head2 is None:
            return False
        self.head_temperature = temperature
        return True

    def _two_stage_head(self) -> Optional[TwoStageHead]:
        """The two-stage head of lm_head, on CUDA checked against the bf16
        head (check_two_stage_head); None when it cannot match it."""
        if self.device.type != "cuda":
            return TwoStageHead(self.lm_head_weight)  # the reference path
        if self.linear_backend != "triton" or self.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                "lm_head_quant two_stage matches the Triton GEMV's head: it needs linear_backend triton and a "
                "bfloat16 or float16 model"
            )
        head = TwoStageHead(self.lm_head_weight)
        if head.split_k != 1:
            logger.warning(
                "nano-vLLM: the bf16 head's GEMV splits K %d ways on this GPU; the two-stage head is off", head.split_k
            )
            return None
        try:
            failure = check_two_stage_head(head, self._full_head)
        except Exception as exc:  # pragma: no cover - depends on CUDA/Triton
            failure = f"{type(exc).__name__}: {exc}"
        if failure is not None:
            logger.warning("nano-vLLM: the two-stage lm_head failed its check (%s); it is off", failure)
            return None
        logger.info(
            "nano-vLLM: two-stage lm_head checked against the bf16 head (%.2f GB more, up to %d rows)",
            head.nbytes() / 1e9, TWO_STAGE_MAX_ROWS,
        )
        return head

    def _mlp(self, x: torch.Tensor, layer: _LayerWeights) -> torch.Tensor:
        return self._mlp_normed(self._norm(x, layer.post_norm), layer)

    def _mlp_normed(self, x_norm: torch.Tensor, layer: _LayerWeights) -> torch.Tensor:
        gate_up = self._linear(x_norm, layer.gate_up)
        return self._linear(qwen_silu_and_mul(gate_up, self.use_triton), layer.down)

    def _paged_norm(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """:meth:`_norm` on the paged path: a kernel when ``norm_backend``
        asks for one (the same values up to the order of a sum)."""
        return scaled_rms_norm(x, scale, self.config.rms_norm_eps, use_triton=self.norm_backend == "triton")

    def _add_norm(
        self, delta: torch.Tensor, residual: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(norm(residual + delta), residual + delta): a sublayer's output
        joins the residual stream, and the sum is normalized for the next."""
        return add_scaled_rms_norm(
            delta, residual, scale, self.config.rms_norm_eps, use_triton=self.norm_backend == "triton"
        )

    def _gdn_split(
        self, proj: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """in_proj's output as (conv input, z, beta logits, decay logits)."""
        config = self.config
        heads = config.linear_num_value_heads
        return proj.split([config.conv_dim, config.value_dim, heads, heads], dim=-1)

    def _gdn_project(
        self, x_norm: torch.Tensor, mixer: _MixerWeights
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._gdn_split(self._linear(x_norm, mixer.in_proj))

    def _gdn_normed(self, out: torch.Tensor, z: torch.Tensor, mixer: _MixerWeights) -> torch.Tensor:
        """Delta-rule output [..., value heads, value head dim] (fp32) through
        the gated norm: out_proj's input [..., value dim]."""
        config = self.config
        lead = out.shape[:-2]
        z = z.reshape(*lead, config.linear_num_value_heads, config.linear_value_head_dim)
        normed = gated_rms_norm(out.to(self.dtype), z, mixer.out_norm, config.rms_norm_eps)
        return normed.reshape(*lead, config.value_dim)

    def _gdn_output(self, out: torch.Tensor, z: torch.Tensor, mixer: _MixerWeights) -> torch.Tensor:
        return self._linear(self._gdn_normed(out, z, mixer), mixer.out_proj)

    def _attention_inputs(
        self, x_norm: torch.Tensor, mixer: _MixerWeights, cos: torch.Tensor, sin: torch.Tensor, paged: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Queries [..., heads, head_dim] (normed, rotated), their gates
        [..., heads * head_dim], keys (normed, rotated) and values
        [..., kv heads, head_dim]; ``cos``/``sin`` broadcast over the heads.
        ``paged``: the per-head norms may be kernels (:meth:`_paged_norm`)."""
        norm = self._paged_norm if paged else self._norm
        config = self.config
        lead = x_norm.shape[:-1]
        q_size = config.num_attention_heads * config.head_dim
        kv_size = config.num_key_value_heads * config.head_dim
        query_gate, key, value = self._linear(x_norm, mixer.in_proj).split([2 * q_size, kv_size, kv_size], dim=-1)
        query, gate = query_gate.reshape(*lead, config.num_attention_heads, 2 * config.head_dim).chunk(2, dim=-1)
        query = apply_partial_rope(norm(query, mixer.q_norm), cos, sin)
        key = key.reshape(*lead, config.num_key_value_heads, config.head_dim)
        key = apply_partial_rope(norm(key, mixer.k_norm), cos, sin)
        value = value.reshape(*lead, config.num_key_value_heads, config.head_dim)
        return query, gate.reshape(*lead, q_size), key, value

    # --- static path ------------------------------------------------------

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, cache: Qwen35StaticCache, start_pos: int = 0) -> torch.Tensor:
        """Logits [batch, tokens, vocab] for tokens at ``start_pos`` onwards of
        every sequence of a static cache."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, tokens]")
        batch_size, seq_len = input_ids.shape
        if batch_size != cache.batch_size:
            raise ValueError("input batch size must match cache batch size")
        positions = torch.arange(start_pos, start_pos + seq_len, dtype=torch.long, device=self.device)
        x = self.embed_tokens[input_ids.to(self.device)]
        for layer in self.layers:
            x_norm = self._norm(x, layer.input_norm)
            if layer.kind == LINEAR_ATTENTION:
                x = x + self._gdn_static(layer, x_norm, cache, start_pos)
            else:
                x = x + self._attention_static(layer, x_norm, cache, positions)
            x = x + self._mlp(x, layer)
        return self._linear(self._norm(x, self.final_norm), self.lm_head_weight)

    def _gdn_static(
        self, layer: _LayerWeights, x_norm: torch.Tensor, cache: Qwen35StaticCache, start_pos: int
    ) -> torch.Tensor:
        mixer = layer.mixer
        seq_len = x_norm.shape[1]
        mixed, z, beta_logits, decay_logits = self._gdn_project(x_norm, mixer)
        if start_pos == 0:
            cache.conv[layer.index].zero_()
            cache.recurrent[layer.index].zero_()
        # [batch, conv_dim, state + tokens]: the convolution sees the state's
        # inputs before this call's.
        window = torch.cat((cache.conv[layer.index], mixed.transpose(1, 2).to(self.dtype)), dim=-1)
        cache.conv[layer.index].copy_(window[:, :, -cache.conv[layer.index].shape[-1] :])
        conv_out = F.silu(F.conv1d(window, mixer.conv.unsqueeze(1), groups=self.config.conv_dim))
        inputs = gdn_inputs(
            self.config, conv_out.transpose(1, 2), beta_logits, decay_logits, mixer.a_log, mixer.dt_bias
        )
        state = cache.recurrent[layer.index]
        if seq_len == 1 and start_pos > 0:
            out, state = gdn_step(*(x[:, 0] for x in inputs), state)
            out = out.unsqueeze(1)
        else:
            out, state = gdn_chunks(*inputs, state)
        cache.recurrent[layer.index].copy_(state)
        return self._gdn_output(out, z, mixer)

    def _attention_static(
        self, layer: _LayerWeights, x_norm: torch.Tensor, cache: Qwen35StaticCache, positions: torch.Tensor
    ) -> torch.Tensor:
        config = self.config
        batch_size, seq_len, _ = x_norm.shape
        cos = self.rope_cos[positions].unsqueeze(1)  # [tokens, 1, rotary]
        sin = self.rope_sin[positions].unsqueeze(1)
        query, gate, key, value = self._attention_inputs(x_norm, layer.mixer, cos, sin)
        cache.kv.update(layer.index, positions, key.transpose(1, 2), value.transpose(1, 2))
        full_key, full_value = cache.kv.read(layer.index, end_position=int(positions[-1]) + 1)
        repeats = config.num_attention_heads // config.num_key_value_heads
        if repeats > 1:
            full_key = full_key.repeat_interleave(repeats, dim=1)
            full_value = full_value.repeat_interleave(repeats, dim=1)
        attn = causal_attention(query.transpose(1, 2), full_key, full_value, query_positions=positions)
        attn = attn.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return self._linear(attn * torch.sigmoid(gate), layer.mixer.out_proj)

    # --- paged path -------------------------------------------------------

    @torch.inference_mode()
    def forward_batch(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: HybridPagedCache,
        metadata: BatchMetadata,
    ) -> torch.Tensor:
        """Forward over a packed scheduler batch; logits for the rows in
        ``metadata.logits_indices`` (all rows when it is None).

        Each sequence's Gated DeltaNet state is in the slot
        ``metadata.state_slots`` names (row i's slot i when it is None, for
        batches built by hand) and is advanced by this sequence's tokens: a
        batch must hold the tokens right after the ones the state has seen,
        or start at position 0, which clears the state first.
        ``metadata.state_snapshots`` copies a prefill sequence's states to
        other slots partway through its tokens (:func:`prefill_waves`).

        A speculative step's verify rows (``metadata.num_block_rows``
        sequences of ``block_len`` tokens, first in the batch) leave their
        states as they are: each token reads the states the tokens before it
        in its block would leave, and :meth:`commit_verify` advances the
        states by the accepted ones once the step has sampled.
        """
        return self._forward_batch(input_ids, positions, cache, metadata, None)

    @torch.inference_mode()
    def forward_batch_taps(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: HybridPagedCache,
        metadata: BatchMetadata,
        tap_layers: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`forward_batch` plus, for every token, the residual stream
        after each layer in ``tap_layers`` (transformers' ``hidden_states[layer
        + 1]``), concatenated in that order: [tokens, len(tap_layers) *
        hidden], what a DFlash drafter reads the target through (dflash.py)."""
        self.check_tap_layers(tap_layers)
        taps: dict[int, torch.Tensor] = {}
        logits = self._forward_batch(input_ids, positions, cache, metadata, taps)
        return logits, torch.cat([taps[layer] for layer in tap_layers], dim=-1)

    def check_tap_layers(self, tap_layers: tuple[int, ...]) -> None:
        """As NanoLlamaForCausalLM's: every layer but the last."""
        if not all(0 <= layer < len(self.layers) - 1 for layer in tap_layers):
            raise ValueError(
                f"tap layers {list(tap_layers)} must be before the last of {len(self.layers)} layers"
            )

    def extend_rope_table(self, num_positions: int) -> None:
        """Make the RoPE table cover ``num_positions`` (speculative decoding
        verifies up to a block of tokens past max_model_len)."""
        if num_positions > self.rope_cos.shape[0]:
            self.rope_cos, self.rope_sin = rope_cos_sin(self.inv_freq, num_positions, self.dtype)

    def _forward_batch(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: HybridPagedCache,
        metadata: BatchMetadata,
        taps: Optional[dict[int, torch.Tensor]],
    ) -> torch.Tensor:
        slots = metadata.state_slots
        if slots is None:
            if metadata.num_seqs > cache.num_state_slots:
                raise ValueError("a batch without state slots needs one slot per sequence")
            slots = torch.arange(metadata.num_seqs, dtype=torch.long, device=self.device)
        # The sequences after the decode rows (or the verify rows) carry
        # several tokens each: as the kernels take them, or in groups for the
        # chunked rule.
        first = metadata.num_block_rows or metadata.num_decode_rows
        # Sequences whose first token here is position 0 start from no state.
        # The decode kernel reads the positions itself: a step of decode rows
        # only does not need the flags.
        fresh = None
        if first < metadata.num_seqs or not (self.gdn_backend == "triton" and self.gdn_warps is not None):
            fresh = positions[metadata.cu_seqlens_q[:-1].long()] == 0
        prefill, groups, waves = None, [], None
        # Each prefill sequence's first position here, for the chunked rule's phases.
        starts_at = None
        if self.gdn_chunk_build is not None:
            starts_at = [
                metadata.context_lens_host[seq] - metadata.query_lens[seq] for seq in range(first, metadata.num_seqs)
            ]
        if first < metadata.num_seqs:
            if self.gdn_prefill_backend == "triton" and self.gdn_prefill_build is not None:
                prefill = prefill_rows(metadata.query_lens, first, slots, fresh, self.device, positions=starts_at)
            else:
                groups = prefill_groups(metadata.query_lens, first, self.device, together=self.gdn_prefill_together)
        if metadata.state_snapshots:
            # State checkpoints taken partway through this step's prompts
            # (state_pool.py): the Gated DeltaNet layers stop there to copy.
            starts_here = [
                metadata.context_lens_host[seq] == metadata.query_lens[seq]
                for seq in range(first, metadata.num_seqs)
            ]
            waves = prefill_waves(
                metadata.query_lens, first, slots, starts_here, metadata.state_snapshots, self.device,
                grouped=prefill is None, together=self.gdn_prefill_together, positions=starts_at,
                lead=metadata.num_block_rows * metadata.block_len if metadata.num_block_rows else first,
            )
        # What every Gated DeltaNet layer of the step passes the prefill
        # kernels, worked out once, with the buffers the layers share.
        prefill_kwargs = None
        if prefill is not None:
            lead = metadata.num_block_rows * metadata.block_len if metadata.num_block_rows else first
            prefill_kwargs = self._gdn_prefill_kwargs(prefill, waves, input_ids.shape[0] - lead)
        # The attention kernels read the tables at the tokens' positions themselves.
        rope = None
        if not (self.fuse_backend == "triton" and "attention" in self.fused):
            rope = (self.rope_cos[positions].unsqueeze(1), self.rope_sin[positions].unsqueeze(1))
        if metadata.num_block_rows:
            # Each Gated DeltaNet layer keeps its verify rows' convolution
            # inputs and gate logits here for commit_verify, after the step.
            verify_tokens = metadata.num_block_rows * metadata.block_len
            cache.verify_inputs = torch.empty(
                len(self.config.linear_layers), verify_tokens,
                self.config.conv_dim + 2 * self.config.linear_num_value_heads,
                dtype=self.dtype, device=self.device,
            )
        x = self.embed_tokens[input_ids]
        # Every sublayer's output joins the residual stream and the sum is
        # normalized for the next sublayer (the last one for the head) in one
        # step: with the kernels, one launch for the add and the norm.
        x_norm = self._paged_norm(x, self.layers[0].input_norm)
        for index, layer in enumerate(self.layers):
            if layer.kind == LINEAR_ATTENTION:
                mixed = self._gdn_paged(
                    layer, x_norm, cache, metadata, slots, fresh, positions, groups, prefill, waves, prefill_kwargs
                )
            else:
                mixed = self._attention_paged(layer, x_norm, cache, metadata, positions, rope)
            x_norm, x = self._add_norm(mixed, x, layer.post_norm)
            last = index + 1 == len(self.layers)
            next_scale = self.final_norm if last else self.layers[index + 1].input_norm
            x_norm, x = self._add_norm(self._mlp_normed(x_norm, layer), x, next_scale)
            if taps is not None:
                taps[index] = x  # the stream after this layer
        # A step of one token per sequence has a row of logits per row.
        if metadata.logits_indices is not None and not metadata.decode_only:
            x_norm = x_norm[metadata.logits_indices]
        return self._head(x_norm)

    def _gdn_paged(
        self,
        layer: _LayerWeights,
        x_norm: torch.Tensor,
        cache: HybridPagedCache,
        metadata: BatchMetadata,
        slots: torch.Tensor,
        fresh: torch.Tensor,
        positions: torch.Tensor,
        groups: list[PrefillGroup],
        prefill: Optional[PrefillRows],
        waves: Optional[PrefillSnapshots] = None,
        prefill_kwargs: Optional[dict] = None,
    ) -> torch.Tensor:
        """``prefill_kwargs``: :meth:`_gdn_prefill_kwargs` of the step, which
        its layers share (default: worked out here, for this call alone)."""
        config, mixer = self.config, layer.mixer
        conv_states = cache.conv_states[layer.index]
        recurrent_states = cache.recurrent_states[layer.index]
        proj = self._linear(x_norm, mixer.in_proj)
        rows = metadata.num_decode_rows  # one token each, so token i is row i
        # The tokens before the prefill rows: the decode rows', or a
        # speculative step's verify rows' (then there are no decode rows).
        lead = rows
        verify_normed = None
        if metadata.num_block_rows:
            lead = metadata.num_block_rows * metadata.block_len
            verify_normed = self._gdn_verify(layer, proj[:lead], cache, slots[: metadata.num_block_rows])
            if lead == proj.shape[0]:
                return self._linear(verify_normed, mixer.out_proj)
        fused = rows > 0 and self.gdn_backend == "triton" and self.gdn_warps is not None
        if fused:
            # The decode rows from in_proj to out_proj in one launch.
            decode_normed = gdn_decode(
                proj[:rows], conv_states, recurrent_states, slots[:rows], positions[:rows], mixer.conv,
                mixer.a_log, mixer.dt_bias, mixer.out_norm, config.rms_norm_eps, num_warps=self.gdn_warps,
            )
            if rows == proj.shape[0]:
                return self._linear(decode_normed, mixer.out_proj)
        if groups or (rows and not fused) or prefill is None:
            # The parts the reference operations below take (the kernels read proj).
            mixed, z, beta_logits, decay_logits = self._gdn_split(proj)
        # Where the reference operations write, fp32 before the output norm.
        out = None
        if groups or (rows and not fused):
            out = torch.empty(
                x_norm.shape[0], config.linear_num_value_heads, config.linear_value_head_dim,
                dtype=torch.float32, device=self.device,
            )
        if rows and not fused:
            # The whole group in one step of the recurrence.
            keep = ~fresh[:rows]
            row_slots = slots[:rows]
            window = torch.cat(
                (conv_states[row_slots] * keep[:, None, None], mixed[:rows].to(self.dtype).unsqueeze(-1)), dim=-1
            )
            conv_states.index_copy_(0, row_slots, window[:, :, 1:])
            conv_out = F.silu((window * mixer.conv).sum(dim=-1))
            query, key, value, beta, g = gdn_inputs(
                config, conv_out, beta_logits[:rows], decay_logits[:rows], mixer.a_log, mixer.dt_bias
            )
            # A fresh row's old state decays to nothing (megabytes a row: not
            # worth a pass of their own to clear).
            g = g.masked_fill(fresh[:rows, None], float("-inf"))
            out[:rows], state = gdn_step(query, key, value, beta, g, recurrent_states[row_slots])
            recurrent_states.index_copy_(0, row_slots, state)
        if waves is None:
            for group in groups:
                gdn_prefill_group(
                    config, group, proj, conv_states, recurrent_states, slots, fresh, mixer.conv, mixer.a_log,
                    mixer.dt_bias, out,
                )
        elif groups:
            # Wave by wave, both states copied where a wave ends at a snapshot.
            for wave in waves.waves:
                for group in wave.groups:
                    gdn_prefill_group(
                        config, group, proj, conv_states, recurrent_states, wave.slots, wave.keep == 0,
                        mixer.conv, mixer.a_log, mixer.dt_bias, out,
                    )
                if wave.copy_src is not None:
                    for states in (recurrent_states, conv_states):
                        states.index_copy_(0, wave.copy_dst, states.index_select(0, wave.copy_src))
        if not fused and prefill is None and verify_normed is None:
            return self._gdn_output(out, z, mixer)
        # out_proj's input, each part from the kernel or the operations that
        # made it; one buffer for the step's layers when the kernels write it
        # (every row each layer, before that layer's out_proj reads it).
        if prefill is not None and prefill_kwargs is None:
            prefill_kwargs = self._gdn_prefill_kwargs(prefill, waves, proj.shape[0] - lead)
        buffers = None if prefill_kwargs is None else prefill_kwargs["buffers"]
        normed = None if buffers is None else buffers.get("normed")
        if normed is None:
            normed = torch.empty(proj.shape[0], config.value_dim, dtype=proj.dtype, device=self.device)
            if buffers is not None:
                buffers["normed"] = normed
        if verify_normed is not None:
            normed[:lead] = verify_normed
        elif fused:
            normed[:rows] = decode_normed
        elif rows:
            normed[:rows] = self._gdn_normed(out[:rows], z[:rows], mixer)
        if prefill is not None:
            gdn_prefill(
                proj[lead:], conv_states, recurrent_states, prefill.token_seqs, prefill.starts, prefill.lens,
                prefill.slots, prefill.keep, mixer.conv, mixer.a_log, mixer.dt_bias, mixer.out_norm,
                config.rms_norm_eps, out=normed[lead:], **prefill_kwargs,
            )
            # The step's other layers pass the same arguments but their own tensors.
            prefill_kwargs["checked"] = True
        elif groups:
            normed[lead:] = self._gdn_normed(out[lead:], z[lead:], mixer)
        return self._linear(normed, mixer.out_proj)

    def _gdn_prefill_kwargs(
        self, prefill: PrefillRows, waves: Optional[PrefillSnapshots], prompt_tokens: int
    ) -> dict:
        """gdn_prefill's keyword arguments for the Gated DeltaNet layers of a
        step with ``prefill`` rows (``prompt_tokens`` of them): the delta
        rule's build by the step's sequences (GDN_PREFILL_TIERS,
        GDN_RULE_TIERS), the chunked rule from gdn_chunk_min_tokens, the
        snapshots, and the buffers the layers share."""
        sequences = prefill.lens.shape[0]
        block_v, num_warps = self.gdn_prefill_build
        for fewest, build in self.gdn_prefill_tiers:
            if sequences >= fewest:
                block_v, num_warps = build
        rule = None
        for fewest, build in self.gdn_rule_tiers:
            if sequences >= fewest:
                rule = build
        kwargs: dict = {"block_v": block_v, "num_warps": num_warps, "buffers": {}}
        if (
            self.gdn_chunk_build is not None and prefill.phases is not None
            and prompt_tokens >= self.gdn_chunk_min_tokens
        ):
            kwargs.update(
                chunk=self.gdn_chunk_build, phases=prefill.phases, max_chunks=prefill.max_chunks,
                fla_plan=prefill.fla_plan,
            )
        elif rule is not None:
            kwargs["rule"] = rule
        if waves is not None:
            kwargs["snapshots"] = waves
        return kwargs

    def prepare_speculation(self) -> None:
        """Before a speculative step can run (the model runner calls this
        when it has a proposer): check kernels/gdn_verify.py's kernels at
        this model's sizes, once per process, with the decode kernel's warps;
        the verify rows and commits take them when they pass. The same for
        each entry of gdn_verify_splits() and gdn_verify_splits_eager(); one
        that fails is left out."""
        if self.gdn_backend == "triton" and self.gdn_warps is not None and self.device.type == "cuda":
            if verified_gdn_verify(self.config, self.dtype, self.device, self.gdn_warps):
                self.gdn_verify_warps = self.gdn_warps

                def checked(table: tuple[VerifySplit, ...]) -> tuple[VerifySplit, ...]:
                    return tuple(
                        entry for entry in table
                        if verified_gdn_verify(
                            self.config, self.dtype, self.device, entry.warps or self.gdn_warps, entry.columns,
                            entry.chunk, entry.prep,
                        )
                    )

                self.gdn_verify_splits = checked(gdn_verify_splits())
                self.gdn_verify_splits_eager = checked(gdn_verify_splits_eager())

    @contextlib.contextmanager
    def graph_verify_kernels(self) -> Iterator[None]:
        """Inside, speculative steps take gdn_verify_splits' verify and
        commit kernels rather than gdn_verify_splits_eager's: the model runner
        captures the speculative cycles in here, and the eager run before
        each capture compiles them. Run q4s: the prep kernels' two more
        launches a call cost an eager step host time, a graph's replay none."""
        previous, self.graph_verify = self.graph_verify, True
        try:
            yield
        finally:
            self.graph_verify = previous

    def gdn_verify_split(self, sequences: int, block: int, graph: Optional[bool] = None) -> dict:
        """The verify and commit kernels' arguments for a step of
        ``sequences`` blocks of ``block`` tokens: num_warps, split (value
        columns a program, 0: whole heads), chunk and prep, from the first
        entry that holds them (past every entry: the whole-head kernels) of
        gdn_verify_splits when ``graph`` (by default: inside
        graph_verify_kernels()), else of gdn_verify_splits_eager."""
        graph = self.graph_verify if graph is None else graph
        table = self.gdn_verify_splits if graph else self.gdn_verify_splits_eager
        entry = next((entry for entry in table if sequences <= entry.rows and block >= entry.min_block), None)
        if entry is None:
            return {"num_warps": self.gdn_verify_warps, "split": 0, "chunk": False, "prep": False}
        return {
            "num_warps": entry.warps or self.gdn_verify_warps, "split": entry.columns, "chunk": entry.chunk,
            "prep": entry.prep,
        }

    def _gdn_verify(
        self, layer: _LayerWeights, proj: torch.Tensor, cache: HybridPagedCache, slots: torch.Tensor
    ) -> torch.Tensor:
        """A Gated DeltaNet layer over a speculative step's verify rows
        (``proj``: in_proj's output for them, ``slots``: their sequences'
        state slots), leaving the states as they are: out_proj's input for
        those rows. Their convolution inputs and gate logits go to
        ``cache.verify_inputs`` for :meth:`commit_verify`."""
        config, mixer = self.config, layer.mixer
        saved = cache.verify_inputs[layer.index]
        if self.gdn_verify_warps is not None:
            return gdn_verify(
                proj, cache.conv_states[layer.index], cache.recurrent_states[layer.index], slots, mixer.conv,
                mixer.a_log, mixer.dt_bias, mixer.out_norm, config.rms_norm_eps, saved,
                **self.gdn_verify_split(slots.shape[0], proj.shape[0] // max(slots.shape[0], 1)),
            )
        saved[:, : config.conv_dim].copy_(proj[:, : config.conv_dim])
        saved[:, config.conv_dim :].copy_(proj[:, config.conv_dim + config.value_dim :])
        out = gdn_verify_reference(
            config, proj, cache.conv_states[layer.index], cache.recurrent_states[layer.index], slots,
            mixer.conv, mixer.a_log, mixer.dt_bias,
        )
        z = proj[:, config.conv_dim : config.conv_dim + config.value_dim]
        return self._gdn_normed(out, z, mixer)

    @torch.inference_mode()
    def commit_verify(self, cache: HybridPagedCache, slots: torch.Tensor, counts: torch.Tensor) -> None:
        """After a speculative step whose verify rows were the sequences in
        state slots ``slots`` [n]: advance each one's states by its first
        ``counts`` [n] tokens (its anchor and accepted drafts), from the
        inputs the verify pass left in ``cache.verify_inputs``. Nothing here
        depends on the counts' values, so it goes in the cycle's CUDA graph."""
        kernel_args = self.gdn_verify_split(slots.shape[0], cache.verify_inputs.shape[1] // max(slots.shape[0], 1))
        for layer in self.layers:
            if layer.kind != LINEAR_ATTENTION:
                continue
            mixer = layer.mixer
            if self.gdn_verify_warps is not None:
                gdn_commit(
                    cache.verify_inputs[layer.index], counts, cache.conv_states[layer.index],
                    cache.recurrent_states[layer.index], slots, mixer.conv, mixer.a_log, mixer.dt_bias,
                    **kernel_args,
                )
                continue
            gdn_commit_reference(
                self.config, cache.verify_inputs[layer.index], counts, cache.conv_states[layer.index],
                cache.recurrent_states[layer.index], slots, mixer.conv, mixer.a_log, mixer.dt_bias,
            )

    def _attention_paged(
        self,
        layer: _LayerWeights,
        x_norm: torch.Tensor,
        cache: HybridPagedCache,
        metadata: BatchMetadata,
        positions: torch.Tensor,
        rope: Optional[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """``rope``: the tables' rows at ``positions`` for the reference
        operations; None takes the layer through kernels/gated_attention.py."""
        if rope is None:
            config, mixer = self.config, layer.mixer
            keys, values = cache.keys[layer.index], cache.values[layer.index]
            proj = self._linear(x_norm, mixer.in_proj)
            if cache.quantized:
                query = qk_norm_rope_pairs(
                    proj, mixer.qk_norm, self.rope_cos, self.rope_sin, positions, metadata.slot_mapping, keys, values,
                    cache.key_scales[layer.index], cache.value_scales[layer.index], config.num_attention_heads,
                    config.rms_norm_eps, cache.kv_codec, use_triton=True,
                )
            else:
                query = qk_norm_rope(
                    proj, mixer.qk_norm, self.rope_cos, self.rope_sin, positions, metadata.slot_mapping, keys, values,
                    config.num_attention_heads, config.rms_norm_eps, use_triton=True,
                )
            attn = self._cache_attention(query, cache, layer.index, metadata)
            return self._linear(sigmoid_gate(attn, proj, use_triton=True), mixer.out_proj)
        query, gate, key, value = self._attention_inputs(x_norm, layer.mixer, *rope, paged=True)
        cache.update(layer.index, metadata.slot_mapping, key, value)
        attn = self._cache_attention(query.contiguous(), cache, layer.index, metadata)
        return self._linear(attn.reshape(attn.shape[0], -1) * torch.sigmoid(gate), layer.mixer.out_proj)

    def _cache_attention(
        self, query: torch.Tensor, cache: HybridPagedCache, index: int, metadata: BatchMetadata
    ) -> torch.Tensor:
        """The attention of a batch's rows over attention layer ``index``'s KV."""
        if cache.quantized:
            return self._pairs_attention(query, cache, index, metadata)
        return self._paged_attention(query, cache.keys[index], cache.values[index], metadata)

    def _pairs_attention(
        self, query: torch.Tensor, cache: HybridPagedCache, index: int, metadata: BatchMetadata
    ) -> torch.Tensor:
        """:meth:`_paged_attention` over an 8-bit cache (kernels/kv_pairs.py,
        with its own launch tables)."""
        scale = 1.0 / math.sqrt(self.config.head_dim)
        kv = (cache.keys[index], cache.values[index], cache.key_scales[index], cache.value_scales[index])
        how = {"codec": cache.kv_codec, "use_triton": self.attention_backend == "triton"}
        verify = metadata.num_block_rows
        # The sequences before the prompts' (verify rows or decode rows) and their rows.
        lead = verify or metadata.num_decode_rows
        first = verify * metadata.block_len if verify else lead
        if lead == 0:
            return paged_prefill_attention_pairs(
                query, *kv, metadata.block_tables, metadata.cu_seqlens_q, metadata.context_lens, metadata.query_lens,
                metadata.context_lens_host, scale, **how,
            )
        out = torch.empty_like(query)
        tables, lens = metadata.block_tables[:lead], metadata.context_lens[:lead]
        if verify:
            paged_block_attention_pairs(
                query[:first], *kv, tables, lens, metadata.block_len, scale, out=out[:first], **how
            )
        else:
            paged_decode_attention_pairs(query[:first], *kv, tables, lens, scale, out=out[:first], **how)
        if lead < metadata.num_seqs:
            paged_prefill_attention_pairs(
                query[first:], *kv, metadata.prefill_block_tables, metadata.prefill_cu_seqlens_q,
                metadata.prefill_context_lens, metadata.query_lens[lead:], metadata.context_lens_host[lead:], scale,
                out=out[first:], **how,
            )
        return out

    def _attention_prefill_launch(self) -> Optional[dict]:
        if self.attention_prefill_config == "auto":
            self.attention_prefill_config = (
                verified_attention_prefill_config(self.config, self.dtype, self.device)
                if ATTENTION_KERNEL_AVAILABLE else None
            )
        return self.attention_prefill_config

    def _paged_attention(
        self, query: torch.Tensor, key_cache: torch.Tensor, value_cache: torch.Tensor, metadata: BatchMetadata
    ) -> torch.Tensor:
        """Decode rows (one token each, first in the batch) through the decode
        kernel, the rows after them through the varlen prefill kernel; a
        speculative step's verify rows (first instead) through the block
        kernel, causally within each block."""
        scale = 1.0 / math.sqrt(self.config.head_dim)
        use_triton = self.attention_backend == "triton"
        launch = self._attention_prefill_launch() if use_triton and not metadata.decode_only else None
        verify = metadata.num_block_rows
        if verify:
            tokens = verify * metadata.block_len
            out = torch.empty_like(query)
            block_launch = None
            if use_triton and query.is_cuda and self.config.head_dim > BLOCK_ATTENTION_WIDE_HEAD:
                block_launch = verify_block_launch(verify, *launch_env(query), tuned=self.verify_launch_tuned)
            paged_block_attention(
                query[:tokens], key_cache, value_cache, metadata.block_tables[:verify],
                metadata.context_lens[:verify], None, metadata.block_len, scale, causal=True,
                use_triton=use_triton, out=out[:tokens], config=block_launch,
            )
            if verify < metadata.num_seqs:
                paged_prefill_attention(
                    query[tokens:], key_cache, value_cache, metadata.prefill_block_tables,
                    metadata.prefill_cu_seqlens_q, metadata.prefill_context_lens, metadata.query_lens[verify:],
                    metadata.context_lens_host[verify:], scale, use_triton=use_triton, out=out[tokens:],
                    config=launch,
                )
            return out
        rows = metadata.num_decode_rows
        if metadata.decode_only:
            return paged_decode_attention(
                query, key_cache, value_cache, metadata.block_tables, metadata.context_lens, scale,
                use_triton=use_triton,
            )
        if rows == 0:
            return paged_prefill_attention(
                query, key_cache, value_cache, metadata.block_tables, metadata.cu_seqlens_q,
                metadata.context_lens, metadata.query_lens, metadata.context_lens_host, scale,
                use_triton=use_triton, config=launch,
            )
        out = torch.empty_like(query)
        paged_decode_attention(
            query[:rows], key_cache, value_cache, metadata.block_tables[:rows], metadata.context_lens[:rows],
            scale, use_triton=use_triton, out=out[:rows],
        )
        paged_prefill_attention(
            query[rows:], key_cache, value_cache, metadata.prefill_block_tables,
            metadata.prefill_cu_seqlens_q, metadata.prefill_context_lens, metadata.query_lens[rows:],
            metadata.context_lens_host[rows:], scale, use_triton=use_triton, out=out[rows:],
            config=launch,
        )
        return out

    @torch.inference_mode()
    def forward_paged(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: HybridPagedCache,
        slot_mapping: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        query_lens: list[int],
        is_prefill: bool,
        state_slots: Optional[list[int]] = None,
    ) -> torch.Tensor:
        """Per-row logits for a batch given as tensors, for tests and scripts
        that build batches by hand (as NanoLlamaForCausalLM.forward_paged)."""
        tables = [[int(block) for block in row if int(block) >= 0] for row in block_tables.tolist()]
        input_ids_t, positions_t, metadata = build_batch(
            input_ids=input_ids.tolist(),
            positions=positions.tolist(),
            slots=slot_mapping.tolist(),
            block_tables=tables,
            context_lens=context_lens.tolist(),
            query_lens=list(query_lens),
            is_prefill=is_prefill,
            null_block=cache.null_block,
            num_slots=cache.total_slots,
            device=self.device,
            all_logits=True,
            state_slots=state_slots,
        )
        return self.forward_batch(input_ids_t, positions_t, cache, metadata)
