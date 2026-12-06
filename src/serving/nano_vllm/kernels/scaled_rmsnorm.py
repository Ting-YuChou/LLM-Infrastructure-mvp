"""RMSNorm with an fp32 scale, alone and fused with the residual add (Qwen3.5).

Qwen3.5's norms are zero-centered: the scale is 1 + weight, kept in fp32, and
the normalized value is multiplied by it in fp32 and rounded to the model
dtype once (rmsnorm.py's kernels are Llama's: they round the normalized value
first and multiply by a weight of the model dtype). As PyTorch operations a
norm is eight launches; a decoder layer has two of them and two residual adds.

- :func:`scaled_rms_norm`: rows [..., D], or the heads of rows [..., H, D]
  (the attention's per-head query and key norms), read where they lie in a
  larger projection output.
- :func:`add_scaled_rms_norm`: the residual add and the next norm in one pass,
  as rmsnorm.py's fused_add_rms_norm does for Llama.

Both give the reference's values up to the order of the sum of squares.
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

MAX_COLS = 8192


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton

    @triton.jit
    def _scaled_rms_norm_kernel(
        x_ptr, scale_ptr, y_ptr, stride_row, stride_group, n_groups, n_cols, eps, BLOCK: tl.constexpr
    ):
        """Program (row, group): the vector at x + row * stride_row + group *
        stride_group, written to y[row, group] (y is contiguous)."""
        row = tl.program_id(0).to(tl.int64)
        group = tl.program_id(1)
        offsets = tl.arange(0, BLOCK)
        mask = offsets < n_cols
        x = tl.load(x_ptr + row * stride_row + group * stride_group + offsets, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + offsets, mask=mask, other=0.0)
        var = tl.sum(x * x, axis=0) / n_cols
        out = x * tl.rsqrt(var + eps) * scale
        tl.store(y_ptr + (row * n_groups + group) * n_cols + offsets, out.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _add_scaled_rms_norm_kernel(
        x_ptr, residual_ptr, scale_ptr, y_ptr, residual_out_ptr, stride_x, stride_residual, n_cols, eps,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offsets = tl.arange(0, BLOCK)
        mask = offsets < n_cols
        x = tl.load(x_ptr + row * stride_x + offsets, mask=mask, other=0.0).to(tl.float32)
        residual = tl.load(residual_ptr + row * stride_residual + offsets, mask=mask, other=0.0).to(tl.float32)
        out_type = residual_out_ptr.dtype.element_ty
        # The sum is rounded to the model dtype first (it is the next
        # residual), and the norm is taken of the rounded value.
        total = (x + residual).to(out_type)
        tl.store(residual_out_ptr + row * n_cols + offsets, total, mask=mask)
        total = total.to(tl.float32)
        scale = tl.load(scale_ptr + offsets, mask=mask, other=0.0)
        var = tl.sum(total * total, axis=0) / n_cols
        out = total * tl.rsqrt(var + eps) * scale
        tl.store(y_ptr + row * n_cols + offsets, out.to(out_type), mask=mask)

    _SCALED_RMS_NORM = CachedLaunch(_scaled_rms_norm_kernel)
    _ADD_SCALED_RMS_NORM = CachedLaunch(_add_scaled_rms_norm_kernel)


def scaled_rms_norm_reference(x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """x / rms(x) * scale over the last dimension: normalized and scaled in
    fp32, then cast to x's dtype (transformers' Qwen3_5RMSNorm with
    ``scale`` = 1 + weight)."""
    x_fp32 = x.float()
    normalized = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normalized * scale).to(dtype=x.dtype)


def add_scaled_rms_norm_reference(
    x: torch.Tensor, residual: torch.Tensor, scale: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    residual = residual + x
    return scaled_rms_norm_reference(residual, scale, eps), residual


def scaled_rms_norm_available(x: torch.Tensor) -> bool:
    """True when the kernels can take this tensor: Triton, CUDA, a width they
    hold in one program."""
    return TRITON_AVAILABLE and x.is_cuda and x.shape[-1] <= MAX_COLS


def scaled_rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float, use_triton: bool = False) -> torch.Tensor:
    """RMSNorm of the last dimension of ``x`` [rows, D] or [rows, groups, D]
    times ``scale`` [D] (fp32); a new contiguous tensor of x's shape and
    dtype. ``x`` may be a view into a wider tensor (a slice of a projection's
    output, reshaped to heads) as long as its last dimension is contiguous."""
    if not (use_triton and scaled_rms_norm_available(x)):
        return scaled_rms_norm_reference(x, scale, eps)
    if x.ndim not in (2, 3) or x.stride(-1) != 1:
        raise ValueError("x must be [rows, D] or [rows, groups, D] with a contiguous last dimension")
    cols = x.shape[-1]
    if scale.shape != (cols,) or scale.dtype != torch.float32 or not scale.is_contiguous():
        raise ValueError("scale must be a contiguous fp32 vector as long as x's last dimension")
    groups = x.shape[1] if x.ndim == 3 else 1
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.shape[0] == 0:
        return out
    _SCALED_RMS_NORM(
        (x.shape[0], groups), x, scale, out, x.stride(0), x.stride(1) if x.ndim == 3 else 0, groups, cols, eps,
        pow2(cols),
    )
    return out


def add_scaled_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, scale: torch.Tensor, eps: float, use_triton: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """(norm(residual + x) * scale, residual + x) for rows [rows, D] in one
    pass; inputs are not modified. ``scale`` [D] is fp32."""
    if not (use_triton and scaled_rms_norm_available(x)):
        return add_scaled_rms_norm_reference(x, residual, scale, eps)
    if x.ndim != 2 or x.shape != residual.shape or x.dtype != residual.dtype:
        raise ValueError("x and residual must be [rows, D] of one dtype")
    if x.stride(1) != 1 or residual.stride(1) != 1:
        raise ValueError("the rows of x and residual must be contiguous")
    cols = x.shape[1]
    if scale.shape != (cols,) or scale.dtype != torch.float32 or not scale.is_contiguous():
        raise ValueError("scale must be a contiguous fp32 vector as long as a row")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    total = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.shape[0]:
        _ADD_SCALED_RMS_NORM(
            (x.shape[0],), x, residual, scale, out, total, x.stride(0), residual.stride(0), cols, eps, pow2(cols)
        )
    return out, total
