"""A few dense output rows of a wide projection, written where they belong (Qwen3.5).

A W4A16 checkpoint keeps a Gated DeltaNet layer's two gate projections
(in_proj_b and in_proj_a: 64 rows of 4096 for the 9B model) in BF16 next to
the 4-bit rows they are stacked with (kernels/w4a16_g32.py). Through cuBLAS
they are two kernels and a copy into the stacked output, 24 times a decode
step. :func:`dense_rows` is one launch that writes them into that output.

The products are summed in fp32 and rounded once, like cuBLAS's, in another
order: the values differ from F.linear's in the last bit at times.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:  # pragma: no cover - exercised only in CUDA/Triton environments
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover - default on CPU-only hosts
    triton = None
    tl = None
    TRITON_AVAILABLE = False

# Outputs a program computes and the inputs it takes at a time: a
# [BLOCK_N, BLOCK_K] tile of the weight in registers. The whole of a 4096-wide
# row at once and one output a program, two from WIDE_ROWS rows: the work is
# small, so it has to be spread over many programs to finish in one launch's
# time. A100, the 9B model's 64 rows of 4096, us a launch in a CUDA graph (run
# k8e), cuBLAS and its copy / 1 x 4096 / 2 x 4096 / 16 x 512: 6.7 / 3.2 / 3.8 /
# 11.5 at one row, 8.8 / 5.3 / 5.1 / 9.8 at 16, 10.2 / 8.8 / 8.1 / 12.2 at 32.
BLOCK_N = 1
BLOCK_N_WIDE = 2
WIDE_ROWS = 16
BLOCK_K = 4096
# Past this many rows cuBLAS's GEMM is the faster one (a program per row and
# BLOCK_N outputs re-reads the weight for every row): 11.0 us against 14.0 at
# 64 rows, 10.7 against 21 or more at 128.
DENSE_ROWS_MAX_ROWS = 32


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton

    @triton.jit
    def _dense_gemm_kernel(
        x_ptr, weight_ptr, y_ptr, stride_x, stride_y, n_out, n_cols,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """Program (row, block of outputs): y[row, outputs] = weight[outputs] @ x[row]."""
        row = tl.program_id(0).to(tl.int64)
        outputs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = outputs < n_out
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for start in range(0, n_cols, BLOCK_K):
            cols = start + tl.arange(0, BLOCK_K)
            mask_k = cols < n_cols
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask_k, other=0.0).to(tl.float32)
            weight = tl.load(
                weight_ptr + outputs[:, None] * n_cols + cols[None, :],
                mask=mask_n[:, None] & mask_k[None, :], other=0.0,
            ).to(tl.float32)
            acc += tl.sum(weight * x[None, :], axis=1)
        tl.store(y_ptr + row * stride_y + outputs, acc.to(y_ptr.dtype.element_ty), mask=mask_n)


def dense_rows_available(x: torch.Tensor) -> bool:
    """True when the kernel takes these rows: Triton, CUDA, few enough rows."""
    return TRITON_AVAILABLE and x.is_cuda and 0 < x.shape[0] <= DENSE_ROWS_MAX_ROWS


def dense_rows(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    use_triton: bool = False,
    blocks: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """``out[:] = x @ weight.T`` for ``x`` [rows, K], ``weight`` [N, K] and
    ``out`` [rows, N], which may be the last columns of a wider tensor's rows.
    Returns ``out``. ``blocks``: (outputs a program, inputs at a time[, warps]),
    powers of two; default (BLOCK_N or, from WIDE_ROWS rows, BLOCK_N_WIDE;
    BLOCK_K), the inputs no wider than the row."""
    rows, k = x.shape
    n = weight.shape[0]
    if weight.shape[1] != k or out.shape != (rows, n):
        raise ValueError(f"x {tuple(x.shape)}, weight {tuple(weight.shape)} and out {tuple(out.shape)} do not match")
    if not (use_triton and dense_rows_available(x)):
        out.copy_(F.linear(x, weight))
        return out
    if x.dtype != weight.dtype or out.dtype != x.dtype:
        raise ValueError("x, weight and out must have one dtype")
    if x.stride(1) != 1 or out.stride(1) != 1 or not weight.is_contiguous():
        raise ValueError("the rows of x and out and the weight must be contiguous")
    block_n, block_k, *warps = blocks or (
        BLOCK_N if rows < WIDE_ROWS else BLOCK_N_WIDE, min(BLOCK_K, triton.next_power_of_2(k))
    )
    _dense_gemm_kernel[(rows, -(-n // block_n))](
        x, weight, out, x.stride(0), out.stride(0), n, k, BLOCK_N=block_n, BLOCK_K=block_k,
        **({"num_warps": warps[0]} if warps else {}),
    )
    return out
