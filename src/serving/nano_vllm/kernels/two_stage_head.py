"""Qwen3.5's two-stage lm_head (K5): an int8 copy of the head picks the vocab
rows that can be a greedy row's token, and the bf16 head computes only those.

The 9B model's head is 248,320 x 4,096, 2.03 GB in bf16: 1.43 ms of a
speculative cycle of 16 rows (run q4f), the largest read after the decoder.
Its int8 copy (kernels/w8a16.py's format: a scale per vocab row) is half
that, but a greedy token must be the bf16 head's, so the int8 logits only
bound the bf16 ones:

- For vocab row v, with W' = q * s the int8 copy as a real matrix,
  |x . W_v - x . W'_v| <= |x| |W_v - W'_v| (Cauchy-Schwarz). Each fp32 sum of
  K products is off its real value by at most c K 2^-23 |x| |W_v| (tensor
  cores add a few products at a time and truncate, c ~ 1.1; SUM_SLACK takes
  2). So with b_v = |W_v - W'_v| + SUM_SLACK K (|W_v| + |W'_v|), computed
  at load, the bf16 head's fp32 accumulator is within |x| b_v of the int8
  logit (plus the roundings of the bound itself: NORM_SLACK, RADIUS_SLACK,
  COARSE_SLACK).
- The bf16 head stores its accumulator rounded to bf16, which is monotone.
  A row whose upper bound is below every row's largest lower bound by
  FLOOR_ULPS bf16 ulps of it rounds to a bf16 logit strictly below that
  row's, so it cannot be the argmax, nor tie with it. Every row equal to the
  maximum stays a candidate, so the first index of the maximum (the
  sampler's greedy rule, kernels/csrc/sampler.cu) is among them.
- The candidates' logits come from the bf16 head's own kernel settings
  (kernels/linear.py's Triton GEMV with split_k 1, which the 9B head's 7,760
  column tiles get anyway), so each is that head's logit bit for bit.

Real hidden states keep 3 rows at the median, 29 at p99 and 131 at most
of the 248,320 (run q4f, 16,384 wikitext positions), against CAPACITY.

One call, at most MAX_ROWS rows (the GEMV's; the bf16 head past them is
cuBLAS, which no gathered product reproduces), five launches:

0. prepare: |x| of each row; ``best`` to -inf, the counts to 0;
1. coarse: the int8 product (kernels/w8a16.py's loop: |x| inside it cost
   a cross-warp sum and its barriers every K step, 1.10 against 0.75 ms
   at 16 rows in run q4g), each row's upper bounds to ``upper``, the
   largest lower bound to ``best`` (a relaxed atomic max per program);
2. select: -inf into every logit, the rows over the floor into ``cand``
   (an atomic count per row, any order);
3. exact: the bf16 head's logits of the candidates, written over the -inf;
4. full: the bf16 head itself, when a row samples (temperature > 0, read
   from the runner's sampler on the device) or has more candidates than
   CAPACITY; otherwise each program returns at once.

When a row samples, launches 1 to 3 return at once too, so a sampled step
costs the bf16 head plus four short launches. The logits come out full
size, -inf outside the candidates of a greedy row: the sampler is the one
every head uses.

Off CUDA (tests) :meth:`TwoStageHead.reference` computes the same logits
from the full head's.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from .linear import GEMV_CONFIG, GEMV_MAX_ROWS, TRITON_AVAILABLE, gemv_config, gemv_split_k
from .w8a16 import W8A16_CONFIGS, quantize_w8a16

MAX_ROWS = GEMV_MAX_ROWS
# Candidates a row keeps; past them it takes the full head.
CAPACITY = 256
# Rounding of an fp32 sum of K products, per product, relative to |x| |W_v|.
SUM_SLACK = 2 * 2.0**-23
# |x| from an fp32 sum of squares and an approximate square root (K 2^-24 + 2^-22 < 2^-9).
NORM_SLACK = 1 + 2.0**-9
# The bound's own fp32 products and sums.
RADIUS_SLACK = 1 + 2.0**-18
COARSE_SLACK = 2.0**-20
# The floor is this many bf16 ulps (2^-7 of the leading bit) below the largest
# lower bound, a power of two: two ulps of the binade below or above it.
FLOOR_ULPS = 4
# The margin's fp32 exponent field is the bound's less this: FLOOR_ULPS 2^(e - 127 - 7).
MARGIN_SHIFT = 7 - (FLOOR_ULPS.bit_length() - 1)
assert FLOOR_ULPS & (FLOOR_ULPS - 1) == 0
# The floor's subtraction may round up by 2^-24 of it; this much of |bound| more.
FLOOR_SLACK = 2.0**-20
# Logits a program of the select launch covers.
SELECT_BLOCK = 2048
# Vocab rows quantized at a time at load.
QUANTIZE_ROWS = 16384
# Inputs a program of the prepare launch sums at a time.
PREPARE_BLOCK = 1024
# The coarse launch: kernels/w8a16.py's settings up to 16 rows.
COARSE_CONFIG = {k: v for k, v in W8A16_CONFIGS[0].items() if k != "rows"}
assert W8A16_CONFIGS[0]["rows"] >= MAX_ROWS and COARSE_CONFIG["block_m"] == MAX_ROWS


if TRITON_AVAILABLE:  # pragma: no cover - depends on CUDA/Triton
    import triton
    import triton.language as tl

    @triton.jit
    def _top_temperature(t_ptr, M, BLOCK_M: tl.constexpr):
        """The largest temperature of the M rows: > 0 when one samples."""
        offs_m = tl.arange(0, BLOCK_M)
        return tl.max(tl.load(t_ptr + offs_m, mask=offs_m < M, other=0.0), axis=0)

    @triton.jit
    def _prepare_kernel(
        x_ptr, norm_ptr, best_ptr, count_ptr, M, K, stride_xm, BLOCK_K: tl.constexpr, NORM_SLACK: tl.constexpr
    ):
        """A program per row of the workspace: |x| of its row (0 past M),
        its largest lower bound at -inf and its count at 0."""
        row = tl.program_id(0)
        squares = tl.zeros([BLOCK_K], dtype=tl.float32)
        if row < M:
            for k in range(0, K, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                x = tl.load(x_ptr + row * stride_xm + offs_k, mask=offs_k < K, other=0.0).to(tl.float32)
                squares += x * x
        tl.store(norm_ptr + row, tl.sqrt(tl.sum(squares, axis=0)) * NORM_SLACK)
        tl.store(best_ptr + row, float("-inf"))
        tl.store(count_ptr + row, 0)

    @triton.jit
    def _coarse_kernel(
        x_ptr, q_ptr, s_ptr, b_ptr, t_ptr, norm_ptr, upper_ptr, best_ptr,
        M, N, K, stride_xm, stride_qn, stride_um,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
        RADIUS_SLACK: tl.constexpr, COARSE_SLACK: tl.constexpr,
    ):
        """kernels/w8a16.py's product, then the bounds: the upper ones
        stored, the largest lower one of each row taken into ``best``."""
        pid = tl.program_id(0)
        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        if _top_temperature(t_ptr, M, BLOCK_M) <= 0:
            offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < N
            x_rows = x_ptr + offs_m[:, None] * stride_xm
            q_rows = q_ptr + offs_n[:, None].to(tl.int64) * stride_qn
            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for k in range(0, K, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                if EVEN_K:
                    x = tl.load(x_rows + offs_k[None, :], mask=m_mask[:, None], other=0.0)
                    w = tl.load(q_rows + offs_k[None, :], mask=n_mask[:, None], other=0)
                else:
                    k_mask = offs_k < K
                    x = tl.load(x_rows + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    w = tl.load(q_rows + offs_k[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0)
                acc += tl.dot(x, tl.trans(w.to(x.dtype)))  # |q| <= 127: exact in bf16 and fp16
            scales = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
            bound = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
            norm = tl.load(norm_ptr + offs_m)
            coarse = acc * scales[None, :]
            radius = (norm[:, None] * bound[None, :]) * RADIUS_SLACK + tl.abs(coarse) * COARSE_SLACK
            mask = m_mask[:, None] & n_mask[None, :]
            tl.store(upper_ptr + offs_m[:, None] * stride_um + offs_n[None, :], coarse + radius, mask=mask)
            lower = tl.where(mask, coarse - radius, float("-inf"))
            # Relaxed: only the next launch reads the maxima.
            tl.atomic_max(best_ptr + offs_m, tl.max(lower, axis=1), mask=m_mask, sem="relaxed")

    @triton.jit
    def _select_kernel(
        upper_ptr, best_ptr, count_ptr, cand_ptr, t_ptr, out_ptr,
        M, N, stride_um, stride_om, stride_cm,
        BLOCK_M: tl.constexpr, BLOCK: tl.constexpr, CAPACITY: tl.constexpr, MARGIN_SHIFT: tl.constexpr,
        FLOOR_SLACK: tl.constexpr,
    ):
        row = tl.program_id(0)
        chunk = tl.program_id(1)
        if _top_temperature(t_ptr, M, BLOCK_M) <= 0:
            best = tl.load(best_ptr + row)
            exponent = (best.to(tl.int32, bitcast=True) >> 23) & 0xFF
            # FLOOR_ULPS bf16 ulps of ``best`` (2^(exponent - 134) each) as an
            # fp32 power of two, 2^-126 at least.
            margin = (tl.maximum(exponent - MARGIN_SHIFT, 1) << 23).to(tl.float32, bitcast=True)
            # And a little more, for the rounding of the subtraction.
            floor = (best - margin) - tl.abs(best) * FLOOR_SLACK
            offs = chunk * BLOCK + tl.arange(0, BLOCK)
            valid = offs < N
            upper = tl.load(upper_ptr + row * stride_um + offs, mask=valid, other=float("-inf"))
            keep = (upper >= floor) & valid
            tl.store(
                out_ptr + row * stride_om + offs,
                tl.full([BLOCK], float("-inf"), dtype=tl.float32).to(out_ptr.dtype.element_ty),
                mask=valid,
            )
            kept = tl.sum(keep.to(tl.int32), axis=0)
            if kept > 0:
                rank = tl.atomic_add(count_ptr + row, kept, sem="relaxed") + tl.cumsum(keep.to(tl.int32), axis=0) - 1
                tl.store(cand_ptr + row * stride_cm + rank, offs, mask=keep & (rank < CAPACITY))
            if (chunk == 0) & (exponent == 0xFF):  # inf or NaN: no floor, the full head
                tl.atomic_add(count_ptr + row, CAPACITY + 1, sem="relaxed")

    @triton.jit
    def _exact_kernel(
        x_ptr, w_ptr, cand_ptr, count_ptr, t_ptr, out_ptr,
        M, K, stride_xm, stride_wn, stride_om, stride_cm,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
        CAPACITY: tl.constexpr,
    ):
        """kernels/linear.py's _gemv_kernel (split_k 1) on the gathered
        candidate rows of one row's logits: the same tiles, loads, dot and
        rounding, so the same logits."""
        row = tl.program_id(0)
        tile = tl.program_id(1)
        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        count = tl.minimum(tl.load(count_ptr + row), CAPACITY)
        if (_top_temperature(t_ptr, M, BLOCK_M) <= 0) & (tile * BLOCK_N < count):
            offs_j = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            j_mask = offs_j < count
            cols = tl.load(cand_ptr + row * stride_cm + offs_j, mask=j_mask, other=0)
            x_rows = x_ptr + offs_m[:, None] * stride_xm
            w_rows = w_ptr + cols[:, None].to(tl.int64) * stride_wn
            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for k in range(0, K, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                if EVEN_K:
                    x = tl.load(x_rows + offs_k[None, :], mask=m_mask[:, None], other=0.0)
                    w = tl.load(w_rows + offs_k[None, :], mask=j_mask[:, None], other=0.0)
                else:
                    k_mask = offs_k < K
                    x = tl.load(x_rows + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    w = tl.load(w_rows + offs_k[None, :], mask=j_mask[:, None] & k_mask[None, :], other=0.0)
                acc += tl.dot(x, tl.trans(w))
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + cols[None, :],
                acc.to(out_ptr.dtype.element_ty),
                mask=(offs_m[:, None] == row) & j_mask[None, :],
            )

    @triton.jit
    def _full_kernel(
        x_ptr, w_ptr, count_ptr, t_ptr, out_ptr,
        M, N, K, stride_xm, stride_wn, stride_om,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, EVEN_K: tl.constexpr,
        CAPACITY: tl.constexpr,
    ):
        """kernels/linear.py's _gemv_kernel (split_k 1), every row, when a
        row samples or has more candidates than CAPACITY."""
        pid_n = tl.program_id(0)
        offs_m = tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        over = tl.max(tl.load(count_ptr + offs_m, mask=m_mask, other=0), axis=0) > CAPACITY
        if (_top_temperature(t_ptr, M, BLOCK_M) > 0) | over:
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < N
            x_rows = x_ptr + offs_m[:, None] * stride_xm
            w_rows = w_ptr + offs_n[:, None].to(tl.int64) * stride_wn
            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for k in range(0, K, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                if EVEN_K:
                    x = tl.load(x_rows + offs_k[None, :], mask=m_mask[:, None], other=0.0)
                    w = tl.load(w_rows + offs_k[None, :], mask=n_mask[:, None], other=0.0)
                else:
                    k_mask = offs_k < K
                    x = tl.load(x_rows + offs_k[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                    w = tl.load(w_rows + offs_k[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                acc += tl.dot(x, tl.trans(w))
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
                acc.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )


def head_bounds(weight: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, chunk_rows: int = 4096) -> torch.Tensor:
    """b_v per vocab row in fp32, rounded up: |W_v - W'_v| + SUM_SLACK K
    (|W_v| + |W'_v|), in fp64 a chunk of rows at a time."""
    rows, k = weight.shape
    bounds = torch.empty(rows, dtype=torch.float32, device=weight.device)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        dense = weight[start:end].double()
        coarse = qweight[start:end].double() * scales[start:end].double()[:, None]
        b = (dense - coarse).norm(dim=1) + SUM_SLACK * k * (dense.norm(dim=1) + coarse.norm(dim=1))
        bounds[start:end] = (b * (1 + 2.0**-20)).float()  # fp64 -> fp32 rounds by at most 2^-24
    return bounds


class TwoStageHead:
    """The int8 copy of a [vocab, hidden] head, its bounds and the four
    launches' workspace, next to the head itself (``weight``, kept: the
    candidates' and the full head's logits come from it)."""

    def __init__(self, weight: torch.Tensor, capacity: Optional[int] = None, kernels: Optional[bool] = None):
        """``capacity``: candidates a row keeps (default CAPACITY); ``kernels``:
        whether calls launch the Triton kernels (default: on CUDA)."""
        if weight.ndim != 2 or weight.stride(-1) != 1:
            raise ValueError("the head must be [vocab, hidden] with contiguous rows")
        capacity = CAPACITY if capacity is None else capacity
        if capacity <= 0 or capacity % 32:
            raise ValueError("capacity must be a positive multiple of 32")
        device = weight.device
        self.weight = weight
        # kernels/w8a16.py's quantization a chunk of rows at a time (all at
        # once would hold the head in fp32 twice: 8 GB for the 9B model's).
        parts = [quantize_w8a16(weight[start : start + QUANTIZE_ROWS]) for start in range(0, weight.shape[0], QUANTIZE_ROWS)]
        self.qweight = torch.cat([part.qweight for part in parts])
        self.scales = torch.cat([part.scales for part in parts])
        del parts
        self.bounds = head_bounds(weight, self.qweight, self.scales)
        self.capacity = capacity
        # Triton kernels on CUDA (or under the interpreter when a test says so).
        self.kernels = (TRITON_AVAILABLE and device.type == "cuda") if kernels is None else kernels
        vocab = weight.shape[0]
        self.upper = torch.empty(MAX_ROWS, vocab, dtype=torch.float32, device=device)
        self.norm = torch.zeros(MAX_ROWS, dtype=torch.float32, device=device)
        self.best = torch.full((MAX_ROWS,), float("-inf"), dtype=torch.float32, device=device)
        self.count = torch.zeros(MAX_ROWS, dtype=torch.int32, device=device)
        self.cand = torch.zeros(MAX_ROWS, capacity, dtype=torch.int32, device=device)
        # The bf16 head's launch settings (kernels/linear.py) on this device.
        if device.type == "cuda":
            from .device import device_profile

            index = device.index if device.index is not None else torch.cuda.current_device()
            self.gemv = gemv_config(device_profile(index))
            self.split_k = gemv_split_k(vocab, weight.shape[1], device, self.gemv["block_n"], self.gemv["block_k"])
        else:
            self.gemv, self.split_k = GEMV_CONFIG, 1

    @property
    def vocab(self) -> int:
        return self.weight.shape[0]

    def nbytes(self) -> int:
        """Bytes this adds to the head: the int8 copy, scales, bounds and workspace."""
        return sum(t.numel() * t.element_size() for t in (self.qweight, self.scales, self.bounds, self.upper, self.cand))

    def __call__(
        self, x: torch.Tensor, temperature: torch.Tensor, full: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """Logits [rows, vocab] of x [rows, hidden] (rows <= MAX_ROWS):
        ``full(x)``'s where a row samples (``temperature`` [>= rows] on the
        device, > 0) or keeps more than ``capacity`` candidates, else
        ``full(x)``'s at the candidates and -inf elsewhere. ``full`` is
        the bf16 head; only the reference path calls it."""
        rows = x.shape[0]
        if not 0 < rows <= MAX_ROWS or x.ndim != 2:
            raise ValueError(f"the two-stage head takes 1 to {MAX_ROWS} rows of [rows, hidden]")
        if self.kernels:
            return self._launch(x, temperature)
        return self.reference(x, temperature, full)

    def keep(self, x: torch.Tensor) -> torch.Tensor:
        """[rows, vocab] bool: the candidates of each row, as the kernels pick
        them (in fp32 here; the kernels' roundings are inside the slacks)."""
        coarse = (x.float() @ self.qweight.float().T) * self.scales
        norm = x.float().norm(dim=-1, keepdim=True) * NORM_SLACK
        radius = norm * self.bounds * RADIUS_SLACK + coarse.abs() * COARSE_SLACK
        best = (coarse - radius).max(dim=-1, keepdim=True).values
        _, exponent = torch.frexp(best)  # |best| in [2^(e-1), 2^e): a bf16 ulp is 2^(e - 8)
        margin = torch.ldexp(torch.ones_like(best), exponent - 8) * FLOOR_ULPS
        floor = best - margin - best.abs() * FLOOR_SLACK
        return (coarse + radius) >= floor

    def reference(
        self, x: torch.Tensor, temperature: torch.Tensor, full: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        logits = full(x)
        rows = x.shape[0]
        if bool((temperature[:rows] > 0).any()):
            return logits
        keep = self.keep(x)
        self.count[:rows] = keep.sum(dim=-1).to(self.count.dtype)  # as the kernels leave them
        if bool((keep.sum(dim=-1) > self.capacity).any()) or not bool(torch.isfinite(logits.float()).all()):
            return logits
        return logits.masked_fill(~keep, float("-inf"))

    def _launch(self, x: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:  # pragma: no cover - Triton
        if x.stride(-1) != 1:
            x = x.contiguous()
        rows, k = x.shape
        vocab = self.vocab
        out = torch.empty(rows, vocab, dtype=x.dtype, device=x.device)
        _prepare_kernel[(MAX_ROWS,)](
            x, self.norm, self.best, self.count, rows, k, x.stride(0), BLOCK_K=PREPARE_BLOCK, NORM_SLACK=NORM_SLACK,
            num_warps=4,
        )
        coarse = COARSE_CONFIG
        _coarse_kernel[(triton.cdiv(vocab, coarse["block_n"]),)](
            x, self.qweight, self.scales, self.bounds, temperature, self.norm, self.upper, self.best,
            rows, vocab, k, x.stride(0), self.qweight.stride(0), self.upper.stride(0),
            BLOCK_M=MAX_ROWS, BLOCK_N=coarse["block_n"], BLOCK_K=coarse["block_k"],
            EVEN_K=k % coarse["block_k"] == 0, RADIUS_SLACK=RADIUS_SLACK, COARSE_SLACK=COARSE_SLACK,
            num_warps=coarse["num_warps"], num_stages=coarse["num_stages"],
        )
        _select_kernel[(rows, triton.cdiv(vocab, SELECT_BLOCK))](
            self.upper, self.best, self.count, self.cand, temperature, out,
            rows, vocab, self.upper.stride(0), out.stride(0), self.cand.stride(0),
            BLOCK_M=MAX_ROWS, BLOCK=SELECT_BLOCK, CAPACITY=self.capacity, MARGIN_SHIFT=MARGIN_SHIFT,
            FLOOR_SLACK=FLOOR_SLACK, num_warps=4,
        )
        # kernels/linear.py's _gemv_triton at split_k 1: one split of K
        # rounded up to block_k, so its EVEN_K is K % block_k == 0.
        gemv = self.gemv
        block_k = gemv["block_k"]
        even_k = k % block_k == 0
        _exact_kernel[(rows, triton.cdiv(self.capacity, gemv["block_n"]))](
            x, self.weight, self.cand, self.count, temperature, out,
            rows, k, x.stride(0), self.weight.stride(0), out.stride(0), self.cand.stride(0),
            BLOCK_M=MAX_ROWS, BLOCK_N=gemv["block_n"], BLOCK_K=block_k, EVEN_K=even_k, CAPACITY=self.capacity,
            num_warps=gemv["num_warps"], num_stages=gemv["num_stages"],
        )
        _full_kernel[(triton.cdiv(vocab, gemv["block_n"]),)](
            x, self.weight, self.count, temperature, out,
            rows, vocab, k, x.stride(0), self.weight.stride(0), out.stride(0),
            BLOCK_M=MAX_ROWS, BLOCK_N=gemv["block_n"], BLOCK_K=block_k, EVEN_K=even_k, CAPACITY=self.capacity,
            num_warps=gemv["num_warps"], num_stages=gemv["num_stages"],
        )
        return out


def check_inputs(weight: torch.Tensor, rows: int, seed: int = 0) -> torch.Tensor:
    """x [rows, hidden] in the head's dtype for :func:`check_two_stage_head`:
    noise plus, in all rows but the last, a random vocab row's direction at
    strengths from a near tie to a clear winner (the candidate path); the
    last row noise alone (on a real head, more than CAPACITY candidates: the
    full path)."""
    generator = torch.Generator().manual_seed(seed)
    vocab, hidden = weight.shape
    picks = torch.randint(0, vocab, (rows,), generator=generator)
    directions = weight[picks.to(weight.device)].float().cpu()
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    strengths = torch.tensor([0.05, 0.25, 1.0, 4.0])[torch.arange(rows) % 4].view(rows, 1)
    x = torch.randn(rows, hidden, generator=generator) + directions * strengths * hidden**0.5
    x[-1] = torch.randn(hidden, generator=generator)
    return x.to(device=weight.device, dtype=weight.dtype)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def check_two_stage_head(
    head: TwoStageHead, full: Callable[[torch.Tensor], torch.Tensor], seed: int = 0
) -> Optional[str]:
    """``head`` against ``full`` (the bf16 head) at 16, 1 and 5 rows (each
    its own Triton specialization), all greedy and with the last row
    sampled: a greedy row's logits are full's bit for bit at its candidates
    (-inf elsewhere) and have full's argmax; with a sampled row they are
    full's. None when they agree, else what differs."""
    device = head.weight.device
    temperature = torch.zeros(MAX_ROWS, dtype=torch.float32, device=device)
    for rows in (MAX_ROWS, 1, 5):
        x = check_inputs(head.weight, rows, seed + rows)
        expected = full(x)
        temperature.zero_()
        logits = head(x, temperature, full)
        for row in range(rows):
            kept = logits[row] != float("-inf")
            if not torch.equal(_bits(logits[row][kept]), _bits(expected[row][kept])):
                return f"{rows} rows, row {row}: a candidate's logit is not the bf16 head's"
            if int(logits[row].float().argmax()) != int(expected[row].float().argmax()):
                return f"{rows} rows, row {row}: the argmax is not the bf16 head's"
        temperature[rows - 1] = 0.7
        logits = head(x, temperature, full)
        if not torch.equal(_bits(logits), _bits(expected)):
            return f"{rows} rows, the last sampled: the logits are not the bf16 head's"
    return None
