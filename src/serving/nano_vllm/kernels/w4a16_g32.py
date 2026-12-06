"""W4A16 linear layers for weights with a scale per 32 of K and no zero point.

compressed-tensors' pack-quantized checkpoints of Qwen3.5-9B (llm-compressor's
AWQ, 4 bits, symmetric, groups of 32) store a linear as
- weight_packed: int32 [N, K / 8], nibble p of word j of a row holding
  k = 8j + p as q + 8, q in -8..7;
- weight_scale: [N, K / 32];
- weight_shape: [N, K];
and w = q * s. w4a16.py's kernels take groups of 128 (AutoAWQ's format, with
zero points), so these weights get a kernel of their own, csrc/w4a16_g32.cu's
gemm_w4g32: gemm_w4a16_tiled with the other scales. Nothing in w4a16.py or
w4a16.cu changes; this module borrows its packing of the codes, its schedule
arithmetic and its counters.

Layout (W4G32Weight):
- qweight: w4a16.py's tiled layout of the unsigned codes q + 8, int32
  [K / 16, N / 64, 32, 4];
- scales: [K / 32, N / 64, 8, 8] in the activation dtype, [.., g, j] being
  column 64t + 8j + g;
- dense: rows the checkpoint keeps in the activation dtype, stacked after the
  quantized ones ([D, K]; a Gated DeltaNet layer's in_proj_b and in_proj_a
  after its in_proj_qkv and in_proj_z), so one call still gives one
  [rows, N + D] tensor.
N and K must be multiples of 128, D of 8.

Up to W4G32_CONFIG["max_rows"] rows of bf16 on CUDA, gemm_w4g32 writes the
quantized columns straight into the output (W4G32_MAX_ROWS rows a launch)
and F.linear adds the dense ones. Anything else (more rows, another dtype, the CPU, no extension)
dequantizes the weight and calls F.linear: (q - 8) * s rounded once to the
activation dtype, the values the kernel multiplies by.

Past max_rows, W4G32_CONFIG["large"] sends bf16 on CUDA to
csrc/w4a16_g32_large.cu's gemm_w4g32_large instead: a block takes 128, 192 or
256 rows and dequantizes each stage of the weight once into shared memory for
all of them, so nothing is written back to global memory (the dequantized
weights of the 9B model are 13.8 GB a step). Off: on the A100 (run s6a) its
first version reached 156 to 172 TFLOPS where gemm_w4g32 reaches 196 and
cuBLAS 250, and a step's 128 products took 83.4 / 170.7 ms at 1,024 / 2,048
rows against the 72.0 / 123.6 of dequantizing for cuBLAS. Rewritten after
ncu's counters (runs s8n, s9) it takes 65.9 / 133.8 ms against 71.6 / 122.1:
ahead up to about 1,300 rows, behind past them, where dequantizing once is
spread over more rows (cuBLAS keeps its tensor pipe 92% busy, this kernel
76%).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .cuda_ext import load_cuda_extension
from .dense_rows import dense_rows
from .w4a16 import (
    W4A16_TILED_TILES,
    _max_smem,
    _pack_tiled,
    _sm_count,
    _tile_scales,
    _unpack_tiled,
    _untile_scales,
    tiled_chunk_rows,
    w4a16_workspace,
)

W4G32_EXTENSION = "w4a16_g32"
W4G32_GROUP_SIZE = 32
W4G32_MULTIPLE = 128  # of N and of K
W4G32_MAX_ROWS = 512  # per launch (csrc/w4a16_g32.cu's kMaxRows)
# (TILE_K, TILE_N) the kernel is built for, by m16 tiles of a chunk of rows
# (csrc/w4a16_g32.cu's gemm_w4g32); the names are W4A16_TILED_TILES'.
W4G32_TILES_BY_MT = {
    1: ("128x128", "256x128", "64x256"),
    2: ("128x128", "256x128", "64x256"),
    3: ("64x256", "64x128", "128x128"),
    4: ("64x256", "64x128", "128x128"),
}
# tile: "auto" (w4g32_launch_config's rule) or one of W4A16_TILED_TILES;
# blocks per SM of the persistent grid, or an explicit grid size; up to
# max_rows rows the product is the kernel's (rows past a launch's go in
# further launches, w4g32_launches), past them the weight is dequantized for
# cuBLAS.
# A100, a step's 128 products of the 9B model, ms (run s4a), the kernel /
# dequantize + cuBLAS: 37.3 / 44.0 at 512 rows, 53.7 / 56.4 at 768, 72.2 / 72.1
# at 1,024, 108.3 / 95.5 at 1,536.
W4G32_KERNEL_ROWS = 896
# large: past max_rows the product is gemm_w4g32_large's (csrc/w4a16_g32_large.cu)
# where a build of it fits the device's shared memory, with its loads
# large_ahead tiles ahead of the multiplication (1 or 2) on a grid of
# large_grid blocks (0: one per SM, which is all that fit), in chunks of
# large_chunk rows (0: w4g32_large_launches' choice), with at most
# large_x_bytes of x a launch (0: no limit). A launch's blocks read all of its
# x once per 128 columns, so it should stay in L2: down's 2,048 rows (48 MB of
# x) did not, and ncu saw that launch read 1.6 GB from DRAM (run s8n). Half
# the A100's 40 MB L2, since what both halves of the GPU read may be held once
# in each of its two partitions (kbench also times 24 MiB and no limit).
W4G32_CONFIG = {
    "tile": "auto", "blocks_per_sm": 1, "grid": 0, "max_rows": W4G32_KERNEL_ROWS,
    "large": False, "large_ahead": 2, "large_grid": 0, "large_chunk": 0, "large_x_bytes": 16 << 20,
}

W4G32_LARGE_EXTENSION = "w4a16_g32_large"
W4G32_LARGE_CHUNK_ROWS = (256, 192, 128)  # rows a block takes, the builds of csrc/w4a16_g32_large.cu
W4G32_LARGE_MAX_CHUNKS = 8  # chunks of rows a launch: the counters hold N / 16 slices
W4G32_LARGE_AHEAD = (1, 2)


@dataclass(frozen=True)
class W4G32Weight:
    """A quantized [N, K] weight, with ``dense`` rows [D, K] after it."""

    qweight: torch.Tensor
    scales: torch.Tensor
    dense: Optional[torch.Tensor] = None

    @property
    def quantized_rows(self) -> int:
        return self.qweight.shape[1] * 64

    @property
    def shape(self) -> torch.Size:
        dense = 0 if self.dense is None else self.dense.shape[0]
        return torch.Size((self.quantized_rows + dense, self.qweight.shape[0] * 16))

    @property
    def device(self) -> torch.device:
        return self.qweight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.scales.dtype

    def nbytes(self) -> int:
        total = self.qweight.numel() * 4 + self.scales.numel() * self.scales.element_size()
        if self.dense is not None:
            total += self.dense.numel() * self.dense.element_size()
        return total


def w4g32_supported(n: int, k: int) -> bool:
    """Whether a quantized [n, k] weight fits the layout and its kernel."""
    return n > 0 and k > 0 and n % W4G32_MULTIPLE == 0 and k % W4G32_MULTIPLE == 0


def compressed_unpack(
    packed: torch.Tensor, scale: torch.Tensor, shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """One pack-quantized linear -> (codes, scales) in pack_w4g32's
    orientation: uint8 [N, K] holding q + 8 and scales [N, K / 32]."""
    n, k = (int(s) for s in shape)
    if packed.dtype != torch.int32 or packed.shape != (n, -(-k // 8)):
        raise ValueError(
            f"weight_packed must be int32 [{n}, {-(-k // 8)}] for a {n} x {k} weight, "
            f"got {packed.dtype} {tuple(packed.shape)}"
        )
    if k % W4G32_GROUP_SIZE or scale.reshape(n, -1).shape != (n, k // W4G32_GROUP_SIZE):
        raise ValueError(
            f"weight_scale must be [{n}, K / {W4G32_GROUP_SIZE}] for a {n} x {k} weight, got {tuple(scale.shape)}"
        )
    shifts = 4 * torch.arange(8, device=packed.device, dtype=torch.int32)
    nibbles = (packed.unsqueeze(-1) >> shifts) & 0xF  # arithmetic shift; the mask drops the sign
    return nibbles.to(torch.uint8).reshape(n, -1)[:, :k].contiguous(), scale.reshape(n, -1)


def compressed_pack(codes: torch.Tensor) -> torch.Tensor:
    """uint8 codes [N, K] (q + 8) -> weight_packed, as compressed-tensors' pack_to_int32 writes it."""
    n, k = codes.shape
    if k % 8:
        raise ValueError("K must be a multiple of 8")
    shifts = 4 * torch.arange(8, device=codes.device, dtype=torch.int64)
    words = (codes.reshape(n, k // 8, 8).to(torch.int64) << shifts).sum(dim=-1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def pack_w4g32(codes: torch.Tensor, scales: torch.Tensor, dense: Optional[torch.Tensor] = None) -> W4G32Weight:
    """uint8 codes [N, K] in 0..15 (q + 8) and scales [N, K / 32] -> a W4G32Weight;
    ``dense``: [D, K] rows in the scales' dtype, stacked after the quantized ones."""
    n, k = codes.shape
    if not w4g32_supported(n, k):
        raise ValueError(f"the layout needs N and K multiples of {W4G32_MULTIPLE}, got {n} x {k}")
    if scales.shape != (n, k // W4G32_GROUP_SIZE):
        raise ValueError(f"scales must be [{n}, {k // W4G32_GROUP_SIZE}] for a {n} x {k} weight")
    if dense is not None:
        if dense.ndim != 2 or dense.shape[1] != k or dense.shape[0] % 8 or dense.dtype != scales.dtype:
            raise ValueError(
                f"dense rows must be [a multiple of 8, {k}] in the scales' dtype, got "
                f"{dense.dtype} {tuple(dense.shape)}"
            )
        dense = dense.contiguous()
    return W4G32Weight(qweight=_pack_tiled(codes.contiguous()), scales=_tile_scales(scales.contiguous()), dense=dense)


def quantize_w4g32(weight: torch.Tensor, dense: Optional[torch.Tensor] = None) -> W4G32Weight:
    """Round-to-nearest into the layout (tests and benchmarks): s = absmax / 8
    per 32 of K, q = clamp(round(w / s), -8, 7). Scales keep the weight's dtype."""
    n, k = weight.shape
    groups = weight.float().reshape(n, k // W4G32_GROUP_SIZE, W4G32_GROUP_SIZE)
    scales = groups.abs().amax(dim=-1) / 8
    scales = torch.where(scales == 0, torch.ones_like(scales), scales).to(weight.dtype)
    q = torch.round(groups / scales.float().unsqueeze(-1)).clamp_(-8, 7) + 8
    return pack_w4g32(q.to(torch.uint8).reshape(n, k), scales, dense)


def w4g32_codes(weight: W4G32Weight) -> torch.Tensor:
    """The codes q + 8 as uint8 [N, K]."""
    return _unpack_tiled(weight.qweight)


def w4g32_row_scales(weight: W4G32Weight) -> torch.Tensor:
    """The scales as [N, K / 32]."""
    return _untile_scales(weight.scales)


def dequantize_w4g32(
    weight: W4G32Weight, dtype: Optional[torch.dtype] = None, use_extension: bool = True
) -> torch.Tensor:
    """The whole [N + D, K] weight in ``dtype`` (default: the scales'): the
    quantized rows are (q - 8) * s in fp32, rounded once to the scales' dtype.
    ``use_extension`` False keeps to PyTorch operations (the same bits)."""
    dtype = dtype or weight.dtype
    n, k = weight.quantized_rows, weight.shape[1]
    if use_extension and weight.qweight.is_cuda and dtype == weight.dtype == torch.bfloat16:
        extension = load_cuda_extension(W4G32_EXTENSION)
        if extension is not None:  # pragma: no cover - depends on CUDA
            out = torch.empty(tuple(weight.shape), dtype=dtype, device=weight.device)
            extension.dequantize_w4g32(weight.qweight, weight.scales, out)
            if weight.dense is not None:
                out[n:] = weight.dense
            return out
    q = w4g32_codes(weight).float().reshape(n, k // W4G32_GROUP_SIZE, W4G32_GROUP_SIZE) - 8
    w = (q * w4g32_row_scales(weight).float().unsqueeze(-1)).reshape(n, k).to(weight.dtype).to(dtype)
    return w if weight.dense is None else torch.cat((w, weight.dense.to(dtype)), dim=0)


def _dequantize_into(weight: W4G32Weight, out: torch.Tensor) -> bool:  # pragma: no cover - depends on CUDA
    """dequantize_w4g32's extension call into ``out`` ([N + D, K] bf16) on the
    current stream; False without the extension."""
    extension = load_cuda_extension(W4G32_EXTENSION)
    if extension is None:
        return False
    extension.dequantize_w4g32(weight.qweight, weight.scales, out)
    if weight.dense is not None:
        out[weight.quantized_rows :].copy_(weight.dense)
    return True


class W4G32Prefetch:
    """Past max_rows, w4g32_linear dequantizes each weight to bf16 and hands
    it to cuBLAS: a kernel bound by memory bandwidth (the 4-bit weight in,
    bf16 out, 14.4 ms of a 2,048-token step's 155 on the A100, run s16c) in
    front of one bound by the tensor cores. Here the weight a forward pass
    multiplies next is dequantized on a side stream while the product before
    it runs, into the one of two bf16 buffers whose last product is done.

    ``weights``: the 4-bit projections in the order a forward pass
    multiplies them (NanoQwen35ForCausalLM.linears). A call out of that
    order dequantizes on the current stream as w4g32_linear does; so do the
    pass's first product and anything other than bf16 on CUDA past max_rows
    (rows the kernel takes, the large kernel, another dtype: w4g32_linear).
    The products are the same bits as w4g32_linear's.
    """

    def __init__(self, weights: list[W4G32Weight], device: torch.device) -> None:
        self.order = list(weights)
        self.position = {id(weight): index for index, weight in enumerate(self.order)}
        numel = max(weight.shape[0] * weight.shape[1] for weight in self.order)
        self.buffers = [torch.empty(numel, dtype=torch.bfloat16, device=device) for _ in range(2)]
        self.stream = torch.cuda.Stream(device=device)
        # Per buffer: its dequantize done (side stream); its last product done
        # (current stream), once one has read it. A wait takes the event's
        # latest record, and each is recorded again only after its waits.
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.released = [torch.cuda.Event() for _ in range(2)]
        self.read = [False, False]
        self.pending: Optional[tuple[int, int]] = None  # (position, buffer) dequantizing on the side
        self.prefetched = 0  # products that found their weight ready (for tests and logs)

    def _view(self, weight: W4G32Weight, buffer: int) -> torch.Tensor:
        rows, k = weight.shape
        return self.buffers[buffer][: rows * k].view(rows, k)

    def linear(
        self, x: torch.Tensor, weight: W4G32Weight, config: Optional[dict] = None, dense_kernel: bool = False
    ) -> torch.Tensor:
        """w4g32_linear(x, weight, config, dense_kernel), the same bits."""
        k = weight.shape[1]
        rows = x.numel() // k
        merged = {**W4G32_CONFIG, **(config or {})}
        position = self.position.get(id(weight))
        if (
            position is None or not x.is_cuda or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or rows <= merged["max_rows"] or merged["large"] or load_cuda_extension(W4G32_EXTENSION) is None
        ):
            return w4g32_linear(x, weight, config, dense_kernel)
        current = torch.cuda.current_stream(x.device)
        pending, self.pending = self.pending, None
        if pending is not None and pending[0] == position:
            buffer = pending[1]
            current.wait_event(self.ready[buffer])
            self.prefetched += 1
        else:
            # Not the weight on the side stream (if any): the other buffer, on
            # this stream, behind the products that read it before.
            buffer = 0 if pending is None else 1 - pending[1]
            _dequantize_into(weight, self._view(weight, buffer))
        if position + 1 < len(self.order):
            following, spare = self.order[position + 1], 1 - buffer
            if self.read[spare]:  # the product before this one, or a stale dequantize
                self.stream.wait_event(self.released[spare])
            with torch.cuda.stream(self.stream):
                _dequantize_into(following, self._view(following, spare))
                self.ready[spare].record(self.stream)
            self.pending = (position + 1, spare)
        out = F.linear(x, self._view(weight, buffer))
        self.released[buffer].record(current)
        self.read[buffer] = True
        return out


def w4g32_linear_reference(x: torch.Tensor, weight: W4G32Weight) -> torch.Tensor:
    """x @ dequant(weight).T as PyTorch operations with the product in fp32:
    the dequantized weight as the kernel multiplies by it (rounded to the
    scales' dtype)."""
    return F.linear(x.float(), dequantize_w4g32(weight, use_extension=False).float()).to(x.dtype)


def w4g32_launch_config(rows: int, n: int, k: int, config: dict, sm_count: int) -> tuple[int, int, int]:
    """(TILE_K, TILE_N, grid) of one gemm_w4g32 launch over ``rows`` rows of a
    quantized [n, k] weight. "auto" is the rule w4a16.py's tiled kernel runs
    by on the A100 (its Llama shapes are close to these): 256-wide K tiles up
    to 32 rows a chunk, past that 256-wide N tiles for the widest weights and
    from three chunks of rows, 128 x 128 otherwise."""
    chunks, chunk_rows = tiled_chunk_rows(rows)
    mt = chunk_rows // 16
    name = config["tile"]
    if name == "auto":
        if mt <= 2:
            name = "256x128" if k % 256 == 0 else "128x128"
        else:
            name = "64x256" if n % 256 == 0 and (n >= 16384 or chunks >= 3) else "128x128"
    if name not in W4G32_TILES_BY_MT[mt]:
        raise ValueError(f"tile {name} is not built for {rows} rows (m16 tiles: {mt})")
    tile_k, tile_n = W4A16_TILED_TILES[name]
    if n % tile_n or k % tile_k:
        raise ValueError(f"tile {name} needs a weight divisible by {tile_n} x {tile_k}, got {n} x {k}")
    return tile_k, tile_n, config["grid"] or sm_count * config["blocks_per_sm"]


def w4g32_launches(rows: int) -> list[int]:
    """The rows of each gemm_w4g32 launch over ``rows`` rows: the fewest
    launches of at most W4G32_MAX_ROWS, evened out to whole 16-row tiles (a
    short last launch would read the whole weight for a few rows)."""
    launches = -(-rows // W4G32_MAX_ROWS)
    each = min(W4G32_MAX_ROWS, 16 * -(-rows // (16 * launches)))
    return [each] * (rows // each) + ([rows % each] if rows % each else [])


def w4g32_large_smem_bytes(chunk_rows: int, ahead: int) -> int:
    """Shared memory a block of gemm_w4g32_large asks for (csrc/w4a16_g32_large.cu's
    Shape): ``ahead`` + 1 stages of x ([chunk_rows, 64] in bf16), two of
    fragments (16 KB), ``ahead`` + 1 of codes and scales (8 KB), and a flag."""
    return (ahead + 1) * chunk_rows * 128 + 2 * 16384 + (ahead + 1) * 8192 + 16


def w4g32_large_chunk_rows(ahead: int, max_smem: int) -> tuple[int, ...]:
    """The rows a block may take with the loads ``ahead`` tiles ahead, within
    ``max_smem`` bytes of shared memory per block; largest first."""
    return tuple(rows for rows in W4G32_LARGE_CHUNK_ROWS if w4g32_large_smem_bytes(rows, ahead) <= max_smem)


def w4g32_large_launches(
    rows: int, chunk_rows: tuple[int, ...] = W4G32_LARGE_CHUNK_ROWS, k: int = 0, x_bytes: int = 0
) -> list[tuple[int, int]]:
    """(rows, rows a chunk) of each gemm_w4g32_large launch over ``rows`` rows:
    the fewest launches of at most W4G32_LARGE_MAX_CHUNKS of the largest
    chunk, evened out, and for each the chunk that pads its rows the least
    (a block multiplies the rows its chunk lacks all the same), the larger
    one when two pad alike. With ``k`` and ``x_bytes``, a launch also takes at
    most the whole chunks of the largest size whose rows of x (bf16, ``k``
    features) fit ``x_bytes``, and at least one."""
    largest = max(chunk_rows)
    limit = W4G32_LARGE_MAX_CHUNKS * largest
    if k and x_bytes:
        limit = min(limit, max(largest, x_bytes // (2 * k) // largest * largest))
    launches = -(-rows // limit)
    each = 64 * -(-rows // (64 * launches))
    parts = [each] * (rows // each) + ([rows % each] if rows % each else [])

    def padded(part: int, chunk: int) -> int:
        return -(-part // chunk) * chunk

    return [
        (
            part,
            min(
                (chunk for chunk in chunk_rows if -(-part // chunk) <= W4G32_LARGE_MAX_CHUNKS),
                key=lambda chunk: (padded(part, chunk), -chunk),
            ),
        )
        for part in parts
    ]


def _w4g32_large(
    x: torch.Tensor, weight: W4G32Weight, config: dict, dense_kernel: bool
) -> Optional[torch.Tensor]:  # pragma: no cover - depends on CUDA
    """gemm_w4g32_large over every row of x; None where no build of it fits."""
    extension = load_cuda_extension(W4G32_LARGE_EXTENSION)
    ahead = config["large_ahead"]
    if ahead not in W4G32_LARGE_AHEAD:
        raise ValueError(f"large_ahead must be one of {W4G32_LARGE_AHEAD}, got {ahead}")
    chunk_rows = w4g32_large_chunk_rows(ahead, _max_smem(x.device))
    if config["large_chunk"]:
        if config["large_chunk"] not in chunk_rows:
            raise ValueError(f"large_chunk must be one of {chunk_rows} here, got {config['large_chunk']}")
        chunk_rows = (config["large_chunk"],)
    if extension is None or not chunk_rows:
        return None
    total, k = weight.shape
    n = weight.quantized_rows
    rows = x.numel() // k
    flat = x.reshape(rows, k).contiguous()
    out = torch.empty(rows, total, dtype=x.dtype, device=x.device)
    _, counters = w4a16_workspace(x.device, n)
    grid = config["large_grid"] or _sm_count(x.device)
    start = 0
    for part, chunk in w4g32_large_launches(rows, chunk_rows, k, config["large_x_bytes"]):
        extension.gemm_w4g32_large(
            flat[start : start + part], weight.qweight, weight.scales, counters, out[start : start + part],
            0, chunk, ahead, grid,
        )
        start += part
    if weight.dense is not None:
        dense_rows(flat, weight.dense, out[:, n:], use_triton=dense_kernel)
    return out.view(*x.shape[:-1], total)


# (rows, n, k, tile, blocks per SM, grid, device) -> w4g32_plan's launches.
_PLANS: dict[tuple, tuple[tuple[int, int, int, int, int], ...]] = {}


def w4g32_plan(
    rows: int, n: int, k: int, config: dict, device: torch.device
) -> tuple[tuple[int, int, int, int, int], ...]:
    """(first row, rows, TILE_K, TILE_N, grid) of each gemm_w4g32 launch over
    ``rows`` rows (w4g32_launches, w4g32_launch_config), worked out once per
    shape and setting: the host spent about 90 us a product on this and the
    call around it in a small prefill step's 128 products (run s17's cProfile)."""
    key = (rows, n, k, config["tile"], config["blocks_per_sm"], config["grid"], device)
    plan = _PLANS.get(key)
    if plan is None:
        sm_count = _sm_count(device)
        launches, start = [], 0
        for part in w4g32_launches(rows):
            launches.append((start, part, *w4g32_launch_config(part, n, k, config, sm_count)))
            start += part
        plan = _PLANS[key] = tuple(launches)
    return plan


# id(weight) -> (the weight, N + D, K, N, its dtype, its device): what every
# product worked out again from the weight's properties (run q4p's cProfile:
# 128 products a prompt step, 75 us of host time each, 17 of them the launch).
# The weight is kept to tell an id that was reused.
_SIZES: dict[int, tuple] = {}


def _weight_sizes(weight: W4G32Weight) -> tuple:
    entry = _SIZES.get(id(weight))
    if entry is None or entry[0] is not weight:
        total, k = weight.shape
        entry = _SIZES[id(weight)] = (weight, total, k, weight.quantized_rows, weight.dtype, weight.device)
    return entry


def w4g32_linear(
    x: torch.Tensor, weight: W4G32Weight, config: Optional[dict] = None, dense_kernel: bool = False
) -> torch.Tensor:
    """y = x @ dequant(weight).T, [.., N + D]. ``config`` overrides W4G32_CONFIG's keys.
    ``dense_kernel``: beside the 4-bit kernel the dense rows go through
    kernels/dense_rows.py's (one launch into the output) where it takes them,
    instead of cuBLAS and a copy."""
    if config is None and x.ndim == 2 and x.dtype is torch.bfloat16 and x.is_cuda:  # pragma: no cover - CUDA
        # The model's products (rows of bf16 on CUDA, the default settings):
        # the kernel path below, without working the weight's sizes out again.
        _, total, k, n, dtype, device = _weight_sizes(weight)
        rows = x.shape[0]
        # The extension only for rows this path takes: past max_rows the path
        # below loads what it uses (tests/gpu/test_nano_vllm_qwen35_w4_gpu.py counts the loads).
        extension = (
            load_cuda_extension(W4G32_EXTENSION)
            if x.shape[1] == k and dtype is torch.bfloat16 and 0 < rows <= W4G32_CONFIG["max_rows"]
            else None
        )
        if extension is not None:
            flat = x if x.is_contiguous() else x.contiguous()
            out = torch.empty(rows, total, dtype=x.dtype, device=device)
            _, counters = w4a16_workspace(device, n)
            plan = w4g32_plan(rows, n, k, W4G32_CONFIG, device)
            if len(plan) == 1:  # no views to make
                _, _, tile_k, tile_n, grid = plan[0]
                extension.gemm_w4g32(flat, weight.qweight, weight.scales, counters, out, 0, tile_k, tile_n, grid)
            for start, part, tile_k, tile_n, grid in plan if len(plan) > 1 else ():
                extension.gemm_w4g32(
                    flat[start : start + part], weight.qweight, weight.scales, counters, out[start : start + part],
                    0, tile_k, tile_n, grid,
                )
            if weight.dense is not None:
                dense_rows(flat, weight.dense, out[:, n:], use_triton=dense_kernel)
            return out
    total, k = weight.shape
    if x.shape[-1] != k:
        raise ValueError(f"x has {x.shape[-1]} features, the weight expects {k}")
    rows = x.numel() // k
    config = {**W4G32_CONFIG, **config} if config else W4G32_CONFIG
    kernels = x.is_cuda and x.dtype == weight.dtype == torch.bfloat16
    if kernels and config["large"] and rows > config["max_rows"]:  # pragma: no cover - depends on CUDA
        out = _w4g32_large(x, weight, config, dense_kernel)
        if out is not None:
            return out
    if (
        kernels
        and 0 < rows <= config["max_rows"]
    ):  # pragma: no cover - depends on CUDA
        extension = load_cuda_extension(W4G32_EXTENSION)
        if extension is not None:
            n = weight.quantized_rows
            flat = x.reshape(rows, k).contiguous()
            out = torch.empty(rows, total, dtype=x.dtype, device=x.device)
            _, counters = w4a16_workspace(x.device, n)
            plan = w4g32_plan(rows, n, k, config, x.device)
            if len(plan) == 1:  # no views to make
                _, _, tile_k, tile_n, grid = plan[0]
                extension.gemm_w4g32(flat, weight.qweight, weight.scales, counters, out, 0, tile_k, tile_n, grid)
            for start, part, tile_k, tile_n, grid in plan if len(plan) > 1 else ():
                extension.gemm_w4g32(
                    flat[start : start + part], weight.qweight, weight.scales, counters, out[start : start + part],
                    0, tile_k, tile_n, grid,
                )
            if weight.dense is not None:
                dense_rows(flat, weight.dense, out[:, n:], use_triton=dense_kernel)
            return out.view(*x.shape[:-1], total)
    return F.linear(x, dequantize_w4g32(weight, x.dtype))
