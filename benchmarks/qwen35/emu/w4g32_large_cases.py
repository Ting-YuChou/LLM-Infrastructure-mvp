"""Cases for w4g32_large_emu.cpp, which runs csrc/w4a16_g32_large.cu's kernel on the CPU.

    python benchmarks/qwen35/emu/w4g32_large_cases.py <directory>

Each file is one launch: random codes and scales packed by kernels/w4a16_g32.py's own
pack_w4g32 (so the emulated kernel reads the layout the model's weights have), random x, and
x @ dequant(W)^T in double precision with the sum of the terms' magnitudes beside it.

A case is (rows, N, K, rows a chunk, tiles the loads run ahead, grid, columns of the output
past N, first column). The grids are small on purpose: with few blocks a chunk the stripes
end inside slices, so blocks share them two, three and six ways; one tile a block, two and
three exercise the start of the load streams.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from serving.nano_vllm.kernels.w4a16_g32 import dequantize_w4g32, pack_w4g32  # noqa: E402

MAGIC = 0x57344C47

CASES = [
    # one block, one slice
    (1, 128, 128, 128, 1, 1, 0, 0),
    (1, 128, 128, 256, 2, 1, 0, 0),
    (37, 128, 256, 128, 1, 1, 0, 0),
    (128, 256, 128, 128, 2, 1, 0, 0),
    # one block over several slices: slice ends inside the loop
    (90, 384, 256, 192, 1, 1, 0, 0),
    (90, 384, 384, 256, 2, 1, 0, 0),
    # several chunks of rows, a block each
    (129, 256, 256, 128, 1, 2, 0, 0),
    (1024, 128, 128, 128, 1, 8, 0, 0),
    # the output inside wider rows
    (200, 256, 384, 192, 1, 3, 8, 8),
    (192, 384, 256, 192, 2, 5, 64, 0),
    (300, 256, 384, 256, 1, 4, 16, 8),
    # blocks that take whole slices
    (300, 384, 128, 256, 2, 10, 0, 0),
    (1024, 256, 128, 128, 2, 16, 0, 0),
    # stripes that end inside slices
    (256, 256, 256, 256, 1, 3, 0, 0),
    (256, 384, 384, 256, 2, 7, 0, 0),
    (700, 256, 256, 256, 2, 9, 0, 0),
    (513, 128, 384, 128, 1, 23, 0, 0),
    (513, 128, 384, 192, 2, 11, 0, 0),
    # blocks whose first and last slices are both shared
    (128, 384, 256, 128, 2, 5, 0, 0),
    (192, 384, 384, 192, 1, 4, 0, 0),
    # one, two and three tiles a block
    (64, 128, 384, 256, 1, 6, 0, 0),
    (64, 128, 384, 256, 2, 6, 0, 0),
    (64, 256, 256, 256, 2, 4, 0, 0),
    (100, 128, 256, 256, 2, 2, 0, 0),
    (100, 128, 384, 256, 2, 2, 0, 0),
    (100, 128, 384, 192, 1, 2, 0, 0),
]


def raw(tensor: torch.Tensor) -> bytes:
    tensor = tensor.contiguous()
    try:
        return tensor.numpy().tobytes()
    except RuntimeError:  # a torch without numpy
        return bytes(tensor.view(torch.uint8).flatten().tolist())


def write_case(path: Path, case: tuple, seed: int) -> None:
    rows, n, k, chunk_rows, ahead, grid, extra, col0 = case
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), generator=generator, dtype=torch.uint8)
    scales = (0.01 + 0.09 * torch.rand(n, k // 32, generator=generator)).to(torch.bfloat16)
    weight = pack_w4g32(codes, scales)
    x = torch.randn(rows, k, generator=generator).to(torch.bfloat16)
    dense = dequantize_w4g32(weight, use_extension=False).double()
    reference = x.double() @ dense.T
    magnitude = x.double().abs() @ dense.abs().T
    with open(path, "wb") as file:
        file.write(struct.pack("<9i", MAGIC, rows, n, k, chunk_rows, ahead, grid, n + extra, col0))
        file.write(raw(x.view(torch.int16)))
        file.write(raw(weight.qweight))
        file.write(raw(weight.scales.view(torch.int16)))
        file.write(raw(reference))
        file.write(raw(magnitude))


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(CASES):
        rows, n, k, chunk_rows, ahead, grid, _, _ = case
        write_case(out / f"{index:02d}_{rows}x{n}x{k}_c{chunk_rows}_a{ahead}_g{grid}.bin", case, seed=index)
    print(f"{len(CASES)} cases in {out}")


if __name__ == "__main__":
    main()
