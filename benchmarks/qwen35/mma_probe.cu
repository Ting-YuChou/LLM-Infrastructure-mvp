// How fast the A100's tensor cores go as a function of how many warps an SM
// holds, with nothing but mma in the loop (kbench_qwen35.py mma).
//
// Three W4A16 kernels of this repository give a warp 64 x 64 outputs (32
// accumulators, 128 registers a thread), which leaves an SM room for 8 warps,
// and all three run at 165 to 196 TFLOPS where cuBLAS reaches 250
// (run s6a). This measures that shape and the others
// directly: a block is 4 warps, every thread holds ACC accumulators and runs
// ACC m16n8k16 mmas a pass on operands that stay in registers, FILL integer
// instructions after each (what a kernel's own bookkeeping, or a
// dequantization, would put between them), spread over four independent
// chains so that they cost issue slots rather than their latency. The grid decides how many blocks
// an SM is given; __launch_bounds__ keeps the registers low enough for them
// to fit at once.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int kThreads = 128;

__device__ __forceinline__ void mma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One integer instruction the compiler cannot fold away or reorder.
__device__ __forceinline__ uint32_t step(uint32_t x) {
  asm volatile("add.u32 %0, %0, 1;\n" : "+r"(x));
  return x;
}

template <int ACC, int FILL, int BLOCKS>
__global__ void __launch_bounds__(kThreads, BLOCKS) mma_probe_kernel(
    const uint32_t* __restrict__ operands, float* __restrict__ out, int iters) {
  uint32_t a[4][4], b[4];
#pragma unroll
  for (int i = 0; i < 16; ++i) a[i / 4][i % 4] = operands[i];
#pragma unroll
  for (int i = 0; i < 4; ++i) b[i] = operands[16 + i];
  float acc[ACC][4];
#pragma unroll
  for (int i = 0; i < ACC; ++i)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[i][r] = 0.f;
  uint32_t x[4] = {threadIdx.x, threadIdx.x + 1, threadIdx.x + 2, threadIdx.x + 3};
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < ACC; ++i) {
      mma16816(acc[i], a[i % 4], b[2 * (i % 2)], b[2 * (i % 2) + 1]);
#pragma unroll
      for (int f = 0; f < FILL; ++f) x[f % 4] = step(x[f % 4]);
    }
  }
  float sum = static_cast<float>(x[0] + x[1] + x[2] + x[3]);
#pragma unroll
  for (int i = 0; i < ACC; ++i) sum += acc[i][0] + acc[i][1] + acc[i][2] + acc[i][3];
  out[blockIdx.x * kThreads + threadIdx.x] = sum;
}

template <int ACC, int FILL, int BLOCKS>
void launch(const torch::Tensor& operands, torch::Tensor& out, int grid, int iters, cudaStream_t stream) {
  mma_probe_kernel<ACC, FILL, BLOCKS><<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(operands.data_ptr<int>()), out.data_ptr<float>(), iters);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The blocks an SM must hold for the build: 65,536 registers / (128 threads x
// BLOCKS) is the most a thread may use (255 at 2, 127 at 4, 63 at 8).
template <int FILL>
void launch_fill(const torch::Tensor& operands, torch::Tensor& out, int64_t acc, int grid, int iters,
                 cudaStream_t stream) {
  if (acc == 32) return launch<32, FILL, 2>(operands, out, grid, iters, stream);
  if (acc == 16) return launch<16, FILL, 4>(operands, out, grid, iters, stream);
  if (acc == 8) return launch<8, FILL, 8>(operands, out, grid, iters, stream);
  TORCH_CHECK(false, "mma_probe: 8, 16 or 32 accumulators, got ", acc);
}

}  // namespace

// `grid` blocks of 4 warps, each thread `iters` passes over `acc` accumulators with `fill`
// integer instructions after every mma. out: float32 [grid * 128].
void mma_probe(torch::Tensor operands, torch::Tensor out, int64_t acc, int64_t fill, int64_t grid, int64_t iters) {
  TORCH_CHECK(operands.is_cuda() && operands.scalar_type() == torch::kInt32 && operands.numel() >= 20 &&
                  operands.is_contiguous(),
              "mma_probe: operands must be a contiguous int32 CUDA tensor of 20 values");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32 && out.is_contiguous() &&
                  out.numel() >= grid * kThreads,
              "mma_probe: out must be a contiguous float32 CUDA tensor of grid * 128 values");
  TORCH_CHECK(grid >= 1 && iters >= 1, "mma_probe: grid and iters must be positive");
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int g = static_cast<int>(grid), n = static_cast<int>(iters);
  if (fill == 0) return launch_fill<0>(operands, out, acc, g, n, stream);
  if (fill == 4) return launch_fill<4>(operands, out, acc, g, n, stream);
  if (fill == 12) return launch_fill<12>(operands, out, acc, g, n, stream);
  TORCH_CHECK(false, "mma_probe: 0, 4 or 12 instructions after an mma, got ", fill);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("mma_probe", &mma_probe, "mma-only loop: tensor core throughput by warps per SM",
             pybind11::arg("operands"), pybind11::arg("out"), pybind11::arg("acc"), pybind11::arg("fill"),
             pybind11::arg("grid"), pybind11::arg("iters"));
}
