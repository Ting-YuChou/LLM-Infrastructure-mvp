// The delta rule of a Gated DeltaNet layer over the tokens of a prefill step
// (Qwen3.5): launch 3 of kernels/gdn_prefill.py, with the formulas and the
// rounding points of its Triton kernel,
//
//     u = S^T k,  w = S^T q
//     delta = beta * (v - alpha * u)
//     S' = alpha * S + k delta^T
//     o = alpha * w + (q . k) * delta
//
// for the tokens of a sequence in order, the state S [key dim, value dim] of
// a value head read once before them and written once after.
//
// Why a kernel of its own. The Triton kernel loads a token's q, k, gates and
// v from global memory when it reaches the token: a dozen loads an iteration
// before its 130 instructions. On the A100 a program takes 0.9 to 1.15 us a
// token whatever its width (runs s4a, s5a), most of it not the instructions.
// Several sequences hide that behind each other; one long prompt cannot.
// Here:
//
// - a block is `cols` value columns of one value head of one sequence. Its
//   first warps compute, its last ones only move data;
// - the moving warps copy the next `chunk` tokens' q, k, gates and v into
//   shared memory while the computing warps work through the chunk before it
//   (two slots, one barrier a chunk), and write a chunk's outputs to global
//   memory once the computing warps have left it. Between the state's load and
//   its store no computing thread touches global memory;
// - a computing thread keeps R rows of one column of S in registers: KD / R
//   threads a column, 32 * R / KD columns a warp. A dot product is four chains
//   over the thread's own rows, then log2(KD / R) shuffles. Every token is the
//   same operations in the same order wherever a chunk or a step ends, so a
//   sequence's state does not depend on how its tokens were split;
// - the rows the threads of a column read in one load are neighbours in
//   shared memory (see fill): in row order every thread's piece falls in the
//   same banks, and with the 9B heads the kernel was then half as fast at 16
//   and 32 rows a thread (run s5k: 6.1 -> 3.1 ms a layer for 4,352 tokens).
//
// A100, one layer with its output norm, ms (run s5k), the fastest Triton
// build against this kernel's: 1.18 / 0.91 for one sequence of 1,024 tokens,
// 3.91 / 2.96 for one of 4,352, 6.07 / 4.74 for two of 4,352, 3.60 / 3.73 for
// eight of 1,024. So it is taken for steps of up to three prefill sequences
// (qwen35.GDN_RULE_TIERS), about 0.68 us a token for one sequence at every
// number of rows a thread; what bounds it there has not been found.
//
// benchmarks/qwen35/emu/ runs this file's kernel on the CPU (a thread per
// GPU thread) against the rule written out token by token; GDN_RULE_EMULATION
// is that build, which brings its own stand-ins for what the headers below
// declare.

#ifndef GDN_RULE_EMULATION
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace {

// The opt-in dynamic shared memory per block: the A100's 163 KB unless the
// build says otherwise (cuda_ext.py passes the device's).
#ifndef NANO_MAX_SMEM_BYTES
#define NANO_MAX_SMEM_BYTES (163 * 1024)
#endif
constexpr int kMaxSmemBytes = NANO_MAX_SMEM_BYTES;
// Computing and moving threads of a block. The bound is also what lets a
// thread keep 2 * R values in registers (a 1,024-thread bound leaves it 64).
constexpr int kMaxThreads = 256;
// Loads a moving thread issues before it stores any of them: the stores wait
// for the data, the loads after them would wait for the stores.
constexpr int kBatch = 16;

// The model dtype of v and of the output, to and from the fp32 of the rule.
struct Bf16 {
  using T = __nv_bfloat16;
  static __device__ __forceinline__ float load(T v) { return __bfloat162float(v); }
  static __device__ __forceinline__ T store(float v) { return __float2bfloat16(v); }
};
struct Fp16 {
  using T = __half;
  static __device__ __forceinline__ float load(T v) { return __half2float(v); }
  static __device__ __forceinline__ T store(float v) { return __float2half(v); }
};
struct Fp32 {
  using T = float;
  static __device__ __forceinline__ float load(T v) { return v; }
  static __device__ __forceinline__ T store(float v) { return v; }
};

struct Layout {
  int key_heads;    // value heads = key_heads * repeat
  int repeat;
  int kd;           // key head dim, a power of two
  int kd_shift;
  int vd;           // value head dim
  int t_shift;      // log2(threads a column) = log2(kd / R)
  int quad_shift;   // log2(R / 4): a thread's 16-byte loads of q, or of k, a token
  int cols;         // value columns a block: computing warps * (32 >> t_shift), a power of two
  int cols_shift;
  int compute;      // computing threads; the block's others move data
  int chunk;        // tokens a slot
  int slot_floats;  // a slot: its tokens' q and k [chunk, 2 * kd], gates [chunk, 4], v [chunk, cols]
};

// What a moving thread needs to find a chunk in global and in shared memory.
template <typename V>
struct Mover {
  const float* keys;
  const float* gates;
  const typename V::T* values;
  typename V::T* out;
  float* smem;
  int64_t start;  // the sequence's first row
  int count;      // its tokens
  int head;
  int key_head;
  int col0;
  int index;      // this thread among the block's moving ones
  int movers;
  Layout lay;
};

// Chunk c of the sequence into its slot: q and k of the block's key head,
// (q . k, beta, alpha) of its value head, v of its columns as fp32.
template <typename V>
__device__ __forceinline__ void fill(const Mover<V>& m, int c) {
  const Layout& lay = m.lay;
  float* slot = m.smem + (c & 1) * lay.slot_floats;
  const int first = c * lay.chunk;
  const int n = m.count - first < lay.chunk ? m.count - first : lay.chunk;
  const int64_t row0 = m.start + first;
  const int key_dim = lay.key_heads * lay.kd;
  const int64_t value_dim = static_cast<int64_t>(lay.key_heads) * lay.repeat * lay.vd;

  // q then k of a token, 16 bytes a load: token p's are the slot's floats
  // [p * 2 * kd, (p + 1) * 2 * kd). Within q (and within k) the four rows a
  // computing thread takes in one load sit next to the other threads' of the
  // same column: a warp's load then reads kd / R neighbouring 16-byte pieces,
  // each in shared memory banks of its own. In row order they would be R rows
  // apart, all in the same banks, and the load would go once per thread.
  const int per_shift = lay.kd_shift - 1;  // log2 of a token's loads
  const int half = lay.kd >> 2;            // of them, q's
  const int loads = n << per_shift;
  const float* keys = m.keys + row0 * (2 * key_dim) + m.key_head * lay.kd;
  for (int i = m.index; i < loads; i += m.movers * kBatch) {
    float4 held[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int at = i + b * m.movers;
      if (at < loads) {
        const int p = at >> per_shift;
        const int rest = at - (p << per_shift);
        const int64_t from =
            static_cast<int64_t>(p) * (2 * key_dim) + (rest < half ? 4 * rest : key_dim + 4 * (rest - half));
        held[b] = __ldg(reinterpret_cast<const float4*>(keys + from));
      }
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int at = i + b * m.movers;
      if (at < loads) {
        const int p = at >> per_shift;
        const int rest = at - (p << per_shift);
        const int piece = rest < half ? rest : rest - half;  // rows 4 * piece onwards of q or of k
        const int to = (rest - piece) + (((piece & ((1 << lay.quad_shift) - 1)) << lay.t_shift) | (piece >> lay.quad_shift));
        *reinterpret_cast<float4*>(slot + 4 * ((p << per_shift) + to)) = held[b];
      }
    }
  }

  const int gate_at = lay.chunk * 2 * lay.kd;
  const int gates = lay.key_heads + 2 * lay.key_heads * lay.repeat;
  for (int p = m.index; p < n; p += m.movers) {
    const float* row = m.gates + (row0 + p) * gates;
    const float qk = __ldg(row + m.key_head);
    const float beta = __ldg(row + lay.key_heads + m.head);
    const float alpha = __ldg(row + lay.key_heads + lay.key_heads * lay.repeat + m.head);
    *reinterpret_cast<float4*>(slot + gate_at + 4 * p) = make_float4(qk, beta, alpha, 0.f);
  }

  const int v_at = gate_at + 4 * lay.chunk;
  const int cells = n << lay.cols_shift;
  const typename V::T* values = m.values + row0 * value_dim + m.head * lay.vd + m.col0;
  for (int i = m.index; i < cells; i += m.movers * kBatch) {
    float held[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int at = i + b * m.movers;
      const int col = at & (lay.cols - 1);
      held[b] = 0.f;  // a column past the head's: nothing of global memory
      if (at < cells && m.col0 + col < lay.vd) {
        held[b] = V::load(values[static_cast<int64_t>(at >> lay.cols_shift) * value_dim + col]);
      }
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int at = i + b * m.movers;
      if (at < cells) slot[v_at + at] = held[b];
    }
  }
}

// Chunk c's outputs, which the computing threads left where its v was, to
// global memory in the model dtype.
template <typename V>
__device__ __forceinline__ void flush(const Mover<V>& m, int c) {
  const Layout& lay = m.lay;
  const float* slot = m.smem + (c & 1) * lay.slot_floats;
  const int first = c * lay.chunk;
  const int n = m.count - first < lay.chunk ? m.count - first : lay.chunk;
  const int64_t value_dim = static_cast<int64_t>(lay.key_heads) * lay.repeat * lay.vd;
  const int v_at = lay.chunk * (2 * lay.kd + 4);
  const int cells = n << lay.cols_shift;
  typename V::T* out = m.out + (m.start + first) * value_dim + m.head * lay.vd + m.col0;
  for (int i = m.index; i < cells; i += m.movers) {
    const int col = i & (lay.cols - 1);
    if (m.col0 + col < lay.vd) {
      out[static_cast<int64_t>(i >> lay.cols_shift) * value_dim + col] = V::store(slot[v_at + i]);
    }
  }
}

template <int R, typename V>
__global__ void __launch_bounds__(kMaxThreads) gdn_rule_kernel(
    const float* __restrict__ keys,             // [tokens, 2 * key dim]: the queries, then the keys
    const float* __restrict__ gates,            // [tokens, key heads + 2 * value heads]: q . k, beta, alpha
    const typename V::T* __restrict__ values,   // [tokens, value dim]
    float* __restrict__ state,                  // [slots, value heads, KD, VD]
    const int64_t* __restrict__ starts,         // [sequences]: the sequence's first row
    const int64_t* __restrict__ lens,
    const int64_t* __restrict__ slots,
    const int64_t* __restrict__ keep,           // 0 starts the sequence here: its slot's state is not read
    typename V::T* __restrict__ out,            // [tokens, value dim]
    int64_t stride_state,
    Layout lay) {
  extern __shared__ __align__(16) float smem[];
  const int seq = blockIdx.z;
  const int head = blockIdx.y;
  const int col0 = blockIdx.x * lay.cols;
  const int count = static_cast<int>(lens[seq]);
  const int chunks = (count + lay.chunk - 1) / lay.chunk;
  const int tid = threadIdx.x;

  if (tid >= lay.compute) {
    Mover<V> m;
    m.keys = keys;
    m.gates = gates;
    m.values = values;
    m.out = out;
    m.smem = smem;
    m.start = starts[seq];
    m.count = count;
    m.head = head;
    m.key_head = head / lay.repeat;
    m.col0 = col0;
    m.index = tid - lay.compute;
    m.movers = static_cast<int>(blockDim.x) - lay.compute;
    m.lay = lay;
    // One chunk ahead of the computing threads; a slot's outputs leave it
    // before the chunk after next takes it.
    fill(m, 0);
    __syncthreads();
    for (int c = 0; c < chunks; ++c) {
      if (c > 0) flush(m, c - 1);
      if (c + 1 < chunks) fill(m, c + 1);
      __syncthreads();
    }
    if (chunks > 0) flush(m, chunks - 1);
    return;
  }

  const int lane = tid & 31;
  const int span = 1 << lay.t_shift;              // threads a column
  const int part = lane & (span - 1);             // this thread's rows are [R * part, R * part + R)
  const int mine = ((tid >> 5) << (5 - lay.t_shift)) + (lane >> lay.t_shift);  // its column in the block
  const int col = col0 + mine;
  const bool live = col < lay.vd;
  float* cells = state + slots[seq] * stride_state + (static_cast<int64_t>(head) * lay.kd + R * part) * lay.vd + col;
  const bool kept = keep[seq] != 0;
  float s[R];
#pragma unroll
  for (int r = 0; r < R; ++r) s[r] = (kept && live) ? cells[static_cast<int64_t>(r) * lay.vd] : 0.f;

  const int gate_at = lay.chunk * 2 * lay.kd;
  const int v_at = gate_at + 4 * lay.chunk;
  __syncthreads();
  for (int c = 0; c < chunks; ++c) {
    float* slot = smem + (c & 1) * lay.slot_floats;
    const int first = c * lay.chunk;
    const int n = count - first < lay.chunk ? count - first : lay.chunk;
    const float* q = slot + 4 * part;  // this thread's piece of a token's first load
    const int step = 4 << lay.t_shift;  // floats from one load's pieces to the next's
    const float4* gate = reinterpret_cast<const float4*>(slot + gate_at);
    float* v = slot + v_at + mine;
    for (int p = 0; p < n; ++p, q += 2 * lay.kd, v += lay.cols) {
      const float* k = q + lay.kd;
      // Before the shuffles: the column's threads write the output here after them.
      const float value = *v;
      float kr[R];
      float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
      float w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f;
#pragma unroll
      for (int r = 0; r < R; r += 4) {
        const float4 kv = *reinterpret_cast<const float4*>(k + (r >> 2) * step);
        const float4 qv = *reinterpret_cast<const float4*>(q + (r >> 2) * step);
        kr[r] = kv.x;
        kr[r + 1] = kv.y;
        kr[r + 2] = kv.z;
        kr[r + 3] = kv.w;
        u0 = fmaf(s[r], kv.x, u0);
        w0 = fmaf(s[r], qv.x, w0);
        u1 = fmaf(s[r + 1], kv.y, u1);
        w1 = fmaf(s[r + 1], qv.y, w1);
        u2 = fmaf(s[r + 2], kv.z, u2);
        w2 = fmaf(s[r + 2], qv.z, w2);
        u3 = fmaf(s[r + 3], kv.w, u3);
        w3 = fmaf(s[r + 3], qv.w, w3);
      }
      float u = (u0 + u1) + (u2 + u3);
      float w = (w0 + w1) + (w2 + w3);
      for (int offset = 1; offset < span; offset <<= 1) {
        u += __shfl_xor_sync(0xffffffffu, u, offset);
        w += __shfl_xor_sync(0xffffffffu, w, offset);
      }
      const float4 g = gate[p];  // q . k, beta, alpha
      const float delta = g.y * (value - g.z * u);
#pragma unroll
      for (int r = 0; r < R; ++r) s[r] = fmaf(s[r], g.z, kr[r] * delta);
      // Every thread of the column: after the shuffles they hold the same u
      // and w, so the same bits, and a store only some lanes make would split
      // the warp at every token.
      *v = g.z * w + g.x * delta;
    }
    __syncthreads();
  }
  if (live) {
#pragma unroll
    for (int r = 0; r < R; ++r) cells[static_cast<int64_t>(r) * lay.vd] = s[r];
  }
}

}  // namespace

#ifndef GDN_RULE_EMULATION

namespace {

int log2_exact(int64_t value) {
  int shift = 0;
  while ((int64_t{1} << shift) < value) ++shift;
  return shift;
}

bool power_of_two(int64_t value) { return value > 0 && (value & (value - 1)) == 0; }

bool aligned16(const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; }

template <int R, typename V>
void launch(const torch::Tensor& keys, const torch::Tensor& gates, const torch::Tensor& values, torch::Tensor& state,
            const torch::Tensor& starts, const torch::Tensor& lens, const torch::Tensor& slots,
            const torch::Tensor& keep, torch::Tensor& out, const Layout& lay, int threads) {
  const auto kernel = gdn_rule_kernel<R, V>;
  static bool configured = false;  // once per instantiation; the first call runs before any capture
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmemBytes));
    configured = true;
  }
  const dim3 grid(static_cast<unsigned>((lay.vd + lay.cols - 1) / lay.cols), static_cast<unsigned>(state.size(1)),
                  static_cast<unsigned>(starts.size(0)));
  const size_t smem = 2 * static_cast<size_t>(lay.slot_floats) * sizeof(float);
  // The current stream, so the launch can be captured in a CUDA graph.
  kernel<<<grid, threads, smem, c10::cuda::getCurrentCUDAStream()>>>(
      static_cast<const float*>(keys.data_ptr()), static_cast<const float*>(gates.data_ptr()),
      static_cast<const typename V::T*>(values.data_ptr()), static_cast<float*>(state.data_ptr()),
      static_cast<const int64_t*>(starts.data_ptr()), static_cast<const int64_t*>(lens.data_ptr()),
      static_cast<const int64_t*>(slots.data_ptr()), static_cast<const int64_t*>(keep.data_ptr()),
      static_cast<typename V::T*>(out.data_ptr()), state.stride(0), lay);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename V>
void launch_rows(int64_t rows, const torch::Tensor& keys, const torch::Tensor& gates, const torch::Tensor& values,
                 torch::Tensor& state, const torch::Tensor& starts, const torch::Tensor& lens,
                 const torch::Tensor& slots, const torch::Tensor& keep, torch::Tensor& out, const Layout& lay,
                 int threads) {
  switch (rows) {
    case 16: launch<16, V>(keys, gates, values, state, starts, lens, slots, keep, out, lay, threads); break;
    case 32: launch<32, V>(keys, gates, values, state, starts, lens, slots, keep, out, lay, threads); break;
    case 64: launch<64, V>(keys, gates, values, state, starts, lens, slots, keep, out, lay, threads); break;
    default: TORCH_CHECK(false, "gdn_rule: built for 16, 32 or 64 state rows a thread, got ", rows);
  }
}

}  // namespace

// The delta rule over `lens` tokens from rows `starts` of every sequence,
// into those rows of `out`, the states `state[slots]` advanced in place.
// rows: state rows a thread; warps, movers: computing and moving warps of a
// block; chunk: tokens a shared memory slot.
void gdn_rule(torch::Tensor keys, torch::Tensor gates, torch::Tensor values, torch::Tensor state,
              torch::Tensor starts, torch::Tensor lens, torch::Tensor slots, torch::Tensor keep, torch::Tensor out,
              int64_t key_heads, int64_t rows, int64_t warps, int64_t movers, int64_t chunk) {
  TORCH_CHECK(state.is_cuda() && state.scalar_type() == torch::kFloat32 && state.dim() == 4 && state.is_contiguous(),
              "gdn_rule: state must be a contiguous fp32 CUDA tensor [slots, value heads, key dim, value dim]");
  const int64_t value_heads = state.size(1), kd = state.size(2), vd = state.size(3);
  TORCH_CHECK(key_heads >= 1 && value_heads % key_heads == 0, "gdn_rule: value heads must be a multiple of key heads");
  const int64_t key_dim = key_heads * kd, value_dim = value_heads * vd;
  const int64_t tokens = keys.size(0);
  TORCH_CHECK(keys.is_cuda() && keys.scalar_type() == torch::kFloat32 && keys.dim() == 2 && keys.is_contiguous() &&
                  keys.size(1) == 2 * key_dim && aligned16(keys),
              "gdn_rule: keys must be contiguous fp32 [tokens, 2 * key dim], 16-byte aligned");
  TORCH_CHECK(gates.is_cuda() && gates.scalar_type() == torch::kFloat32 && gates.dim() == 2 &&
                  gates.is_contiguous() && gates.size(0) == tokens && gates.size(1) == key_heads + 2 * value_heads,
              "gdn_rule: gates must be contiguous fp32 [tokens, key heads + 2 * value heads]");
  TORCH_CHECK(values.is_cuda() && values.dim() == 2 && values.is_contiguous() && values.size(0) == tokens &&
                  values.size(1) == value_dim,
              "gdn_rule: values must be contiguous [tokens, value dim]");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == values.scalar_type() &&
                  out.sizes() == values.sizes(),
              "gdn_rule: out must be contiguous, of values' shape and dtype");
  for (const torch::Tensor* index : {&starts, &lens, &slots, &keep}) {
    TORCH_CHECK(index->is_cuda() && index->scalar_type() == torch::kInt64 && index->dim() == 1 &&
                    index->is_contiguous() && index->size(0) == starts.size(0),
                "gdn_rule: starts, lens, slots and keep are contiguous int64, one entry a sequence");
  }
  TORCH_CHECK(power_of_two(kd) && kd % rows == 0 && kd / rows <= 32 && rows % 4 == 0,
              "gdn_rule: the key head dim must be a power of two, `rows` up to 32 times");
  TORCH_CHECK(power_of_two(warps) && movers >= 1 && (warps + movers) * 32 <= kMaxThreads,
              "gdn_rule: a power of two of computing warps, at least one moving warp, ", kMaxThreads / 32,
              " warps a block at most");
  TORCH_CHECK(chunk >= 1, "gdn_rule: a slot holds at least one token");
  TORCH_CHECK(starts.size(0) <= 65535 && value_heads <= 65535, "gdn_rule: too many sequences or heads for one grid");
  if (tokens == 0 || starts.size(0) == 0) return;

  Layout lay;
  lay.key_heads = static_cast<int>(key_heads);
  lay.repeat = static_cast<int>(value_heads / key_heads);
  lay.kd = static_cast<int>(kd);
  lay.kd_shift = log2_exact(kd);
  lay.vd = static_cast<int>(vd);
  lay.t_shift = log2_exact(kd / rows);
  lay.quad_shift = log2_exact(rows / 4);
  lay.cols = static_cast<int>(warps * (32 >> lay.t_shift));
  lay.cols_shift = log2_exact(lay.cols);
  lay.compute = static_cast<int>(warps * 32);
  lay.chunk = static_cast<int>(chunk);
  const int64_t slot_floats = (chunk * (2 * kd + 4 + lay.cols) + 3) / 4 * 4;
  TORCH_CHECK(2 * slot_floats * static_cast<int64_t>(sizeof(float)) <= kMaxSmemBytes, "gdn_rule: two slots of ", chunk,
              " tokens need more than the ", kMaxSmemBytes, " bytes of shared memory per block this build targets");
  lay.slot_floats = static_cast<int>(slot_floats);
  const int threads = static_cast<int>((warps + movers) * 32);

  switch (values.scalar_type()) {
    case torch::kBFloat16:
      launch_rows<Bf16>(rows, keys, gates, values, state, starts, lens, slots, keep, out, lay, threads);
      break;
    case torch::kFloat16:
      launch_rows<Fp16>(rows, keys, gates, values, state, starts, lens, slots, keep, out, lay, threads);
      break;
    case torch::kFloat32:
      launch_rows<Fp32>(rows, keys, gates, values, state, starts, lens, slots, keep, out, lay, threads);
      break;
    default: TORCH_CHECK(false, "gdn_rule: values must be bf16, fp16 or fp32");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("gdn_rule", &gdn_rule, "the Gated DeltaNet delta rule over the tokens of a prefill step",
             pybind11::arg("keys"), pybind11::arg("gates"), pybind11::arg("values"), pybind11::arg("state"),
             pybind11::arg("starts"), pybind11::arg("lens"), pybind11::arg("slots"), pybind11::arg("keep"),
             pybind11::arg("out"), pybind11::arg("key_heads"), pybind11::arg("rows"), pybind11::arg("warps"),
             pybind11::arg("movers"), pybind11::arg("chunk"));
}

#endif  // GDN_RULE_EMULATION
