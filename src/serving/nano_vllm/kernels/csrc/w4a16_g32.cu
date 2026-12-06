// W4A16 GEMM for 4-bit weights with a scale per group of 32 along K and no
// zero point (w = (q - 8) * s): compressed-tensors' pack-quantized checkpoints
// of Qwen3.5-9B. w4a16.cu's gemm_w4a16_tiled takes groups of 128 with a zero
// point (AutoAWQ); gemm_w4g32 here is that kernel with the other scales, in a
// file of its own so that w4a16.cu and the code built from it stay as they are.
//
// Layout (w4a16_g32.py): qweight is w4a16.py's tiled one, int32
// [K/16, N/64, 32, 4], each 512-byte unit the B operand of a 16 x 64 (k x n)
// tile with lane 4g + c's fragments in one 16-byte word; scales are
// [K/32, N/64, 8, 8] in T, [.., g, j] being column 64t + 8j + g, so one
// 16-byte load gives lane (g, c) the scales of its eight columns for one
// group, which is two k16 rows.
//
// What differs from gemm_w4a16_tiled:
// - a stage holds TILE_K / 32 groups of scales and no zero points; a warp
//   reads its scales with the first k16 row of each group instead of once a
//   tile (its rows of a stage are one row, or whole groups);
// - codes are dequantized against the constant 8;
// - y may be a block of columns of a wider row (y_stride): a Gated DeltaNet
//   layer's in_proj has 64 rows the checkpoint leaves in T, whose outputs sit
//   after the quantized ones in the same rows;
// - bf16 only, and no trace build.
// The schedule (persistent striped grid, chunks of rows, fp32 slots where
// blocks share a slice) is gemm_w4a16_tiled's, and w4a16.py's tiled_schedule
// and tiled_chunk_rows describe it.

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <type_traits>

namespace {

using T = __nv_bfloat16;
using T2 = __nv_bfloat162;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxStages = 4;  // at most; fewer where the shared memory per block is smaller
// The opt-in dynamic shared memory per block: the A100's 163 KB unless the
// build says otherwise (cuda_ext.py passes the device's).
#ifndef NANO_MAX_SMEM_BYTES
#define NANO_MAX_SMEM_BYTES (163 * 1024)
#endif
constexpr int kMaxSmemBytes = NANO_MAX_SMEM_BYTES;
constexpr int kMaxChunkRows = 64;  // 16 MT for the largest MT built
constexpr int kMaxRows = 512;      // rows per launch: up to 8 chunks
constexpr int kGroup = 32;         // K per scale
constexpr uint32_t kMagic = 0x43004300u;  // 128.0 in both halves
constexpr uint32_t kBias = 0x43084308u;   // 136.0 in both halves

__device__ __forceinline__ T2 as_t2(uint32_t bits) { return *reinterpret_cast<T2*>(&bits); }

// (a & b) | c in one instruction.
__device__ __forceinline__ uint32_t and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));  // 0xEA = (0xF0 & 0xCC) | 0xAA
  return d;
}

// One pair of codes (mask shift 4i) as the packed bits of q - 8: OR-ing a
// code into the mantissa of 128.0 (an ulp of 1) gives 128 + q, and one packed
// subtraction of 136 leaves q - 8 exactly.
__device__ __forceinline__ uint32_t dequant_pair(uint32_t word, int i) {
  const uint32_t bits = and_or(word >> (4 * i), 0x000F000Fu, kMagic);
  const T2 v = __hsub2(as_t2(bits), as_t2(kBias));
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, int src_bytes) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ uint32_t broadcast_scale(T s) {
  T2 v;
  v.x = s;
  v.y = s;
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t hmul2_bits(uint32_t a, uint32_t b) {
  const T2 v = __hmul2(as_t2(a), as_t2(b));
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
  __align__(16) T out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = __float2bfloat16(v[i]);
  return *reinterpret_cast<const uint4*>(out);
}

__device__ __forceinline__ void add8(float (&sum)[8], float4 lo, float4 hi) {
  sum[0] += lo.x; sum[1] += lo.y; sum[2] += lo.z; sum[3] += lo.w;
  sum[4] += hi.x; sum[5] += hi.y; sum[6] += hi.z; sum[7] += hi.w;
}

// w4a16.cu's TiledShape with TILE_K / 32 groups of scales a stage and no zero points.
template <int MT, int TILE_K, int TILE_N>
struct Shape {
  static constexpr int kCols = TILE_N / 64;           // n64 columns per slice
  static constexpr int kKRows = TILE_K / 16;          // k16 rows per stage
  static constexpr int kWarpsPerCol = kWarps / kCols;
  static constexpr int kRowsPerWarp = kKRows / kWarpsPerCol;
  static constexpr int kRows = 16 * MT;               // rows of x, padded
  static constexpr int kAChunks = TILE_K / 8;         // 16-byte chunks per row of the x tile
  static constexpr int kABytes = kRows * TILE_K * 2;
  static constexpr int kBWords = kKRows * kCols * 32;  // 16-byte words of weights per stage
  static constexpr int kGroups = TILE_K / kGroup;      // scale groups per stage
  static constexpr int kSWords = kGroups * kCols * 8;  // 16-byte words of scales per stage
  static constexpr int kStageBytes = kABytes + 16 * (kBWords + kSWords);
  static constexpr int kTileStride = TILE_N + 8;  // fp32 slice tile row; the pad spreads banks
  static constexpr int kPartFloats = kRows * kTileStride;
  static constexpr int kMaxSmem = kMaxSmemBytes;
  // As many stages (up to kMaxStages, at least 2) as fit next to one slice
  // tile; every shape takes 4 on the A100. kFits is false when not even 2 do.
  static constexpr int kFixedBytes = kPartFloats * 4 + 16;
  static constexpr int kStages = kMaxStages * kStageBytes + kFixedBytes <= kMaxSmem ? kMaxStages
                                 : 3 * kStageBytes + kFixedBytes <= kMaxSmem        ? 3
                                                                                    : 2;
  static constexpr bool kFits = kStages * kStageBytes + kFixedBytes <= kMaxSmem;
  static constexpr int kTileOffset = kStages * kStageBytes;
  // One fp32 tile per warp of a column but the last, when they fit (w4a16.cu).
  static constexpr bool kParallel = MT <= 2 && kWarpsPerCol >= 3 &&
      kTileOffset + (kWarpsPerCol - 1) * kPartFloats * 4 + 16 <= kMaxSmem;
  static constexpr int kFlagOffset = kTileOffset + (kParallel ? kWarpsPerCol - 1 : 1) * kPartFloats * 4;
  static constexpr int kSmemBytes = kFlagOffset + 16;
  // Otherwise, at the last slice end, one fp32 tile per warp laid over the drained stages.
  static constexpr bool kSpreadFits = !kParallel && kWarpsPerCol * kPartFloats * 4 <= kTileOffset;
  static_assert(kStageBytes % 128 == 0, "stages start on 128-byte lines");
  static_assert(!kFits || kSmemBytes <= kMaxSmem, "shared memory per block");
  static_assert(kKRows % kWarpsPerCol == 0 && kRowsPerWarp >= 1, "the warps of a column split the k16 rows");
  static_assert(kAChunks >= 8, "the x swizzle spans 8 chunks");
  static_assert(kBWords % kThreads == 0 && kSWords <= kThreads, "whole cp.async rounds");
  static_assert(kRowsPerWarp == 1 || kRowsPerWarp % 2 == 0, "a warp's k16 rows are one row or whole groups");
};

template <int MT, int TILE_K, int TILE_N>
__global__ void __launch_bounds__(kThreads, 1) gemm_w4g32_kernel(
    const T* __restrict__ x,
    const uint4* __restrict__ qweight,
    const uint4* __restrict__ scales,
    T* __restrict__ y,
    float* __restrict__ slots,
    int* __restrict__ counters,
    int rows,
    int n,
    int k,
    int y_stride,
    int iters,
    int chunk_blocks) {
  using Sh = Shape<MT, TILE_K, TILE_N>;
  constexpr int R = Sh::kRowsPerWarp;
  // This block's chunk of rows and its place among the chunk's blocks.
  const int chunk = blockIdx.x / chunk_blocks;
  const int block = blockIdx.x - chunk * chunk_blocks;
  const int m = min(Sh::kRows, rows - chunk * Sh::kRows);
  x += static_cast<int64_t>(chunk) * Sh::kRows * k;
  y += static_cast<int64_t>(chunk) * Sh::kRows * y_stride;
  slots += static_cast<int64_t>(chunk) * (chunk_blocks + n / TILE_N) * Sh::kRows * TILE_N;
  counters += chunk * (n / TILE_N);
  // Everything lives in the dynamic allocation, which then starts at shared
  // address 0, so the stages sit on 128-byte lines (w4a16.cu).
  extern __shared__ __align__(128) unsigned char smem[];
  int& last_block = *reinterpret_cast<int*>(smem + Sh::kFlagOffset);
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int g = lane / 4;
  const int c = lane % 4;
  const int col = warp % Sh::kCols;  // this warp's n64 column of the slice
  const int row0 = (warp / Sh::kCols) * R;  // its first k16 row of each stage
  const int k_tiles = k / TILE_K;
  const int units = n / 64;  // weight units per k16 row
  const int total = k_tiles * (n / TILE_N);
  const int begin = block * iters;
  const int end = min(begin + iters, total);
  if (begin >= end) return;
  float* tile = reinterpret_cast<float*>(smem + Sh::kTileOffset);
  auto stage = [&](int s) { return smem + s * Sh::kStageBytes; };

  // Rows m .. 16 MT - 1 of x are never loaded: zero them once in every stage.
  {
    const int pad = (Sh::kRows - m) * Sh::kAChunks;
    for (int i = tid; i < Sh::kStages * pad; i += kThreads)
      reinterpret_cast<uint4*>(stage(i / pad))[m * Sh::kAChunks + i % pad] = make_uint4(0, 0, 0, 0);
  }

  // This thread's weight words of a stage sit at fixed offsets from the
  // tile's first unit: computed once, then each load adds the tile's base.
  int b_off[Sh::kBWords / kThreads];
#pragma unroll
  for (int j = 0; j < Sh::kBWords / kThreads; ++j) {
    const int i = tid + j * kThreads;
    const int unit = i / 32;  // k16 row unit / kCols, column unit % kCols
    b_off[j] = ((unit / Sh::kCols) * units + unit % Sh::kCols) * 32 + i % 32;
  }
  // Likewise for x: thread tid copies chunk tid % kAChunks of rows
  // tid / kAChunks + j * kARowStep. kARowStep is a multiple of 8, so the
  // swizzle is the same for all of them.
  constexpr int kARowStep = kThreads / Sh::kAChunks;
  constexpr int kAJobs = (Sh::kRows + kARowStep - 1) / kARowStep;
  static_assert(kThreads % Sh::kAChunks == 0 && kARowStep % 8 == 0, "one swizzle per thread");
  const int a_row = tid / Sh::kAChunks;
  const int a_ch = tid % Sh::kAChunks;
  const T* x_thread = x + static_cast<int64_t>(a_row) * k + a_ch * 8;
  const int a_dst = a_row * TILE_K + (a_ch ^ (a_row % 8)) * 8;
  const int a_step = kARowStep * k;
  unsigned a_rows = 0;  // bit j: row a_row + j * kARowStep is below m
#pragma unroll
  for (int j = 0; j < kAJobs; ++j) a_rows |= (a_row + j * kARowStep < m ? 1u : 0u) << j;
  // The load stream runs kStages - 1 tiles ahead of the compute stream. Its
  // x and weight pointers step one k tile at a time and restart at each slice.
  int ld_t = begin;
  int ld_slice = begin / k_tiles;
  int ld_kr = begin - ld_slice * k_tiles;
  const int b_step = Sh::kKRows * units * 32;  // uint4 per k tile
  auto b_slice = [&](int slice) { return qweight + slice * Sh::kCols * 32; };
  const T* ld_x = x_thread + ld_kr * TILE_K;
  const uint4* ld_b = b_slice(ld_slice) + static_cast<int64_t>(ld_kr) * b_step;
  auto load = [&](int s) {
    T* a = reinterpret_cast<T*>(stage(s));
#pragma unroll
    for (int j = 0; j < kAJobs; ++j)
      if (a_rows >> j & 1) cp_async_16(a + a_dst + j * kARowStep * TILE_K, ld_x + j * a_step, 16);
    uint4* b = reinterpret_cast<uint4*>(stage(s) + Sh::kABytes);
#pragma unroll
    for (int j = 0; j < Sh::kBWords / kThreads; ++j) cp_async_16(b + tid + j * kThreads, ld_b + b_off[j], 16);
    if (tid < Sh::kSWords) {
      const int group = ld_kr * Sh::kGroups + tid / (Sh::kCols * 8);
      cp_async_16(b + Sh::kBWords + tid,
                  scales + (static_cast<int64_t>(group) * units + ld_slice * Sh::kCols) * 8 + tid % (Sh::kCols * 8), 16);
    }
  };
  auto load_next = [&](int s) {
    if (ld_t < end) load(s);
    cp_async_commit();  // an empty group past the end keeps the wait counts uniform
    ++ld_t;
    if (++ld_kr == k_tiles) {
      ld_kr = 0;
      ++ld_slice;
      ld_x = x_thread;
      ld_b = b_slice(ld_slice);
    } else {
      ld_x += TILE_K;
      ld_b += b_step;
    }
  };

  float acc[MT][8][4];
  auto zero_acc = [&]() {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[mt][j][r] = 0.f;
  };

  // The fragments of one k16 row: x by ldmatrix (lane l addresses row l % 16
  // of the m16 tile and k8 half l / 16, giving a0..a3 = rows g / g + 8 at k 2c
  // and 2c + 8, the mma A layout), the weights by one 16-byte shared load.
  auto fetch = [&](int s, int r, uint32_t (&af)[MT][4], uint4& bw) {
    const T* a = reinterpret_cast<const T*>(stage(s));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
      ldmatrix_x4(af[mt], a + (16 * mt + lane % 16) * TILE_K + ((2 * r + lane / 16) ^ (lane % 8)) * 8);
    bw = reinterpret_cast<const uint4*>(stage(s) + Sh::kABytes)[(r * Sh::kCols + col) * 32 + lane];
  };
  // The scales of this lane's eight columns (n8 tiles 0..7, column g) for the
  // group of k16 row r; kept packed and broadcast to both halves where used.
  auto fetch_scales = [&](int s, int r) {
    return reinterpret_cast<const uint4*>(stage(s) + Sh::kABytes)[Sh::kBWords + ((r / 2) * Sh::kCols + col) * 8 + g];
  };
  auto mma_row = [&](const uint32_t (&af)[MT][4], const uint4& bw, const uint4& packed_scales) {
    const uint32_t* words = reinterpret_cast<const uint32_t*>(&bw);
    const T* s8 = reinterpret_cast<const T*>(&packed_scales);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t sc[2] = {broadcast_scale(s8[2 * i]), broadcast_scale(s8[2 * i + 1])};
      uint32_t bf[4];  // b0, b1 of n8 tile 2i, then of tile 2i + 1
#pragma unroll
      for (int p = 0; p < 4; ++p) bf[p] = hmul2_bits(dequant_pair(words[i], p), sc[p / 2]);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816(acc[mt][2 * i], af[mt], bf[0], bf[1]);
        mma16816(acc[mt][2 * i + 1], af[mt], bf[2], bf[3]);
      }
    }
  };

  // Every thread runs this (it has barriers). The block's sum of the slice
  // is ((w0 + w1) + w2) + ... over the column's warps w in order, whichever
  // way it is formed, so every path gives the same bits.
  auto finish_slice = [&](int slice, auto final_c) {
    constexpr bool final_end = decltype(final_c)::value;  // the block's last slice end, after the main loop
    const int first = slice * k_tiles;
    const int lo = first / iters;  // the blocks whose stripes meet this slice
    const int hi = (first + k_tiles - 1) / iters;
    // A shared slice's counter, read now so the load overlaps the warps'
    // sums: when every other block has already arrived, this one is the last
    // and needs neither its own slot nor the atomic.
    int seen = -1;
    if (lo != hi && tid == 0) seen = ld_acquire(counters + slice);
    // acc[mt][j] holds rows g, g + 8 of m16 tile mt at columns 2c, 2c + 1 of
    // n8 tile j. With room for a tile per warp but the last (kParallel), all
    // warps of a column but the last store theirs at once, and the last adds
    // them in order and its own into the first. Else, at the block's last
    // slice end, the drained stages hold one copy per warp (spread) and
    // readers add them in warp order. Else the column's warps add into one
    // tile in turn.
    constexpr bool spread = Sh::kSpreadFits && final_end;
    float* parts = reinterpret_cast<float*>(smem);
    const int kw = warp / Sh::kCols;
    auto store_acc = [&](float* dst, bool add) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float2* p = reinterpret_cast<float2*>(dst + (16 * mt + g + 8 * h) * Sh::kTileStride + col * 64 + 8 * j + 2 * c);
            float2 v = make_float2(acc[mt][j][2 * h], acc[mt][j][2 * h + 1]);
            if (add) {
              const float2 o = *p;
              v = make_float2(o.x + v.x, o.y + v.y);
            }
            *p = v;
          }
    };
    auto decide = [&]() {  // before the barrier that ends the sums
      if (tid == 0) last_block = seen == hi - lo ? 2 : 0;  // 2: last already, skip the slot
    };
    if constexpr (Sh::kParallel) {
      if (kw < Sh::kWarpsPerCol - 1) store_acc(tile + kw * Sh::kPartFloats, false);
      __syncthreads();
      if (kw == Sh::kWarpsPerCol - 1) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int at = (16 * mt + g + 8 * h) * Sh::kTileStride + col * 64 + 8 * j + 2 * c;
              float2 v = *reinterpret_cast<const float2*>(tile + at);
#pragma unroll
              for (int w = 1; w < Sh::kWarpsPerCol - 1; ++w) {
                const float2 o = *reinterpret_cast<const float2*>(tile + w * Sh::kPartFloats + at);
                v = make_float2(v.x + o.x, v.y + o.y);
              }
              v = make_float2(v.x + acc[mt][j][2 * h], v.y + acc[mt][j][2 * h + 1]);
              *reinterpret_cast<float2*>(tile + at) = v;
            }
      }
      decide();
      __syncthreads();
    } else if constexpr (spread) {
      __syncthreads();  // every warp is done with the last stage
      store_acc(parts + kw * Sh::kPartFloats, false);
      decide();
      __syncthreads();
    } else {
#pragma unroll
      for (int w = 0; w < Sh::kWarpsPerCol; ++w) {
        if (kw == w) store_acc(tile, w > 0);
        if (w == Sh::kWarpsPerCol - 1) decide();
        __syncthreads();
      }
    }
    zero_acc();
    // The block's sum at 4 columns from 4 * v4 of a row.
    auto block_sum4 = [&](int row, int v4) {
      if (!spread) return *reinterpret_cast<const float4*>(tile + row * Sh::kTileStride + 4 * v4);
      float4 b = *reinterpret_cast<const float4*>(parts + row * Sh::kTileStride + 4 * v4);
#pragma unroll
      for (int w = 1; w < Sh::kWarpsPerCol; ++w) {
        const float4 o = *reinterpret_cast<const float4*>(parts + w * Sh::kPartFloats + row * Sh::kTileStride + 4 * v4);
        b = make_float4(b.x + o.x, b.y + o.y, b.z + o.z, b.w + o.w);
      }
      return b;
    };
    T* ys = y + slice * TILE_N;
    constexpr int kVecs = TILE_N / 8;  // 8 outputs per thread and step
    if (lo == hi) {
      for (int i = tid; i < m * kVecs; i += kThreads) {
        const int row = i / kVecs;
        const int v = i % kVecs;
        float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        add8(sum, block_sum4(row, 2 * v), block_sum4(row, 2 * v + 1));
        *reinterpret_cast<uint4*>(ys + static_cast<int64_t>(row) * y_stride + 8 * v) = pack8(sum);
      }
      __syncthreads();  // the tile is rewritten at the next slice
      return;
    }
    const int64_t slot_floats = Sh::kRows * TILE_N;
    const bool early = last_block == 2;
    if (!early) {
      float* mine = slots + (block + slice) * slot_floats;
      for (int i = tid; i < m * TILE_N / 4; i += kThreads) {
        const int row = i / (TILE_N / 4);
        const int v = i % (TILE_N / 4);
        __stcg(reinterpret_cast<float4*>(mine + row * TILE_N) + v, block_sum4(row, v));
      }
      // Release and acquire in one atomic: the barrier orders every thread's
      // slot stores before thread 0's release, and the barrier after it
      // orders the last block's L2 reads (ld.cg) after its acquire.
      __syncthreads();
      if (tid == 0) last_block = atom_add_acq_rel(counters + slice, 1) == hi - lo;
      __syncthreads();
    }
    if (last_block) {
      // Slots read before any is added, so their L2 latencies overlap: a few
      // at a time while the next tile's fragments fill the registers, four
      // at the last slice end, which runs after the loop.
      auto sum_slots = [&](auto batch) {
        constexpr int kBatch = decltype(batch)::value;
        for (int i = tid; i < m * kVecs; i += kThreads) {
          const int row = i / kVecs;
          const int v = i % kVecs;
          float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          for (int blk0 = lo; blk0 <= hi; blk0 += kBatch) {  // block order, whoever arrived last
            float4 part[kBatch][2];
#pragma unroll
            for (int q = 0; q < kBatch; ++q) {
              const int blk = blk0 + q;
              if (blk > hi) break;
              if (blk == block) {
                part[q][0] = block_sum4(row, 2 * v);
                part[q][1] = block_sum4(row, 2 * v + 1);
              } else {
                const float4* src =
                    reinterpret_cast<const float4*>(slots + (blk + slice) * slot_floats + row * TILE_N + 8 * v);
                part[q][0] = __ldcg(src);
                part[q][1] = __ldcg(src + 1);
              }
            }
#pragma unroll
            for (int q = 0; q < kBatch; ++q)
              if (blk0 + q <= hi) add8(sum, part[q][0], part[q][1]);
          }
          *reinterpret_cast<uint4*>(ys + static_cast<int64_t>(row) * y_stride + 8 * v) = pack8(sum);
        }
      };
      constexpr int kBatch = final_end ? 4 : (MT >= 4 ? 1 : (MT == 3 ? 2 : 4));
      sum_slots(std::integral_constant<int, kBatch>{});
      if (tid == 0) counters[slice] = 0;  // ready for the next call
    }
    __syncthreads();
  };

  // Main loop. A warp holds the fragments of its next k16 row while it
  // multiplies the current one; before its last row of a stage it refills
  // the oldest stage, waits for the next one and fetches that stage's first
  // row, so stage changes leave no bubble. The scales follow the same double
  // buffer: a row that opens a group (the first of a stage, and every second
  // one after it) brings the group's, read a row ahead of their first use.
  // Those reads of a stage all precede this warp's arrival at the stage's
  // last barrier, before which no warp can refill it.
  zero_acc();
#pragma unroll
  for (int s = 0; s < Sh::kStages - 1; ++s) load_next(s);
  cp_async_wait<Sh::kStages - 2>();
  __syncthreads();
  uint32_t a_cur[MT][4], a_nxt[MT][4];
  uint4 b_cur, b_nxt;
  fetch(0, row0, a_cur, b_cur);
  uint4 sc_cur = fetch_scales(0, row0), sc_nxt = sc_cur;
  int s = 0;
  int slice = begin / k_tiles;
  int kr = begin - slice * k_tiles;
  for (int t = begin; t < end; ++t) {
    const int s_next = s + 1 == Sh::kStages ? 0 : s + 1;
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
      if (rr + 1 < R) {
        fetch(s, row0 + rr + 1, a_nxt, b_nxt);
        if ((rr + 1) % 2 == 0) sc_nxt = fetch_scales(s, row0 + rr + 1);
      } else {
        load_next(s == 0 ? Sh::kStages - 1 : s - 1);  // the stage of tile t - 1, read by everyone
        cp_async_wait<Sh::kStages - 2>();             // tile t + 1 has landed
        __syncthreads();
        // Past the last tile this reads a stale stage, unused: unconditional,
        // the double buffer needs no register copies around the branch.
        fetch(s_next, row0, a_nxt, b_nxt);
        sc_nxt = fetch_scales(s_next, row0);
      }
      mma_row(a_cur, b_cur, sc_cur);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) a_cur[mt][q] = a_nxt[mt][q];
      b_cur = b_nxt;
      sc_cur = sc_nxt;
    }
    s = s_next;
    if (kr == k_tiles - 1 && t != end - 1) finish_slice(slice, std::false_type{});
    if (++kr == k_tiles) {
      kr = 0;
      ++slice;
    }
  }
  // Outside the loop, so its registers do not crowd the main loop's.
  finish_slice((end - 1) / k_tiles, std::true_type{});
  cp_async_wait<0>();
}

// The weight back to [N, K] in T, for batches too big for the GEMM kernel. A
// block takes one 128 x 64 (k x n) piece, four groups: each lane dequantizes
// its 32 codes into a shared tile, which is then written out in 16-byte row
// stores. (q - 8) exactly, times the scale in fp32, rounded once: the values
// the GEMM kernel multiplies by.
__global__ void __launch_bounds__(256) dequantize_w4g32_kernel(
    const uint4* __restrict__ qweight, const uint4* __restrict__ scales, T* __restrict__ out, int n, int k) {
  constexpr int kStride = 128 + 8;  // T per row of the piece
  __shared__ __align__(16) T piece[64 * kStride];
  const int piece_k = blockIdx.x;  // 128 values of K
  const int t = blockIdx.y;        // 64 values of N
  const int units = n / 64;
  const int r = threadIdx.x / 32;  // k16 row of the piece
  const int lane = threadIdx.x % 32;
  const int g = lane / 4;
  const int c = lane % 4;
  const uint4 packed = qweight[(static_cast<int64_t>(piece_k * 8 + r) * units + t) * 32 + lane];
  const uint4 packed_scales = scales[(static_cast<int64_t>(piece_k * 4 + r / 2) * units + t) * 8 + g];
  const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
  const T* s8 = reinterpret_cast<const T*>(&packed_scales);
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int j = 2 * i + p / 2;  // n8 tile
      const float2 f = __bfloat1622float2(as_t2(dequant_pair(words[i], p)));
      const float scale = __bfloat162float(s8[j]);
      T* dst = piece + (8 * j + g) * kStride + 16 * r + 8 * (p % 2) + 2 * c;
      dst[0] = __float2bfloat16(f.x * scale);
      dst[1] = __float2bfloat16(f.y * scale);
    }
  __syncthreads();
  for (int i = threadIdx.x; i < 64 * 16; i += 256) {
    const int row = i / 16;
    const int v = i % 16;
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(t * 64 + row) * k + piece_k * 128 + 8 * v) =
        *reinterpret_cast<const uint4*>(piece + row * kStride + 8 * v);
  }
}

template <int MT, int TILE_K, int TILE_N>
void launch(const torch::Tensor& x, const torch::Tensor& qweight, const torch::Tensor& scales,
            const torch::Tensor& counters, torch::Tensor& out, int64_t col0, int grid, cudaStream_t stream) {
  using Sh = Shape<MT, TILE_K, TILE_N>;
  if constexpr (!Sh::kFits) {
    TORCH_CHECK(false, "gemm_w4g32: ", TILE_K, "x", TILE_N, " tiles at MT ", MT, " need more than the ",
                kMaxSmemBytes, " bytes of shared memory per block this build targets");
  } else {
    const auto kernel = gemm_w4g32_kernel<MT, TILE_K, TILE_N>;
    static bool configured = false;  // once per instantiation; the first call runs before any capture
    if (!configured) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Sh::kSmemBytes));
      configured = true;
    }
    const int m = static_cast<int>(x.size(0));
    const int k = static_cast<int>(x.size(1));
    const int n = static_cast<int>(qweight.size(1) * 64);
    const int slices = n / TILE_N;
    const int total = (k / TILE_K) * slices;
    // Chunks of 16 MT rows share the grid; each stripes the whole weight.
    const int chunks = (m + Sh::kRows - 1) / Sh::kRows;
    const int chunk_grid = std::max(1, grid / chunks);
    const int iters = (total + chunk_grid - 1) / chunk_grid;
    const int chunk_blocks = (total + iters - 1) / iters;
    TORCH_CHECK(counters.numel() >= static_cast<int64_t>(chunks) * slices,
                "gemm_w4g32: counters must have one entry per slice and chunk of rows");
    // Partial sums of slices shared by several blocks; slot (block + slice) of the chunk's.
    torch::Tensor slots = torch::empty({static_cast<int64_t>(chunks) * (chunk_blocks + slices) * Sh::kRows * TILE_N},
                                       x.options().dtype(torch::kFloat32));
    kernel<<<chunks * chunk_blocks, kThreads, Sh::kSmemBytes, stream>>>(
        static_cast<const T*>(x.data_ptr()), static_cast<const uint4*>(qweight.data_ptr()),
        static_cast<const uint4*>(scales.data_ptr()), static_cast<T*>(out.data_ptr()) + col0,
        slots.data_ptr<float>(), counters.data_ptr<int>(), m, n, k, static_cast<int>(out.size(1)), iters,
        chunk_blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

// m16 tiles per chunk of rows: up to 64 rows one chunk, past that the fewest
// 64-row chunks, evened out (w4a16.py's tiled_chunk_rows).
int chunk_mt(int64_t rows) {
  const int64_t chunks = (rows + kMaxChunkRows - 1) / kMaxChunkRows;
  return static_cast<int>((rows + 16 * chunks - 1) / (16 * chunks));
}

void check_weight(const torch::Tensor& qweight, const torch::Tensor& scales) {
  TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(), "w4g32: CUDA tensors expected");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt32 && qweight.dim() == 4 && qweight.is_contiguous() &&
                  qweight.size(2) == 32 && qweight.size(3) == 4 && qweight.size(0) % 8 == 0,
              "w4g32: qweight must be a contiguous int32 [K/16, N/64, 32, 4] tensor, K a multiple of 128");
  TORCH_CHECK(scales.scalar_type() == torch::kBFloat16, "w4g32: bf16 scales expected");
  TORCH_CHECK(scales.dim() == 4 && scales.is_contiguous() && scales.size(0) == qweight.size(0) / 2 &&
                  scales.size(1) == qweight.size(1) && scales.size(2) == 8 && scales.size(3) == 8,
              "w4g32: scales must be a contiguous [K/32, N/64, 8, 8] tensor");
}

bool aligned16(const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; }

}  // namespace

// y = x @ dequant(W)^T into columns [col0, col0 + N) of out's rows. The
// (MT, TILE_K, TILE_N) built are w4a16_g32.py's TILES_BY_MT.
void gemm_w4g32(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales, torch::Tensor counters,
                torch::Tensor out, int64_t col0, int64_t tile_k, int64_t tile_n, int64_t grid) {
  check_weight(qweight, scales);
  const int64_t k = qweight.size(0) * 16;
  const int64_t n = qweight.size(1) * 64;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.size(1) == k && aligned16(x) &&
                  x.scalar_type() == torch::kBFloat16,
              "gemm_w4g32: x must be a contiguous, 16-byte aligned bf16 [M, K] CUDA tensor");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= kMaxRows, "gemm_w4g32: 1 to ", kMaxRows, " rows per launch");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == x.scalar_type() && out.dim() == 2 &&
                  out.size(0) == x.size(0) && aligned16(out),
              "gemm_w4g32: out must be a contiguous, 16-byte aligned [M, columns] tensor of x's dtype");
  TORCH_CHECK(col0 >= 0 && col0 % 8 == 0 && out.size(1) % 8 == 0 && col0 + n <= out.size(1),
              "gemm_w4g32: out's rows must hold N columns from col0, both multiples of 8");
  TORCH_CHECK(tile_n > 0 && n % tile_n == 0 && tile_k > 0 && k % tile_k == 0,
              "gemm_w4g32: TILE_N must divide N and TILE_K must divide K");
  TORCH_CHECK(counters.is_cuda() && counters.scalar_type() == torch::kInt32 && counters.is_contiguous(),
              "gemm_w4g32: counters must be a zeroed int32 CUDA tensor");
  TORCH_CHECK(grid >= 1, "gemm_w4g32: grid must be positive");
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int mt = chunk_mt(x.size(0));
  const int gr = static_cast<int>(grid);
  if (tile_k == 128 && tile_n == 128 && mt == 1) return launch<1, 128, 128>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 128 && tile_n == 128 && mt == 2) return launch<2, 128, 128>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 128 && tile_n == 128 && mt == 3) return launch<3, 128, 128>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 128 && tile_n == 128 && mt == 4) return launch<4, 128, 128>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 256 && tile_n == 128 && mt == 1) return launch<1, 256, 128>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 256 && tile_n == 128 && mt == 2) return launch<2, 256, 128>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 64 && tile_n == 256 && mt == 1) return launch<1, 64, 256>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 64 && tile_n == 256 && mt == 2) return launch<2, 64, 256>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 64 && tile_n == 256 && mt == 3) return launch<3, 64, 256>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 64 && tile_n == 256 && mt == 4) return launch<4, 64, 256>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 64 && tile_n == 128 && mt == 3) return launch<3, 64, 128>(x, qweight, scales, counters, out, col0, gr, stream);
  if (tile_k == 64 && tile_n == 128 && mt == 4) return launch<4, 64, 128>(x, qweight, scales, counters, out, col0, gr, stream);
  TORCH_CHECK(false, "gemm_w4g32: no kernel built for ", tile_k, "x", tile_n, " tiles and ", x.size(0), " rows");
}

// The weight as T into rows [0, N) of out, [rows >= N, K]: a caller that
// stacks rows kept in T after the quantized ones fills the rest.
void dequantize_w4g32(torch::Tensor qweight, torch::Tensor scales, torch::Tensor out) {
  check_weight(qweight, scales);
  const int64_t k = qweight.size(0) * 16;
  const int64_t n = qweight.size(1) * 64;
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16 && out.dim() == 2 &&
                  out.size(0) >= n && out.size(1) == k && aligned16(out),
              "dequantize_w4g32: out must be a contiguous, 16-byte aligned bf16 [rows >= N, K] CUDA tensor");
  if (n == 0 || k == 0) return;
  const dim3 grid(static_cast<unsigned>(k / 128), static_cast<unsigned>(n / 64));
  const auto stream = c10::cuda::getCurrentCUDAStream();
  dequantize_w4g32_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const uint4*>(qweight.data_ptr()), static_cast<const uint4*>(scales.data_ptr()),
      static_cast<T*>(out.data_ptr()), static_cast<int>(n), static_cast<int>(k));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("gemm_w4g32", &gemm_w4g32, "W4A16 GEMM for 1-512 rows, symmetric weights with scales per 32 of K",
             pybind11::arg("x"), pybind11::arg("qweight"), pybind11::arg("scales"), pybind11::arg("counters"),
             pybind11::arg("out"), pybind11::arg("col0"), pybind11::arg("tile_k"), pybind11::arg("tile_n"),
             pybind11::arg("grid"));
  module.def("dequantize_w4g32", &dequantize_w4g32, "tiled int4 weight with scales per 32 of K -> rows of out",
             pybind11::arg("qweight"), pybind11::arg("scales"), pybind11::arg("out"));
}
