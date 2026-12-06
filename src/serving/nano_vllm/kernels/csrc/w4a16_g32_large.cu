// W4A16 GEMM for prefill-sized batches of the weights w4a16_g32.cu takes: 4
// bits, a scale per group of 32 along K, no zero point (Qwen3.5-9B's
// pack-quantized checkpoints; the layout is w4a16_g32.py's).
//
// gemm_w4g32's warp dequantizes a weight fragment in its registers and
// multiplies at most 64 rows by it, so every 64 rows dequantize the whole
// weight again, and on the A100 a row costs 1.4 times what it does in cuBLAS
// on a BF16 weight. Past about 900 rows the weight was therefore written back
// to BF16 in global memory for cuBLAS: 13.8 GB written and read again per
// step of the 9B model, 12 to 19 ms whatever the rows.
//
// Here a block takes 64 MT rows by 128 columns, and a stage (64 of K) of the
// weight is dequantized once into shared memory, as the BF16 fragments the
// mma takes: each of the block's 256 threads turns one 16-byte word of codes
// into four 16-byte words of fragments. The four warps along the rows read
// the same fragments, so a value is dequantized once per 64 MT rows, and the
// main loop is a BF16 one: ldmatrix for x, one 16-byte shared load for the
// fragments of two n8 tiles, mma.
//
// A block's shared memory:
// - D + 1 stages of x, [64 MT rows, 64] in T with gemm_w4g32's swizzle;
// - 2 stages of fragments, [k16 row, n64 column, word, lane] 16-byte words:
//   lane 4g + c's b0, b1 of n8 tiles 2 * word and 2 * word + 1;
// - D + 1 stages of what was read from global memory and waits to be
//   dequantized: every thread's word of codes and the scales that go with it
//   (a copy per thread, so a thread only reads what it loaded itself). A
//   thread reads a 32-bit word of each when it dequantizes it, lanes 8 apart
//   in different orders, so that a warp's 32 reads fall in 32 banks.
// D is how many tiles ahead of the multiplication the loads run (1 or 2).
//
// One barrier a tile, placed before the tile's last k16 row is multiplied.
// By then a warp holds that row's fragments in registers, so past the barrier
// nobody reads the tile's stages again: its x stage takes the loads of tile
// t + D + 1. The fragments of tile t + 1 are written while tile t is
// multiplied, a word of codes after each of its first three rows, into the
// stage tile t - 1 was read from (free since the last barrier), and are
// complete at the barrier, after which row 0 of tile t + 1 is read.
//
// The schedule is gemm_w4g32's: a persistent grid, the chunks of rows sharing
// it, a block taking a stripe of (k tile, slice) in order. A warp's outputs
// are its own (the warps split rows and columns, not K), so a slice that one
// block computes whole goes from registers to y, and a slice shared by
// several blocks goes through fp32 slots in global memory: every block but
// the last to arrive stores its part, and the last adds the parts in block
// order, whoever arrived last, so the bits do not depend on timing.
//
// History. The first version (run s6a)
// was right and slower than dequantizing for cuBLAS: 156 to 172 TFLOPS, the
// tensor pipe busy 58 to 61% of the time against cuBLAS's 92% (run s8n). Per
// 128 mmas of a tile it ran about 430 other instructions: the dequantization
// through I2F, FMUL and F2FP, all of it after the tile's last row, and 64-bit
// address arithmetic for every load. This one dequantizes as gemm_w4g32 does
// (same bits), spreads it over the rows, keeps shared memory addresses as
// 32-bit offsets computed outside the loop and global ones as 32-bit offsets
// stepped a tile at a time.
//
// benchmarks/qwen35/emu/ runs this file's kernel on the CPU (a fiber per GPU
// thread) against the product written out in double precision;
// W4G32_LARGE_EMULATION is that build, which brings its own stand-ins for
// what the headers below declare and for the helpers written in PTX.

#ifndef W4G32_LARGE_EMULATION
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>

#include <algorithm>
#endif

namespace {

using T = __nv_bfloat16;
using T2 = __nv_bfloat162;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kTileK = 64;                 // K per stage
constexpr int kTileN = 128;                // columns per slice
constexpr int kKRows = kTileK / 16;        // k16 rows per stage
constexpr int kCols = kTileN / 64;         // n64 columns per slice
constexpr int kWarpRows = kWarps / kCols;  // warps along the rows of a chunk
constexpr int kGroup = 32;                 // K per scale
constexpr int kGroups = kTileK / kGroup;   // scale groups per stage
constexpr int kMaxChunks = 8;              // chunks of rows per launch
// The opt-in dynamic shared memory per block: the A100's 163 KB unless the
// build says otherwise (cuda_ext.py passes the device's).
#ifndef NANO_MAX_SMEM_BYTES
#define NANO_MAX_SMEM_BYTES (163 * 1024)
#endif
constexpr int kMaxSmemBytes = NANO_MAX_SMEM_BYTES;
static_assert(kKRows * kCols == kWarps, "a stage's units of codes: one per warp");

// (chunks of rows, (k tile, slice) units per block, blocks per chunk) of a
// launch over a grid of at most `grid` blocks: w4a16_g32.cu's.
struct Schedule {
  int chunks, iters, chunk_blocks;
};

inline Schedule make_schedule(int rows, int n, int k, int chunk_rows, int grid) {
  const int total = (k / kTileK) * (n / kTileN);
  const int chunks = (rows + chunk_rows - 1) / chunk_rows;
  const int chunk_grid = grid / chunks > 1 ? grid / chunks : 1;
  const int iters = (total + chunk_grid - 1) / chunk_grid;
  return {chunks, iters, (total + iters - 1) / iters};
}

#ifndef W4G32_LARGE_EMULATION

__device__ __forceinline__ void mma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Shared memory is addressed by 32-bit offsets in the shared window.
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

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

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}

__device__ __forceinline__ void sts128(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

#endif  // W4G32_LARGE_EMULATION

__device__ __forceinline__ T2 as_t2(uint32_t bits) { return *reinterpret_cast<const T2*>(&bits); }
__device__ __forceinline__ uint32_t t2_bits(T2 v) { return *reinterpret_cast<const uint32_t*>(&v); }

// Two values of T as the 32 bits of an mma operand: the first in the low half.
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  T2 v;
  v.x = __float2bfloat16(lo);
  v.y = __float2bfloat16(hi);
  return t2_bits(v);
}

constexpr uint32_t kMagic = 0x43004300u;  // 128.0 in both halves
constexpr uint32_t kBias = 0x43084308u;   // 136.0 in both halves

// A word of codes and the word of scales that goes with it (the scales of n8
// tiles 2i and 2i + 1 in its low and high halves) as four fragment words:
// b0, b1 of tile 2i, then of tile 2i + 1. Pair p holds the codes at nibbles p
// and p + 4: OR-ing a code into the mantissa of 128.0 (an ulp of 1) gives
// 128 + q, one packed subtraction leaves q - 8 exactly, and one packed
// multiplication rounds (q - 8) * s once: the bits of gemm_w4g32 and of
// dequantize_w4g32.
__device__ __forceinline__ uint4 dequant_word(uint32_t word, uint32_t scale_pair) {
  const T2 s0 = as_t2((scale_pair & 0xFFFFu) | (scale_pair << 16));
  const T2 s1 = as_t2((scale_pair >> 16) | (scale_pair & 0xFFFF0000u));
  uint32_t out[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const T2 q = __hsub2(as_t2(((word >> (4 * p)) & 0x000F000Fu) | kMagic), as_t2(kBias));
    out[p] = t2_bits(__hmul2(q, p < 2 ? s0 : s1));
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

// MT: m16 tiles a warp takes, so a chunk is 64 MT rows. D: tiles the loads
// run ahead.
template <int MT, int D>
struct Shape {
  static constexpr int kRows = kWarpRows * 16 * MT;  // rows of a chunk, padded
  static constexpr int kAStages = D + 1;
  static constexpr int kRawStages = D + 1;
  static constexpr int kAChunks = kTileK / 8;  // 16-byte chunks per row of the x tile
  static constexpr int kABytes = kRows * kTileK * 2;
  static constexpr int kBWords = kKRows * kCols * 4 * 32;  // 16-byte words of fragments per stage
  static constexpr int kBBytes = 16 * kBWords;
  static constexpr int kRawBytes = kThreads * 32;  // a word of codes and one of scales per thread
  static constexpr int kBRowBytes = kCols * 4 * 32 * 16;  // a k16 row of a fragment stage
  static constexpr int kBOffset = kAStages * kABytes;
  static constexpr int kRawOffset = kBOffset + 2 * kBBytes;
  static constexpr int kFlagOffset = kRawOffset + kRawStages * kRawBytes;
  static constexpr int kSmemBytes = kFlagOffset + 16;
  static constexpr bool kFits = kSmemBytes <= kMaxSmemBytes;
  static_assert(D >= 1, "the loads run at least one tile ahead");
  static_assert(kABytes % 128 == 0, "stages start on 128-byte lines");
  static_assert(kAChunks == 8, "the x swizzle spans 8 chunks");
  static_assert(kRows % (kThreads / kAChunks) == 0, "whole cp.async rounds of x");
};

template <int MT, int D>
__global__ void __launch_bounds__(kThreads, 1) gemm_w4g32_large_kernel(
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
  using Sh = Shape<MT, D>;
  // This block's chunk of rows and its place among the chunk's blocks.
  const int chunk = blockIdx.x / chunk_blocks;
  const int block = blockIdx.x - chunk * chunk_blocks;
  const int m = min(Sh::kRows, rows - chunk * Sh::kRows);
  x += static_cast<int64_t>(chunk) * Sh::kRows * k;
  y += static_cast<int64_t>(chunk) * Sh::kRows * y_stride;
  const int64_t slot_floats = static_cast<int64_t>(Sh::kRows) * kTileN;
  slots += static_cast<int64_t>(chunk) * 2 * chunk_blocks * slot_floats;
  counters += chunk * (n / kTileN);
#ifdef W4G32_LARGE_EMULATION
  unsigned char* const smem = emulated_smem();
#else
  // Everything lives in the dynamic allocation, so the stages sit on 128-byte
  // lines (where it starts in the shared window is the GPU's choice: the
  // A100 keeps 1 KB before it).
  extern __shared__ __align__(128) unsigned char smem[];
#endif
  int& last_block = *reinterpret_cast<int*>(smem + Sh::kFlagOffset);
  const uint32_t s0 = smem_u32(smem);
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int g = lane / 4;
  const int c = lane % 4;
  // The warp multiplies rows 16 MT wm .. of the chunk into columns 64 wn .. of
  // the slice, and dequantizes k16 row wm, n64 column wn of every stage.
  const int wn = warp % kCols;
  const int wm = warp / kCols;
  const int k_tiles = k / kTileK;
  const int units = n / 64;  // weight units per k16 row
  const int total = k_tiles * (n / kTileN);
  const int begin = block * iters;
  const int end = min(begin + iters, total);
  if (begin >= end) return;

  // This thread's addresses in shared memory, stage 0; a stage adds its offset.
  // x's stages for the copies: chunk tid % 8 of rows tid / 8 + j * kARowStep
  // (kARowStep is a multiple of 8, so the swizzle is the same for all of them).
  constexpr int kARowStep = kThreads / Sh::kAChunks;
  constexpr int kAJobs = Sh::kRows / kARowStep;
  static_assert(kARowStep % 8 == 0, "one swizzle per thread");
  const int a_row = tid / Sh::kAChunks;
  const int a_ch = tid % Sh::kAChunks;
  const uint32_t a_copy = s0 + (a_row * kTileK + (a_ch ^ (a_row % 8)) * 8) * 2;
  // x's stages for ldmatrix: lane l addresses row l % 16 of the m16 tile and
  // k8 half l / 16 of k16 row r, the 16-byte chunk (2r + l / 16) ^ (l % 8) of
  // its 128-byte row. 2r + h is 2r ^ h, so the chunk is (h ^ l % 8) ^ 2r, and
  // with the row's start a multiple of 128 bytes row r's address is row 0's
  // XOR 32 r.
  const uint32_t a_read = s0 + (16 * MT * wm + lane % 16) * kTileK * 2 + (((lane / 16) ^ (lane % 8)) << 4);
  constexpr uint32_t kMTBytes = 16 * kTileK * 2;  // an m16 tile of x
  // Fragment stages: the warp's words of a row to read, its unit to write.
  // A thread dequantizes its words in the order rot, rot ^ 1, rot ^ 2, rot ^
  // 3 (rot = lane / 8): in a raw stage word i of lane l sits in bank 4 (l %
  // 8) + i, so lanes 8 apart would otherwise read the same bank. The write
  // follows by XOR-ing bits 9 and 10 (word i is 512 i bytes into the unit) of
  // the offset from the allocation's start, a multiple of 2048 there.
  const uint32_t rot = lane / 8;
  const uint32_t b_read = s0 + Sh::kBOffset + (wn * 4 * 32 + lane) * 16;
  const uint32_t b_write = Sh::kBOffset + ((wm * kCols + wn) * 4 * 32 + lane) * 16 + 512 * rot;
  // This thread's word of codes of a raw stage; its scales sit kThreads words
  // on, so a warp's 32 words of either are neighbours in the banks.
  const uint32_t raw = s0 + Sh::kRawOffset + tid * 16;
  const uint32_t raw_read = raw + 4 * rot;
  constexpr uint32_t kScalesBytes = kThreads * 16;

  // Rows m .. 64 MT - 1 are never loaded: what the stages hold there is
  // multiplied into accumulators that are never stored.
  const T* x_thread = x + static_cast<int64_t>(a_row) * k + a_ch * 8;
  const int64_t a_step = static_cast<int64_t>(kARowStep) * k;
  unsigned a_rows = 0;  // bit j: row a_row + j * kARowStep is below m
#pragma unroll
  for (int j = 0; j < kAJobs; ++j) a_rows |= (a_row + j * kARowStep < m ? 1u : 0u) << j;
  // Its word of codes and its scales at k tile 0 of slice 0; a k tile adds
  // w_step / s_step words, a slice kCols units (a weight has fewer than 2^31
  // 16-byte words, so offsets fit an int).
  const uint4* b_thread = qweight + (static_cast<int64_t>(wm) * units + wn) * 32 + lane;
  const uint4* s_thread = scales + (static_cast<int64_t>(wm / 2) * units + wn) * 8 + g;
  const int w_step = kKRows * units * 32;
  const int s_step = kGroups * units * 8;

  // The two load streams: x runs D tiles ahead of the multiplication, the
  // codes D + 1 (they are dequantized during the tile before theirs). Each
  // keeps its k tile, its offsets in global memory and its stage's offset.
  const int slice0 = begin / k_tiles;
  const int kr0 = begin - slice0 * k_tiles;
  int a_t = begin, a_kr = kr0;
  uint32_t a_stage = 0;
  int w_t = begin, w_kr = kr0;
  int w_off = slice0 * kCols * 32 + kr0 * w_step;
  int s_off = slice0 * kCols * 8 + kr0 * s_step;
  uint32_t w_stage = 0;
  auto load_a = [&]() {
    if (a_t < end) {
      const T* src = x_thread + a_kr * kTileK;
#pragma unroll
      for (int j = 0; j < kAJobs; ++j) {
        if (a_rows >> j & 1) cp_async_16(a_copy + a_stage + j * kARowStep * kTileK * 2, src);
        src += a_step;
      }
    }
    ++a_t;
    if (++a_kr == k_tiles) a_kr = 0;
    a_stage = a_stage + Sh::kABytes == Sh::kAStages * Sh::kABytes ? 0 : a_stage + Sh::kABytes;
  };
  auto load_w = [&]() {
    if (w_t < end) {
      cp_async_16(raw + w_stage, b_thread + w_off);
      cp_async_16(raw + w_stage + kScalesBytes, s_thread + s_off);
    }
    ++w_t;
    w_off += w_step;
    s_off += s_step;
    if (++w_kr == k_tiles) {  // back to k tile 0, one slice on
      w_kr = 0;
      w_off += kCols * 32 - k_tiles * w_step;
      s_off += kCols * 8 - k_tiles * s_step;
    }
    w_stage = w_stage + Sh::kRawBytes == Sh::kRawStages * Sh::kRawBytes ? 0 : w_stage + Sh::kRawBytes;
  };
  // Step s (0 to 3) of a tile's dequantization: word i = rot ^ s of the codes
  // in the raw stage at offset `from` (its 32-bit word i, and the scales'
  // word i: those of n8 tiles 2i and 2i + 1) as fragments, into the fragment
  // stage at offset `to`. The reads are issued first, so the mmas between
  // them and their use hide their latency.
  struct Pending {
    uint32_t word, scale_pair;
  };
  auto fetch_codes = [&](int s, uint32_t from) {
    const uint32_t a = (raw_read + from) ^ (4u * s);  // bits 2 and 3: the stage is 16-byte aligned
    return Pending{lds32(a), lds32(a + kScalesBytes)};
  };
  auto dequantize = [&](int s, const Pending& codes, uint32_t to) {
    sts128(s0 + ((b_write + to) ^ (512u * s)), dequant_word(codes.word, codes.scale_pair));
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
  // The fragments of k16 row r: x by ldmatrix (giving a0..a3 = rows g / g + 8
  // at k 2c and 2c + 8, the mma A layout), the weight's by four 16-byte shared
  // loads.
  uint32_t af[MT][4];
  uint4 bw[4];
  // Multiplies the row in the registers, and reads row r of the stages at
  // offsets (sa, sb) into them: each word of the weight right after its last
  // mma, x's fragments after theirs, so one set of registers holds both rows
  // and the next row's reads overlap this one's mmas.
  auto mma_row = [&](uint32_t sa, uint32_t sb, int r) {
    const uint32_t a = (a_read + sa) ^ (32u * r);
    const uint32_t b = b_read + sb + r * Sh::kBRowBytes;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816(acc[mt][2 * i], af[mt], bw[i].x, bw[i].y);
        mma16816(acc[mt][2 * i + 1], af[mt], bw[i].z, bw[i].w);
        if (i == 3) ldmatrix_x4(af[mt], a + mt * kMTBytes);
      }
      bw[i] = lds128(b + 512 * i);
    }
  };

  // Every thread runs this (a shared slice has barriers). acc[mt][j] holds
  // rows g and g + 8 of the warp's m16 tile mt at columns 2c, 2c + 1 of its
  // n8 tile j.
  auto finish_slice = [&](int slice) {
    const int first = slice * k_tiles;
    const int lo = first / iters;  // the blocks whose stripes meet this slice
    const int hi = (first + k_tiles - 1) / iters;
    const int row0 = 16 * MT * wm + g;
    const int col0 = 64 * wn + 2 * c;
    T* ys = y + slice * kTileN + col0;
    auto store = [&](int row, int j, float2 v) {
      *reinterpret_cast<uint32_t*>(ys + static_cast<int64_t>(row) * y_stride + 8 * j) = pack2(v.x, v.y);
    };
    if (lo == hi) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = row0 + 16 * mt + 8 * h;
          if (row < m) {
#pragma unroll
            for (int j = 0; j < 8; ++j) store(row, j, make_float2(acc[mt][j][2 * h], acc[mt][j][2 * h + 1]));
          }
        }
      zero_acc();
      return;
    }
    // A block's part of a shared slice: slot 2 * block, or 2 * block + 1 when
    // the slice is not the first of its stripe (a stripe's first and last
    // slices are the only ones it can share).
    auto slot = [&](int blk) {
      return slots + (2 * blk + (slice != blk * iters / k_tiles ? 1 : 0)) * slot_floats + col0;
    };
    // When every other block has already arrived, this one is the last and
    // needs neither its own slot nor the atomic.
    if (tid == 0) last_block = ld_acquire(counters + slice) == hi - lo ? 2 : 0;
    __syncthreads();
    if (last_block != 2) {
      float* mine = slot(block);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = row0 + 16 * mt + 8 * h;
          if (row < m) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
              __stcg(reinterpret_cast<float2*>(mine + row * kTileN + 8 * j),
                     make_float2(acc[mt][j][2 * h], acc[mt][j][2 * h + 1]));
          }
        }
      // Release and acquire in one atomic: the barrier orders every thread's
      // slot stores before thread 0's release, and the barrier after it
      // orders the last block's L2 reads (ld.cg) after its acquire.
      __syncthreads();
      if (tid == 0) last_block = atom_add_acq_rel(counters + slice, 1) == hi - lo;
      __syncthreads();
    }
    if (last_block) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = row0 + 16 * mt + 8 * h;
          if (row < m) {
            float2 sum[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) sum[j] = make_float2(0.f, 0.f);
            for (int blk = lo; blk <= hi; ++blk) {  // block order, whoever arrived last
              float2 part[8];
              if (blk == block) {
#pragma unroll
                for (int j = 0; j < 8; ++j) part[j] = make_float2(acc[mt][j][2 * h], acc[mt][j][2 * h + 1]);
              } else {
                const float* src = slot(blk) + row * kTileN;
#pragma unroll
                for (int j = 0; j < 8; ++j) part[j] = __ldcg(reinterpret_cast<const float2*>(src + 8 * j));
              }
#pragma unroll
              for (int j = 0; j < 8; ++j) sum[j] = make_float2(sum[j].x + part[j].x, sum[j].y + part[j].y);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) store(row, j, sum[j]);
          }
        }
      if (tid == 0) counters[slice] = 0;  // ready for the next call
    }
    // Not needed for the flag (it is not written again before a tile's
    // barrier): without a barrier here ptxas spills 0.5 KB of the 256-row
    // build's registers.
    __syncthreads();
    zero_acc();
  };

  // Before the loop: x of tile 0, the fragments of tile 0, the codes of tile
  // 1 landed, and the D groups of loads the loop's waits count on (x of tiles
  // 1 .. D, codes of tiles 2 .. D + 1; the last of them goes to tile 0's raw
  // stage, read by then).
  zero_acc();
  load_a();
  load_w();
  cp_async_commit();
  load_w();
  cp_async_commit();
  cp_async_wait<0>();
#pragma unroll
  for (int i = 0; i < 4; ++i) dequantize(i, fetch_codes(i, 0), 0);
#pragma unroll
  for (int d = 0; d < D; ++d) {
    load_a();
    load_w();
    cp_async_commit();
  }
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) ldmatrix_x4(af[mt], a_read + mt * kMTBytes);
#pragma unroll
  for (int i = 0; i < 4; ++i) bw[i] = lds128(b_read + 512 * i);
  uint32_t sa = 0;                // offset of tile t's x stage
  uint32_t sb = 0;                // of its fragment stage (0 or kBBytes)
  uint32_t sd = Sh::kRawBytes;    // of the raw stage of tile t + 1's codes
  int slice = slice0;
  int kr = kr0;
  for (int t = begin; t < end; ++t) {
    const uint32_t sa_next = sa + Sh::kABytes == Sh::kAStages * Sh::kABytes ? 0 : sa + Sh::kABytes;
    const uint32_t sb_next = sb ^ Sh::kBBytes;
    // Rows 1 to 3, each followed by a word of tile t + 1's codes. Past the
    // last tile the codes are stale and so are those fragments, never read.
    Pending w0 = fetch_codes(0, sd);
    mma_row(sa, sb, 1);
    Pending w1 = fetch_codes(1, sd);
    dequantize(0, w0, sb_next);
    mma_row(sa, sb, 2);
    Pending w2 = fetch_codes(2, sd);
    Pending w3 = fetch_codes(3, sd);
    dequantize(1, w1, sb_next);
    mma_row(sa, sb, 3);
    dequantize(2, w2, sb_next);
    dequantize(3, w3, sb_next);
    // The tile's last row is in the registers: past this barrier nobody
    // reads its stages, and tile t + 1's fragments are complete.
    cp_async_wait<D - 1>();  // x of tile t + 1 and the codes of tile t + 2 have landed
    __syncthreads();
    load_a();  // into tile t's x stage
    load_w();  // into tile t + 1's raw stage, dequantized above
    cp_async_commit();  // an empty group past the end keeps the wait counts uniform
    // Past the last tile this reads a stale stage into the registers, unused.
    mma_row(sa_next, sb_next, 0);
    sd = sd + Sh::kRawBytes == Sh::kRawStages * Sh::kRawBytes ? 0 : sd + Sh::kRawBytes;
    sa = sa_next;
    sb = sb_next;
    if (kr == k_tiles - 1 && t != end - 1) finish_slice(slice);
    if (++kr == k_tiles) {
      kr = 0;
      ++slice;
    }
  }
  cp_async_wait<0>();
  finish_slice((end - 1) / k_tiles);
}

}  // namespace

#ifndef W4G32_LARGE_EMULATION

namespace {

template <int MT, int D>
void launch(const torch::Tensor& x, const torch::Tensor& qweight, const torch::Tensor& scales,
            const torch::Tensor& counters, torch::Tensor& out, int64_t col0, int grid, cudaStream_t stream) {
  using Sh = Shape<MT, D>;
  if constexpr (!Sh::kFits) {
    TORCH_CHECK(false, "gemm_w4g32_large: chunks of ", Sh::kRows, " rows with the loads ", D,
                " tiles ahead need more than the ", kMaxSmemBytes,
                " bytes of shared memory per block this build targets");
  } else {
    const auto kernel = gemm_w4g32_large_kernel<MT, D>;
    static bool configured = false;  // once per instantiation; the first call runs before any capture
    if (!configured) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Sh::kSmemBytes));
      configured = true;
    }
    const int m = static_cast<int>(x.size(0));
    const int k = static_cast<int>(x.size(1));
    const int n = static_cast<int>(qweight.size(1) * 64);
    const Schedule sched = make_schedule(m, n, k, Sh::kRows, grid);
    TORCH_CHECK(sched.chunks <= kMaxChunks, "gemm_w4g32_large: at most ", kMaxChunks, " chunks of ", Sh::kRows,
                " rows per launch");
    TORCH_CHECK(counters.numel() >= static_cast<int64_t>(sched.chunks) * (n / kTileN),
                "gemm_w4g32_large: counters must have one entry per slice and chunk of rows");
    // Parts of slices shared by several blocks: two slots per block.
    torch::Tensor slots =
        torch::empty({static_cast<int64_t>(sched.chunks) * 2 * sched.chunk_blocks * Sh::kRows * kTileN},
                     x.options().dtype(torch::kFloat32));
    kernel<<<sched.chunks * sched.chunk_blocks, kThreads, Sh::kSmemBytes, stream>>>(
        static_cast<const T*>(x.data_ptr()), static_cast<const uint4*>(qweight.data_ptr()),
        static_cast<const uint4*>(scales.data_ptr()), static_cast<T*>(out.data_ptr()) + col0,
        slots.data_ptr<float>(), counters.data_ptr<int>(), m, n, k, static_cast<int>(out.size(1)), sched.iters,
        sched.chunk_blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

template <int MT>
void launch_ahead(const torch::Tensor& x, const torch::Tensor& qweight, const torch::Tensor& scales,
                  const torch::Tensor& counters, torch::Tensor& out, int64_t col0, int64_t ahead, int grid,
                  cudaStream_t stream) {
  if (ahead == 1) return launch<MT, 1>(x, qweight, scales, counters, out, col0, grid, stream);
  if (ahead == 2) return launch<MT, 2>(x, qweight, scales, counters, out, col0, grid, stream);
  TORCH_CHECK(false, "gemm_w4g32_large: the loads run 1 or 2 tiles ahead, got ", ahead);
}

bool aligned16(const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0; }

}  // namespace

// y = x @ dequant(W)^T into columns [col0, col0 + N) of out's rows, for up to
// 8 chunks of chunk_rows (128, 192 or 256) rows; `ahead`: tiles the loads run
// ahead of the multiplication (1 or 2).
void gemm_w4g32_large(torch::Tensor x, torch::Tensor qweight, torch::Tensor scales, torch::Tensor counters,
                      torch::Tensor out, int64_t col0, int64_t chunk_rows, int64_t ahead, int64_t grid) {
  TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(), "gemm_w4g32_large: CUDA tensors expected");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt32 && qweight.dim() == 4 && qweight.is_contiguous() &&
                  qweight.size(2) == 32 && qweight.size(3) == 4 && qweight.size(0) % 8 == 0 &&
                  qweight.size(1) % 2 == 0,
              "gemm_w4g32_large: qweight must be a contiguous int32 [K/16, N/64, 32, 4] tensor, K and N multiples "
              "of 128");
  TORCH_CHECK(scales.scalar_type() == torch::kBFloat16 && scales.dim() == 4 && scales.is_contiguous() &&
                  scales.size(0) == qweight.size(0) / 2 && scales.size(1) == qweight.size(1) &&
                  scales.size(2) == 8 && scales.size(3) == 8,
              "gemm_w4g32_large: scales must be a contiguous bf16 [K/32, N/64, 8, 8] tensor");
  const int64_t k = qweight.size(0) * 16;
  const int64_t n = qweight.size(1) * 64;
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.size(1) == k && aligned16(x) &&
                  x.scalar_type() == torch::kBFloat16,
              "gemm_w4g32_large: x must be a contiguous, 16-byte aligned bf16 [M, K] CUDA tensor");
  TORCH_CHECK(x.size(0) >= 1, "gemm_w4g32_large: at least one row");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == x.scalar_type() && out.dim() == 2 &&
                  out.size(0) == x.size(0) && aligned16(out),
              "gemm_w4g32_large: out must be a contiguous, 16-byte aligned [M, columns] tensor of x's dtype");
  TORCH_CHECK(col0 >= 0 && col0 % 8 == 0 && out.size(1) % 8 == 0 && col0 + n <= out.size(1),
              "gemm_w4g32_large: out's rows must hold N columns from col0, both multiples of 8");
  TORCH_CHECK(counters.is_cuda() && counters.scalar_type() == torch::kInt32 && counters.is_contiguous(),
              "gemm_w4g32_large: counters must be a zeroed int32 CUDA tensor");
  TORCH_CHECK(grid >= 1, "gemm_w4g32_large: grid must be positive");
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int gr = static_cast<int>(grid);
  if (chunk_rows == 128) return launch_ahead<2>(x, qweight, scales, counters, out, col0, ahead, gr, stream);
  if (chunk_rows == 192) return launch_ahead<3>(x, qweight, scales, counters, out, col0, ahead, gr, stream);
  if (chunk_rows == 256) return launch_ahead<4>(x, qweight, scales, counters, out, col0, ahead, gr, stream);
  TORCH_CHECK(false, "gemm_w4g32_large: chunks of 128, 192 or 256 rows, got ", chunk_rows);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("gemm_w4g32_large", &gemm_w4g32_large,
             "W4A16 GEMM for prefill-sized batches, symmetric weights with scales per 32 of K",
             pybind11::arg("x"), pybind11::arg("qweight"), pybind11::arg("scales"), pybind11::arg("counters"),
             pybind11::arg("out"), pybind11::arg("col0"), pybind11::arg("chunk_rows"), pybind11::arg("ahead"),
             pybind11::arg("grid"));
}

#endif  // W4G32_LARGE_EMULATION
