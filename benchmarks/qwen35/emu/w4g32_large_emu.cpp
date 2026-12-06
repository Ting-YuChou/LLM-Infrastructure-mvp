// kernels/csrc/w4a16_g32_large.cu's kernel on the CPU, without a GPU or nvcc. What this checks
// is the kernel's logic (which bytes a thread loads, where the fragments go, which stage is
// read when, the barriers, the parts of a slice that several blocks share), not the code nvcc
// builds from it.
//
// Every GPU thread of a launch is a fiber, and one scheduler picks which runs next, at random
// (a block's weight in the draw differs per seed, so blocks reach a shared slice in different
// orders):
// - __syncthreads() parks a fiber until every thread of its block is there;
// - ldmatrix and mma are a rendezvous of a warp's 32 lanes: the 32 addresses give each lane its
//   registers, the 32 operands the product (summed in double, rounded once to fp32);
// - cp.async is modelled at its two extremes: the bytes of shared memory turn to 0xFF (a NaN,
//   or code 15 times a NaN scale) when the copy is issued, and the data lands only when the
//   issuing thread's cp.async.wait_group says it must have. A read between the two, by any
//   thread, poisons the output;
// - the atomic, the acquire and the L2 loads and stores are plain reads and writes that let the
//   scheduler switch fibers first.
// Shared memory, the slots and y start as poison; shared memory has guard bytes on both sides.
//
// The cases come from w4g32_large_cases.py, which packs random weights with
// kernels/w4a16_g32.py's own pack_w4g32 and writes the product of the dequantized weight in
// double precision:
//
//   python benchmarks/qwen35/emu/w4g32_large_cases.py /tmp/w4g32_large_cases
//   docker run --rm -v "$PWD":/repo:ro -v /tmp/w4g32_large_cases:/cases:ro --entrypoint bash nano-nvcc -c \
//     'g++ -std=c++20 -O1 -w -o /tmp/emu /repo/benchmarks/qwen35/emu/w4g32_large_emu.cpp && /tmp/emu /cases/*.bin'
//
// Each case runs under several seeds: every output must be the product to within half a bf16
// ulp plus the fp32 sums' rounding, the bits must not depend on the seed, the counters must be
// back at zero, and nothing outside the output's rows and columns may change. Exit status 0
// when every case passes.

#include <ucontext.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#define W4G32_LARGE_EMULATION
#define __device__
#define __forceinline__ inline
#define __global__
#define __restrict__
#define __launch_bounds__(...)

struct Dim3 {
  unsigned x, y, z;
};
struct uint4 {
  uint32_t x, y, z, w;
};
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
struct float2 {
  float x, y;
};
inline float2 make_float2(float x, float y) { return {x, y}; }
inline int min(int a, int b) { return a < b ? a : b; }

struct __nv_bfloat16 {
  uint16_t bits;
};
struct __nv_bfloat162 {
  __nv_bfloat16 x, y;
};
inline float __bfloat162float(__nv_bfloat16 h) {
  const uint32_t u = static_cast<uint32_t>(h.bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline __nv_bfloat16 __float2bfloat16(float f) {  // round to nearest, ties to even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return {static_cast<uint16_t>((u >> 16) | 0x40)};
  u += 0x7fffu + ((u >> 16) & 1);
  return {static_cast<uint16_t>(u >> 16)};
}
// HFMA2.BF16: the exact result rounded once. Products and differences of the
// values the kernel feeds them (codes, 128 + q, scales) are exact in double.
inline __nv_bfloat162 bf16x2_op(__nv_bfloat162 a, __nv_bfloat162 b, bool multiply) {
  auto one = [&](__nv_bfloat16 u, __nv_bfloat16 v) {
    const double x = __bfloat162float(u), y = __bfloat162float(v);
    return __float2bfloat16(static_cast<float>(multiply ? x * y : x - y));
  };
  return {one(a.x, b.x), one(a.y, b.y)};
}
inline __nv_bfloat162 __hsub2(__nv_bfloat162 a, __nv_bfloat162 b) { return bf16x2_op(a, b, false); }
inline __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) { return bf16x2_op(a, b, true); }

namespace emu {

constexpr int kThreadsPerBlock = 256;
constexpr int kStackBytes = 64 * 1024;
constexpr int kSmemGuard = 256;
constexpr unsigned char kPoison = 0xFF;

enum class Wait { kNone, kBarrier, kWarp, kDone };
enum class Op { kNone, kLdmatrix, kMma };

struct Fiber {
  ucontext_t context;
  std::unique_ptr<char[]> stack;
  Dim3 thread_idx{}, block_idx{};
  int block = 0;
  Wait wait = Wait::kNone;
  Op op = Op::kNone;
  const unsigned char* address = nullptr;  // ldmatrix: this lane's row
  uint32_t regs[4] = {};                   // ldmatrix result; mma A operand
  uint32_t b[2] = {};
  float d[4] = {};
  // cp.async: groups committed and not yet landed, oldest first, and the one being issued.
  std::deque<std::vector<std::pair<unsigned char*, const unsigned char*>>> groups;
  std::vector<std::pair<unsigned char*, const unsigned char*>> open;
};

struct Machine {
  std::vector<Fiber> fibers;
  std::vector<std::vector<unsigned char>> smem;  // per block, guards on both sides
  std::vector<std::vector<int>> runnable;        // per block: indices into fibers
  std::vector<int> at_barrier, live;             // per block
  std::vector<int> at_warp;                      // per warp
  std::vector<double> weight;                    // per block, for the scheduler's draw
  ucontext_t scheduler;
  Fiber* current = nullptr;
  std::function<void()> body;
  std::mt19937 rng;
  std::string error;
  int smem_bytes = 0;
};

Machine* machine = nullptr;

inline void yield(Wait wait) {
  machine->current->wait = wait;
  swapcontext(&machine->current->context, &machine->scheduler);
}

void entry() {
  machine->body();
  yield(Wait::kDone);
}

inline uint32_t load32(const unsigned char* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

inline float half_of(uint32_t reg, int which) { return __bfloat162float({static_cast<uint16_t>(reg >> (16 * which))}); }

// The warp of 32 fibers starting at `base` has met on one operation.
void run_warp_op(int base) {
  Fiber* lanes = &machine->fibers[base];
  for (int l = 1; l < 32; ++l) {
    if (lanes[l].op != lanes[0].op) {
      machine->error = "the lanes of a warp met on different operations";
      return;
    }
  }
  if (lanes[0].op == Op::kLdmatrix) {
    // Lane l's address is row l % 8 of matrix l / 8; a thread takes, from each matrix, the pair
    // at row lane / 4, columns 2 (lane % 4) and the next.
    for (int l = 0; l < 32; ++l)
      for (int i = 0; i < 4; ++i) lanes[l].regs[i] = load32(lanes[8 * i + l / 4].address + 4 * (l % 4));
    return;
  }
  // mma.m16n8k16: A[16][16] row-major from a0..a3, B[16][8] (k, n) from b0, b1, C[16][8].
  float a[16][16], b[16][8];
  for (int l = 0; l < 32; ++l) {
    const int g = l / 4, c = l % 4;
    for (int e = 0; e < 2; ++e) {
      a[g][2 * c + e] = half_of(lanes[l].regs[0], e);
      a[g + 8][2 * c + e] = half_of(lanes[l].regs[1], e);
      a[g][8 + 2 * c + e] = half_of(lanes[l].regs[2], e);
      a[g + 8][8 + 2 * c + e] = half_of(lanes[l].regs[3], e);
      b[2 * c + e][g] = half_of(lanes[l].b[0], e);
      b[8 + 2 * c + e][g] = half_of(lanes[l].b[1], e);
    }
  }
  for (int l = 0; l < 32; ++l) {
    const int g = l / 4, c = l % 4;
    for (int q = 0; q < 4; ++q) {
      const int row = g + 8 * (q / 2), col = 2 * c + q % 2;
      double sum = lanes[l].d[q];
      for (int kk = 0; kk < 16; ++kk) sum += static_cast<double>(a[row][kk]) * b[kk][col];
      lanes[l].d[q] = static_cast<float>(sum);
    }
  }
}

// Runs `body` as every thread of `blocks` blocks; false (and machine->error) on a deadlock or
// a warp whose lanes disagree.
bool run(int blocks, int smem_bytes, uint32_t seed, std::function<void()> body) {
  Machine m;
  machine = &m;
  m.body = std::move(body);
  m.rng.seed(seed);
  m.smem_bytes = smem_bytes;
  m.fibers.resize(static_cast<size_t>(blocks) * kThreadsPerBlock);
  m.smem.assign(blocks, std::vector<unsigned char>(smem_bytes + 2 * kSmemGuard, kPoison));
  m.runnable.resize(blocks);
  m.at_barrier.assign(blocks, 0);
  m.live.assign(blocks, kThreadsPerBlock);
  m.at_warp.assign(static_cast<size_t>(blocks) * kThreadsPerBlock / 32, 0);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  for (int blk = 0; blk < blocks; ++blk) m.weight.push_back(seed == 0 ? 1.0 : std::pow(8.0, unit(m.rng)));
  for (size_t i = 0; i < m.fibers.size(); ++i) {
    Fiber& f = m.fibers[i];
    f.block = static_cast<int>(i / kThreadsPerBlock);
    f.block_idx = {static_cast<unsigned>(f.block), 0, 0};
    f.thread_idx = {static_cast<unsigned>(i % kThreadsPerBlock), 0, 0};
    f.stack = std::make_unique<char[]>(kStackBytes);
    std::memset(f.stack.get(), 0x5A, 256);  // the far end of the stack: must stay untouched
    getcontext(&f.context);
    f.context.uc_stack.ss_sp = f.stack.get();
    f.context.uc_stack.ss_size = kStackBytes;
    f.context.uc_link = nullptr;
    makecontext(&f.context, entry, 0);
    m.runnable[f.block].push_back(static_cast<int>(i));
  }
  size_t done = 0;
  while (done < m.fibers.size() && m.error.empty()) {
    double total = 0.0;
    for (int blk = 0; blk < blocks; ++blk)
      if (!m.runnable[blk].empty()) total += m.weight[blk];
    if (total == 0.0) {
      m.error = "deadlock: no thread can run (threads disagree on the barriers)";
      break;
    }
    double draw = unit(m.rng) * total;
    int blk = -1;
    for (int cand = 0; cand < blocks; ++cand) {
      if (m.runnable[cand].empty()) continue;
      blk = cand;
      draw -= m.weight[cand];
      if (draw < 0.0) break;
    }
    std::vector<int>& ready = m.runnable[blk];
    const size_t pick = std::uniform_int_distribution<size_t>(0, ready.size() - 1)(m.rng);
    const int index = ready[pick];
    ready[pick] = ready.back();
    ready.pop_back();
    Fiber& f = m.fibers[index];
    m.current = &f;
    swapcontext(&m.scheduler, &f.context);
    switch (f.wait) {
      case Wait::kNone:
        ready.push_back(index);
        break;
      case Wait::kDone:
        ++done;
        --m.live[blk];
        if (m.at_barrier[blk] > 0) m.error = "a thread returned while its block waits at a barrier";
        break;
      case Wait::kBarrier:
        if (++m.at_barrier[blk] == m.live[blk]) {
          m.at_barrier[blk] = 0;
          for (int t = 0; t < kThreadsPerBlock; ++t) {
            Fiber& other = m.fibers[blk * kThreadsPerBlock + t];
            if (other.wait == Wait::kBarrier) {
              other.wait = Wait::kNone;
              ready.push_back(blk * kThreadsPerBlock + t);
            }
          }
        }
        break;
      case Wait::kWarp: {
        const int warp = index / 32;
        if (++m.at_warp[warp] == 32) {
          m.at_warp[warp] = 0;
          run_warp_op(warp * 32);
          for (int l = 0; l < 32; ++l) {
            m.fibers[warp * 32 + l].wait = Wait::kNone;
            ready.push_back(warp * 32 + l);
          }
        }
        break;
      }
    }
  }
  bool ok = m.error.empty();
  for (const Fiber& f : m.fibers) {
    for (int i = 0; i < 256 && ok; ++i) {
      if (f.stack[i] != 0x5A) {
        m.error = "a fiber's stack overflowed";
        ok = false;
      }
    }
  }
  for (const auto& block_smem : m.smem) {
    for (int i = 0; i < kSmemGuard && ok; ++i) {
      if (block_smem[i] != kPoison || block_smem[kSmemGuard + smem_bytes + i] != kPoison) {
        m.error = "shared memory written outside the block's allocation";
        ok = false;
      }
    }
  }
  if (!ok) std::printf("    %s\n", m.error.c_str());
  machine = nullptr;
  return ok;
}

}  // namespace emu

#define threadIdx (emu::machine->current->thread_idx)
#define blockIdx (emu::machine->current->block_idx)

inline unsigned char* emulated_smem() {
  return emu::machine->smem[emu::machine->current->block].data() + emu::kSmemGuard;
}
// Shared memory addresses are offsets in the shared window, where the A100
// puts the dynamic allocation 1 KB in: an address that assumes it starts at 0
// (or on a line wider than its declared alignment) goes wrong here too. One
// past its end (or before its start) lands in the guard bytes, which must
// stay as they were.
constexpr uint32_t kSmemWindowStart = 1024;
inline uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(static_cast<const unsigned char*>(p) - emulated_smem()) + kSmemWindowStart;
}
inline unsigned char* smem_at(uint32_t addr) {
  return emulated_smem() + (static_cast<int32_t>(addr) - static_cast<int32_t>(kSmemWindowStart));
}
inline void __syncthreads() { emu::yield(emu::Wait::kBarrier); }

template <typename V>
inline void __stcg(V* p, V v) {
  emu::yield(emu::Wait::kNone);
  *p = v;
}
template <typename V>
inline V __ldcg(const V* p) {
  emu::yield(emu::Wait::kNone);
  return *p;
}

namespace {

inline void mma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  emu::Fiber& f = *emu::machine->current;
  f.op = emu::Op::kMma;
  for (int i = 0; i < 4; ++i) {
    f.regs[i] = a[i];
    f.d[i] = d[i];
  }
  f.b[0] = b0;
  f.b[1] = b1;
  emu::yield(emu::Wait::kWarp);
  for (int i = 0; i < 4; ++i) d[i] = f.d[i];
}

inline void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  emu::Fiber& f = *emu::machine->current;
  f.op = emu::Op::kLdmatrix;
  f.address = smem_at(addr);
  emu::yield(emu::Wait::kWarp);
  for (int i = 0; i < 4; ++i) r[i] = f.regs[i];
}

inline void cp_async_16(uint32_t dst, const void* gmem) {
  unsigned char* smem = smem_at(dst);
  std::memset(smem, emu::kPoison, 16);
  emu::machine->current->open.emplace_back(smem, static_cast<const unsigned char*>(gmem));
}

// A shared load or store lets another thread run first, so that a missing
// barrier shows as a stale or poisoned value.
inline uint4 lds128(uint32_t addr) {
  emu::yield(emu::Wait::kNone);
  uint4 v;
  std::memcpy(&v, smem_at(addr), 16);
  return v;
}
inline uint32_t lds32(uint32_t addr) {
  emu::yield(emu::Wait::kNone);
  uint32_t v;
  std::memcpy(&v, smem_at(addr), 4);
  return v;
}
inline void sts128(uint32_t addr, const uint4& v) {
  emu::yield(emu::Wait::kNone);
  std::memcpy(smem_at(addr), &v, 16);
}
inline void cp_async_commit() {
  emu::Fiber& f = *emu::machine->current;
  f.groups.push_back(std::move(f.open));
  f.open.clear();
}
template <int N>
inline void cp_async_wait() {
  emu::Fiber& f = *emu::machine->current;
  while (f.groups.size() > static_cast<size_t>(N)) {
    for (const auto& [dst, src] : f.groups.front()) std::memcpy(dst, src, 16);
    f.groups.pop_front();
  }
}

inline int ld_acquire(const int* p) {
  emu::yield(emu::Wait::kNone);
  return *p;
}
inline int atom_add_acq_rel(int* p, int v) {
  emu::yield(emu::Wait::kNone);
  const int old = *p;
  *p = old + v;
  return old;
}

}  // namespace

#include "../../../src/serving/nano_vllm/kernels/csrc/w4a16_g32_large.cu"

namespace {

constexpr int32_t kMagicHeader = 0x57344C47;  // w4g32_large_cases.py's
constexpr uint16_t kGuardBits = 0x7E57;       // y where the kernel must not write

struct Case {
  std::string name;
  int rows = 0, n = 0, k = 0, chunk_rows = 0, ahead = 0, grid = 0, columns = 0, col0 = 0;
  std::vector<uint16_t> x;        // [rows, k] bf16
  std::vector<uint4> qweight;     // [k / 16, n / 64, 32] 16-byte words
  std::vector<uint4> scales;      // [k / 32, n / 64, 8] 16-byte words of bf16
  std::vector<double> reference;  // [rows, n]
  std::vector<double> magnitude;  // [rows, n]: sum of |x w|
};

template <typename V>
bool read_array(std::FILE* file, std::vector<V>& out, size_t count) {
  out.resize(count);
  return std::fread(out.data(), sizeof(V), count, file) == count;
}

bool read_case(const char* path, Case& c) {
  std::FILE* file = std::fopen(path, "rb");
  if (file == nullptr) return false;
  int32_t header[9];
  bool ok = std::fread(header, 4, 9, file) == 9 && header[0] == kMagicHeader;
  if (ok) {
    c.name = path;
    c.rows = header[1], c.n = header[2], c.k = header[3], c.chunk_rows = header[4], c.ahead = header[5];
    c.grid = header[6], c.columns = header[7], c.col0 = header[8];
    const size_t rows = c.rows, n = c.n, k = c.k;
    ok = read_array(file, c.x, rows * k) && read_array(file, c.qweight, (k / 16) * (n / 64) * 32) &&
         read_array(file, c.scales, (k / 32) * (n / 64) * 8) && read_array(file, c.reference, rows * n) &&
         read_array(file, c.magnitude, rows * n);
  }
  std::fclose(file);
  return ok;
}

// One launch under one seed; `y` is [rows + 1, columns] bf16 bits, the last row a guard.
template <int MT, int D>
bool launch(const Case& c, uint32_t seed, std::vector<uint16_t>& y, std::vector<int>& counters) {
  using Sh = Shape<MT, D>;
  const Schedule sched = make_schedule(c.rows, c.n, c.k, Sh::kRows, c.grid);
  if (sched.chunks > kMaxChunks) {
    std::printf("    more than %d chunks of rows\n", kMaxChunks);
    return false;
  }
  std::vector<float> slots(static_cast<size_t>(sched.chunks) * 2 * sched.chunk_blocks * Sh::kRows * kTileN,
                           std::nanf(""));
  counters.assign(static_cast<size_t>(sched.chunks) * (c.n / kTileN) + 4, 0);
  y.assign(static_cast<size_t>(c.rows + 1) * c.columns, kGuardBits);
  auto body = [&] {
    gemm_w4g32_large_kernel<MT, D>(
        reinterpret_cast<const T*>(c.x.data()), c.qweight.data(), c.scales.data(),
        reinterpret_cast<T*>(y.data()) + c.col0, slots.data(), counters.data(), c.rows, c.n, c.k, c.columns,
        sched.iters, sched.chunk_blocks);
  };
  return emu::run(sched.chunks * sched.chunk_blocks, Sh::kSmemBytes, seed, body);
}

bool launch_case(const Case& c, uint32_t seed, std::vector<uint16_t>& y, std::vector<int>& counters) {
  const int key = c.chunk_rows * 10 + c.ahead;
  switch (key) {
    case 1281: return launch<2, 1>(c, seed, y, counters);
    case 1282: return launch<2, 2>(c, seed, y, counters);
    case 1921: return launch<3, 1>(c, seed, y, counters);
    case 1922: return launch<3, 2>(c, seed, y, counters);
    case 2561: return launch<4, 1>(c, seed, y, counters);
    case 2562: return launch<4, 2>(c, seed, y, counters);
  }
  std::printf("    no kernel for chunks of %d rows with the loads %d ahead\n", c.chunk_rows, c.ahead);
  return false;
}

double bf16_ulp(double value) {
  const double a = std::fabs(value);
  if (a < 1e-30) return 0.0;
  return std::ldexp(1.0, static_cast<int>(std::floor(std::log2(a))) - 7);
}

bool check(const Case& c, const std::vector<uint16_t>& y, const std::vector<int>& counters) {
  for (int count : counters) {
    if (count != 0) {
      std::printf("    a counter was left at %d\n", count);
      return false;
    }
  }
  int bad = 0;
  double worst = 0.0;
  for (int row = 0; row <= c.rows; ++row) {
    for (int col = 0; col < c.columns; ++col) {
      const uint16_t bits = y[static_cast<size_t>(row) * c.columns + col];
      const bool inside = row < c.rows && col >= c.col0 && col < c.col0 + c.n;
      if (!inside) {
        if (bits != kGuardBits && bad++ < 5) std::printf("    y[%d][%d] written outside the output\n", row, col);
        continue;
      }
      const size_t at = static_cast<size_t>(row) * c.n + (col - c.col0);
      const double got = __bfloat162float({bits});
      const double want = c.reference[at];
      // Half a bf16 ulp of rounding, and the fp32 sums' own (K terms and a few partial sums).
      const double allowed = 0.5 * std::fmax(bf16_ulp(want), bf16_ulp(got)) + 1e-5 * c.magnitude[at] + 1e-30;
      const double error = std::fabs(got - want);
      if (!(error <= allowed)) {
        if (bad++ < 5) std::printf("    y[%d][%d] = %g, expected %g (allowed %g)\n", row, col, got, want, allowed);
      } else if (allowed > 0) {
        worst = std::fmax(worst, error / allowed);
      }
    }
  }
  if (bad) {
    std::printf("    %d wrong values\n", bad);
    return false;
  }
  std::printf("    worst error %.3f of the allowed\n", worst);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  int seeds = 3;
  int failed = 0, cases = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--seeds=", 8) == 0) {
      seeds = std::atoi(argv[i] + 8);
      continue;
    }
    Case c;
    if (!read_case(argv[i], c)) {
      std::printf("cannot read %s\n", argv[i]);
      ++failed;
      continue;
    }
    ++cases;
    const Schedule sched = make_schedule(c.rows, c.n, c.k, c.chunk_rows, c.grid);
    std::printf("%s: %d rows x [%d, %d], chunks of %d, loads %d ahead, grid %d -> %d x %d blocks of %d tiles\n",
                c.name.c_str(), c.rows, c.n, c.k, c.chunk_rows, c.ahead, c.grid, sched.chunks, sched.chunk_blocks,
                sched.iters);
    std::fflush(stdout);
    std::vector<uint16_t> first;
    bool ok = true;
    for (int seed = 0; seed < seeds && ok; ++seed) {
      std::vector<uint16_t> y;
      std::vector<int> counters;
      ok = launch_case(c, static_cast<uint32_t>(seed), y, counters) && check(c, y, counters);
      if (ok && seed == 0) first = y;
      if (ok && seed > 0 && y != first) {
        std::printf("    the bits depend on the order the threads ran in (seed %d)\n", seed);
        ok = false;
      }
    }
    std::printf("  %s\n", ok ? "ok" : "FAILED");
    std::fflush(stdout);
    failed += ok ? 0 : 1;
  }
  std::printf("%d cases, %d failed\n", cases, failed);
  return failed || cases == 0 ? 1 : 0;
}
