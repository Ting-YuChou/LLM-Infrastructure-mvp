// kernels/csrc/gdn_rule.cu's kernel on the CPU, without a GPU or nvcc: every GPU thread of a
// block is a std::thread, __syncthreads() a barrier of the block's threads, a warp shuffle a
// rendezvous of the warp's 32. Blocks run one after another. What this checks is the kernel's
// logic (which token, row and column a thread touches, the slots, the barriers), not the code
// nvcc builds from it.
//
//   docker run --rm -v "$PWD":/repo:ro --entrypoint bash nano-nvcc -c \
//     'g++ -std=c++20 -O1 -pthread -w -o /tmp/emu /repo/benchmarks/qwen35/emu/gdn_rule_emu.cpp && timeout 900 /tmp/emu'
//
// Each case: random inputs, sequences of several lengths (some starting on a slot full of
// garbage), against the rule written out token by token in double precision; then the same
// tokens in two launches, which must leave the same bits as one. Arrays carry guard cells on
// both sides, shared memory after its two slots. Exit status 0 when every case passes; a
// deadlock (threads disagreeing on the number of barriers) is the timeout.

#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#define GDN_RULE_EMULATION
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__
#define __align__(bytes)
#define __launch_bounds__(...)

struct Dim3 {
  unsigned x, y, z;
};
struct float4 {
  float x, y, z, w;
};
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
template <typename T>
inline T __ldg(const T* p) { return *p; }

struct __nv_bfloat16 {
  uint16_t bits;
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
struct __half {  // only so the kernel's fp16 codec compiles; no case uses it
  float v;
};
inline float __half2float(__half h) { return h.v; }
inline __half __float2half(float f) { return {f}; }

constexpr int kSmemFloats = 1 << 16;
constexpr float kGuard = 12345.678f;

struct Block {
  explicit Block(int threads) : all(threads) {
    for (int w = 0; w < threads / 32; ++w) warps.emplace_back(std::make_unique<Warp>());
  }
  struct Warp {
    std::barrier<> meet{32};
    float lanes[32];
  };
  std::barrier<> all;
  std::vector<std::unique_ptr<Warp>> warps;
};

thread_local Dim3 blockIdx, threadIdx, blockDim;
thread_local Block* block = nullptr;

inline void __syncthreads() { block->all.arrive_and_wait(); }
inline float __shfl_xor_sync(unsigned, float value, int offset) {
  Block::Warp& warp = *block->warps[threadIdx.x / 32];
  const int lane = threadIdx.x % 32;
  warp.lanes[lane] = value;
  warp.meet.arrive_and_wait();
  const float other = warp.lanes[lane ^ offset];
  warp.meet.arrive_and_wait();  // nobody writes its next value before everyone has read this one
  return other;
}

namespace {
alignas(16) float smem[kSmemFloats];
}

#include "../../../src/serving/nano_vllm/kernels/csrc/gdn_rule.cu"

namespace {

template <typename T>
struct Guarded {  // a vector with guard cells on both sides
  static constexpr int kPad = 64;
  std::vector<T> cells;
  T guard;
  Guarded(size_t n, T guard_value) : cells(n + 2 * kPad, guard_value), guard(guard_value) {}
  T* data() { return cells.data() + kPad; }
  size_t size() const { return cells.size() - 2 * kPad; }
  bool intact() const {
    for (int i = 0; i < kPad; ++i) {
      if (std::memcmp(&cells[i], &guard, sizeof(T)) || std::memcmp(&cells[cells.size() - 1 - i], &guard, sizeof(T))) {
        return false;
      }
    }
    return true;
  }
};

int log2_exact(int value) {
  int shift = 0;
  while ((1 << shift) < value) ++shift;
  return shift;
}

struct Sizes {
  int key_heads, repeat, kd, vd;
  int value_heads() const { return key_heads * repeat; }
  int key_dim() const { return key_heads * kd; }
  int value_dim() const { return value_heads() * vd; }
  int gates() const { return key_heads + 2 * value_heads(); }
};

Layout layout(const Sizes& sz, int rows, int warps, int chunk) {
  Layout lay;
  lay.key_heads = sz.key_heads;
  lay.repeat = sz.repeat;
  lay.kd = sz.kd;
  lay.kd_shift = log2_exact(sz.kd);
  lay.vd = sz.vd;
  lay.t_shift = log2_exact(sz.kd / rows);
  lay.quad_shift = log2_exact(rows / 4);
  lay.cols = warps * (32 >> lay.t_shift);
  lay.cols_shift = log2_exact(lay.cols);
  lay.compute = warps * 32;
  lay.chunk = chunk;
  lay.slot_floats = (chunk * (2 * sz.kd + 4 + lay.cols) + 3) / 4 * 4;
  return lay;
}

// One launch: every block of the grid, its threads as std::threads.
template <int R, typename V>
bool launch(const float* keys, const float* gates, const typename V::T* values, float* state, int64_t stride_state,
            const std::vector<int64_t>& starts, const std::vector<int64_t>& lens, const std::vector<int64_t>& slots,
            const std::vector<int64_t>& keep, typename V::T* out, const Sizes& sz, int warps, int movers, int chunk) {
  const Layout lay = layout(sz, R, warps, chunk);
  const int threads = (warps + movers) * 32;
  if (2 * lay.slot_floats + 16 > kSmemFloats) {
    std::printf("the emulated shared memory is too small\n");
    return false;
  }
  const Dim3 grid{static_cast<unsigned>((sz.vd + lay.cols - 1) / lay.cols), static_cast<unsigned>(sz.value_heads()),
                  static_cast<unsigned>(starts.size())};
  for (unsigned z = 0; z < grid.z; ++z) {
    for (unsigned y = 0; y < grid.y; ++y) {
      for (unsigned x = 0; x < grid.x; ++x) {
        for (int i = 0; i < kSmemFloats; ++i) smem[i] = kGuard;  // a slot never read before it is filled
        Block shared(threads);
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
          pool.emplace_back([&, t] {
            blockIdx = {x, y, z};
            threadIdx = {static_cast<unsigned>(t), 0, 0};
            blockDim = {static_cast<unsigned>(threads), 1, 1};
            block = &shared;
            gdn_rule_kernel<R, V>(keys, gates, values, state, starts.data(), lens.data(), slots.data(), keep.data(),
                                  out, stride_state, lay);
          });
        }
        for (auto& thread : pool) thread.join();
        for (int i = 2 * lay.slot_floats; i < 2 * lay.slot_floats + 16; ++i) {
          if (smem[i] != kGuard) {
            std::printf("shared memory written past its two slots\n");
            return false;
          }
        }
      }
    }
  }
  return true;
}

template <int R, typename V>
bool run_case(const Sizes& sz, int warps, int movers, int chunk, const std::vector<int64_t>& lens, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_real_distribution<float> unit(0.f, 1.f);
  const int sequences = static_cast<int>(lens.size());
  const int pool_slots = sequences + 2;
  int64_t tokens = 0;
  std::vector<int64_t> starts, slots, keep;
  for (int i = 0; i < sequences; ++i) {
    starts.push_back(tokens);
    tokens += lens[i];
    slots.push_back((i * 2 + 1) % pool_slots);  // not in order, none twice
    keep.push_back(i % 2);                      // every other sequence starts here
  }
  const int64_t stride_state = static_cast<int64_t>(sz.value_heads()) * sz.kd * sz.vd;
  Guarded<float> keys(tokens * 2 * sz.key_dim(), kGuard), gates(tokens * sz.gates(), kGuard);
  Guarded<float> state(pool_slots * stride_state, kGuard);
  Guarded<typename V::T> values(tokens * sz.value_dim(), V::store(kGuard)), out(tokens * sz.value_dim(), V::store(kGuard));
  for (size_t i = 0; i < keys.size(); ++i) keys.data()[i] = normal(rng) * 0.1f;
  for (int64_t t = 0; t < tokens; ++t) {
    float* row = gates.data() + t * sz.gates();
    for (int h = 0; h < sz.key_heads; ++h) row[h] = normal(rng) * 0.3f;
    for (int h = 0; h < sz.value_heads(); ++h) {
      row[sz.key_heads + h] = unit(rng);                                // beta
      row[sz.key_heads + sz.value_heads() + h] = 0.5f + 0.5f * unit(rng);  // alpha
    }
  }
  for (size_t i = 0; i < values.size(); ++i) values.data()[i] = V::store(normal(rng));
  for (size_t i = 0; i < state.size(); ++i) state.data()[i] = normal(rng) * 0.3f;
  for (int i = 0; i < sequences; ++i) {
    if (keep[i]) continue;  // what a starting sequence's slot holds must not count
    for (int64_t j = 0; j < stride_state; ++j) state.data()[slots[i] * stride_state + j] = 1e6f;
  }
  const std::vector<float> state0(state.data(), state.data() + state.size());

  // The rule, token by token.
  std::vector<double> want_state(state0.begin(), state0.end());
  std::vector<double> want_out(tokens * sz.value_dim(), 0.0);
  for (int i = 0; i < sequences; ++i) {
    for (int head = 0; head < sz.value_heads(); ++head) {
      double* s = want_state.data() + slots[i] * stride_state + static_cast<int64_t>(head) * sz.kd * sz.vd;
      if (!keep[i]) std::fill(s, s + sz.kd * sz.vd, 0.0);
      const int key_head = head / sz.repeat;
      for (int64_t t = starts[i]; t < starts[i] + lens[i]; ++t) {
        const float* q = keys.data() + t * 2 * sz.key_dim() + key_head * sz.kd;
        const float* k = q + sz.key_dim();
        const float* gate = gates.data() + t * sz.gates();
        const double qk = gate[key_head], beta = gate[sz.key_heads + head];
        const double alpha = gate[sz.key_heads + sz.value_heads() + head];
        for (int col = 0; col < sz.vd; ++col) {
          double u = 0, w = 0;
          for (int r = 0; r < sz.kd; ++r) {
            u += s[r * sz.vd + col] * k[r];
            w += s[r * sz.vd + col] * q[r];
          }
          const double v = V::load(values.data()[t * sz.value_dim() + head * sz.vd + col]);
          const double delta = beta * (v - alpha * u);
          for (int r = 0; r < sz.kd; ++r) s[r * sz.vd + col] = alpha * s[r * sz.vd + col] + k[r] * delta;
          want_out[t * sz.value_dim() + head * sz.vd + col] = alpha * w + qk * delta;
        }
      }
    }
  }

  if (!launch<R, V>(keys.data(), gates.data(), values.data(), state.data(), stride_state, starts, lens, slots, keep,
                    out.data(), sz, warps, movers, chunk)) {
    return false;
  }
  if (!keys.intact() || !gates.intact() || !state.intact() || !values.intact() || !out.intact()) {
    std::printf("a guard cell was written\n");
    return false;
  }
  double state_err = 0, state_max = 0, out_err = 0, out_max = 0;
  std::vector<bool> used(pool_slots, false);
  for (int i = 0; i < sequences; ++i) used[slots[i]] = true;
  for (int slot = 0; slot < pool_slots; ++slot) {
    for (int64_t j = 0; j < stride_state; ++j) {
      const int64_t at = slot * stride_state + j;
      if (!used[slot]) {
        if (state.data()[at] != state0[at]) {
          std::printf("a slot no sequence names was written\n");
          return false;
        }
        continue;
      }
      state_err = std::max(state_err, std::abs(state.data()[at] - want_state[at]));
      state_max = std::max(state_max, std::abs(want_state[at]));
    }
  }
  const bool rounded = sizeof(typename V::T) < 4;
  for (size_t i = 0; i < out.size(); ++i) {
    const double got = V::load(out.data()[i]);
    const double scale = rounded ? std::max(std::abs(want_out[i]), 1e-3) : 1.0;  // the dtype's rounding is relative
    out_err = std::max(out_err, std::abs(got - want_out[i]) / scale);
    out_max = std::max(out_max, std::abs(want_out[i]));
  }
  const double out_tol = rounded ? 5e-3 : 2e-5 * out_max;
  const bool close = state_err <= 2e-5 * state_max && out_err <= out_tol && std::isfinite(state_err) && std::isfinite(out_err);
  if (!close) {
    std::printf("state off by %.3g of %.3g, out by %.3g (tolerance %.3g)\n", state_err, state_max, out_err, out_tol);
    return false;
  }

  // The same tokens in two launches: the bits of one.
  Guarded<float> split_state(state0.size(), kGuard);
  std::copy(state0.begin(), state0.end(), split_state.data());
  Guarded<typename V::T> split_out(out.size(), V::store(kGuard));
  std::vector<int64_t> first, rest_starts, rest, kept(sequences, 1);
  for (int i = 0; i < sequences; ++i) {
    first.push_back((lens[i] + 1) / 3);  // 0 for a sequence of one token: a launch may give a sequence nothing
    rest_starts.push_back(starts[i] + first[i]);
    rest.push_back(lens[i] - first[i]);
    if (first[i] == 0) kept[i] = keep[i];
  }
  if (!launch<R, V>(keys.data(), gates.data(), values.data(), split_state.data(), stride_state, starts, first, slots,
                    keep, split_out.data(), sz, warps, movers, chunk) ||
      !launch<R, V>(keys.data(), gates.data(), values.data(), split_state.data(), stride_state, rest_starts, rest,
                    slots, kept, split_out.data(), sz, warps, movers, chunk)) {
    return false;
  }
  for (int slot = 0; slot < pool_slots; ++slot) {
    if (!used[slot]) continue;
    if (std::memcmp(split_state.data() + slot * stride_state, state.data() + slot * stride_state,
                    stride_state * sizeof(float))) {
      std::printf("two launches left another state than one\n");
      return false;
    }
  }
  if (std::memcmp(split_out.data(), out.data(), out.size() * sizeof(typename V::T)) || !split_out.intact() ||
      !split_state.intact()) {
    std::printf("two launches left another output than one\n");
    return false;
  }
  return true;
}

template <int R, typename V>
int sweep(const char* name) {
  int failed = 0, cases = 0;
  const std::vector<std::vector<int64_t>> lengths = {{1}, {5, 16, 1}, {17, 2, 33}};
  for (const Sizes& sz : {Sizes{2, 2, 64, 20}, Sizes{1, 2, 128, 9}, Sizes{2, 1, 64, 40}}) {
    if (sz.kd % R || sz.kd / R > 32) continue;
    for (const auto& [warps, movers, chunk] :
         {std::tuple{1, 1, 1}, std::tuple{1, 1, 8}, std::tuple{2, 1, 3}, std::tuple{2, 2, 16}, std::tuple{4, 1, 5},
          std::tuple{1, 3, 40}}) {
      for (const auto& lens : lengths) {
        ++cases;
        const bool ok = run_case<R, V>(sz, warps, movers, chunk, lens, 1000u * cases + R);
        if (!ok) {
          ++failed;
          std::printf("FAIL %s rows %d, heads %dx%d of %dx%d, warps %d + %d, chunk %d, %zu sequences\n", name, R,
                      sz.key_heads, sz.repeat, sz.kd, sz.vd, warps, movers, chunk, lens.size());
        }
      }
    }
  }
  std::printf("%s, %d rows a thread: %d of %d cases pass\n", name, R, cases - failed, cases);
  std::fflush(stdout);
  return failed;
}

}  // namespace

int main() {
  int failed = 0;
  failed += sweep<16, Fp32>("fp32");
  failed += sweep<32, Fp32>("fp32");
  failed += sweep<64, Fp32>("fp32");
  failed += sweep<16, Bf16>("bf16");
  failed += sweep<32, Bf16>("bf16");
  failed += sweep<64, Bf16>("bf16");
  std::printf(failed ? "FAILED: %d cases\n" : "all cases pass\n", failed);
  return failed ? 1 : 0;
}
