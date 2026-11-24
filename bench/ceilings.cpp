// minillm-metal — ceilings.cpp: this machine's measured roofline ceilings.
//
// Every number this program prints is measured here, now. None is a
// datasheet figure. Together they form the roof of the roofline plot that
// every kernel is judged against:
//
//   ceiling.gpu.read_bw      GB/s     streaming read of a 1 GiB buffer
//   ceiling.gpu.copy_bw      GB/s     512 MiB -> 512 MiB, read + write bytes
//   ceiling.gpu.write_bw     GB/s     streaming write of 512 MiB
//   bw.gpu.read.<bytes>      GB/s     the read kernel over working sets 16 KiB..1 GiB
//   ceiling.gpu.fma_f32      GFLOP/s  independent float4 FMA chains, 2 flops per FMA
//   ceiling.gpu.mma_f32      GFLOP/s  simdgroup_float8x8 multiply-accumulate
//   gpu.dispatch_overhead    us       per dispatch, 1000 trivial dispatches in a batch
//   gpu.commit_wait_latency  us       wall clock: record + commit + wait, one dispatch
//   ceiling.cpu.read_bw      GB/s     NEON streaming read at 1, P-core, all-core threads
//
// Method (same for every measurement):
//   * GPU time is the command buffer's GPUEndTime - GPUStartTime
//     (Batch::gpu_seconds), so CPU-side encoding and commit are not in it.
//     Every reported bandwidth sample is a Batch that moves 2 GiB (tuning
//     samples: 512 MiB to 1 GiB), and every compute sample runs ~69 GFLOP in
//     one big grid. The per-dispatch cost measured below (under a
//     microsecond) is therefore far below 0.1% of a sample: launch overhead
//     is amortized, not timed.
//   * Warm-up runs first (clocks ramp, pages map, pipelines build), then >= 7
//     timed samples. Each line reports the median, with min and max.
//   * Launch configurations are tuned. Every candidate runs 3 samples and the
//     best median wins. The winner is then re-measured on fresh samples, so
//     the reported number is not just the luckiest of 36-81 draws.
//   * Contention shows as spread. On a shared machine (another GPU client, a
//     busy background daemon), the samples of a memory-bound measurement
//     spread out. The summary flags any rate whose median is more than 5%
//     below its best sample; such a run should be repeated on a quiet
//     machine.
//   * Nothing can be optimized away, and a broken kernel fails loudly (exit 1).
//     Every output is checked on the CPU, and the checks are exact: wrapping
//     integer sums for reads, a full compare for copies and writes, a
//     bit-exact CPU replay of the FMA chains, and integer-valued matrices for
//     the MMA, so its fp32 result is exact in any accumulation order.
//   * GB = 1e9 bytes, GFLOP = 1e9 flops.

#include <arm_neon.h>
#include <pthread/qos.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bench_util.h"
#include "metal/device.h"

namespace {

namespace mtl = minillm::metal;
namespace bench = minillm::metal::bench;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kKiB = 1024;
constexpr std::uint64_t kMiB = 1024 * kKiB;
constexpr std::uint64_t kGiB = 1024 * kMiB;
constexpr std::uint64_t kElem = 16;  // one uint4: every GPU load or store is this wide
constexpr double kGiga = 1e9;

// ===========================================================================
// The kernels. They are compiled from this string, independent of kernels/.
// ===========================================================================

constexpr const char* kMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

// A streaming walk over a virtual array of E elements, folded onto a buffer
// of n = mask + 1 uint4 elements (n a power of two, n divides E). Thread l of
// threadgroup g, at iteration j and unroll slot u, touches element
//   (g*group_stride + l*thread_stride + u*unroll_stride + j*iter_stride) & mask.
// Every layout the host builds enumerates 0..E-1 exactly once, so every
// buffer element is touched exactly E/n times (E > n re-reads a small
// buffer). Strides and mask are runtime values, so the compiler cannot prove
// that two loads alias, and it can neither hoist nor merge any of them.
struct Walk {
  uint group_stride;
  uint thread_stride;
  uint unroll_stride;
  uint iter_stride;
  uint iters;
  uint mask;
  uint seed;
  uint pad;
};

// Read: U independent 16-byte loads in flight per thread, four accumulators,
// then a simdgroup and threadgroup reduction and one 16-byte write per
// threadgroup. Integer adds wrap, so the total is exact in any order and the
// host checks it bit for bit.
template <uint U>
kernel void read_sum(device const uint4* src [[buffer(0)]],
                     device uint4* partial [[buffer(1)]],
                     constant Walk& w [[buffer(2)]],
                     uint g [[threadgroup_position_in_grid]],
                     uint l [[thread_position_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint4 sums[32];
  uint4 acc[4] = {uint4(0), uint4(0), uint4(0), uint4(0)};
  uint b = g * w.group_stride + l * w.thread_stride;
  for (uint j = 0; j < w.iters; ++j, b += w.iter_stride) {
#pragma clang loop unroll(full)
    for (uint u = 0; u < U; ++u) {
      acc[u % 4] += src[(b + u * w.unroll_stride) & w.mask];
    }
  }
  const uint4 t = simd_sum((acc[0] + acc[1]) + (acc[2] + acc[3]));
  if (lane == 0) sums[sg] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (l == 0) {
    uint4 s = uint4(0);
    for (uint i = 0; i < nsg; ++i) s += sums[i];
    partial[g] = s;
  }
}

// Copy: all U loads are issued before any store (src and dst may alias as far
// as the compiler knows, so it could not reorder them itself).
template <uint U>
kernel void copy_walk(device const uint4* src [[buffer(0)]],
                      device uint4* dst [[buffer(1)]],
                      constant Walk& w [[buffer(2)]],
                      uint g [[threadgroup_position_in_grid]],
                      uint l [[thread_position_in_threadgroup]]) {
  uint b = g * w.group_stride + l * w.thread_stride;
  for (uint j = 0; j < w.iters; ++j, b += w.iter_stride) {
    uint4 v[U];
#pragma clang loop unroll(full)
    for (uint u = 0; u < U; ++u) v[u] = src[(b + u * w.unroll_stride) & w.mask];
#pragma clang loop unroll(full)
    for (uint u = 0; u < U; ++u) dst[(b + u * w.unroll_stride) & w.mask] = v[u];
  }
}

// Write: element i becomes uint4(i) + (seed, seed+1, seed+2, seed+3); the
// seed changes on every run, so the host can tell a fresh write from an old one.
template <uint U>
kernel void write_walk(device uint4* dst [[buffer(1)]],
                       constant Walk& w [[buffer(2)]],
                       uint g [[threadgroup_position_in_grid]],
                       uint l [[thread_position_in_threadgroup]]) {
  const uint4 seed = uint4(w.seed) + uint4(0, 1, 2, 3);
  uint b = g * w.group_stride + l * w.thread_stride;
  for (uint j = 0; j < w.iters; ++j, b += w.iter_stride) {
#pragma clang loop unroll(full)
    for (uint u = 0; u < U; ++u) {
      const uint i = (b + u * w.unroll_stride) & w.mask;
      dst[i] = uint4(i) + seed;
    }
  }
}

// FP32 FMA peak: K independent float4 chains a = fma(a, b, c) per thread. b
// and c come from a buffer, so nothing folds. The chains' sum is written, so
// nothing is dead. The host replays some threads with std::fma, bit-exact.
template <uint K>
kernel void fma_chains(device const float* coef [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       constant uint& iters [[buffer(2)]],
                       uint tid [[thread_position_in_grid]]) {
  const float4 b = float4(coef[0]);
  const float4 c = float4(coef[1]);
  float4 a[K];
#pragma clang loop unroll(full)
  for (uint k = 0; k < K; ++k) {
    a[k] = float4((uint4(tid * 13u + k * 4u) + uint4(0, 1, 2, 3)) & 1023u) * (1.0f / 1024.0f);
  }
  for (uint i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (uint k = 0; k < K; ++k) a[k] = fma(a[k], b, c);
  }
  float4 s = float4(0.0f);
#pragma clang loop unroll(full)
  for (uint k = 0; k < K; ++k) s += a[k];
  out[tid] = (s.x + s.y) + (s.z + s.w);
}

// simdgroup MMA peak: per simdgroup, K independent 8x8 accumulators held in
// registers, C_k = A * B_k + C_k. The inputs are small integers, so every
// partial sum is an integer below 2^24 and the result is exact whatever the
// hardware's accumulation order. The K accumulators are summed element by
// element via thread_elements() (the same element-to-thread layout for all
// of them), then the one sum matrix is stored.
template <uint K>
kernel void mma_chains(device const float* A [[buffer(0)]],
                       device const float* B [[buffer(1)]],
                       device const float* C0 [[buffer(2)]],
                       device float* out [[buffer(3)]],
                       constant uint& iters [[buffer(4)]],
                       uint g [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint nsg [[simdgroups_per_threadgroup]]) {
  simdgroup_float8x8 a;
  simdgroup_float8x8 b[K];
  simdgroup_float8x8 c[K];
  simdgroup_load(a, A, 8);
#pragma clang loop unroll(full)
  for (uint k = 0; k < K; ++k) {
    simdgroup_load(b[k], B + 64 * k, 8);
    simdgroup_load(c[k], C0 + 64 * k, 8);
  }
  for (uint i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (uint k = 0; k < K; ++k) simdgroup_multiply_accumulate(c[k], a, b[k], c[k]);
  }
#pragma clang loop unroll(full)
  for (uint k = 1; k < K; ++k) c[0].thread_elements() += c[k].thread_elements();
  simdgroup_store(c[0], out + 64 * (g * nsg + sg), 8);
}

// The cheapest kernel that still proves it ran: thread 0 bumps a counter.
// Dispatches in a serial encoder run in order and see each other's writes,
// so after N dispatches the counter has gone up by exactly N.
kernel void tick(device uint* counter [[buffer(0)]],
                 uint tid [[thread_position_in_grid]]) {
  if (tid == 0) counter[0] += 1;
}

#define INSTANTIATE(name, fn, n) template [[host_name(name)]] [[kernel]] decltype(fn<n>) fn<n>;
INSTANTIATE("read_u4", read_sum, 4)
INSTANTIATE("read_u8", read_sum, 8)
INSTANTIATE("read_u16", read_sum, 16)
INSTANTIATE("copy_u4", copy_walk, 4)
INSTANTIATE("copy_u8", copy_walk, 8)
INSTANTIATE("write_u4", write_walk, 4)
INSTANTIATE("write_u8", write_walk, 8)
INSTANTIATE("fma_k4", fma_chains, 4)
INSTANTIATE("fma_k8", fma_chains, 8)
INSTANTIATE("fma_k16", fma_chains, 16)
INSTANTIATE("fma_k32", fma_chains, 32)
INSTANTIATE("mma_k4", mma_chains, 4)
INSTANTIATE("mma_k8", mma_chains, 8)
INSTANTIATE("mma_k16", mma_chains, 16)
)msl";

// ===========================================================================
// Small utilities
// ===========================================================================

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

using Lanes = std::array<std::uint32_t, 4>;

std::string bytes_label(std::uint64_t b) {
  if (b >= kGiB && b % kGiB == 0) return std::to_string(b / kGiB) + " GiB";
  if (b >= kMiB && b % kMiB == 0) return std::to_string(b / kMiB) + " MiB";
  if (b >= kKiB && b % kKiB == 0) return std::to_string(b / kKiB) + " KiB";
  return std::to_string(b) + " B";
}

std::uint32_t log2_exact(std::uint64_t v) {
  std::uint32_t k = 0;
  while ((std::uint64_t{1} << k) < v) ++k;
  if ((std::uint64_t{1} << k) != v) fail("log2_exact: " + std::to_string(v) + " is not a power of two");
  return k;
}

/// The extra JSON fields of a BENCH line: ",\"key\":value,...".
class Extra {
 public:
  Extra& integer(const char* key, std::int64_t v) {
    s_ += ",\"" + std::string(key) + "\":" + std::to_string(v);
    return *this;
  }
  Extra& number(const char* key, double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    s_ += ",\"" + std::string(key) + "\":" + buf;
    return *this;
  }
  Extra& text(const char* key, const std::string& v) {
    s_ += ",\"" + std::string(key) + "\":\"" + v + "\"";
    return *this;
  }
  const std::string& str() const { return s_; }

 private:
  std::string s_;
};

struct Row {
  std::string name;
  std::string unit;
  bench::Stats stats;
  std::string detail;
};
std::vector<Row> g_rows;

/// Emits one BENCH line (with the thermal state at the time) and keeps it for
/// the summary table.
void report(const std::string& name, const std::string& unit, const bench::Stats& s, Extra extra,
            const std::string& detail) {
  extra.text("thermal_state", bench::thermal_state());
  bench::emit(name, s.median, unit, s, extra.str());
  g_rows.push_back({name, unit, s, detail});
}

/// Rates (work / seconds) of each sample.
bench::Stats rate_stats(const std::vector<double>& seconds, double work) {
  std::vector<double> r;
  r.reserve(seconds.size());
  for (const double s : seconds) {
    if (!(s > 0.0)) fail("a sample took a non-positive time");
    r.push_back(work / s);
  }
  return bench::stats_of(r);
}

/// Runs f(begin, end) over [0, n) on all cores.
template <class F>
void parallel_for(std::size_t n, F f) {
  const std::size_t t = std::max(1u, std::thread::hardware_concurrency());
  const std::size_t chunk = (n + t - 1) / t;
  std::vector<std::thread> pool;
  pool.reserve(t);
  for (std::size_t i = 0; i < t; ++i) {
    const std::size_t b = std::min(n, i * chunk);
    const std::size_t e = std::min(n, b + chunk);
    pool.emplace_back([&f, b, e] { f(b, e); });
  }
  for (std::thread& th : pool) th.join();
}

std::uint32_t mix32(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

/// Pseudo-random words: a kernel that skips, repeats or misplaces any
/// element changes the checked sums.
void fill_pattern(std::uint32_t* p, std::size_t words) {
  parallel_for(words, [p](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i) p[i] = mix32(static_cast<std::uint32_t>(i) * 0x9E3779B9u + 0x632BE5ABu);
  });
}

/// prefix[k] = per-lane wrapping sums of the first 2^k uint4 elements.
/// Plain scalar code, independent of every kernel it checks.
std::vector<Lanes> prefix_sums(const std::uint32_t* p, std::uint64_t elems) {
  std::vector<Lanes> out;
  Lanes s{};
  std::uint64_t done = 0;
  for (std::uint64_t end = 1; end <= elems; end *= 2) {
    for (; done < end; ++done) {
      for (int lane = 0; lane < 4; ++lane) s[lane] += p[4 * done + lane];
    }
    out.push_back(s);
  }
  return out;
}

// ===========================================================================
// GPU
// ===========================================================================

class Gpu {
 public:
  Gpu() : lib_(dev_.compile(kMsl)) {}
  const mtl::Device& dev() const { return dev_; }
  const mtl::Pipeline& pipeline(const std::string& name) {
    auto it = cache_.find(name);
    if (it == cache_.end()) it = cache_.emplace(name, lib_.pipeline(name)).first;
    return it->second;
  }

 private:
  mtl::Device dev_;
  mtl::Library lib_;
  std::map<std::string, mtl::Pipeline> cache_;
};

// ---------------------------------------------------------------------------
// Memory: streaming read, copy, write, and the working-set sweep
// ---------------------------------------------------------------------------

/// Must match struct Walk in the MSL source.
struct Walk {
  std::uint32_t group_stride = 0;
  std::uint32_t thread_stride = 0;
  std::uint32_t unroll_stride = 0;
  std::uint32_t iter_stride = 0;
  std::uint32_t iters = 0;
  std::uint32_t mask = 0;
  std::uint32_t seed = 0;
  std::uint32_t pad = 0;
};
static_assert(sizeof(Walk) == 32);

/// How threads map onto the elements. In all three layouts a simdgroup's
/// loads are contiguous; they differ in what each thread and group walks.
///   grid      grid-stride: each unroll slot and iteration jumps by the whole
///             grid, so all groups advance through memory together.
///   blocked   each group streams its own contiguous slice; thread l takes
///             element l of each tg-wide row (one 16-byte load per lane).
///   blocked_t like blocked, but each thread takes U consecutive elements
///             (U*16 contiguous bytes per thread per iteration).
enum class Layout { Grid, Blocked, BlockedPerThread };

const char* layout_name(Layout l) {
  switch (l) {
    case Layout::Grid:
      return "grid";
    case Layout::Blocked:
      return "blocked";
    case Layout::BlockedPerThread:
      return "blocked_t";
  }
  return "?";
}

struct WalkConfig {
  Layout layout = Layout::Blocked;
  std::uint32_t tg = 0;      ///< threads per threadgroup
  std::uint32_t unroll = 0;  ///< independent 16-byte accesses in flight per thread
  std::uint32_t elems = 0;   ///< 16-byte elements per thread per dispatch
};

std::string config_label(const WalkConfig& c) {
  return std::string(layout_name(c.layout)) + " tg=" + std::to_string(c.tg) + " unroll=" + std::to_string(c.unroll) +
         " elems/thread=" + std::to_string(c.elems);
}

Extra config_extra(const WalkConfig& c, std::uint32_t groups) {
  Extra e;
  e.text("layout", layout_name(c.layout))
      .integer("threadgroup", c.tg)
      .integer("unroll", c.unroll)
      .integer("elems_per_thread", c.elems)
      .integer("load_bytes", kElem)
      .integer("groups", groups);
  return e;
}

struct Launch {
  Walk walk;
  std::uint32_t groups = 0;
};

/// The launch that walks a virtual array of `virt` elements folded onto `n`
/// buffer elements (powers of two, n divides virt). Empty if `c` does not
/// tile it.
std::optional<Launch> plan(const WalkConfig& c, std::uint64_t virt, std::uint64_t n) {
  const std::uint64_t per_group = std::uint64_t{c.tg} * c.elems;
  if (c.elems % c.unroll != 0 || virt % per_group != 0 || virt % n != 0) return std::nullopt;
  if (virt > (std::uint64_t{1} << 31)) fail("plan: the virtual array is too large for 32-bit indices");
  Launch L;
  L.groups = static_cast<std::uint32_t>(virt / per_group);
  const std::uint32_t threads = static_cast<std::uint32_t>(virt / c.elems);
  const std::uint32_t iters = c.elems / c.unroll;
  Walk& w = L.walk;
  w.iters = iters;
  w.mask = static_cast<std::uint32_t>(n - 1);
  switch (c.layout) {
    case Layout::Grid:
      w.group_stride = c.tg;
      w.thread_stride = 1;
      w.unroll_stride = threads;
      w.iter_stride = threads * c.unroll;
      break;
    case Layout::Blocked:
      w.group_stride = static_cast<std::uint32_t>(per_group);
      w.thread_stride = 1;
      w.unroll_stride = c.tg;
      w.iter_stride = c.tg * c.unroll;
      break;
    case Layout::BlockedPerThread:
      w.group_stride = static_cast<std::uint32_t>(per_group);
      w.thread_stride = c.unroll;
      w.unroll_stride = 1;
      w.iter_stride = c.tg * c.unroll;
      break;
  }
  return L;
}

std::vector<WalkConfig> walk_configs(const std::vector<Layout>& layouts, const std::vector<std::uint32_t>& tgs,
                                     const std::vector<std::uint32_t>& unrolls,
                                     const std::vector<std::uint32_t>& elems) {
  std::vector<WalkConfig> out;
  for (const Layout l : layouts) {
    for (const std::uint32_t tg : tgs) {
      for (const std::uint32_t u : unrolls) {
        for (const std::uint32_t e : elems) {
          out.push_back({l, tg, u, e == 0 ? u : e});  // e == 0: one iteration of U
        }
      }
    }
  }
  return out;
}

class MemoryBench {
 public:
  explicit MemoryBench(Gpu& gpu) : gpu_(gpu) {
    if (gpu_.dev().max_buffer_bytes() < kReadBytes) fail("the GPU's max buffer size is below 1 GiB");
    std::fprintf(stderr, "[mem] filling %s with a hashed pattern...\n", bytes_label(kReadBytes).c_str());
    src_ = gpu_.dev().alloc(kReadBytes);
    dst_ = gpu_.dev().alloc(kCopyBytes);
    partial_ = gpu_.dev().alloc(kPartialBytes);
    fill_pattern(src_.data_as<std::uint32_t>(), kReadBytes / 4);
    prefix_ = prefix_sums(src_.data_as<const std::uint32_t>(), kReadBytes / kElem);
  }

  void run() {
    read_ceiling_and_sweep();
    copy_ceiling();
    write_ceiling();
  }

 private:
  static constexpr std::uint64_t kReadBytes = kGiB;      // >> the system-level cache
  static constexpr std::uint64_t kCopyBytes = 512 * kMiB;
  static constexpr std::uint64_t kPartialBytes = 4 * kMiB;
  static constexpr std::uint64_t kSweepMinBytes = 2 * kGiB;  // read per sweep sample
  static constexpr int kTuneSamples = 3;
  static constexpr int kWarmup = 2;
  static constexpr int kSamples = 21;  // ceilings: more samples, so a short burst of contention moves the median less
  static constexpr int kSweepSamples = 7;

  enum class Kind { Read, Copy, Write };

  struct Candidate {
    WalkConfig cfg;
    Launch launch;
    double gbs = 0;
  };

  static std::string kernel_name(Kind k, std::uint32_t unroll) {
    const char* base = k == Kind::Read ? "read_u" : k == Kind::Copy ? "copy_u" : "write_u";
    return base + std::to_string(unroll);
  }

  /// One sample: `reps` identical dispatches in one Batch. With verify, the
  /// output is checked (reads are always checked: it costs nothing).
  double run_once(Kind kind, const WalkConfig& c, const Launch& L, std::uint64_t virt, std::uint64_t n, int reps,
                  bool verify) {
    Walk w = L.walk;
    if (kind == Kind::Read) {
      if (std::uint64_t{L.groups} * kElem > partial_.size()) fail("read: partial-sum buffer too small");
      std::memset(partial_.data(), 0, std::size_t{L.groups} * kElem);
    }
    if (kind == Kind::Copy && verify) {
      parallel_for(n * kElem, [this](std::size_t b, std::size_t e) {
        std::memset(dst_.data_as<char>() + b, 0, e - b);
      });
    }
    if (kind == Kind::Write) w.seed = ++seed_;

    mtl::Batch batch = gpu_.dev().batch();
    batch.set_pipeline(gpu_.pipeline(kernel_name(kind, c.unroll)));
    if (kind != Kind::Write) batch.set_buffer(0, src_);
    batch.set_buffer(1, kind == Kind::Read ? partial_ : dst_);
    batch.set_value(2, w);
    for (int r = 0; r < reps; ++r) batch.dispatch_groups({L.groups, 1, 1}, {c.tg, 1, 1});
    batch.run();
    const double seconds = batch.gpu_seconds();

    if (kind == Kind::Read) check_read(L.groups, virt, n, config_label(c));
    if (kind == Kind::Copy && verify) check_copy(n, config_label(c));
    if (kind == Kind::Write && verify) check_write(n, w.seed, config_label(c));
    return seconds;
  }

  void check_read(std::uint32_t groups, std::uint64_t virt, std::uint64_t n, const std::string& what) const {
    Lanes got{};
    const std::uint32_t* p = partial_.data_as<const std::uint32_t>();
    for (std::uint64_t g = 0; g < groups; ++g) {
      for (int lane = 0; lane < 4; ++lane) got[lane] += p[4 * g + lane];
    }
    const Lanes& s = prefix_.at(log2_exact(n));
    const std::uint32_t times = static_cast<std::uint32_t>(virt / n);
    Lanes want{};
    for (int lane = 0; lane < 4; ++lane) want[lane] = s[lane] * times;
    if (got != want) {
      fail("read kernel (" + what + ", " + bytes_label(n * kElem) + "): the GPU sum " + std::to_string(got[0]) +
           " differs from the CPU sum " + std::to_string(want[0]));
    }
  }

  void check_copy(std::uint64_t n, const std::string& what) const {
    std::atomic<bool> ok{true};
    const char* a = src_.data_as<const char>();
    const char* b = dst_.data_as<const char>();
    parallel_for(n * kElem, [&ok, a, b](std::size_t lo, std::size_t hi) {
      if (std::memcmp(a + lo, b + lo, hi - lo) != 0) ok = false;
    });
    if (!ok) fail("copy kernel (" + what + "): destination differs from source");
  }

  void check_write(std::uint64_t n, std::uint32_t seed, const std::string& what) const {
    std::atomic<bool> ok{true};
    const std::uint32_t* p = dst_.data_as<const std::uint32_t>();
    parallel_for(n, [&ok, p, seed](std::size_t lo, std::size_t hi) {
      for (std::size_t i = lo; i < hi; ++i) {
        for (std::uint32_t lane = 0; lane < 4; ++lane) {
          if (p[4 * i + lane] != static_cast<std::uint32_t>(i) + seed + lane) {
            ok = false;
            return;
          }
        }
      }
    });
    if (!ok) fail("write kernel (" + what + "): an element does not hold the value of this run");
  }

  /// Every candidate: one verified warm-up, kTuneSamples timed single
  /// dispatches; sorted best first by median GB/s.
  std::vector<Candidate> tune(Kind kind, const std::vector<WalkConfig>& cfgs, std::uint64_t n,
                              double bytes_per_dispatch) {
    std::vector<Candidate> out;
    for (const WalkConfig& c : cfgs) {
      const std::optional<Launch> L = plan(c, n, n);
      if (!L || gpu_.pipeline(kernel_name(kind, c.unroll)).max_threads() < c.tg) continue;
      run_once(kind, c, *L, n, n, 1, true);
      std::vector<double> t;
      for (int i = 0; i < kTuneSamples; ++i) t.push_back(run_once(kind, c, *L, n, n, 1, false));
      out.push_back({c, *L, rate_stats(t, bytes_per_dispatch).median / kGiga});
    }
    if (out.empty()) fail("tune: no launch configuration fits");
    std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) { return a.gbs > b.gbs; });
    std::fprintf(stderr, "  %zu configs; best five, and the worst (median of %d, GB/s):\n", out.size(), kTuneSamples);
    for (std::size_t i = 0; i < out.size(); ++i) {
      if (i < 5 || i + 1 == out.size()) {
        std::fprintf(stderr, "    %7.2f  %s\n", out[i].gbs, config_label(out[i].cfg).c_str());
      }
    }
    return out;
  }

  /// The final measurement of one launch: verified warm-up, timed samples,
  /// then one more verified run so a late failure cannot slip through.
  bench::Stats measure(Kind kind, const WalkConfig& c, const Launch& L, std::uint64_t virt, std::uint64_t n,
                       int reps, int samples, double bytes_per_dispatch) {
    run_once(kind, c, L, virt, n, reps, true);
    for (int i = 1; i < kWarmup; ++i) run_once(kind, c, L, virt, n, reps, false);
    std::vector<double> t;
    for (int i = 0; i < samples; ++i) t.push_back(run_once(kind, c, L, virt, n, reps, false));
    run_once(kind, c, L, virt, n, 1, true);
    const bench::Stats s = rate_stats(t, bytes_per_dispatch * reps);
    return {s.median / kGiga, s.min / kGiga, s.max / kGiga, s.samples};
  }

  void read_ceiling_and_sweep() {
    const std::uint64_t n = kReadBytes / kElem;
    const auto cfgs = walk_configs({Layout::Grid, Layout::Blocked, Layout::BlockedPerThread}, {256, 512, 1024},
                                   {4, 8, 16}, {0, 64, 1024});
    std::fprintf(stderr, "[read] tuning over a %s buffer\n", bytes_label(kReadBytes).c_str());
    const std::vector<Candidate> ranked = tune(Kind::Read, cfgs, n, static_cast<double>(kReadBytes));
    const Candidate& best = ranked.front();
    constexpr int kReps = 2;  // 2 GiB read per sample
    const bench::Stats s = measure(Kind::Read, best.cfg, best.launch, n, n, kReps, kSamples, kReadBytes);
    report("ceiling.gpu.read_bw", "GB/s", s,
           config_extra(best.cfg, best.launch.groups)
               .integer("buffer_bytes", kReadBytes)
               .integer("bytes_per_sample", kReadBytes * kReps)
               .integer("dispatches_per_sample", kReps)
               .integer("configs_tried", static_cast<std::int64_t>(ranked.size())),
           config_label(best.cfg));

    // The sweep re-reads a working set of n bytes until >= 2 GiB have been
    // read. Its launch is fixed rather than taken from the tuning above,
    // because the launch decides what "working set" means. Here each
    // threadgroup reads one small 32 KiB slice of the virtual array, and the
    // GPU starts groups in index order (in practice; Metal does not promise
    // it). The groups that run at the same time
    // therefore cover a window that slides through the buffer, and a line is
    // read again only after the whole working set has streamed past. That
    // reuse distance is the definition of the working set.
    // Larger slices break this. When the slice size is a multiple of n, every
    // group starts at the same offset, and concurrent groups stream the same
    // lines in lock-step. Measured on an M4: a 4 MiB working set read at ~620
    // GB/s with 4 MiB slices (it looks cache-resident) against ~150 GB/s here.
    // A grid-stride walk is worse still: once the grid outgrows the buffer,
    // each thread re-reads one address. The same launch is within a few
    // percent of the tuned DRAM ceiling (compare the 1 GiB point with
    // ceiling.gpu.read_bw). At cache-resident sizes, each thread's 4 loads
    // amortize little per-group overhead, so those points are what a streaming
    // kernel achieves, a lower bound on the raw cache bandwidth.
    const WalkConfig sweep_cfg{Layout::BlockedPerThread, 512, 4, 4};
    if (gpu_.pipeline(kernel_name(Kind::Read, sweep_cfg.unroll)).max_threads() < sweep_cfg.tg) {
      fail("sweep: read_u4 cannot run 512-thread groups");
    }
    std::fprintf(stderr, "[read] working-set sweep with %s\n", config_label(sweep_cfg).c_str());
    const std::vector<std::uint64_t> sizes = {16 * kKiB,  32 * kKiB,  64 * kKiB,  128 * kKiB, 256 * kKiB,
                                              1 * kMiB,   2 * kMiB,   4 * kMiB,   8 * kMiB,   16 * kMiB,
                                              32 * kMiB,  64 * kMiB,  128 * kMiB, 256 * kMiB, 512 * kMiB,
                                              1 * kGiB};
    for (const std::uint64_t bytes : sizes) {
      const std::uint64_t ws = bytes / kElem;
      const std::uint64_t virt = std::max(bytes, kSweepMinBytes) / kElem;
      const std::optional<Launch> L = plan(sweep_cfg, virt, ws);
      if (!L) fail("sweep: the launch does not tile " + bytes_label(bytes));
      const double moved = static_cast<double>(virt * kElem);
      const bench::Stats s = measure(Kind::Read, sweep_cfg, *L, virt, ws, 1, kSweepSamples, moved);
      report("bw.gpu.read." + std::to_string(bytes), "GB/s", s,
             config_extra(sweep_cfg, L->groups)
                 .integer("working_set_bytes", bytes)
                 .integer("slice_bytes_per_group", std::int64_t{sweep_cfg.tg} * sweep_cfg.elems * kElem)
                 .integer("bytes_per_sample", virt * kElem)
                 .integer("dispatches_per_sample", 1),
             bytes_label(bytes) + " working set");
    }
  }

  void copy_ceiling() {
    const std::uint64_t n = kCopyBytes / kElem;
    const auto cfgs = walk_configs({Layout::Grid, Layout::Blocked, Layout::BlockedPerThread}, {256, 1024}, {4, 8},
                                   {0, 64, 1024});
    std::fprintf(stderr, "[copy] tuning %s -> %s\n", bytes_label(kCopyBytes).c_str(), bytes_label(kCopyBytes).c_str());
    const double moved = 2.0 * kCopyBytes;  // read + write
    const std::vector<Candidate> ranked = tune(Kind::Copy, cfgs, n, moved);
    const Candidate& best = ranked.front();
    constexpr int kReps = 2;
    const bench::Stats s = measure(Kind::Copy, best.cfg, best.launch, n, n, kReps, kSamples, moved);
    report("ceiling.gpu.copy_bw", "GB/s", s,
           config_extra(best.cfg, best.launch.groups)
               .integer("buffer_bytes", kCopyBytes)
               .text("bytes_counted", "read+write")
               .integer("bytes_per_sample", static_cast<std::int64_t>(moved) * kReps)
               .integer("dispatches_per_sample", kReps)
               .integer("configs_tried", static_cast<std::int64_t>(ranked.size())),
           config_label(best.cfg) + ", read+write bytes");
  }

  void write_ceiling() {
    const std::uint64_t n = kCopyBytes / kElem;
    const auto cfgs = walk_configs({Layout::Grid, Layout::Blocked, Layout::BlockedPerThread}, {256, 1024}, {4, 8},
                                   {0, 64, 1024});
    std::fprintf(stderr, "[write] tuning over %s\n", bytes_label(kCopyBytes).c_str());
    const double moved = static_cast<double>(kCopyBytes);
    const std::vector<Candidate> ranked = tune(Kind::Write, cfgs, n, moved);
    const Candidate& best = ranked.front();
    constexpr int kReps = 4;  // 2 GiB written per sample
    const bench::Stats s = measure(Kind::Write, best.cfg, best.launch, n, n, kReps, kSamples, moved);
    report("ceiling.gpu.write_bw", "GB/s", s,
           config_extra(best.cfg, best.launch.groups)
               .integer("buffer_bytes", kCopyBytes)
               .integer("bytes_per_sample", kCopyBytes * kReps)
               .integer("dispatches_per_sample", kReps)
               .integer("configs_tried", static_cast<std::int64_t>(ranked.size())),
           config_label(best.cfg));
  }

  Gpu& gpu_;
  mtl::Buffer src_;
  mtl::Buffer dst_;
  mtl::Buffer partial_;
  std::vector<Lanes> prefix_;
  std::uint32_t seed_ = 0x51ED0000u;
};

// ---------------------------------------------------------------------------
// Compute: FP32 FMA and simdgroup MMA
// ---------------------------------------------------------------------------

struct ComputeConfig {
  std::uint32_t chains = 0;  ///< independent accumulators per thread (FMA) or per simdgroup (MMA)
  std::uint32_t tg = 0;
};

struct ComputeResult {
  ComputeConfig cfg;
  double gflops = 0;
};

/// Tunes over `cfgs` (1 verified warm-up + 3 samples each), then re-measures
/// the winner: 2 warm-ups (the first verified), 21 samples, one verified run.
/// run(cfg, verify) returns GPU seconds; flops is per dispatch.
template <class Run>
std::pair<ComputeConfig, bench::Stats> tune_compute(const char* what, const std::vector<ComputeConfig>& cfgs,
                                                    double flops, Run run) {
  std::vector<ComputeResult> ranked;
  for (const ComputeConfig& c : cfgs) {
    if (!run(c, true)) continue;  // 0: does not fit (max threads)
    std::vector<double> t;
    for (int i = 0; i < 3; ++i) t.push_back(run(c, false));
    ranked.push_back({c, rate_stats(t, flops).median / kGiga});
  }
  if (ranked.empty()) fail(std::string(what) + ": no configuration fits");
  std::sort(ranked.begin(), ranked.end(),
            [](const ComputeResult& a, const ComputeResult& b) { return a.gflops > b.gflops; });
  std::fprintf(stderr, "  %zu configs (median of 3, GFLOP/s):\n", ranked.size());
  for (const ComputeResult& r : ranked) {
    std::fprintf(stderr, "    %8.1f  chains=%u tg=%u\n", r.gflops, r.cfg.chains, r.cfg.tg);
  }
  const ComputeConfig best = ranked.front().cfg;
  run(best, true);
  run(best, false);
  std::vector<double> t;
  for (int i = 0; i < 21; ++i) t.push_back(run(best, false));
  run(best, true);
  const bench::Stats s = rate_stats(t, flops);
  return {best, {s.median / kGiga, s.min / kGiga, s.max / kGiga, s.samples}};
}

/// The CPU's replay of fma_chains for one thread: same initial values, the
/// same correctly rounded fma, the same summation order. Bit-exact.
float fma_replay(std::uint32_t tid, std::uint32_t chains, std::uint32_t iters, float b, float c) {
  std::array<float, 4> s{};
  for (std::uint32_t k = 0; k < chains; ++k) {
    for (std::uint32_t lane = 0; lane < 4; ++lane) {
      float a = static_cast<float>((tid * 13u + k * 4u + lane) & 1023u) * (1.0f / 1024.0f);
      for (std::uint32_t i = 0; i < iters; ++i) a = std::fma(a, b, c);
      s[lane] += a;
    }
  }
  return (s[0] + s[1]) + (s[2] + s[3]);
}

void fma_ceiling(Gpu& gpu) {
  constexpr std::uint32_t kThreads = 1u << 18;     // 256K threads: many waves on every core
  constexpr std::uint32_t kFmaPerThread = 1u << 15;  // float4 FMAs per thread per dispatch
  constexpr double kFlops = double{kThreads} * kFmaPerThread * 4 * 2;  // 4 lanes, 2 flops per FMA
  // b = 1 - 2^-10, c = 2^-10: a converges to 1, nothing overflows or goes subnormal.
  const float coef[2] = {1.0f - 1.0f / 1024.0f, 1.0f / 1024.0f};
  const mtl::Buffer coef_buf = gpu.dev().upload(coef, sizeof coef);
  const mtl::Buffer out = gpu.dev().alloc(std::size_t{kThreads} * sizeof(float));

  auto run = [&](const ComputeConfig& c, bool verify) -> double {
    const mtl::Pipeline& p = gpu.pipeline("fma_k" + std::to_string(c.chains));
    if (p.max_threads() < c.tg) return 0.0;
    const std::uint32_t iters = kFmaPerThread / c.chains;
    if (verify) std::memset(out.data(), 0, out.size());
    mtl::Batch batch = gpu.dev().batch();
    batch.set_pipeline(p);
    batch.set_buffer(0, coef_buf);
    batch.set_buffer(1, out);
    batch.set_value(2, iters);
    batch.dispatch_groups({kThreads / c.tg, 1, 1}, {c.tg, 1, 1});
    batch.run();
    if (verify) {
      const float* o = out.data_as<const float>();
      for (const std::uint32_t tid : {0u, 1u, 31u, 1000u, kThreads / 2 + 7, kThreads - 33, kThreads - 1}) {
        const float want = fma_replay(tid, c.chains, iters, coef[0], coef[1]);
        if (std::memcmp(&o[tid], &want, sizeof want) != 0) {
          fail("fma kernel (chains=" + std::to_string(c.chains) + "): thread " + std::to_string(tid) + " gave " +
               std::to_string(o[tid]) + ", the CPU replay gives " + std::to_string(want));
        }
      }
    }
    return batch.gpu_seconds();
  };

  std::vector<ComputeConfig> cfgs;
  for (const std::uint32_t k : {4u, 8u, 16u, 32u}) {
    for (const std::uint32_t tg : {256u, 512u, 1024u}) cfgs.push_back({k, tg});
  }
  std::fprintf(stderr, "[fma] tuning float4 FMA chains\n");
  const auto [best, s] = tune_compute("fma", cfgs, kFlops, run);
  report("ceiling.gpu.fma_f32", "GFLOP/s", s,
         Extra()
             .integer("float4_chains_per_thread", best.chains)
             .integer("threadgroup", best.tg)
             .integer("threads", kThreads)
             .integer("fma_per_thread", std::int64_t{kFmaPerThread} * 4)
             .number("flop_per_sample", kFlops)
             .integer("configs_tried", static_cast<std::int64_t>(cfgs.size())),
         std::to_string(best.chains) + " float4 chains/thread, tg=" + std::to_string(best.tg));
}

void mma_ceiling(Gpu& gpu) {
  constexpr std::uint32_t kThreads = 1u << 18;
  constexpr std::uint32_t kMmaPerSimdgroup = 1u << 13;  // per dispatch
  constexpr std::uint32_t kMaxChains = 16;

  // A, B_k in {1,2,3} and C0_k in {0..7}: every product and partial sum is an
  // integer far below 2^24, so the fp32 result is exact (checked below).
  std::vector<float> A(64), B(64 * kMaxChains), C0(64 * kMaxChains);
  for (std::uint32_t i = 0; i < A.size(); ++i) A[i] = static_cast<float>(1 + mix32(i + 1) % 3);
  for (std::uint32_t i = 0; i < B.size(); ++i) B[i] = static_cast<float>(1 + mix32(i + 1000) % 3);
  for (std::uint32_t i = 0; i < C0.size(); ++i) C0[i] = static_cast<float>(mix32(i + 5000) % 8);
  const mtl::Buffer a_buf = gpu.dev().upload(A.data(), A.size() * sizeof(float));
  const mtl::Buffer b_buf = gpu.dev().upload(B.data(), B.size() * sizeof(float));
  const mtl::Buffer c_buf = gpu.dev().upload(C0.data(), C0.size() * sizeof(float));

  std::uint32_t simd_width = 0;
  std::uint32_t simdgroups = 0;
  mtl::Buffer out;

  // expected = sum_k C0_k + iters * A * (sum_k B_k), exact in int64.
  auto expected = [&](std::uint32_t chains, std::uint32_t iters) {
    std::array<std::int64_t, 64> e{};
    for (std::uint32_t k = 0; k < chains; ++k) {
      for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
          std::int64_t dot = 0;
          for (int t = 0; t < 8; ++t) {
            dot += static_cast<std::int64_t>(A[8 * i + t]) * static_cast<std::int64_t>(B[64 * k + 8 * t + j]);
          }
          e[8 * i + j] += static_cast<std::int64_t>(C0[64 * k + 8 * i + j]) + std::int64_t{iters} * dot;
        }
      }
    }
    for (const std::int64_t v : e) {
      if (v >= (std::int64_t{1} << 24)) fail("mma: the configuration would leave fp32's exact-integer range");
    }
    return e;
  };

  auto run = [&](const ComputeConfig& c, bool verify) -> double {
    const mtl::Pipeline& p = gpu.pipeline("mma_k" + std::to_string(c.chains));
    if (p.max_threads() < c.tg) return 0.0;
    if (simd_width == 0) {
      simd_width = p.simd_width();
      simdgroups = kThreads / simd_width;
      out = gpu.dev().alloc(std::size_t{simdgroups} * 64 * sizeof(float));
    }
    const std::uint32_t iters = kMmaPerSimdgroup / c.chains;
    if (verify) std::memset(out.data(), 0, out.size());
    mtl::Batch batch = gpu.dev().batch();
    batch.set_pipeline(p);
    batch.set_buffer(0, a_buf);
    batch.set_buffer(1, b_buf);
    batch.set_buffer(2, c_buf);
    batch.set_buffer(3, out);
    batch.set_value(4, iters);
    batch.dispatch_groups({kThreads / c.tg, 1, 1}, {c.tg, 1, 1});
    batch.run();
    if (verify) {
      const auto want = expected(c.chains, iters);
      const float* o = out.data_as<const float>();
      for (std::uint64_t sg = 0; sg < simdgroups; ++sg) {
        for (int e = 0; e < 64; ++e) {
          if (o[64 * sg + e] != static_cast<float>(want[e])) {
            fail("mma kernel (chains=" + std::to_string(c.chains) + "): simdgroup " + std::to_string(sg) +
                 " element " + std::to_string(e) + " is " + std::to_string(o[64 * sg + e]) + ", expected " +
                 std::to_string(want[e]));
          }
        }
      }
    }
    return batch.gpu_seconds();
  };

  std::vector<ComputeConfig> cfgs;
  for (const std::uint32_t k : {4u, 8u, 16u}) {
    for (const std::uint32_t tg : {256u, 512u, 1024u}) cfgs.push_back({k, tg});
  }
  // Needs the simd width, which run() learns from the first pipeline.
  run(cfgs.front(), false);
  const double flops = double{kThreads} / simd_width * kMmaPerSimdgroup * (2.0 * 8 * 8 * 8);
  std::fprintf(stderr, "[mma] tuning simdgroup_float8x8 multiply-accumulate\n");
  const auto [best, s] = tune_compute("mma", cfgs, flops, run);
  report("ceiling.gpu.mma_f32", "GFLOP/s", s,
         Extra()
             .integer("accumulators_per_simdgroup", best.chains)
             .integer("threadgroup", best.tg)
             .integer("simdgroups", simdgroups)
             .integer("mma_per_simdgroup", kMmaPerSimdgroup)
             .integer("flop_per_mma", 2 * 8 * 8 * 8)
             .number("flop_per_sample", flops)
             .integer("configs_tried", static_cast<std::int64_t>(cfgs.size())),
         std::to_string(best.chains) + " 8x8 accumulators/simdgroup, tg=" + std::to_string(best.tg));
}

// ---------------------------------------------------------------------------
// Overheads: why a GPU can lose to a CPU at small sizes
// ---------------------------------------------------------------------------

void overheads(Gpu& gpu) {
  const mtl::Pipeline& tick = gpu.pipeline("tick");
  const mtl::Buffer counter = gpu.dev().alloc(sizeof(std::uint32_t));
  auto count = [&] { return *counter.data_as<const std::uint32_t>(); };

  // N trivial dispatches (one simdgroup each) back to back in one serial
  // Batch: GPU time / N is the cost of a dispatch, including the barrier the
  // serial encoder puts between dependent dispatches.
  constexpr int kDispatches = 1000;
  auto many = [&]() -> double {
    const std::uint32_t before = count();
    mtl::Batch batch = gpu.dev().batch();
    batch.set_pipeline(tick);
    batch.set_buffer(0, counter);
    for (int i = 0; i < kDispatches; ++i) batch.dispatch_groups({1, 1, 1}, {32, 1, 1});
    batch.run();
    if (count() != before + kDispatches) fail("tick: the counter did not advance once per dispatch");
    return batch.gpu_seconds();
  };
  std::fprintf(stderr, "[overhead] dispatch cost and commit/wait latency\n");
  for (int i = 0; i < 3; ++i) many();
  std::vector<double> per_dispatch_us;
  for (int i = 0; i < 11; ++i) per_dispatch_us.push_back(many() / kDispatches * 1e6);
  report("gpu.dispatch_overhead", "us", bench::stats_of(per_dispatch_us),
         Extra().integer("dispatches_per_batch", kDispatches).integer("threads_per_dispatch", 32),
         "GPU time per trivial dispatch, 1000 in one batch");

  // Wall clock from creating the batch to wait() returning, one dispatch:
  // the floor on any single GPU call made synchronously from the CPU.
  auto once = [&]() -> double {
    const std::uint32_t before = count();
    const auto t0 = Clock::now();
    mtl::Batch batch = gpu.dev().batch();
    batch.set_pipeline(tick);
    batch.set_buffer(0, counter);
    batch.dispatch_groups({1, 1, 1}, {32, 1, 1});
    batch.run();
    const auto t1 = Clock::now();
    if (count() != before + 1) fail("tick: a single dispatch did not run");
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
  };
  for (int i = 0; i < 10; ++i) once();
  std::vector<double> latency_us;
  for (int i = 0; i < 51; ++i) latency_us.push_back(once());
  report("gpu.commit_wait_latency", "us", bench::stats_of(latency_us),
         Extra().text("clock", "steady_clock").text("span", "batch+record+commit+wait"),
         "wall clock, one trivial dispatch");
}

// ===========================================================================
// CPU streaming read
// ===========================================================================

/// Per-lane wrapping sums of p[0..words), words a multiple of 64. Eight NEON
/// accumulators, four 64-byte loads per iteration.
Lanes neon_sum(const std::uint32_t* p, std::size_t words) {
  uint32x4_t a0 = vdupq_n_u32(0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
  for (std::size_t i = 0; i < words; i += 64) {
    const uint32x4x4_t x = vld1q_u32_x4(p + i);
    const uint32x4x4_t y = vld1q_u32_x4(p + i + 16);
    const uint32x4x4_t z = vld1q_u32_x4(p + i + 32);
    const uint32x4x4_t w = vld1q_u32_x4(p + i + 48);
    a0 = vaddq_u32(a0, x.val[0]);
    a1 = vaddq_u32(a1, x.val[1]);
    a2 = vaddq_u32(a2, x.val[2]);
    a3 = vaddq_u32(a3, x.val[3]);
    a4 = vaddq_u32(a4, y.val[0]);
    a5 = vaddq_u32(a5, y.val[1]);
    a6 = vaddq_u32(a6, y.val[2]);
    a7 = vaddq_u32(a7, y.val[3]);
    a0 = vaddq_u32(a0, z.val[0]);
    a1 = vaddq_u32(a1, z.val[1]);
    a2 = vaddq_u32(a2, z.val[2]);
    a3 = vaddq_u32(a3, z.val[3]);
    a4 = vaddq_u32(a4, w.val[0]);
    a5 = vaddq_u32(a5, w.val[1]);
    a6 = vaddq_u32(a6, w.val[2]);
    a7 = vaddq_u32(a7, w.val[3]);
  }
  const uint32x4_t s = vaddq_u32(vaddq_u32(vaddq_u32(a0, a1), vaddq_u32(a2, a3)),
                                 vaddq_u32(vaddq_u32(a4, a5), vaddq_u32(a6, a7)));
  Lanes out;
  vst1q_u32(out.data(), s);
  return out;
}

void prefer_performance_cores() {
  // macOS has no core affinity; user-interactive QoS is the strongest hint
  // that a thread should run on a P-core.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}

constexpr std::size_t kCpuChunkWords = 4 * kMiB / 4;  // 4 MiB, a multiple of neon_sum's 64 words

/// One sample with `threads` threads (the caller is thread 0). The threads
/// claim 4 MiB chunks from an atomic counter until none are left. With a
/// static split, one thread that the OS time-slices with a background process
/// would set the time for all of them. The clock starts once every worker is
/// spinning on the start flag and stops when the last one is done, so thread
/// creation and join are not timed.
double cpu_read_once(const std::uint32_t* p, std::size_t words, int threads, const Lanes& want) {
  const std::size_t chunks = words / kCpuChunkWords;
  std::atomic<std::size_t> next{0};
  auto work = [&]() {
    Lanes s{};
    for (std::size_t c = next.fetch_add(1, std::memory_order_relaxed); c < chunks;
         c = next.fetch_add(1, std::memory_order_relaxed)) {
      const Lanes l = neon_sum(p + c * kCpuChunkWords, kCpuChunkWords);
      for (int lane = 0; lane < 4; ++lane) s[lane] += l[lane];
    }
    return s;
  };
  std::vector<Lanes> part(static_cast<std::size_t>(threads));
  std::atomic<int> ready{0};
  std::atomic<int> done{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t) {
    pool.emplace_back([&, t] {
      prefer_performance_cores();
      ready.fetch_add(1);
      while (!go.load(std::memory_order_acquire)) {
      }
      part[static_cast<std::size_t>(t)] = work();
      done.fetch_add(1, std::memory_order_release);
    });
  }
  while (ready.load() < threads - 1) std::this_thread::yield();
  const auto t0 = Clock::now();
  go.store(true, std::memory_order_release);
  part[0] = work();
  while (done.load(std::memory_order_acquire) < threads - 1) {
  }
  const auto t1 = Clock::now();
  for (std::thread& th : pool) th.join();

  Lanes got{};
  for (const Lanes& l : part) {
    for (int lane = 0; lane < 4; ++lane) got[lane] += l[lane];
  }
  if (got != want) fail("cpu read (" + std::to_string(threads) + " threads): sum differs from the reference");
  return std::chrono::duration<double>(t1 - t0).count();
}

void cpu_read_ceiling(const bench::Machine& m) {
  constexpr std::size_t kBytes = kGiB;
  constexpr std::size_t kWords = kBytes / 4;
  std::unique_ptr<std::uint32_t, decltype(&std::free)> buf(
      static_cast<std::uint32_t*>(std::aligned_alloc(16 * kKiB, kBytes)), &std::free);
  if (!buf) fail("cpu read: cannot allocate 1 GiB");
  std::fprintf(stderr, "[cpu] filling %s (first touch)\n", bytes_label(kBytes).c_str());
  fill_pattern(buf.get(), kWords);  // also maps every page before timing
  Lanes want{};
  for (std::size_t i = 0; i < kWords; ++i) want[i % 4] += buf.get()[i];

  prefer_performance_cores();
  const int perf = m.perf_cores > 0 ? m.perf_cores : 1;
  const int all = m.perf_cores + m.eff_cores > 0 ? m.perf_cores + m.eff_cores
                                                 : static_cast<int>(std::thread::hardware_concurrency());
  std::vector<int> counts = {1, perf, all};
  counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
  for (const int threads : counts) {
    for (int i = 0; i < 2; ++i) cpu_read_once(buf.get(), kWords, threads, want);
    std::vector<double> t;
    for (int i = 0; i < 15; ++i) t.push_back(cpu_read_once(buf.get(), kWords, threads, want));
    const bench::Stats r = rate_stats(t, static_cast<double>(kBytes));
    const bench::Stats s{r.median / kGiga, r.min / kGiga, r.max / kGiga, r.samples};
    report("ceiling.cpu.read_bw", "GB/s", s,
           Extra()
               .integer("threads", threads)
               .integer("buffer_bytes", kBytes)
               .text("qos", "user_interactive")
               .text("kernel", "neon_u32x4_8acc")
               .integer("chunk_bytes", kCpuChunkWords * 4),
           std::to_string(threads) + " thread" + (threads == 1 ? "" : "s"));
  }
}

void print_summary() {
  // For a rate, the best sample is the least disturbed one. A median more
  // than 5% below it means contention (another GPU client, a busy
  // background daemon) shifted the median itself, not just one stray
  // sample. Such a rate is flagged '!', and the remedy is a re-run on a
  // quiet machine. Latencies are wall-clock and spread by nature, so they
  // are not flagged.
  constexpr double kShifted = 0.05;
  bool any_shifted = false;
  std::fprintf(stderr, "\nmm_ceilings summary (median [min .. max], n samples)\n");
  for (const Row& r : g_rows) {
    const bool rate = r.unit != "us";
    const bool shifted = rate && r.stats.max > 0 && r.stats.median < (1.0 - kShifted) * r.stats.max;
    any_shifted = any_shifted || shifted;
    std::fprintf(stderr, "%c %-26s %9.2f %-8s [%9.2f .. %9.2f] n=%-2d %s\n", shifted ? '!' : ' ', r.name.c_str(),
                 r.stats.median, r.unit.c_str(), r.stats.min, r.stats.max, r.stats.samples, r.detail.c_str());
  }
  if (any_shifted) {
    std::fprintf(stderr,
                 "! = median more than %.0f%% below the best sample: probably contended; re-run on a quiet machine\n",
                 kShifted * 100);
  }
  std::fprintf(stderr, "thermal state at end: %s\n", bench::thermal_state().c_str());
}

}  // namespace

int main() {
  bench::require_release_build("mm_ceilings");
  bench::print_meta("mm_ceilings");
  try {
    const auto start = Clock::now();
    const bench::Machine machine = bench::machine();
    {
      Gpu gpu;
      MemoryBench(gpu).run();
      fma_ceiling(gpu);
      mma_ceiling(gpu);
      overheads(gpu);
    }  // GPU buffers are freed before the CPU allocates its own
    cpu_read_ceiling(machine);
    print_summary();
    std::fprintf(stderr, "total time: %.1f s\n", std::chrono::duration<double>(Clock::now() - start).count());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mm_ceilings: FAILED: %s\n", e.what());
    return 1;
  }
  return 0;
}
