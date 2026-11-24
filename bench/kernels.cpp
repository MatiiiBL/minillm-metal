// mm_bench_kernels — the kernels the GPU forward pass dispatches
// (src/model/gpu_model.cpp), at the shapes it dispatches them with: time per
// call, achieved bandwidth and FLOP/s, fast against naive, F32 against BF16
// against Q8_0, and minillm's CPU kernels (ops::) on the same math.
//
// Method (see docs/benchmarks.md, which also gives every byte and FLOP
// formula):
//   * The cases are the forward pass's ops, one per (op, shape, weight
//     format): embedding, rmsnorm, the fused QKV projection (n = 960),
//     rope_store_kv, attention, o_proj and down_proj through matmul_add (the
//     residual add in the epilogue), the MLP through matmul_swiglu, and the
//     LM head; at decode (m = 1), batched decode (m = 2..32) and prefill
//     (m = 128, 512), plus attention at several contexts and chunked prefill.
//   * One case at a time: its memory is allocated, every row of it (fast,
//     naive, cpu) is timed, and the memory is freed before the next case is
//     built, in a fixed order.
//   * Cold data: every call reads its inputs from, and writes its outputs to,
//     a slot of its own in one large buffer. Consecutive calls cycle through
//     enough slots that one cycle touches >= 192 MB (rotation_bytes in the
//     BENCH line), far past the GPU's and the CPU's caches, so each call
//     streams from DRAM, as each of the 30 layers does in a forward pass.
//   * A GPU sample is one command buffer holding N back-to-back calls; time
//     per call = GPU time of the buffer / N, N calibrated so a sample takes
//     >= 4 ms of GPU time. Launch latency is amortized; the serial encoder's
//     gap between dependent dispatches is included, as in the forward pass.
//     Before calibrating, one full cycle over the slots runs untimed.
//   * Bytes and FLOPs are algorithmic minimums of the op: every input read
//     once, every output written once, 2 FLOPs per multiply-add.
//   * Every GPU row names the pipelines one call dispatched ("kernels"),
//     taken from the Batch's dispatch log, so a number is attributed to the
//     kernel that produced it.
//   * CPU rows time minillm::ops (its optimized, multi-threaded kernels,
//     default thread count) by wall clock, with the same rotation, on the
//     same math as the GPU kernel. They are NOT minillm::Model's exact op
//     sequence: "cpu_ops" says what each one runs.
//   * Median of --samples samples (default 7), with min and max.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "bench_util.h"
#include "metal/device.h"
#include "metal/gtensor.h"
#include "metal/model_ops.h"
#include "metal/ops.h"
#include "minillm/loader.h"
#include "minillm/ops.h"
#include "minillm/runtime.h"

namespace {

using minillm::DType;
using minillm::Shape;
using minillm::Tensor;
using minillm::metal::Batch;
using minillm::metal::Buffer;
using minillm::metal::Device;
using minillm::metal::GInts;
using minillm::metal::GTensor;
using minillm::metal::ops::Impl;
namespace gops = minillm::metal::ops;
namespace bench = minillm::metal::bench;

/// One cycle through a case's slots touches at least this many bytes.
constexpr double kColdBytes = 192e6;
/// Every tensor in a slot starts on its own 256-byte boundary, so no cache
/// line is shared between two slots (Apple's lines are 128 bytes).
constexpr std::size_t kAlign = 256;
/// The most calls one GPU sample (one command buffer) records.
constexpr int kMaxCalls = 4096;

// SmolLM2-135M (its config.json): every shape below comes from these.
constexpr std::int64_t kHidden = 576, kInter = 1536, kVocab = 49152;
constexpr std::int64_t kQHeads = 9, kKvHeads = 3, kHeadDim = 64;
constexpr std::int64_t kQDim = kQHeads * kHeadDim;      // 576
constexpr std::int64_t kKvDim = kKvHeads * kHeadDim;    // 192
constexpr std::int64_t kQkvDim = kQDim + 2 * kKvDim;    // 960: the fused QKV projection
constexpr float kEps = 1e-5f, kTheta = 100000.0f, kScale = 0.125f;

struct Options {
  std::string filter;
  int samples = 7;
  bool cpu = true;
  bool list = false;   // print the rows and their accounting, build nothing
  bool check = false;  // build every selected case and run each row once, untimed
};

[[noreturn]] void usage(int status) {
  std::fprintf(status == 0 ? stdout : stderr,
               "usage: mm_bench_kernels [--filter SUBSTRING] [--samples N] [--no-cpu] [--list] [--check]\n"
               "                        [tuning overrides]\n"
               "  --filter SUBSTRING   only rows whose name contains SUBSTRING, e.g. decode.qkv or .q8_0.fast\n"
               "  --samples N          timed samples per row (default 7, at least 3)\n"
               "  --no-cpu             skip minillm's CPU rows\n"
               "  --list               print every selected row with its bytes, FLOPs and rotation; time nothing\n"
               "  --check              build every selected case and run each row once; time nothing\n"
               "tuning overrides (ops::Tuning; 0 = the launcher's default), for sweeps:\n%s",
               bench::tuning_usage().c_str());
  std::exit(status);
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (bench::parse_tuning_flag(argc, argv, i)) continue;
    if (a == "--filter" && i + 1 < argc) {
      o.filter = argv[++i];
    } else if (a == "--samples" && i + 1 < argc) {
      o.samples = std::max(3, std::atoi(argv[++i]));
    } else if (a == "--no-cpu") {
      o.cpu = false;
    } else if (a == "--list") {
      o.list = true;
    } else if (a == "--check") {
      o.check = true;
    } else {
      usage(a == "--help" || a == "-h" ? 0 : 1);
    }
  }
  return o;
}

std::size_t round_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

Tensor random_tensor(const Shape& shape, std::uint32_t seed, float scale) {
  Tensor t = Tensor::empty(shape);
  std::uint32_t s = seed * 2654435761u + 1;
  float* p = t.f32();
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    s = s * 1664525u + 1013904223u;
    p[i] = scale * (static_cast<float>(s >> 8) / 16777216.0f * 2.0f - 1.0f);
  }
  return t;
}

Tensor as_dtype(const Tensor& f32, DType dtype) {
  if (dtype == DType::BF16) return minillm::convert_to_bf16(f32);
  if (dtype == DType::Q8_0) return minillm::quantize_q8_0(f32);
  return f32;
}

const char* dname(DType d) { return minillm::dtype_name(d); }

std::string json_str(const std::string& s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + "\"";
}

// ---------------------------------------------------------------------------
// Slots and the arena that holds them
// ---------------------------------------------------------------------------

/// The tensors one call reads and writes, laid out in one slot.
struct Slot {
  struct Field {
    std::size_t offset;
    Shape shape;
    DType dtype;
  };
  std::vector<Field> fields;
  std::size_t bytes = 0;

  int add(const Shape& shape, DType dtype = DType::F32) {
    return push(shape, dtype, minillm::dtype_nbytes(dtype, shape.numel()));
  }
  /// n int32s (token ids), in an F32-sized field.
  int add_ints(std::int64_t n) {
    return push(Shape{n}, DType::F32, static_cast<std::size_t>(n) * sizeof(std::int32_t));
  }

 private:
  int push(const Shape& shape, DType dtype, std::size_t nbytes) {
    fields.push_back({bytes, shape, dtype});
    bytes += round_up(nbytes, kAlign);
    return static_cast<int>(fields.size()) - 1;
  }
};

/// One shared MTLBuffer: a prefix the case lays out itself (an embedding
/// table's copies, KV caches written in place), then `slots` copies of a
/// Slot. Call i of a case uses slot i % slots. The CPU rows read the same
/// bytes through Tensor views (shared memory: the CPU's pointer to the
/// GPU's buffer).
class Arena {
 public:
  Arena(const Device& dev, std::size_t prefix, Slot slot, std::int64_t slots)
      : prefix_(round_up(prefix, kAlign)), slot_(std::move(slot)), slots_(slots) {
    buffer_ = dev.alloc(prefix_ + static_cast<std::size_t>(slots_) * slot_.bytes);
  }

  std::size_t bytes() const { return buffer_.size(); }
  std::byte* ptr(std::size_t offset) const { return static_cast<std::byte*>(buffer_.data()) + offset; }
  std::size_t offset(int f, std::int64_t s) const {
    return prefix_ + static_cast<std::size_t>(s) * slot_.bytes + slot_.fields[static_cast<std::size_t>(f)].offset;
  }
  const Slot::Field& field(int f) const { return slot_.fields[static_cast<std::size_t>(f)]; }

  GTensor view(std::size_t offset, const Shape& shape, DType dtype = DType::F32) const {
    GTensor t;
    t.buffer = buffer_;
    t.offset = offset;
    t.shape = shape;
    t.dtype = dtype;
    return t;
  }
  Tensor host(std::size_t offset, const Shape& shape, DType dtype = DType::F32) const {
    return Tensor::wrap(ptr(offset), shape, dtype);
  }
  GTensor g(int f, std::int64_t s) const { return view(offset(f, s), field(f).shape, field(f).dtype); }
  Tensor h(int f, std::int64_t s) const { return host(offset(f, s), field(f).shape, field(f).dtype); }
  GInts gi(int f, std::int64_t s) const {
    GInts g;
    g.buffer = buffer_;
    g.offset = offset(f, s);
    g.n = field(f).shape[0];
    return g;
  }
  std::int32_t* ints(int f, std::int64_t s) const { return reinterpret_cast<std::int32_t*>(ptr(offset(f, s))); }

  /// Random values into field f of slot 0, copied to every other slot. The
  /// copies hold the same values at distinct addresses; caches are indexed
  /// by address.
  void fill_random(int f, std::uint32_t seed, float scale) const {
    const Slot::Field& fd = field(f);
    write_random(ptr(offset(f, 0)), fd.shape, fd.dtype, seed, scale);
    const std::size_t n = minillm::dtype_nbytes(fd.dtype, fd.shape.numel());
    for (std::int64_t s = 1; s < slots_; ++s) std::memcpy(ptr(offset(f, s)), ptr(offset(f, 0)), n);
  }

  /// Deterministic values in [-scale, scale) for a tensor of `shape` and
  /// `dtype` at dst, generated and converted 256 rows at a time, so no
  /// full-size F32 copy of a large weight is ever held.
  static void write_random(std::byte* dst, const Shape& shape, DType dtype, std::uint32_t seed, float scale) {
    const std::int64_t cols = shape[shape.ndim() - 1];
    const std::int64_t rows = shape.numel() / cols;
    constexpr std::int64_t kChunk = 256;
    for (std::int64_t r0 = 0; r0 < rows; r0 += kChunk) {
      const std::int64_t n = std::min(kChunk, rows - r0);
      const Tensor t = as_dtype(random_tensor(Shape{n, cols}, seed + static_cast<std::uint32_t>(r0 / kChunk), scale), dtype);
      std::memcpy(dst + minillm::dtype_nbytes(dtype, r0 * cols), t.data(), t.nbytes());
    }
  }

 private:
  Buffer buffer_;
  std::size_t prefix_;
  Slot slot_;
  std::int64_t slots_;
};

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

using GpuCall = std::function<void(Device&, Batch&, std::int64_t slot, Impl)>;
using CpuCall = std::function<void(std::int64_t slot)>;

/// A built case: its memory and the two ways to run call i.
struct Calls {
  std::shared_ptr<const Arena> arena;
  GpuCall gpu;
  CpuCall cpu;
  /// For the layouts that are more than plain slots (an embedding table's
  /// copies, caches written in place): checks that no two calls of a cycle
  /// touch the same data; returns what is wrong, or "". Run by --check.
  std::function<std::string(Device&)> verify;
};

/// One case: an op of the forward pass at one shape and weight format. Its
/// rows are `name + "." + impl` for each GPU impl, plus ".cpu".
struct Case {
  std::string name;  ///< "<regime>.<op>.<shape>.<dtype>"
  std::string op;
  std::string dtype;
  std::int64_t m = 0, n = 0, k = 0;
  double bytes = 0;   ///< algorithmic, per call
  double flops = 0;   ///< algorithmic, per call
  std::string extra;  ///< further BENCH fields: ",\"key\":value..."
  std::vector<Impl> gpu_impls;
  std::string cpu_ops;  ///< what the CPU row runs, in minillm::ops terms
  std::function<Calls(Device&, std::int64_t slots)> build;

  /// Enough slots that one cycle touches >= kColdBytes, and at least two, so
  /// no call ever re-reads the previous call's data.
  std::int64_t slots() const {
    return std::max<std::int64_t>(2, static_cast<std::int64_t>(std::ceil(kColdBytes / bytes)));
  }
  double rotation_bytes() const { return static_cast<double>(slots()) * bytes; }
};

std::vector<Impl> impls(bool naive) {
  if (naive) return {Impl::kNaive, Impl::kFast};
  return {Impl::kFast};
}

// ---- projections: qkv, o_proj, swiglu, down_proj, lm_head -----------------

enum class Proj { kQkv, kOProj, kSwiglu, kDownProj, kLmHead };

void add_projection(std::vector<Case>& cases, const std::string& regime, Proj proj, std::int64_t m, DType dtype,
                    bool naive) {
  struct Info {
    const char* op;
    std::int64_t n, k;
    const char* cpu_ops;
  };
  static const Info kInfo[] = {
      {"qkv", kQkvDim, kHidden,
       "ops::matmul with q_proj, k_proj and v_proj stacked into one [960, 576] weight (minillm::Model runs "
       "three matmuls)"},
      {"o_proj", kHidden, kQDim, "ops::matmul, then ops::add of the residual in place (minillm has no fused op)"},
      {"swiglu", kInter, kHidden, "ops::matmul (gate), ops::matmul (up), ops::silu_mul"},
      {"down_proj", kHidden, kInter, "ops::matmul, then ops::add of the residual in place (minillm has no fused op)"},
      {"lm_head", kVocab, kHidden, "ops::matmul"},
  };
  const Info& in = kInfo[static_cast<int>(proj)];
  const bool residual = proj == Proj::kOProj || proj == Proj::kDownProj;
  const bool swiglu = proj == Proj::kSwiglu;
  const std::int64_t n = in.n, k = in.k;

  Case c;
  c.name = regime + "." + in.op + ".m" + std::to_string(m) + "." + dname(dtype);
  c.op = in.op;
  c.dtype = dname(dtype);
  c.m = m;
  c.n = n;
  c.k = k;
  const double w = static_cast<double>(minillm::dtype_nbytes(dtype, n * k));
  const double mk = static_cast<double>(m * k), mn = static_cast<double>(m * n);
  // Weights; x read; out written; the residual read (matmul_add).
  c.bytes = (swiglu ? 2 * w : w) + 4.0 * (mk + mn + (residual ? mn : 0.0));
  // 2 per multiply-add, per weight; + 1 per element for the residual add,
  // + 5 per element for silu(g) * u (negate, exp, add, divide, multiply).
  c.flops = (swiglu ? 2.0 : 1.0) * 2.0 * mn * static_cast<double>(k) + (residual ? mn : 0.0) + (swiglu ? 5.0 * mn : 0.0);
  c.gpu_impls = impls(naive);
  c.cpu_ops = in.cpu_ops;
  c.build = [=](Device& dev, std::int64_t slots) {
    Slot s;
    const int fx = s.add(Shape{m, k});
    const int fw = s.add(Shape{n, k}, dtype);
    const int fw2 = swiglu ? s.add(Shape{n, k}, dtype) : -1;
    const int fo = s.add(Shape{m, n});  // out; for matmul_add the residual, updated in place
    // matmul_add's scratch (used by its naive path; the CPU's matmul
    // result), matmul_swiglu's up projection (m > matvec_max_m; the CPU's).
    const int fs = residual || swiglu ? s.add(Shape{m, n}) : -1;
    auto a = std::make_shared<const Arena>(dev, 0, std::move(s), slots);
    a->fill_random(fx, 3, 1.0f);
    a->fill_random(fw, 17, 0.05f);
    if (swiglu) a->fill_random(fw2, 18, 0.05f);
    if (residual) a->fill_random(fo, 4, 1.0f);
    Calls calls;
    calls.arena = a;
    calls.gpu = [a, proj, fx, fw, fw2, fo, fs](Device& d, Batch& b, std::int64_t i, Impl impl) {
      switch (proj) {
        case Proj::kOProj:
        case Proj::kDownProj:
          gops::matmul_add(d, b, a->g(fx, i), a->g(fw, i), a->g(fo, i), a->g(fo, i), a->g(fs, i), impl);
          break;
        case Proj::kSwiglu:
          gops::matmul_swiglu(d, b, a->g(fx, i), a->g(fw, i), a->g(fw2, i), a->g(fo, i), a->g(fs, i), impl);
          break;
        default:
          gops::matmul(d, b, a->g(fx, i), a->g(fw, i), a->g(fo, i), impl);
      }
    };
    calls.cpu = [a, proj, fx, fw, fw2, fo, fs](std::int64_t i) {
      const Tensor x = a->h(fx, i);
      Tensor out = a->h(fo, i);
      switch (proj) {
        case Proj::kOProj:
        case Proj::kDownProj: {
          Tensor tmp = a->h(fs, i);
          minillm::ops::matmul(x, a->h(fw, i), tmp);
          minillm::ops::add(out, tmp, out);
          break;
        }
        case Proj::kSwiglu: {
          Tensor up = a->h(fs, i);
          minillm::ops::matmul(x, a->h(fw, i), out);
          minillm::ops::matmul(x, a->h(fw2, i), up);
          minillm::ops::silu_mul(out, up, out);
          break;
        }
        default:
          minillm::ops::matmul(x, a->h(fw, i), out);
      }
    };
    return calls;
  };
  cases.push_back(std::move(c));
}

// ---- embedding -------------------------------------------------------------

void add_embedding(std::vector<Case>& cases, const std::string& regime, std::int64_t m, DType dtype, bool naive) {
  const std::size_t row_bytes = minillm::dtype_nbytes(dtype, kHidden);
  Case c;
  c.name = regime + ".embedding.m" + std::to_string(m) + "." + dname(dtype);
  c.op = "embedding";
  c.dtype = dname(dtype);
  c.m = m;
  c.n = kHidden;
  c.k = kVocab;
  // m table rows read, m ids read, m rows written. A gather: no FLOPs
  // counted (Q8_0's scale multiply neither).
  c.bytes = static_cast<double>(m) * (static_cast<double>(row_bytes) + 4.0 + 4.0 * kHidden);
  c.flops = 0;
  c.gpu_impls = impls(naive);
  c.cpu_ops = "ops::embedding";
  c.build = [=](Device& dev, std::int64_t slots) {
    // Slot i reads m rows of its own: rows (i % per_copy) * m + t of the
    // vocabulary, scattered by a stride coprime with it, in table copy
    // i / per_copy. No (copy, row) pair is read twice in a cycle.
    const std::int64_t per_copy = kVocab / m;
    const std::int64_t copies = ceil_div(slots, per_copy);
    const std::size_t table = round_up(minillm::dtype_nbytes(dtype, kVocab * kHidden), kAlign);
    Slot s;
    const int fids = s.add_ints(m);
    const int fo = s.add(Shape{m, kHidden});
    auto a = std::make_shared<const Arena>(dev, static_cast<std::size_t>(copies) * table, std::move(s), slots);
    Arena::write_random(a->ptr(0), Shape{kVocab, kHidden}, dtype, 11, 1.0f);
    for (std::int64_t j = 1; j < copies; ++j) {
      std::memcpy(a->ptr(static_cast<std::size_t>(j) * table), a->ptr(0), minillm::dtype_nbytes(dtype, kVocab * kHidden));
    }
    for (std::int64_t i = 0; i < slots; ++i) {
      std::int32_t* ids = a->ints(fids, i);
      for (std::int64_t t = 0; t < m; ++t) ids[t] = static_cast<std::int32_t>((((i % per_copy) * m + t) * 7919) % kVocab);
    }
    const auto table_at = [per_copy, table](std::int64_t i) { return static_cast<std::size_t>(i / per_copy) * table; };
    Calls calls;
    calls.arena = a;
    calls.gpu = [a, fids, fo, table_at, dtype](Device& d, Batch& b, std::int64_t i, Impl impl) {
      gops::embedding(d, b, a->view(table_at(i), Shape{kVocab, kHidden}, dtype), a->gi(fids, i), a->g(fo, i), impl);
    };
    calls.cpu = [a, fids, fo, table_at, dtype, m](std::int64_t i) {
      Tensor out = a->h(fo, i);
      minillm::ops::embedding(a->host(table_at(i), Shape{kVocab, kHidden}, dtype),
                              std::span<const std::int32_t>(a->ints(fids, i), static_cast<std::size_t>(m)), out);
    };
    calls.verify = [a, fids, table_at, slots, m, table, copies](Device&) -> std::string {
      // Every (table copy, row) pair a cycle reads, counted once.
      std::vector<bool> seen(static_cast<std::size_t>(copies * kVocab));
      for (std::int64_t i = 0; i < slots; ++i) {
        const std::size_t copy = table_at(i) / table;
        for (std::int64_t t = 0; t < m; ++t) {
          const std::size_t pair = copy * kVocab + static_cast<std::size_t>(a->ints(fids, i)[t]);
          if (copy >= static_cast<std::size_t>(copies) || seen[pair]) {
            return "slot " + std::to_string(i) + " reads a row another slot of the cycle reads, or past the copies";
          }
          seen[pair] = true;
        }
      }
      return "";
    };
    return calls;
  };
  cases.push_back(std::move(c));
}

// ---- rmsnorm ---------------------------------------------------------------

void add_rmsnorm(std::vector<Case>& cases, const std::string& regime, std::int64_t m, bool naive) {
  Case c;
  c.name = regime + ".rmsnorm.m" + std::to_string(m) + ".f32";
  c.op = "rmsnorm";
  c.dtype = "f32";
  c.m = m;
  c.k = kHidden;
  const double mh = static_cast<double>(m * kHidden);
  c.bytes = 4.0 * (2.0 * mh + kHidden);  // x read, out written, the weight read
  c.flops = 4.0 * mh;                    // square-accumulate, then scale by 1/rms and by the weight
  c.gpu_impls = impls(naive);
  c.cpu_ops = "ops::rmsnorm";
  c.build = [=](Device& dev, std::int64_t slots) {
    Slot s;
    const int fx = s.add(Shape{m, kHidden});
    const int fw = s.add(Shape{kHidden});
    const int fo = s.add(Shape{m, kHidden});
    auto a = std::make_shared<const Arena>(dev, 0, std::move(s), slots);
    a->fill_random(fx, 1, 1.0f);
    a->fill_random(fw, 2, 1.0f);
    Calls calls;
    calls.arena = a;
    calls.gpu = [a, fx, fw, fo](Device& d, Batch& b, std::int64_t i, Impl impl) {
      gops::rmsnorm(d, b, a->g(fx, i), a->g(fw, i), kEps, a->g(fo, i), impl);
    };
    calls.cpu = [a, fx, fw, fo](std::int64_t i) {
      Tensor out = a->h(fo, i);
      minillm::ops::rmsnorm(a->h(fx, i), a->h(fw, i), kEps, out);
    };
    return calls;
  };
  cases.push_back(std::move(c));
}

// ---- rope_store_kv ---------------------------------------------------------

/// n_seqs sequences of n_tokens rows each, at positions start..start+n_tokens.
void add_rope_store_kv(std::vector<Case>& cases, const std::string& regime, std::int64_t n_seqs,
                       std::int64_t n_tokens, std::int64_t start) {
  const std::int64_t rows = n_seqs * n_tokens;
  Case c;
  c.name = regime + ".rope_store_kv.m" + std::to_string(rows) + ".f32";
  c.op = "rope_store_kv";
  c.dtype = "f32";
  c.m = rows;
  c.n = kQkvDim;
  c.k = kHeadDim;
  c.extra = ",\"seqs\":" + std::to_string(n_seqs) + ",\"start_pos\":" + std::to_string(start);
  c.bytes = 4.0 * 2.0 * static_cast<double>(rows * kQkvDim);  // qkv read; q, k, v written
  c.flops = 3.0 * static_cast<double>(rows * (kQDim + kKvDim));  // 6 per rotated pair: 4 multiplies, 2 adds
  c.gpu_impls = {Impl::kFast};  // one implementation
  c.cpu_ops = "memcpy q and k out of the fused qkv rows, ops::rope(q, k), memcpy k and v into the cache";
  c.build = [=](Device& dev, std::int64_t slots) {
    // The caches are written in place, one position per row, so they live
    // in the prefix, laid out so that every slot's writes land on rows of
    // their own: slot i's view [n_seqs, M, kv_heads, head_dim] starts at
    // row i * n_tokens, and with several sequences M >= slots * n_tokens
    // keeps the sequences of different slots apart. Slot i, sequence s,
    // token t writes row i * n_tokens + start + t + s * M of the region.
    const std::int64_t max_seq = n_seqs > 1 ? std::max(slots * n_tokens, start + n_tokens) : start + n_tokens;
    const std::int64_t region_rows = (slots - 1) * n_tokens + n_seqs * max_seq;
    constexpr std::size_t row_bytes = static_cast<std::size_t>(kKvDim) * sizeof(float);
    const std::size_t region = round_up(static_cast<std::size_t>(region_rows) * row_bytes, kAlign);
    Slot s;
    const int fqkv = s.add(Shape{rows, kQkvDim});
    const int fq = s.add(Shape{rows, kQHeads, kHeadDim});
    auto a = std::make_shared<const Arena>(dev, 2 * region, std::move(s), slots);
    a->fill_random(fqkv, 5, 1.0f);
    const auto cache = [=](int which, std::int64_t i) {
      return static_cast<std::size_t>(which) * region + static_cast<std::size_t>(i * n_tokens) * row_bytes;
    };
    Calls calls;
    calls.arena = a;
    calls.gpu = [a, fqkv, fq, cache, n_seqs, n_tokens, start, max_seq](Device& d, Batch& b, std::int64_t i, Impl) {
      const Shape cs{n_seqs, max_seq, kKvHeads, kHeadDim};
      gops::rope_store_kv(d, b, a->g(fqkv, i), a->g(fq, i), a->view(cache(0, i), cs), a->view(cache(1, i), cs),
                          n_tokens, start, kTheta);
    };
    std::vector<std::int64_t> positions(static_cast<std::size_t>(rows));
    for (std::int64_t r = 0; r < rows; ++r) positions[static_cast<std::size_t>(r)] = start + r % n_tokens;
    auto k_tmp = std::make_shared<Tensor>(Tensor::empty(Shape{rows, kKvHeads, kHeadDim}));
    calls.cpu = [a, fqkv, fq, cache, n_tokens, start, max_seq, rows, positions, k_tmp](std::int64_t i) {
      const float* qkv = a->h(fqkv, i).f32();
      Tensor q = a->h(fq, i);
      float* kt = k_tmp->f32();
      for (std::int64_t r = 0; r < rows; ++r) {
        std::memcpy(q.f32() + r * kQDim, qkv + r * kQkvDim, kQDim * sizeof(float));
        std::memcpy(kt + r * kKvDim, qkv + r * kQkvDim + kQDim, row_bytes);
      }
      minillm::ops::rope(q, k_tmp.get(), positions, kTheta);
      for (std::int64_t r = 0; r < rows; ++r) {
        const std::int64_t row = start + r % n_tokens + (r / n_tokens) * max_seq;  // of slot i's view
        std::memcpy(a->ptr(cache(0, i) + static_cast<std::size_t>(row) * row_bytes), kt + r * kKvDim, row_bytes);
        std::memcpy(a->ptr(cache(1, i) + static_cast<std::size_t>(row) * row_bytes), qkv + r * kQkvDim + kQDim + kKvDim,
                    row_bytes);
      }
    };
    // Fill both caches with NaN, run every slot once (GPU, then CPU), and
    // count the cache rows written: a cycle must write rows * slots distinct
    // rows of each cache.
    calls.verify = [a, region, slots, rows, gpu = calls.gpu, cpu = calls.cpu](Device& d) -> std::string {
      const std::size_t floats = region / sizeof(float);
      float* caches = reinterpret_cast<float*>(a->ptr(0));
      for (int pass = 0; pass < 2; ++pass) {
        std::fill(caches, caches + 2 * floats, std::numeric_limits<float>::quiet_NaN());
        if (pass == 0) {
          for (std::int64_t i = 0; i < slots;) {
            Batch b = d.batch();
            for (int n = 0; n < kMaxCalls && i < slots; ++n, ++i) gpu(d, b, i, Impl::kFast);
            b.run();
          }
        } else {
          for (std::int64_t i = 0; i < slots; ++i) cpu(i);
        }
        std::int64_t written = 0;
        for (std::size_t r = 0; r < 2 * floats / kKvDim; ++r) written += std::isnan(caches[r * kKvDim]) ? 0 : 1;
        if (written != 2 * rows * slots) {
          return std::string(pass == 0 ? "GPU" : "CPU") + " calls wrote " + std::to_string(written) +
                 " distinct cache rows, not " + std::to_string(2 * rows * slots);
        }
      }
      return "";
    };
    return calls;
  };
  cases.push_back(std::move(c));
}

// ---- attention -------------------------------------------------------------

/// n_seqs sequences, each with n_tokens query rows at positions
/// [context - n_tokens, context) over a cache of `context` positions.
void add_attention(std::vector<Case>& cases, const std::string& regime, std::int64_t n_seqs, std::int64_t n_tokens,
                   std::int64_t context, bool naive) {
  const std::int64_t start = context - n_tokens, rows = n_seqs * n_tokens;
  Case c;
  c.name = regime + ".attention.ctx" + std::to_string(context) + ".n" + std::to_string(n_tokens) +
           (n_seqs > 1 ? ".b" + std::to_string(n_seqs) : "") + ".f32";
  c.op = "attention";
  c.dtype = "f32";
  c.m = rows;
  c.n = context;
  c.k = kHeadDim;
  c.extra = ",\"seqs\":" + std::to_string(n_seqs) + ",\"start_pos\":" + std::to_string(start);
  double keys = 0;  // (query row, key) pairs: row t attends to [0, start + t]
  for (std::int64_t t = 0; t < n_tokens; ++t) keys += static_cast<double>(start + t + 1);
  keys *= static_cast<double>(n_seqs);
  // K and V of every sequence read once; q read, out written.
  c.bytes = 4.0 * (2.0 * static_cast<double>(n_seqs * context * kKvDim) + 2.0 * static_cast<double>(rows * kQDim));
  c.flops = 4.0 * keys * static_cast<double>(kQDim);  // q.k and p.v: 2 x 2 per head channel; softmax not counted
  c.gpu_impls = impls(naive);
  c.cpu_ops = n_seqs > 1 ? "ops::attention, once per sequence" : "ops::attention";
  c.build = [=](Device& dev, std::int64_t slots) {
    Slot s;
    const Shape cache = n_seqs > 1 ? Shape{n_seqs, context, kKvHeads, kHeadDim} : Shape{context, kKvHeads, kHeadDim};
    const int fq = s.add(Shape{rows, kQHeads, kHeadDim});
    const int fk = s.add(cache);
    const int fv = s.add(cache);
    const int fo = s.add(Shape{rows, kQHeads, kHeadDim});
    auto a = std::make_shared<const Arena>(dev, 0, std::move(s), slots);
    a->fill_random(fq, 7, 1.0f);
    a->fill_random(fk, 50, 1.0f);
    a->fill_random(fv, 90, 1.0f);
    Calls calls;
    calls.arena = a;
    calls.gpu = [a, fq, fk, fv, fo, start](Device& d, Batch& b, std::int64_t i, Impl impl) {
      gops::attention(d, b, a->g(fq, i), a->g(fk, i), a->g(fv, i), start, kScale, a->g(fo, i), impl);
    };
    calls.cpu = [a, fq, fk, fv, fo, start, n_seqs, n_tokens, context](std::int64_t i) {
      const std::size_t q_seq = static_cast<std::size_t>(n_tokens * kQDim) * sizeof(float);
      const std::size_t kv_seq = static_cast<std::size_t>(context * kKvDim) * sizeof(float);
      const Shape qs{n_tokens, kQHeads, kHeadDim}, kvs{context, kKvHeads, kHeadDim};
      for (std::int64_t sq = 0; sq < n_seqs; ++sq) {
        const auto u = static_cast<std::size_t>(sq);
        Tensor out = a->host(a->offset(fo, i) + u * q_seq, qs);
        minillm::ops::attention(a->host(a->offset(fq, i) + u * q_seq, qs), a->host(a->offset(fk, i) + u * kv_seq, kvs),
                                a->host(a->offset(fv, i) + u * kv_seq, kvs), start, kScale, out);
      }
    };
    return calls;
  };
  cases.push_back(std::move(c));
}

/// Every case, in the order they run.
std::vector<Case> all_cases() {
  std::vector<Case> cs;
  struct Regime {
    const char* name;
    std::int64_t m;
  };
  // m = tokens in the pass: one (decode), one per sequence (batched decode),
  // the prompt (prefill).
  const Regime regimes[] = {{"decode", 1},  {"batch", 2},   {"batch", 4},     {"batch", 8},
                            {"batch", 16},  {"batch", 32},  {"prefill", 128}, {"prefill", 512}};
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    for (const Regime& r : regimes) {
      const bool naive = r.m == 1 || r.m == 128;  // the naive kernels at one decode and one prefill size
      add_embedding(cs, r.name, r.m, dtype, naive);
      add_projection(cs, r.name, Proj::kQkv, r.m, dtype, naive);
      add_projection(cs, r.name, Proj::kOProj, r.m, dtype, naive);
      add_projection(cs, r.name, Proj::kSwiglu, r.m, dtype, naive);
      add_projection(cs, r.name, Proj::kDownProj, r.m, dtype, naive);
      // The LM head sees one row per sequence (the last), so prefill's is
      // decode's m = 1.
      if (r.m <= 32) add_projection(cs, r.name, Proj::kLmHead, r.m, dtype, r.m == 1);
    }
  }
  for (const Regime& r : regimes) {
    const bool naive = r.m == 1 || r.m == 128;
    add_rmsnorm(cs, r.name, r.m, naive);
    // Decode and batched decode at position 127 (a 128-token context), one
    // row per sequence; prefill from position 0.
    const bool prefill = std::string(r.name) == "prefill";
    add_rope_store_kv(cs, r.name, prefill ? 1 : r.m, prefill ? r.m : 1, prefill ? 0 : 127);
  }
  for (const std::int64_t ctx : {128, 512, 2048}) add_attention(cs, "decode", 1, 1, ctx, true);
  for (const std::int64_t b : {2, 4, 8, 16, 32}) add_attention(cs, "batch", b, 1, 128, false);
  // Chunked prefill: a chunk of n tokens after context - n cached ones (n = 1
  // is decode.attention at the same context).
  // The MMA kernel takes over from the SIMD-group kernel between 16 and 32
  // new rows here (see ops::attention), so the chunk sizes straddle that.
  for (const std::int64_t ctx : {512, 2048}) {
    for (const std::int64_t n : {4, 16, 32, 64, 128}) add_attention(cs, "chunk", 1, n, ctx, false);
  }
  for (const std::int64_t n : {16, 64, 128, 256, 512}) add_attention(cs, "prefill", 1, n, n, n == 128 || n == 512);
  return cs;
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

/// Hands out slots round robin: consecutive calls never share data, and a
/// slot comes back only after a full cycle.
struct Rotor {
  std::int64_t slots;
  std::int64_t next = 0;
  std::int64_t take() {
    const std::int64_t s = next;
    next = (next + 1) % slots;
    return s;
  }
};

/// The pipelines one call dispatches, from the Batch's dispatch log (the
/// call runs, untimed).
std::vector<std::string> gpu_kernels(Device& dev, const GpuCall& call, Impl impl) {
  Batch b = dev.batch();
  b.log_dispatches();
  call(dev, b, 0, impl);
  b.run();
  return b.dispatch_log();
}

/// One untimed pass over the slots before anything is timed, so every slot
/// has been touched once (pages mapped, clocks up), in batches of 1, 2, 4,
/// ... calls; it stops early after ~1 s, which only a slow naive kernel
/// reaches (its calls are then long against any first-touch cost).
template <class Run>
void warm_up(const Run& run, std::int64_t slots) {
  const auto t0 = std::chrono::steady_clock::now();
  std::int64_t done = 0;
  for (int n = 1; done < slots; n = std::min(2 * n, kMaxCalls)) {
    const int k = static_cast<int>(std::min<std::int64_t>(n, slots - done));
    run(k);
    done += k;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 1.0) break;
  }
}

bench::Stats time_gpu(Device& dev, const GpuCall& call, Impl impl, std::int64_t slots, int samples) {
  Rotor rotor{slots};
  const auto run = [&](int n) {
    Batch b = dev.batch();
    for (int i = 0; i < n; ++i) call(dev, b, rotor.take(), impl);
    b.run();
    return b.gpu_seconds();
  };
  warm_up(run, slots);
  // Calibrate N so one sample is >= 4 ms of GPU time.
  int n = 4;
  while (run(n) < 4e-3 && n < kMaxCalls) n *= 2;
  std::vector<double> per_call;
  for (int s = 0; s < samples; ++s) per_call.push_back(run(n) / n * 1e6);
  return bench::stats_of(per_call);
}

bench::Stats time_cpu(const CpuCall& call, std::int64_t slots, int samples) {
  using Clock = std::chrono::steady_clock;
  Rotor rotor{slots};
  const auto run = [&](int n) {
    const auto t0 = Clock::now();
    for (int i = 0; i < n; ++i) call(rotor.take());
    return std::chrono::duration<double>(Clock::now() - t0).count();
  };
  warm_up(run, slots);
  int n = 1;
  while (run(n) < 20e-3 && n < kMaxCalls) n *= 2;
  std::vector<double> per_call;
  for (int s = 0; s < samples; ++s) per_call.push_back(run(n) / n * 1e6);
  return bench::stats_of(per_call);
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

bool selected(const Options& o, const std::string& row) {
  return o.filter.empty() || row.find(o.filter) != std::string::npos;
}

std::string joined(const std::vector<std::string>& v, const char* sep) {
  std::string out;
  for (const std::string& s : v) out += (out.empty() ? "" : sep) + s;
  return out;
}

void report(const Case& c, const std::string& impl, const bench::Stats& s, const std::vector<std::string>& kernels,
            std::size_t arena_bytes) {
  const double sec = s.median * 1e-6;
  const double gbps = c.bytes / sec / 1e9;
  const double gflops = c.flops / sec / 1e9;
  std::string what;
  if (impl == "cpu") {
    what = ",\"cpu_ops\":" + json_str(c.cpu_ops);
  } else {
    std::string list;
    for (const std::string& k : kernels) list += (list.empty() ? "" : ",") + json_str(k);
    what = ",\"kernels\":[" + list + "],\"dispatches\":" + std::to_string(kernels.size());
  }
  char extra[768];
  std::snprintf(extra, sizeof(extra),
                ",\"case\":\"%s\",\"op\":\"%s\",\"impl\":\"%s\",\"dtype\":\"%s\",\"m\":%lld,\"n\":%lld,\"k\":%lld,"
                "\"bytes\":%.0f,\"flops\":%.0f,\"gbps\":%.4g,\"gflops\":%.4g,\"rotation_bytes\":%.0f,"
                "\"slots\":%lld,\"arena_bytes\":%zu",
                c.name.c_str(), c.op.c_str(), impl.c_str(), c.dtype.c_str(), static_cast<long long>(c.m),
                static_cast<long long>(c.n), static_cast<long long>(c.k), c.bytes, c.flops, gbps, gflops,
                c.rotation_bytes(), static_cast<long long>(c.slots()), arena_bytes);
  bench::emit("kernel." + c.name + "." + impl, s.median, "us", s, extra + c.extra + what);
  std::fprintf(stderr, "%-38s %-5s %10.2f us [%9.2f, %9.2f] %7.1f GB/s %8.1f GFLOP/s  %s\n", c.name.c_str(),
               impl.c_str(), s.median, s.min, s.max, gbps, gflops,
               impl == "cpu" ? "(cpu)" : joined(kernels, " + ").c_str());
}

void run_case(Device& dev, const Options& opt, const Case& c, std::int64_t slots);

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse(argc, argv);
  const std::vector<Case> cases = all_cases();

  if (opt.list) {
    for (const Case& c : cases) {
      std::vector<std::string> rows;
      for (const Impl impl : c.gpu_impls) rows.push_back(gops::impl_name(impl));
      if (opt.cpu) rows.emplace_back("cpu");
      for (const std::string& r : rows) {
        if (!selected(opt, c.name + "." + r)) continue;
        std::printf("%-44s bytes %12.0f  flops %14.0f  slots %7lld  rotation %6.1f MB\n", (c.name + "." + r).c_str(),
                    c.bytes, c.flops, static_cast<long long>(c.slots()), c.rotation_bytes() / 1e6);
      }
    }
    return 0;
  }
  // --check times nothing, so it may run from any build (under ASan with
  // Metal's validation layers, it checks every case's views).
  if (!opt.check) bench::require_release_build("mm_bench_kernels");
  bench::print_meta("mm_bench_kernels");
  Device dev;

  int n_cases = 0, n_rows = 0;
  for (const Case& c : cases) {
    int rows = 0;
    for (const Impl impl : c.gpu_impls) rows += selected(opt, c.name + "." + gops::impl_name(impl)) ? 1 : 0;
    rows += opt.cpu && selected(opt, c.name + ".cpu") ? 1 : 0;
    n_cases += rows > 0 ? 1 : 0;
    n_rows += rows;
  }
  std::fprintf(stderr, "mm_bench_kernels: %d cases, %d rows%s\n", n_cases, n_rows, opt.check ? " (check: untimed)" : "");

  // One case at a time: build, run its rows, free.
  for (const Case& c : cases) {
    const bool want_cpu = opt.cpu && selected(opt, c.name + ".cpu");
    bool want_gpu = false;
    for (const Impl impl : c.gpu_impls) want_gpu = want_gpu || selected(opt, c.name + "." + gops::impl_name(impl));
    if (!want_gpu && !want_cpu) continue;
    if (c.rotation_bytes() < kColdBytes) {
      std::fprintf(stderr, "mm_bench_kernels: internal error: %s rotates %.0f bytes\n", c.name.c_str(), c.rotation_bytes());
      return 1;
    }
    const std::int64_t slots = c.slots();
    run_case(dev, opt, c, slots);
    if (opt.check) {
      std::fprintf(stderr, "check %-38s freed; process footprint now %.0f MB\n", c.name.c_str(),
                   bench::footprint_bytes() / 1e6);
    }
  }
  bench::print_end_meta("mm_bench_kernels", ",\"cpu_threads\":" + std::to_string(minillm::num_threads()) +
                                                ",\"tuning\":" + bench::tuning_json());
  return 0;
}

namespace {

/// Builds one case, runs (or, with --check, checks) its selected rows, and
/// frees it on return.
void run_case(Device& dev, const Options& opt, const Case& c, std::int64_t slots) {
  const bool want_cpu = opt.cpu && selected(opt, c.name + ".cpu");
  const Calls calls = c.build(dev, slots);
  const std::size_t arena = calls.arena->bytes();
  for (const Impl impl : c.gpu_impls) {
    const std::string in = gops::impl_name(impl);
    if (!selected(opt, c.name + "." + in)) continue;
    const std::vector<std::string> kernels = gpu_kernels(dev, calls.gpu, impl);
    if (opt.check) {
      std::fprintf(stderr, "check %-38s %-5s %7.1f MB rotation, %lld slots: %s\n", c.name.c_str(), in.c_str(),
                   c.rotation_bytes() / 1e6, static_cast<long long>(slots), joined(kernels, " + ").c_str());
      continue;
    }
    report(c, in, time_gpu(dev, calls.gpu, impl, slots, opt.samples), kernels, arena);
  }
  if (opt.check && calls.verify) {
    const std::string wrong = calls.verify(dev);
    if (!wrong.empty()) {
      std::fprintf(stderr, "check %-38s FAILED: %s\n", c.name.c_str(), wrong.c_str());
      std::exit(1);
    }
    std::fprintf(stderr, "check %-38s layout: no data touched twice in a cycle\n", c.name.c_str());
  }
  if (want_cpu) {
    if (opt.check) {
      calls.cpu(0);
      std::fprintf(stderr, "check %-38s cpu   %7.1f MB rotation, %lld slots: %s\n", c.name.c_str(),
                   c.rotation_bytes() / 1e6, static_cast<long long>(slots), c.cpu_ops.c_str());
    } else {
      report(c, "cpu", time_cpu(calls.cpu, slots, opt.samples), {}, arena);
    }
  }
}

}  // namespace
