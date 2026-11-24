// minillm-metal — ops.cpp: validation and dispatch geometry for every op.
//
// Validation mirrors minillm's src/ops_ref/check.h: every check happens
// before anything is recorded, and a failure throws std::invalid_argument
// naming the op and the offending shapes.

#include "metal/ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/params.h"

namespace minillm::metal::ops {
namespace {

[[noreturn]] void fail(const char* op, const std::string& message) {
  throw std::invalid_argument(std::string("metal::ops::") + op + ": " + message);
}

void require_f32(const char* op, const char* name, const GTensor& t) {
  if (t.empty()) fail(op, std::string(name) + " is empty");
  if (t.dtype != DType::F32) fail(op, std::string(name) + " must be f32, got " + t.to_string());
}

void require_rank(const char* op, const char* name, const GTensor& t, int rank) {
  if (t.ndim() != rank) {
    fail(op, std::string(name) + " must have rank " + std::to_string(rank) + ", got " + t.to_string());
  }
}

void require_weight(const char* op, const char* name, const GTensor& t) {
  if (t.empty()) fail(op, std::string(name) + " is empty");
  if (t.dtype != DType::F32 && t.dtype != DType::BF16 && t.dtype != DType::Q8_0) {
    fail(op, std::string(name) + " must be f32, bf16 or q8_0, got " + t.to_string());
  }
  require_rank(op, name, t, 2);
  // minillm's Q8_0 rule: every row is a whole number of blocks. Every Q8_0
  // kernel addresses row r at block r * (k / 32), so a partial last block
  // would shift each row onto the next one's data. GTensor is an aggregate,
  // so this cannot be left to the factories.
  if (t.dtype == DType::Q8_0 && t.dim(1) % kQ8_0Block != 0) {
    fail(op, std::string(name) + " " + t.to_string() + ": a q8_0 row must be a multiple of " +
                 std::to_string(kQ8_0Block) + " wide");
  }
}

void require_same_shape(const char* op, const char* an, const GTensor& a, const char* bn,
                        const GTensor& b) {
  if (a.shape != b.shape) {
    fail(op, std::string(an) + " " + a.to_string() + " and " + bn + " " + b.to_string() +
                 " must have the same shape");
  }
}

/// Every extent a kernel sees is a uint32; keep them, and the element
/// counts, well inside int32 so index arithmetic cannot wrap.
std::uint32_t u32(const char* op, std::int64_t v, const char* what) {
  if (v < 0 || v > std::numeric_limits<std::int32_t>::max()) {
    fail(op, std::string(what) + " = " + std::to_string(v) + " is out of range");
  }
  return static_cast<std::uint32_t>(v);
}

const char* weight_suffix(DType dt) {
  switch (dt) {
    case DType::F32:
      return "f32";
    case DType::BF16:
      return "bf16";
    case DType::Q8_0:
      return "q8_0";
    default:
      return "?";
  }
}

std::string kernel_name(const char* base, Impl impl, const char* suffix = nullptr) {
  std::string name = std::string(base) + (impl == Impl::kNaive ? "_naive" : "_fast");
  if (suffix != nullptr) name += std::string("_") + suffix;
  return name;
}

void bind(Batch& b, std::uint32_t index, const GTensor& t) { b.set_buffer(index, t.buffer, t.offset); }
void bind(Batch& b, std::uint32_t index, const GInts& t) { b.set_buffer(index, t.buffer, t.offset); }

std::uint64_t ceil_div(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }

/// The shared checks of matmul, matmul_add and matmul_swiglu.
MatmulParams check_matmul(const char* op, const GTensor& x, const GTensor& w, const GTensor& out) {
  require_f32(op, "x", x);
  require_rank(op, "x", x, 2);
  require_weight(op, "w", w);
  require_f32(op, "out", out);
  require_rank(op, "out", out, 2);
  if (x.dim(1) != w.dim(1)) fail(op, "x " + x.to_string() + " and w " + w.to_string() + ": k differs");
  if (out.dim(0) != x.dim(0) || out.dim(1) != w.dim(0)) {
    fail(op, "out " + out.to_string() + " must be [" + std::to_string(x.dim(0)) + ", " +
                 std::to_string(w.dim(0)) + "]");
  }
  return MatmulParams{u32(op, x.dim(0), "m"), u32(op, w.dim(0), "n"), u32(op, x.dim(1), "k")};
}

void require_scratch(const char* op, const GTensor& scratch, const GTensor& out) {
  require_f32(op, "scratch", scratch);
  require_same_shape(op, "scratch", scratch, "out", out);
}

/// Which kernel family a fast matmul of this shape uses.
enum class MatmulPath { kNaive, kMatvec, kMma };

MatmulPath matmul_path(const MatmulParams& p) {
  // The matvec kernels take m <= matvec_max_m. By default that is m <= 4, and
  // m <= 8 when the weight is narrow (n <= 960): an m = 5..8 MMA call is one
  // row of 32x32 tiles, only n / 32 <= 30 threadgroups for the 10-core GPU.
  // Measured at m = 8, cold weights (docs/kernels.md): matvec 2-3x faster at
  // n = 576 (o_proj, down_proj), a tie at 960 (qkv), MMA 1.2-1.3x faster at
  // n >= 1536 (the MLP, the LM head).
  int max_m = tuning().matvec_max_m;
  if (max_m < 1 || max_m > 8) max_m = p.n <= 960 ? 8 : 4;
  if (p.k % 8 == 0 && p.m <= static_cast<std::uint32_t>(max_m)) return MatmulPath::kMatvec;
  if (p.k % 32 == 0) return MatmulPath::kMma;
  if (p.k % 8 == 0 && p.m <= 8) return MatmulPath::kMatvec;
  return MatmulPath::kNaive;
}

void record_naive_matmul(Device& d, Batch& b, const GTensor& x, const GTensor& w,
                         const GTensor& out, const MatmulParams& p) {
  b.set_pipeline(d.kernel(std::string("matmul_naive_") + weight_suffix(w.dtype)));
  bind(b, 0, x);
  bind(b, 1, w);
  bind(b, 2, out);
  b.set_value(3, p);
  b.dispatch_threads({p.n, p.m, 1}, {64, 1, 1});
}

/// kind: "fast" (plain), "add" (extra = res), "swiglu" (extra = up weight).
void record_matvec(Device& d, Batch& b, const char* kind, const GTensor& x, const GTensor& w,
                   const GTensor& out, const MatmulParams& p, const GTensor* extra) {
  const std::uint32_t nm = p.m <= 1 ? 1 : p.m <= 2 ? 2 : p.m <= 4 ? 4 : 8;
  constexpr std::uint32_t kRowsPerSimdgroup = 4;  // kMatvecRows in matvec.metal
  const Pipeline& pipeline = d.kernel(std::string("matvec_") + kind + "_" + weight_suffix(w.dtype) + "_m" +
                                      std::to_string(nm));
  // SIMD-groups per threadgroup: the knob, or 2, within [1, 32] and within
  // what the pipeline can launch (32 * nsg threads).
  const int max_sg = static_cast<int>(std::clamp<std::uint32_t>(pipeline.max_threads() / 32, 1, 32));
  const auto nsg = static_cast<std::uint32_t>(
      std::clamp(tuning().matvec_simdgroups > 0 ? tuning().matvec_simdgroups : 2, 1, max_sg));
  b.set_pipeline(pipeline);
  bind(b, 0, x);
  bind(b, 1, w);
  bind(b, 2, out);
  b.set_value(3, p);
  if (extra != nullptr) bind(b, 4, *extra);
  b.dispatch_groups({ceil_div(p.n, kRowsPerSimdgroup * nsg), ceil_div(p.m, nm), 1}, {32 * nsg, 1, 1});
}

void record_mma(Device& d, Batch& b, const GTensor& x, const GTensor& w, const GTensor& out,
                const MatmulParams& p, const GTensor* res) {
  // Tiles: 1 = 32x32, 2 = 64x32, 3 = 64x64 (BM x BN). By default the largest
  // tile that still gives the 10-core GPU enough threadgroups; the
  // thresholds come from the tile sweep recorded in commit d6f1f06 (SmolLM2's
  // projections at m = 16 to 512): 64x64 wins from ~72 threadgroups up,
  // 64x32 from ~32, but a 64-row tile wastes most of itself below m = 64
  // (and 64x64 below ~256), and below that the smaller tile wins.
  int tile = tuning().mma_tile;
  if (tile < 1 || tile > 3) {
    const auto groups = [&](std::uint64_t bm, std::uint64_t bn) { return ceil_div(p.m, bm) * ceil_div(p.n, bn); };
    tile = p.m >= 256 && groups(64, 64) >= 72 ? 3 : p.m >= 64 && groups(64, 32) >= 32 ? 2 : 1;
  }
  const std::uint32_t bm = tile == 1 ? 32 : 64;
  const std::uint32_t bn = tile == 3 ? 64 : 32;
  const std::string name = std::string(res != nullptr ? "matmul_mma_add_" : "matmul_mma_") +
                           weight_suffix(w.dtype) + "_" + std::to_string(bm) + "x" + std::to_string(bn);
  b.set_pipeline(d.kernel(name));
  bind(b, 0, x);
  bind(b, 1, w);
  bind(b, 2, out);
  b.set_value(3, p);
  if (res != nullptr) bind(b, 4, *res);
  constexpr std::size_t kTileStride = 36;  // kTileStride in matmul.metal
  b.set_threadgroup_memory(0, (bm + bn) * kTileStride * sizeof(float));
  b.dispatch_groups({ceil_div(p.n, bn), ceil_div(p.m, bm), 1}, {128, 1, 1});
}

void record_elementwise(Device& d, Batch& b, const char* name, Impl impl, const GTensor& a,
                        const GTensor& bb, const GTensor& out, std::uint32_t n) {
  b.set_pipeline(d.kernel(kernel_name(name, impl)));
  bind(b, 0, a);
  bind(b, 1, bb);
  bind(b, 2, out);
  b.set_value(3, ElementwiseParams{n});
  if (impl == Impl::kNaive) {
    b.dispatch_threads({n, 1, 1}, {256, 1, 1});
  } else {
    b.dispatch_threads({ceil_div(n, 4), 1, 1}, {256, 1, 1});
  }
}

/// Whether attention runs on the MMA (flash-attention) kernel. It exists for
/// head_dim 32, 64 and 128, any group size, and reads q and out as float2,
/// K and V as float4.
bool use_attention_mma(const AttentionParams& p, const GTensor& q, const GTensor& k_cache,
                       const GTensor& v_cache, const GTensor& out) {
  const bool supported = (p.head_dim == 32 || p.head_dim == 64 || p.head_dim == 128) && q.offset % 8 == 0 &&
                         out.offset % 8 == 0 && k_cache.offset % 16 == 0 && v_cache.offset % 16 == 0;
  if (!supported || tuning().attention_mma == 1) return false;
  if (tuning().attention_mma == 2) return true;
  // By query channels (row, query head) per (sequence, KV head), what fills
  // the kernel's 32-row tiles, and keys. Measured with G = 3
  // (docs/kernels.md): with few channels the MMA kernel has few
  // threadgroups, each walking every key in series, and loses to the
  // SIMD-group kernel, which splits the keys; from 72 channels (24 tokens)
  // it ties or wins at every context, 2-3x in long chunks, and from 48 (16
  // tokens) it wins 2x while the keys are few (prefill from position 0) but
  // loses by 15-35% at 512-2048 keys. Never for decode.
  const std::uint64_t channels = static_cast<std::uint64_t>(p.n_tokens) * (p.n_q_heads / p.n_kv_heads);
  const std::uint64_t keys = static_cast<std::uint64_t>(p.start_pos) + p.n_tokens;
  return p.n_tokens > 1 && (channels >= 72 || (channels >= 48 && keys <= 256));
}

void record_attention_mma(Device& d, Batch& b, const GTensor& q, const GTensor& k_cache,
                          const GTensor& v_cache, const GTensor& out, const AttentionParams& p) {
  // The kernel's tile (kernels/attention_mma.metal): 4 SIMD-groups of 8 rows,
  // key blocks of 32 (16 at head_dim 128).
  constexpr std::uint64_t kSimdgroups = 4;
  const std::uint64_t bk = p.head_dim == 128 ? 16 : 32;
  const std::uint64_t channels = static_cast<std::uint64_t>(p.n_tokens) * (p.n_q_heads / p.n_kv_heads);
  b.set_pipeline(d.kernel("attention_mma_hd" + std::to_string(p.head_dim)));
  bind(b, 0, q);
  bind(b, 1, k_cache);
  bind(b, 2, v_cache);
  bind(b, 3, out);
  b.set_value(4, p);
  b.set_threadgroup_memory(0, 2 * bk * (p.head_dim + 4) * sizeof(float));
  b.dispatch_groups({ceil_div(channels, 8 * kSimdgroups), p.n_kv_heads, p.n_seqs}, {32 * kSimdgroups, 1, 1});
}

}  // namespace

const char* impl_name(Impl impl) { return impl == Impl::kNaive ? "naive" : "fast"; }

Tuning& tuning() {
  static Tuning t;
  return t;
}

// ---------------------------------------------------------------------------

void embedding(Device& d, Batch& b, const GTensor& table, const GInts& ids, const GTensor& out,
               Impl impl) {
  const char* op = "embedding";
  require_weight(op, "table", table);
  require_f32(op, "out", out);
  require_rank(op, "out", out, 2);
  if (out.dim(0) != ids.n) {
    fail(op, "out " + out.to_string() + " has " + std::to_string(out.dim(0)) + " rows for " +
                 std::to_string(ids.n) + " ids");
  }
  if (out.dim(1) != table.dim(1)) {
    fail(op, "out " + out.to_string() + " width differs from table " + table.to_string());
  }
  EmbeddingParams p{u32(op, ids.n, "n_tokens"), u32(op, table.dim(1), "hidden"),
                    u32(op, table.dim(0), "vocab")};
  // Nothing to write; and an empty out may be a view at the very end of its
  // buffer, which Metal does not let us bind.
  if (p.n_tokens == 0 || p.hidden == 0) return;
  // The fast kernel moves float4s; it needs hidden % 4 == 0.
  const Impl use = impl == Impl::kFast && p.hidden % 4 == 0 ? Impl::kFast : Impl::kNaive;
  b.set_pipeline(d.kernel(kernel_name(op, use, weight_suffix(table.dtype))));
  bind(b, 0, table);
  bind(b, 1, ids);
  bind(b, 2, out);
  b.set_value(3, p);
  if (use == Impl::kFast) {
    b.dispatch_threads({p.hidden / 4, p.n_tokens, 1}, {64, 1, 1});
  } else {
    b.dispatch_threads({p.hidden, p.n_tokens, 1}, {64, 1, 1});
  }
}

void matmul(Device& d, Batch& b, const GTensor& x, const GTensor& w, const GTensor& out, Impl impl) {
  const MatmulParams p = check_matmul("matmul", x, w, out);
  if (p.m == 0 || p.n == 0) return;
  const MatmulPath path = impl == Impl::kNaive ? MatmulPath::kNaive : matmul_path(p);
  if (path == MatmulPath::kMatvec) {
    record_matvec(d, b, "fast", x, w, out, p, nullptr);
  } else if (path == MatmulPath::kMma) {
    record_mma(d, b, x, w, out, p, nullptr);
  } else {
    record_naive_matmul(d, b, x, w, out, p);
  }
}

void matmul_add(Device& d, Batch& b, const GTensor& x, const GTensor& w, const GTensor& res,
                const GTensor& out, const GTensor& scratch, Impl impl) {
  const char* op = "matmul_add";
  const MatmulParams p = check_matmul(op, x, w, out);
  require_f32(op, "res", res);
  require_same_shape(op, "res", res, "out", out);
  require_scratch(op, scratch, out);
  if (p.m == 0 || p.n == 0) return;
  const MatmulPath path = impl == Impl::kNaive ? MatmulPath::kNaive : matmul_path(p);
  if (path == MatmulPath::kMatvec) {
    record_matvec(d, b, "add", x, w, out, p, &res);
  } else if (path == MatmulPath::kMma) {
    record_mma(d, b, x, w, out, p, &res);
  } else {
    record_naive_matmul(d, b, x, w, scratch, p);
    record_elementwise(d, b, "add", impl, res, scratch, out, u32(op, out.numel(), "numel"));
  }
}

void matmul_swiglu(Device& d, Batch& b, const GTensor& x, const GTensor& w_gate,
                   const GTensor& w_up, const GTensor& out, const GTensor& scratch, Impl impl) {
  const char* op = "matmul_swiglu";
  const MatmulParams p = check_matmul(op, x, w_gate, out);
  check_matmul(op, x, w_up, out);
  if (w_up.dtype != w_gate.dtype) fail(op, "w_gate " + w_gate.to_string() + " and w_up " + w_up.to_string() + " differ in dtype");
  require_scratch(op, scratch, out);
  if (p.m == 0 || p.n == 0) return;
  const MatmulPath path = impl == Impl::kNaive ? MatmulPath::kNaive : matmul_path(p);
  if (path == MatmulPath::kMatvec) {
    record_matvec(d, b, "swiglu", x, w_gate, out, p, &w_up);
    return;
  }
  if (path == MatmulPath::kMma) {
    record_mma(d, b, x, w_gate, out, p, nullptr);
    record_mma(d, b, x, w_up, scratch, p, nullptr);
  } else {
    record_naive_matmul(d, b, x, w_gate, out, p);
    record_naive_matmul(d, b, x, w_up, scratch, p);
  }
  record_elementwise(d, b, "silu_mul", impl, out, scratch, out, u32(op, out.numel(), "numel"));
}

void rmsnorm(Device& d, Batch& b, const GTensor& x, const GTensor& weight, float eps,
             const GTensor& out, Impl impl) {
  const char* op = "rmsnorm";
  require_f32(op, "x", x);
  require_rank(op, "x", x, 2);
  require_f32(op, "weight", weight);
  require_rank(op, "weight", weight, 1);
  require_f32(op, "out", out);
  require_same_shape(op, "x", x, "out", out);
  if (weight.dim(0) != x.dim(1)) fail(op, "weight " + weight.to_string() + " vs x " + x.to_string());
  RmsnormParams p{u32(op, x.dim(0), "m"), u32(op, x.dim(1), "k"), eps};
  if (p.m == 0) return;
  if (impl == Impl::kNaive) {
    b.set_pipeline(d.kernel("rmsnorm_naive"));
  } else {
    b.set_pipeline(d.kernel(p.k % 4 == 0 ? "rmsnorm_fast_vec4" : "rmsnorm_fast"));
  }
  bind(b, 0, x);
  bind(b, 1, weight);
  bind(b, 2, out);
  b.set_value(3, p);
  if (impl == Impl::kNaive) {
    b.dispatch_threads({p.m, 1, 1}, {64, 1, 1});
  } else {
    // One threadgroup per row, one thread per float4 (or float), in whole
    // SIMD-groups, at most 1024.
    const std::uint64_t items = p.k % 4 == 0 ? p.k / 4 : p.k;
    const std::uint64_t threads = std::clamp<std::uint64_t>(ceil_div(items, 32) * 32, 32, 1024);
    b.dispatch_groups({p.m, 1, 1}, {threads, 1, 1});
  }
}

namespace {

void elementwise3(const char* op, Device& d, Batch& b, const GTensor& a, const GTensor& bb,
                  const GTensor& out, Impl impl, const char* an, const char* bn) {
  require_f32(op, an, a);
  require_f32(op, bn, bb);
  require_f32(op, "out", out);
  require_same_shape(op, an, a, bn, bb);
  require_same_shape(op, an, a, "out", out);
  const std::uint32_t n = u32(op, a.numel(), "numel");
  if (n == 0) return;
  record_elementwise(d, b, op, impl, a, bb, out, n);
}

}  // namespace

void silu_mul(Device& d, Batch& b, const GTensor& gate, const GTensor& up, const GTensor& out,
              Impl impl) {
  elementwise3("silu_mul", d, b, gate, up, out, impl, "gate", "up");
}

void add(Device& d, Batch& b, const GTensor& a, const GTensor& bb, const GTensor& out, Impl impl) {
  elementwise3("add", d, b, a, bb, out, impl, "a", "b");
}

void softmax(Device& d, Batch& b, const GTensor& x, Impl impl) {
  const char* op = "softmax";
  require_f32(op, "x", x);
  if (x.ndim() != 1 && x.ndim() != 2) fail(op, "x must have rank 1 or 2, got " + x.to_string());
  const std::int64_t rows = x.ndim() == 1 ? 1 : x.dim(0);
  const std::int64_t cols = x.ndim() == 1 ? x.dim(0) : x.dim(1);
  SoftmaxParams p{u32(op, rows, "rows"), u32(op, cols, "cols")};
  if (p.m == 0 || p.n == 0) return;
  b.set_pipeline(d.kernel(kernel_name(op, impl)));
  bind(b, 0, x);
  b.set_value(1, p);
  if (impl == Impl::kNaive) {
    b.dispatch_threads({p.m, 1, 1}, {64, 1, 1});
  } else {
    const std::uint64_t threads = std::clamp<std::uint64_t>(ceil_div(p.n, 32) * 32, 32, 1024);
    b.dispatch_groups({p.m, 1, 1}, {threads, 1, 1});
  }
}

void rope(Device& d, Batch& b, const GTensor& q, const GTensor* k, const GInts& positions,
          float theta, Impl impl) {
  const char* op = "rope";
  if (!(theta > 0.0f)) fail(op, "theta must be positive, got " + std::to_string(theta));
  const auto check = [&](const GTensor& t, const char* name) {
    require_f32(op, name, t);
    require_rank(op, name, t, 3);
    if (t.dim(0) != positions.n) {
      fail(op, std::string(name) + " has " + std::to_string(t.dim(0)) + " tokens but positions has " +
                   std::to_string(positions.n));
    }
    if (t.dim(2) % 2 != 0) fail(op, std::string(name) + " head_dim must be even, got " + t.to_string());
    if (t.dim(2) > 512) fail(op, std::string(name) + " head_dim over 512: " + t.to_string());
  };
  check(q, "q");
  if (k != nullptr) {
    check(*k, "k");
    if (k->dim(2) != q.dim(2)) fail(op, "q " + q.to_string() + " and k " + k->to_string() + " head_dim differ");
  }
  // head_dim 0 is a no-op, as in ref::rope (and inv_freq below would be
  // empty, its data() null, which setBytes refuses).
  const std::int64_t head_dim = q.dim(2);
  if (q.dim(0) == 0 || head_dim == 0) return;
  // inv_freq exactly as minillm's reference (and transformers) computes it:
  // a float32 exponent, a float32 pow, a float32 reciprocal.
  std::vector<float> inv_freq(static_cast<std::size_t>(head_dim / 2));
  for (std::int64_t i = 0; i < head_dim / 2; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dim);
    inv_freq[static_cast<std::size_t>(i)] = 1.0f / std::pow(theta, exponent);
  }
  if (impl == Impl::kFast) {
    RopeFastParams p{u32(op, q.dim(0), "n_tokens"), u32(op, q.dim(1), "n_q_heads"),
                     k != nullptr ? u32(op, k->dim(1), "n_k_heads") : 0u, u32(op, head_dim, "head_dim")};
    b.set_pipeline(d.kernel("rope_fast"));
    bind(b, 0, q);
    bind(b, 1, k != nullptr ? *k : q);  // never read when n_k_heads is 0
    bind(b, 2, positions);
    b.set_bytes(3, inv_freq.data(), inv_freq.size() * sizeof(float));
    b.set_value(4, p);
    const std::uint64_t half = static_cast<std::uint64_t>(head_dim / 2);
    b.dispatch_threads({half, p.n_q_heads + p.n_k_heads, p.n_tokens}, {std::min<std::uint64_t>(half, 64), 1, 1});
    return;
  }
  for (const GTensor* t : {&q, k}) {
    if (t == nullptr) continue;
    RopeParams p{u32(op, t->dim(0), "n_tokens"), u32(op, t->dim(1), "n_heads"),
                 u32(op, t->dim(2), "head_dim")};
    b.set_pipeline(d.kernel("rope_naive"));
    bind(b, 0, *t);
    bind(b, 1, positions);
    b.set_bytes(2, inv_freq.data(), inv_freq.size() * sizeof(float));
    b.set_value(3, p);
    b.dispatch_threads({p.n_heads, p.n_tokens, 1}, {32, 1, 1});
  }
}

void attention(Device& d, Batch& b, const GTensor& q, const GTensor& k_cache,
               const GTensor& v_cache, std::int64_t start_pos, float scale, const GTensor& out,
               Impl impl) {
  const char* op = "attention";
  require_f32(op, "q", q);
  require_rank(op, "q", q, 3);
  require_f32(op, "out", out);
  require_same_shape(op, "q", q, "out", out);
  require_f32(op, "k_cache", k_cache);
  require_f32(op, "v_cache", v_cache);
  require_same_shape(op, "k_cache", k_cache, "v_cache", v_cache);
  if (k_cache.ndim() != 3 && k_cache.ndim() != 4) {
    fail(op, "k_cache must be [n_kv, n_kv_heads, head_dim] or [n_seqs, max_seq, n_kv_heads, "
             "head_dim], got " + k_cache.to_string());
  }
  const bool batched = k_cache.ndim() == 4;
  const std::int64_t n_seqs = batched ? k_cache.dim(0) : 1;
  const std::int64_t n_kv = batched ? k_cache.dim(1) : k_cache.dim(0);
  const std::int64_t n_kv_heads = k_cache.dim(batched ? 2 : 1);
  const std::int64_t head_dim = q.dim(2);
  const std::int64_t n_q_heads = q.dim(1);
  if (k_cache.dim(batched ? 3 : 2) != head_dim) {
    fail(op, "k_cache " + k_cache.to_string() + " head_dim differs from q " + q.to_string());
  }
  if (head_dim > 256) fail(op, "head_dim over 256: " + q.to_string());
  if (n_seqs <= 0) fail(op, "k_cache " + k_cache.to_string() + " holds no sequences");
  if (q.dim(0) % n_seqs != 0) {
    fail(op, "q " + q.to_string() + " rows are not a multiple of " + std::to_string(n_seqs) + " sequences");
  }
  const std::int64_t n_tokens = q.dim(0) / n_seqs;
  if (start_pos < 0) fail(op, "start_pos must be >= 0, got " + std::to_string(start_pos));
  if (n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0) {
    fail(op, "n_q_heads " + std::to_string(n_q_heads) + " is not a multiple of n_kv_heads " +
                 std::to_string(n_kv_heads));
  }
  if (start_pos + n_tokens > n_kv) {
    fail(op, "cache holds " + std::to_string(n_kv) + " positions but the pass needs " +
                 std::to_string(start_pos + n_tokens));
  }
  AttentionParams p{u32(op, n_seqs, "n_seqs"),
                    u32(op, n_tokens, "n_tokens"),
                    u32(op, n_q_heads, "n_q_heads"),
                    u32(op, n_kv_heads, "n_kv_heads"),
                    u32(op, head_dim, "head_dim"),
                    u32(op, start_pos, "start_pos"),
                    u32(op, n_kv * n_kv_heads * head_dim, "kv_seq_stride"),
                    scale};
  if (q.dim(0) == 0) return;
  const std::int64_t group = n_q_heads / n_kv_heads;
  if (impl == Impl::kFast && use_attention_mma(p, q, k_cache, v_cache, out)) {
    record_attention_mma(d, b, q, k_cache, v_cache, out, p);
    return;
  }
  const bool fast_ok = (head_dim == 32 || head_dim == 64 || head_dim == 128) &&
                       (group == 1 || group == 2 || group == 3 || group == 4 || group == 8);
  if (impl == Impl::kFast && fast_ok) {
    const std::uint64_t rows = p.n_seqs * p.n_tokens;
    const std::uint64_t max_keys = p.start_pos + p.n_tokens;
    const std::uint64_t mem = d.max_threadgroup_memory_bytes();
    // Threadgroup memory for R rows and nsg SIMD-groups: q for R * G
    // channels, plus one (m, l, acc) partial per SIMD-group and channel.
    const auto tg_bytes = [&](std::uint64_t r, std::uint64_t nsg) {
      const std::uint64_t channels = r * static_cast<std::uint64_t>(group);
      return (channels * static_cast<std::uint64_t>(head_dim) + nsg * channels * static_cast<std::uint64_t>(head_dim + 2)) *
             sizeof(float);
    };

    // Query rows per threadgroup (R): several rows of a sequence share every
    // K/V load. Measured (commit 20e71cc): R = 2 is 5-6% faster than R = 1
    // in prefill, R = 4 is 21-38% slower; each extra row costs a shuffle and
    // an FMA chain per key, and those, not K/V traffic, bound this kernel.
    // R > 1 only without a cross-threadgroup split, within threadgroup memory.
    int r = tuning().attention_rows == 1 || tuning().attention_rows == 2 || tuning().attention_rows == 4
                ? tuning().attention_rows
                : (p.n_tokens >= 16 ? 2 : 1);
    while (r > 1 && (tg_bytes(static_cast<std::uint64_t>(r), 1) > mem || p.n_tokens < static_cast<std::uint64_t>(r))) r /= 2;
    const std::uint64_t row_groups = p.n_seqs * ceil_div(p.n_tokens, static_cast<std::uint64_t>(r));
    const std::uint64_t groups = row_groups * p.n_kv_heads;

    // Split-K across threadgroups (flash-decoding) when there are too few
    // (row group, KV head) pairs to occupy the GPU's cores: enough splits for
    // ~40 threadgroups, each with at least 64 keys. Only for R = 1.
    std::uint64_t splits = tuning().attention_splits > 0 ? static_cast<std::uint64_t>(tuning().attention_splits)
                                                         : ceil_div(40, groups);
    splits = std::clamp<std::uint64_t>(splits, 1, std::max<std::uint64_t>(1, ceil_div(max_keys, 64)));
    splits = std::min<std::uint64_t>(splits, 64);
    if (r > 1) splits = 1;
    const std::uint64_t chunk = ceil_div(ceil_div(max_keys, splits), 32) * 32;  // whole key blocks
    splits = ceil_div(max_keys, chunk);

    // V rows loaded ahead per step: 8 wins or ties at every shape in the
    // sweep (commit d6f1f06); the multi-row variants exist with 8 only.
    int vb = tuning().attention_vblock == 1 || tuning().attention_vblock == 4 || tuning().attention_vblock == 8
                 ? tuning().attention_vblock
                 : 8;
    if (r > 1) vb = 8;
    const std::string suffix = "_hd" + std::to_string(head_dim) + "_g" + std::to_string(group);
    const Pipeline& pipeline =
        d.kernel("attention_fast" + suffix + "_vb" + std::to_string(vb) + "_r" + std::to_string(r));

    // Split-K SIMD-groups within the threadgroup: enough to give the GPU ~256
    // SIMD-groups of work, no more than the chunk has 32-key blocks, no more
    // than the pipeline can launch, and within threadgroup memory.
    std::uint64_t nsg = tuning().attention_simdgroups > 0
                            ? static_cast<std::uint64_t>(tuning().attention_simdgroups)
                            : ceil_div(256, groups * splits);
    const std::uint64_t max_sg = std::clamp<std::uint64_t>(pipeline.max_threads() / 32, 1, 32);
    nsg = std::clamp<std::uint64_t>(nsg, 1, std::min<std::uint64_t>(ceil_div(chunk, 32), max_sg));
    while (nsg > 1 && tg_bytes(static_cast<std::uint64_t>(r), nsg) > mem) --nsg;

    const AttentionSplitParams sp{static_cast<std::uint32_t>(splits), static_cast<std::uint32_t>(chunk)};
    Buffer partials;
    if (splits > 1) {
      partials = d.scratch(rows * p.n_kv_heads * splits * static_cast<std::uint64_t>(group * (head_dim + 2)) *
                           sizeof(float));
    }
    b.set_pipeline(pipeline);
    bind(b, 0, q);
    bind(b, 1, k_cache);
    bind(b, 2, v_cache);
    bind(b, 3, out);
    b.set_value(4, p);
    b.set_value(5, sp);
    if (splits > 1) {
      b.set_buffer(6, partials);
    } else {
      bind(b, 6, out);  // not written when there is one split
    }
    b.set_threadgroup_memory(0, tg_bytes(static_cast<std::uint64_t>(r), nsg));
    b.dispatch_groups({p.n_kv_heads, row_groups, splits}, {32 * nsg, 1, 1});
    if (splits > 1) {
      b.set_pipeline(d.kernel("attention_combine" + suffix));
      b.set_buffer(0, partials);
      bind(b, 1, out);
      b.set_value(2, p);
      b.set_value(3, sp);
      b.dispatch_threads({static_cast<std::uint64_t>(head_dim), p.n_q_heads, rows},
                         {static_cast<std::uint64_t>(head_dim), 1, 1});
    }
    return;
  }
  b.set_pipeline(d.kernel("attention_naive"));
  bind(b, 0, q);
  bind(b, 1, k_cache);
  bind(b, 2, v_cache);
  bind(b, 3, out);
  b.set_value(4, p);
  b.dispatch_threads({p.n_q_heads, p.n_seqs * p.n_tokens, 1}, {32, 1, 1});
}

}  // namespace minillm::metal::ops
