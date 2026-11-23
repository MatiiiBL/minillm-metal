// minillm-metal — ops.cpp: validation and dispatch geometry for every op.
//
// Validation mirrors minillm's src/ops_ref/check.h: every check happens
// before anything is recorded, and a failure throws std::invalid_argument
// naming the op and the offending shapes.

#include "metal/ops.h"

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

[[noreturn]] void no_fast(const char* op) {
  throw std::logic_error(std::string("metal::ops::") + op + ": no fast kernel yet");
}

}  // namespace

const char* impl_name(Impl impl) { return impl == Impl::kNaive ? "naive" : "fast"; }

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
  if (impl != Impl::kNaive) no_fast(op);
  b.set_pipeline(d.kernel(kernel_name(op, impl, weight_suffix(table.dtype))));
  bind(b, 0, table);
  bind(b, 1, ids);
  bind(b, 2, out);
  b.set_value(3, p);
  b.dispatch_threads({p.hidden, p.n_tokens, 1}, {64, 1, 1});
}

void matmul(Device& d, Batch& b, const GTensor& x, const GTensor& w, const GTensor& out, Impl impl) {
  const char* op = "matmul";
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
  MatmulParams p{u32(op, x.dim(0), "m"), u32(op, w.dim(0), "n"), u32(op, x.dim(1), "k")};
  if (impl != Impl::kNaive) no_fast(op);
  b.set_pipeline(d.kernel(kernel_name(op, impl, weight_suffix(w.dtype))));
  bind(b, 0, x);
  bind(b, 1, w);
  bind(b, 2, out);
  b.set_value(3, p);
  b.dispatch_threads({p.n, p.m, 1}, {64, 1, 1});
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
  if (impl != Impl::kNaive) no_fast(op);
  b.set_pipeline(d.kernel(kernel_name(op, impl)));
  bind(b, 0, x);
  bind(b, 1, weight);
  bind(b, 2, out);
  b.set_value(3, p);
  b.dispatch_threads({p.m, 1, 1}, {64, 1, 1});
}

namespace {

void elementwise3(const char* op, Device& d, Batch& b, const GTensor& a, const GTensor& bb,
                  const GTensor& out, Impl impl, const char* an, const char* bn) {
  require_f32(op, an, a);
  require_f32(op, bn, bb);
  require_f32(op, "out", out);
  require_same_shape(op, an, a, bn, bb);
  require_same_shape(op, an, a, "out", out);
  ElementwiseParams p{u32(op, a.numel(), "numel")};
  if (impl != Impl::kNaive) no_fast(op);
  b.set_pipeline(d.kernel(kernel_name(op, impl)));
  bind(b, 0, a);
  bind(b, 1, bb);
  bind(b, 2, out);
  b.set_value(3, p);
  b.dispatch_threads({p.n, 1, 1}, {256, 1, 1});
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
  if (impl != Impl::kNaive) no_fast(op);
  b.set_pipeline(d.kernel(kernel_name(op, impl)));
  bind(b, 0, x);
  b.set_value(1, p);
  b.dispatch_threads({p.m, 1, 1}, {64, 1, 1});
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
  // inv_freq exactly as minillm's reference (and transformers) computes it:
  // a float32 exponent, a float32 pow, a float32 reciprocal.
  const std::int64_t head_dim = q.dim(2);
  std::vector<float> inv_freq(static_cast<std::size_t>(head_dim / 2));
  for (std::int64_t i = 0; i < head_dim / 2; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dim);
    inv_freq[static_cast<std::size_t>(i)] = 1.0f / std::pow(theta, exponent);
  }
  if (impl != Impl::kNaive) no_fast(op);
  for (const GTensor* t : {&q, k}) {
    if (t == nullptr || t->dim(0) == 0) continue;
    RopeParams p{u32(op, t->dim(0), "n_tokens"), u32(op, t->dim(1), "n_heads"),
                 u32(op, t->dim(2), "head_dim")};
    b.set_pipeline(d.kernel(kernel_name(op, impl)));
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
  if (impl != Impl::kNaive) no_fast(op);
  b.set_pipeline(d.kernel(kernel_name(op, impl)));
  bind(b, 0, q);
  bind(b, 1, k_cache);
  bind(b, 2, v_cache);
  bind(b, 3, out);
  b.set_value(4, p);
  b.dispatch_threads({p.n_q_heads, p.n_seqs * p.n_tokens, 1}, {32, 1, 1});
}

}  // namespace minillm::metal::ops
