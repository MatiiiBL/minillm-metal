#include "metal/model_ops.h"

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

void require_f32_rank(const char* op, const char* name, const GTensor& t, int rank) {
  if (t.empty() || t.dtype != DType::F32 || t.ndim() != rank) {
    fail(op, std::string(name) + " must be f32 of rank " + std::to_string(rank) + ", got " +
                 (t.empty() ? std::string("empty") : t.to_string()));
  }
}

std::uint32_t u32(const char* op, std::int64_t v, const char* what) {
  if (v < 0 || v > std::numeric_limits<std::int32_t>::max()) {
    fail(op, std::string(what) + " = " + std::to_string(v) + " is out of range");
  }
  return static_cast<std::uint32_t>(v);
}

}  // namespace

void rope_store_kv(Device& d, Batch& b, const GTensor& qkv, const GTensor& q_out,
                   const GTensor& k_cache, const GTensor& v_cache, std::int64_t n_tokens,
                   std::int64_t start_pos, float theta) {
  const char* op = "rope_store_kv";
  require_f32_rank(op, "qkv", qkv, 2);
  require_f32_rank(op, "q_out", q_out, 3);
  require_f32_rank(op, "k_cache", k_cache, 4);
  require_f32_rank(op, "v_cache", v_cache, 4);
  if (k_cache.shape != v_cache.shape) fail(op, "k_cache and v_cache differ: " + k_cache.to_string() + " vs " + v_cache.to_string());
  const std::int64_t n_seqs = k_cache.dim(0), max_seq = k_cache.dim(1), hk = k_cache.dim(2), hd = k_cache.dim(3);
  const std::int64_t hq = q_out.dim(1);
  if (q_out.dim(2) != hd || hd % 2 != 0) fail(op, "head_dim mismatch or odd: " + q_out.to_string() + ", " + k_cache.to_string());
  if (n_tokens <= 0 || q_out.dim(0) != n_seqs * n_tokens || qkv.dim(0) != q_out.dim(0)) {
    fail(op, "rows: qkv " + qkv.to_string() + ", q_out " + q_out.to_string() + " for " +
                 std::to_string(n_seqs) + " sequences of " + std::to_string(n_tokens) + " tokens");
  }
  if (qkv.dim(1) != (hq + 2 * hk) * hd) fail(op, "qkv " + qkv.to_string() + " is not q | k | v wide");
  if (start_pos < 0 || start_pos + n_tokens > max_seq) {
    fail(op, "positions [" + std::to_string(start_pos) + ", " + std::to_string(start_pos + n_tokens) +
                 ") do not fit a cache of " + std::to_string(max_seq));
  }
  if (!(theta > 0.0f)) fail(op, "theta must be positive");
  // Nothing to rotate or store. (With hd 0, inv_freq would also be empty and
  // its data() null, which setBytes refuses; with no rows, the views may sit
  // at the very end of their buffers, which cannot be bound.)
  if (hd == 0 || n_seqs == 0 || hq + 2 * hk == 0) return;
  std::vector<float> inv_freq(static_cast<std::size_t>(hd / 2));
  for (std::int64_t i = 0; i < hd / 2; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(hd);
    inv_freq[static_cast<std::size_t>(i)] = 1.0f / std::pow(theta, exponent);
  }
  RopeStoreParams p{u32(op, n_seqs, "n_seqs"),   u32(op, n_tokens, "n_tokens"),
                    u32(op, hq, "n_q_heads"),    u32(op, hk, "n_kv_heads"),
                    u32(op, hd, "head_dim"),     u32(op, start_pos, "start_pos"),
                    u32(op, max_seq, "max_seq"), u32(op, qkv.dim(1), "qkv_stride")};
  b.set_pipeline(d.kernel("rope_store_kv"));
  b.set_buffer(0, qkv.buffer, qkv.offset);
  b.set_buffer(1, q_out.buffer, q_out.offset);
  b.set_buffer(2, k_cache.buffer, k_cache.offset);
  b.set_buffer(3, v_cache.buffer, v_cache.offset);
  b.set_bytes(4, inv_freq.data(), inv_freq.size() * sizeof(float));
  b.set_value(5, p);
  const std::uint64_t half = static_cast<std::uint64_t>(hd / 2);
  b.dispatch_threads({half, p.n_q_heads + 2 * p.n_kv_heads, p.n_seqs * p.n_tokens},
                     {half < 64 ? half : 64, 1, 1});
}

void gather_rows(Device& d, Batch& b, const GTensor& x, const GTensor& out, std::int64_t stride,
                 std::int64_t offset) {
  const char* op = "gather_rows";
  require_f32_rank(op, "x", x, 2);
  require_f32_rank(op, "out", out, 2);
  if (x.dim(1) != out.dim(1)) fail(op, "widths differ: " + x.to_string() + " vs " + out.to_string());
  if (out.dim(0) > 0 && (out.dim(0) - 1) * stride + offset >= x.dim(0)) {
    fail(op, "row " + std::to_string((out.dim(0) - 1) * stride + offset) + " is past " + x.to_string());
  }
  GatherRowsParams p{u32(op, out.dim(0), "rows"), u32(op, out.dim(1), "width"), u32(op, stride, "stride"),
                     u32(op, offset, "offset")};
  if (p.rows == 0) return;
  b.set_pipeline(d.kernel("gather_rows"));
  b.set_buffer(0, x.buffer, x.offset);
  b.set_buffer(1, out.buffer, out.offset);
  b.set_value(2, p);
  b.dispatch_threads({p.width, p.rows, 1}, {64, 1, 1});
}

}  // namespace minillm::metal::ops
