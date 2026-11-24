#include "model/gpu_model.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "metal/gtensor.h"
#include "metal/model_ops.h"
#include "metal/ops.h"

namespace minillm::metal {
namespace {

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error("GpuModel: " + message); }

[[noreturn]] void bad_argument(const std::string& message) {
  throw std::invalid_argument("GpuModel: " + message);
}

/// Looks a tensor up and checks it the way minillm::Model's constructor
/// does: present, contiguous, the shape the config implies, and F32 unless
/// it is a projection or the embedding (which may also be BF16 or Q8_0).
const Tensor& require(const Weights& w, const std::string& name, const Shape& shape, bool weight) {
  const Tensor* t = w.find(name);
  if (t == nullptr) fail("missing tensor '" + name + "', expected " + shape.to_string());
  const bool dtype_ok = t->dtype() == DType::F32 ||
                        (weight && (t->dtype() == DType::BF16 || t->dtype() == DType::Q8_0));
  if (!dtype_ok || t->shape() != shape || !t->is_contiguous()) {
    fail("tensor '" + name + "' is " + t->to_string() + ", expected " +
         (weight ? "f32, bf16 or q8_0" : "f32") + shape.to_string());
  }
  return *t;
}

/// Rows of q, k and v stacked into one [q_dim + 2 kv_dim, hidden] weight, so
/// the three projections are one matmul. Rows are whole Q8_0 blocks and
/// BF16/F32 rows are plain arrays, so stacking is byte concatenation and
/// changes no value.
GTensor fused_qkv(const Device& dev, const Tensor& q, const Tensor& k, const Tensor& v) {
  if (q.dtype() != k.dtype() || q.dtype() != v.dtype()) {
    fail("q_proj, k_proj and v_proj must share a dtype, got " + q.to_string() + ", " + k.to_string() +
         ", " + v.to_string());
  }
  GTensor g = gpu_zeros(dev, Shape{q.dim(0) + k.dim(0) + v.dim(0), q.dim(1)}, q.dtype());
  auto* dst = static_cast<std::byte*>(g.buffer.data());
  for (const Tensor* t : {&q, &k, &v}) {
    std::memcpy(dst, t->data(), t->nbytes());
    dst += t->nbytes();
  }
  return g;
}

struct LayerWeights {
  GTensor input_norm, w_qkv, w_o, post_norm, w_gate, w_up, w_down;
};

}  // namespace

struct GpuModel::Impl {
  Device* dev = nullptr;
  ModelConfig cfg;
  ops::Impl kind = ops::Impl::kFast;
  std::int64_t max_seq = 0;
  std::int64_t max_batch = 1;
  float attention_scale = 0;

  GTensor embed, final_norm, lm_head;
  std::vector<LayerWeights> layers;
  std::size_t weight_bytes = 0;

  GTensor k_cache, v_cache;  // [layers * max_batch, max_seq, kv_heads, head_dim]
  std::int64_t seq_len = 0;
  std::int64_t active_seqs = 0;  // sequences the cache currently holds

  // Activation scratch, sized for `rows` rows and grown on demand (outside
  // any timed pass: the first pass of a new size allocates).
  std::int64_t rows = 0;
  GTensor h, x, qkv, q, attn, gate, up, tmp;
  GInts ids;
  GTensor last, logits;  // [max_batch, hidden], [max_batch, vocab]

  Model::HiddenStateHook hook;
  PassStats stats;

  void ensure_rows(std::int64_t r) {
    if (r <= rows) return;
    const Device& d = *dev;
    const std::int64_t hidden = cfg.hidden_size, inter = cfg.intermediate_size;
    h = gpu_zeros(d, Shape{r, hidden});
    x = gpu_zeros(d, Shape{r, hidden});
    qkv = gpu_zeros(d, Shape{r, cfg.q_dim() + 2 * cfg.kv_dim()});
    q = gpu_zeros(d, Shape{r, cfg.q_dim()});
    attn = gpu_zeros(d, Shape{r, cfg.q_dim()});
    gate = gpu_zeros(d, Shape{r, inter});
    up = gpu_zeros(d, Shape{r, inter});
    tmp = gpu_zeros(d, Shape{r, hidden});
    ids.buffer = d.alloc(static_cast<std::size_t>(r) * sizeof(std::int32_t));
    rows = r;
  }

  /// Layer l's cache for the first n_seqs sequences: [n_seqs, max_seq,
  /// kv_heads, head_dim].
  GTensor cache_view(const GTensor& cache, std::int64_t l, std::int64_t n_seqs) const {
    GTensor v = cache;
    const std::int64_t per_layer = max_batch * max_seq * cfg.kv_dim();
    v.offset += static_cast<std::size_t>(l * per_layer) * sizeof(float);
    v.shape = Shape{n_seqs, max_seq, cfg.num_key_value_heads, cfg.head_dim};
    return v;
  }
};

GpuModel::GpuModel(Device& device, ModelConfig cfg, const Weights& weights, std::int64_t max_seq_len,
                   std::int64_t max_batch, ops::Impl impl)
    : impl_(std::make_unique<Impl>()) {
  cfg.validate();
  if (cfg.head_dim % 2 != 0) fail("head_dim must be even for RoPE");
  if (max_seq_len <= 0) bad_argument("max_seq_len must be positive");
  if (max_batch <= 0) bad_argument("max_batch must be positive");
  Impl& m = *impl_;
  m.dev = &device;
  m.cfg = std::move(cfg);
  m.kind = impl;
  m.max_seq = std::min(max_seq_len, m.cfg.max_position_embeddings);
  m.max_batch = max_batch;
  m.attention_scale = m.cfg.attention_scale();
  const ModelConfig& c = m.cfg;
  const std::int64_t hidden = c.hidden_size, inter = c.intermediate_size;

  // Check everything before uploading anything.
  const Tensor& embed = require(weights, "model.embed_tokens.weight", Shape{c.vocab_size, hidden}, true);
  const Tensor& final_norm = require(weights, "model.norm.weight", Shape{hidden}, false);
  struct HostLayer {
    const Tensor *in, *q, *k, *v, *o, *post, *g, *u, *d;
  };
  std::vector<HostLayer> host(static_cast<std::size_t>(c.num_hidden_layers));
  for (std::int64_t i = 0; i < c.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    HostLayer& hl = host[static_cast<std::size_t>(i)];
    hl.in = &require(weights, p + "input_layernorm.weight", Shape{hidden}, false);
    hl.q = &require(weights, p + "self_attn.q_proj.weight", Shape{c.q_dim(), hidden}, true);
    hl.k = &require(weights, p + "self_attn.k_proj.weight", Shape{c.kv_dim(), hidden}, true);
    hl.v = &require(weights, p + "self_attn.v_proj.weight", Shape{c.kv_dim(), hidden}, true);
    hl.o = &require(weights, p + "self_attn.o_proj.weight", Shape{hidden, c.q_dim()}, true);
    hl.post = &require(weights, p + "post_attention_layernorm.weight", Shape{hidden}, false);
    hl.g = &require(weights, p + "mlp.gate_proj.weight", Shape{inter, hidden}, true);
    hl.u = &require(weights, p + "mlp.up_proj.weight", Shape{inter, hidden}, true);
    hl.d = &require(weights, p + "mlp.down_proj.weight", Shape{hidden, inter}, true);
    if (hl.g->dtype() != hl.u->dtype()) fail("gate_proj and up_proj of layer " + std::to_string(i) + " differ in dtype");
  }
  const Tensor* lm_head = nullptr;
  if (!c.tie_word_embeddings) lm_head = &require(weights, "lm_head.weight", Shape{c.vocab_size, hidden}, true);

  auto upload = [&](const Tensor& t) {
    GTensor g = gpu_upload(device, t);
    m.weight_bytes += g.nbytes();
    return g;
  };
  m.embed = upload(embed);
  m.final_norm = upload(final_norm);
  m.lm_head = lm_head != nullptr ? upload(*lm_head) : m.embed;  // tied: the same buffer
  for (const HostLayer& hl : host) {
    LayerWeights lw;
    lw.input_norm = upload(*hl.in);
    lw.w_qkv = fused_qkv(device, *hl.q, *hl.k, *hl.v);
    m.weight_bytes += lw.w_qkv.nbytes();
    lw.w_o = upload(*hl.o);
    lw.post_norm = upload(*hl.post);
    lw.w_gate = upload(*hl.g);
    lw.w_up = upload(*hl.u);
    lw.w_down = upload(*hl.d);
    m.layers.push_back(std::move(lw));
  }

  // [layers * max_batch, max_seq, kv_heads, head_dim]: layer-major, then
  // sequence (Shape stops at rank 4); cache_view() slices one layer.
  const Shape cache_shape{c.num_hidden_layers * m.max_batch, m.max_seq, c.num_key_value_heads, c.head_dim};
  if (cache_shape.numel() > std::int64_t{1} << 31) bad_argument("KV cache over 2^31 elements: " + cache_shape.to_string());
  m.k_cache = gpu_zeros(device, cache_shape);
  m.v_cache = gpu_zeros(device, cache_shape);
  m.last = gpu_zeros(device, Shape{m.max_batch, hidden});
  m.logits = gpu_zeros(device, Shape{m.max_batch, c.vocab_size});
}

GpuModel::~GpuModel() = default;
GpuModel::GpuModel(GpuModel&&) noexcept = default;
GpuModel& GpuModel::operator=(GpuModel&&) noexcept = default;

GpuModel GpuModel::from_dir(Device& device, const std::filesystem::path& model_dir,
                            std::int64_t max_seq_len, DType weight_dtype, std::int64_t max_batch,
                            ops::Impl impl) {
  if (weight_dtype != DType::F32 && weight_dtype != DType::BF16 && weight_dtype != DType::Q8_0) {
    bad_argument("from_dir: weight_dtype must be f32, bf16 or q8_0");
  }
  ModelConfig cfg = ModelConfig::from_json_file(model_dir / "config.json");
  Weights weights = load_checkpoint(model_dir);
  if (weight_dtype == DType::BF16) convert_weights_bf16(weights, cfg);
  if (weight_dtype == DType::Q8_0) quantize_weights_q8_0(weights, cfg);
  return GpuModel(device, std::move(cfg), weights, max_seq_len, max_batch, impl);
}

std::span<const float> GpuModel::forward(std::span<const std::int32_t> tokens, std::int64_t start_pos) {
  return forward_batch(tokens, 1, start_pos);
}

std::span<const float> GpuModel::forward_batch(std::span<const std::int32_t> tokens, std::int64_t n_seqs,
                                               std::int64_t start_pos) {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  Impl& m = *impl_;
  const ModelConfig& c = m.cfg;
  Device& d = *m.dev;

  // Every argument is checked before anything is written.
  const auto total = static_cast<std::int64_t>(tokens.size());
  if (total == 0) bad_argument("forward: tokens is empty");
  if (n_seqs <= 0 || n_seqs > m.max_batch) {
    bad_argument("forward: n_seqs " + std::to_string(n_seqs) + " outside [1, " + std::to_string(m.max_batch) + "]");
  }
  if (total % n_seqs != 0) {
    bad_argument("forward: " + std::to_string(total) + " tokens do not split into " + std::to_string(n_seqs) +
                 " equal sequences");
  }
  const std::int64_t n = total / n_seqs;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i] < 0 || tokens[i] >= c.vocab_size) {
      bad_argument("forward: token id " + std::to_string(tokens[i]) + " at index " + std::to_string(i) +
                   " is outside [0, " + std::to_string(c.vocab_size) + ")");
    }
  }
  if (start_pos < 0) bad_argument("forward: start_pos is negative");
  if (start_pos > m.seq_len) {
    bad_argument("forward: start_pos " + std::to_string(start_pos) + " is past the " + std::to_string(m.seq_len) +
                 " cached positions");
  }
  if (start_pos > 0 && n_seqs != m.active_seqs) {
    bad_argument("forward: continuing " + std::to_string(m.active_seqs) + " cached sequences with " +
                 std::to_string(n_seqs));
  }
  if (n > m.max_seq - start_pos) {
    bad_argument("forward: start_pos " + std::to_string(start_pos) + " + " + std::to_string(n) +
                 " tokens exceeds the KV cache's " + std::to_string(m.max_seq) + " positions");
  }

  const std::int64_t rows = total;
  m.ensure_rows(rows);
  std::memcpy(m.ids.buffer.data(), tokens.data(), tokens.size_bytes());
  GInts ids = m.ids;
  ids.n = rows;

  const ops::Impl k = m.kind;
  const GTensor h = m.h.rows(0, rows);
  const GTensor x = m.x.rows(0, rows);
  const GTensor tmp = m.tmp.rows(0, rows);
  const GTensor qkv = m.qkv.rows(0, rows);
  const GTensor q3 = m.q.rows(0, rows).reshape(Shape{rows, c.num_attention_heads, c.head_dim});
  const GTensor attn = m.attn.rows(0, rows);
  const GTensor attn3 = attn.reshape(Shape{rows, c.num_attention_heads, c.head_dim});
  const GTensor gate = m.gate.rows(0, rows);
  const GTensor up = m.up.rows(0, rows);

  PassStats stats;
  Batch b = d.batch();
  auto flush = [&]() {
    b.run();
    stats.dispatches += b.dispatches();
    stats.gpu_seconds += b.gpu_seconds();
    b = d.batch();
  };

  ops::embedding(d, b, m.embed, ids, h, k);
  for (std::int64_t l = 0; l < c.num_hidden_layers; ++l) {
    if (m.hook) {
      flush();
      m.hook(l, h.host());
    }
    const LayerWeights& lw = m.layers[static_cast<std::size_t>(l)];
    const GTensor kc = m.cache_view(m.k_cache, l, n_seqs);
    const GTensor vc = m.cache_view(m.v_cache, l, n_seqs);
    ops::rmsnorm(d, b, h, lw.input_norm, c.rms_norm_eps, x, k);
    ops::matmul(d, b, x, lw.w_qkv, qkv, k);
    ops::rope_store_kv(d, b, qkv, q3, kc, vc, n, start_pos, c.rope_theta);
    ops::attention(d, b, q3, kc, vc, start_pos, m.attention_scale, attn3, k);
    ops::matmul_add(d, b, attn, lw.w_o, h, h, tmp, k);
    ops::rmsnorm(d, b, h, lw.post_norm, c.rms_norm_eps, x, k);
    ops::matmul_swiglu(d, b, x, lw.w_gate, lw.w_up, gate, up, k);
    ops::matmul_add(d, b, gate, lw.w_down, h, h, tmp, k);
  }

  // The last row of each sequence through the final norm and the LM head.
  // With a hook every row is normed, because the hook sees all of them.
  const GTensor last = m.last.rows(0, n_seqs);
  const GTensor logits = m.logits.rows(0, n_seqs);
  if (m.hook) {
    ops::rmsnorm(d, b, h, m.final_norm, c.rms_norm_eps, x, k);
    flush();
    m.hook(c.num_hidden_layers, x.host());
    ops::gather_rows(d, b, x, last, n, n - 1);
  } else {
    ops::gather_rows(d, b, h, last, n, n - 1);
    ops::rmsnorm(d, b, last, m.final_norm, c.rms_norm_eps, last, k);
  }
  ops::matmul(d, b, last, m.lm_head, logits, k);
  b.run();
  stats.dispatches += b.dispatches();
  stats.gpu_seconds += b.gpu_seconds();

  m.seq_len = start_pos + n;
  m.active_seqs = n_seqs;
  stats.wall_seconds = std::chrono::duration<double>(Clock::now() - t0).count();
  m.stats = stats;
  return {logits.host().f32(), static_cast<std::size_t>(n_seqs * c.vocab_size)};
}

std::int64_t GpuModel::seq_len() const { return impl_->seq_len; }

void GpuModel::reset() {
  impl_->seq_len = 0;
  impl_->active_seqs = 0;
}

const ModelConfig& GpuModel::config() const { return impl_->cfg; }

ops::Impl GpuModel::impl() const { return impl_->kind; }

void GpuModel::set_hidden_state_hook(Model::HiddenStateHook hook) { impl_->hook = std::move(hook); }

const GpuModel::PassStats& GpuModel::last_pass() const { return impl_->stats; }

std::size_t GpuModel::weight_bytes() const { return impl_->weight_bytes; }

}  // namespace minillm::metal
