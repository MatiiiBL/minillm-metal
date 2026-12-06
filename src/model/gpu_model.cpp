#include "model/gpu_model.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <set>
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

/// What a tensor may be stored as: norms are always F32, while the
/// projections, the embedding and an untied LM head may also be BF16 or Q8_0.
enum class Stored { kF32, kWeight };

/// minillm::Model's TensorBinder (src/model/model.cpp, internal to minillm,
/// so mirrored here with the same checks and messages): looks tensors up by
/// name, checks each against the shape the config implies, and remembers
/// which names it handed out so that leftovers can be refused afterwards.
class TensorBinder {
 public:
  explicit TensorBinder(const Weights& weights) : weights_(weights) {}

  /// The tensor `name`, which must exist with exactly `shape`, stored as
  /// `stored` allows.
  const Tensor& require(const std::string& name, const Shape& shape, Stored stored = Stored::kF32) {
    const Tensor* t = weights_.find(name);
    if (t == nullptr) fail("missing tensor '" + name + "': expected f32" + shape.to_string() + ", the checkpoint has none");
    check(name, *t, shape, stored);
    used_.insert(name);
    return *t;
  }

  /// Throws naming the first tensor that no require() call asked for.
  void reject_unused() const {
    if (weights_.size() == used_.size()) return;
    for (const std::string& name : weights_.names()) {
      if (used_.count(name) == 0) {
        fail("unexpected tensor '" + name + "' (" + weights_.get(name).to_string() + "): " +
             std::to_string(weights_.size() - used_.size()) +
             " tensor(s) in the checkpoint are not part of the model this config describes");
      }
    }
  }

  void mark_used(const std::string& name) { used_.insert(name); }

  /// A misshapen tensor of an allowed dtype is reported against the same
  /// dtype; a disallowed dtype against every dtype the slot takes.
  static void check(const std::string& name, const Tensor& t, const Shape& shape, Stored stored) {
    const bool dtype_ok = t.dtype() == DType::F32 ||
                          (stored == Stored::kWeight && (t.dtype() == DType::BF16 || t.dtype() == DType::Q8_0));
    if (!dtype_ok || t.shape() != shape) {
      const char* expected = dtype_ok                    ? dtype_name(t.dtype())
                             : stored == Stored::kWeight ? "f32, bf16 or q8_0"
                                                         : "f32";
      fail("tensor '" + name + "' is " + dtype_name(t.dtype()) + t.shape().to_string() + ", expected " + expected +
           shape.to_string());
    }
    if (!t.is_contiguous()) fail("tensor '" + name + "' is not contiguous: " + t.to_string());
  }

 private:
  const Weights& weights_;
  std::set<std::string> used_;
};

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

  // Check everything before uploading anything, in minillm::Model's order
  // and with its checks, so the two engines accept and refuse the same
  // (config, checkpoint) pairs.
  constexpr Stored kWeight = Stored::kWeight;
  TensorBinder bind(weights);
  const Tensor& embed = bind.require("model.embed_tokens.weight", Shape{c.vocab_size, hidden}, kWeight);
  struct HostLayer {
    const Tensor *in, *q, *k, *v, *o, *post, *g, *u, *d;
  };
  std::vector<HostLayer> host(static_cast<std::size_t>(c.num_hidden_layers));
  for (std::int64_t i = 0; i < c.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    HostLayer& hl = host[static_cast<std::size_t>(i)];
    hl.in = &bind.require(p + "input_layernorm.weight", Shape{hidden});
    hl.q = &bind.require(p + "self_attn.q_proj.weight", Shape{c.q_dim(), hidden}, kWeight);
    hl.k = &bind.require(p + "self_attn.k_proj.weight", Shape{c.kv_dim(), hidden}, kWeight);
    hl.v = &bind.require(p + "self_attn.v_proj.weight", Shape{c.kv_dim(), hidden}, kWeight);
    hl.o = &bind.require(p + "self_attn.o_proj.weight", Shape{hidden, c.q_dim()}, kWeight);
    hl.post = &bind.require(p + "post_attention_layernorm.weight", Shape{hidden});
    hl.g = &bind.require(p + "mlp.gate_proj.weight", Shape{inter, hidden}, kWeight);
    hl.u = &bind.require(p + "mlp.up_proj.weight", Shape{inter, hidden}, kWeight);
    hl.d = &bind.require(p + "mlp.down_proj.weight", Shape{hidden, inter}, kWeight);
    if (hl.g->dtype() != hl.u->dtype()) fail("gate_proj and up_proj of layer " + std::to_string(i) + " differ in dtype");
  }
  const Tensor& final_norm = bind.require("model.norm.weight", Shape{hidden});

  // Tied embeddings: the LM head is embed_tokens' buffer. A tied checkpoint
  // may still carry an lm_head.weight (some exporters write the shared
  // matrix twice); as minillm::Model does, accept it only if it is bit for
  // bit embed_tokens in the same dtype, because anything else means the
  // config and the checkpoint disagree about the model, and using either
  // one silently computes plausible but wrong logits.
  const Tensor* lm_head = nullptr;
  const std::string lm_head_name = "lm_head.weight";
  if (!c.tie_word_embeddings) {
    lm_head = &bind.require(lm_head_name, Shape{c.vocab_size, hidden}, kWeight);
  } else if (const Tensor* extra = weights.find(lm_head_name)) {
    TensorBinder::check(lm_head_name, *extra, embed.shape(), kWeight);
    if (extra->dtype() != embed.dtype()) {
      fail("tie_word_embeddings is true, but the checkpoint's lm_head.weight is " +
           std::string(dtype_name(extra->dtype())) + " and model.embed_tokens.weight " + dtype_name(embed.dtype()));
    }
    if (extra->data() != embed.data() && std::memcmp(extra->data(), embed.data(), embed.nbytes()) != 0) {
      fail("tie_word_embeddings is true, but the checkpoint's lm_head.weight differs from "
           "model.embed_tokens.weight; the config and the checkpoint disagree");
    }
    bind.mark_used(lm_head_name);
  }

  // A tensor the model does not use is an error, not something to skip: the
  // likeliest cause is a config that describes a different model than the
  // checkpoint (minillm: "a 32-layer checkpoint read as 30 layers runs, and
  // produces fluent garbage").
  bind.reject_unused();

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
  std::vector<Batch> in_flight;
  auto submit = [&]() {
    b.commit();
    in_flight.push_back(std::move(b));
    b = d.batch();
  };
  auto drain = [&]() {
    for (Batch& done : in_flight) {
      done.wait();
      stats.dispatches += done.dispatches();
      stats.gpu_seconds += done.gpu_seconds();
    }
    in_flight.clear();
  };
  auto flush = [&]() {
    submit();
    drain();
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
    // One command buffer per layer, committed as soon as it is recorded: the
    // GPU starts on layer 0 while the host still encodes the rest, and the
    // queue runs the buffers in order, so results are unchanged. Measured on
    // batch-1 Q8_0 decode: 150-500 us less host overhead per step than one
    // buffer per pass (README, "Changes after bcf06ad").
    submit();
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
  flush();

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
