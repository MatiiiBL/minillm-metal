// minillm-metal — gpu_model.h: the Llama forward pass on the GPU.
//
// The same model as minillm::Model (same config, same loader, the same F32,
// BF16 or Q8_0 weights) with the same forward() contract, plus batching:
// forward_batch() runs n_seqs independent sequences of equal length at once,
// each with its own KV cache, so decoding n_seqs sequences costs one pass
// over the weights instead of n_seqs.
//
// One forward pass is one command buffer per layer (the embedding rides in
// layer 0's, the final norm and LM head in their own), each committed as
// soon as it is recorded so the GPU starts while the host still encodes;
// the queue runs them in order and the pass waits once at the end. Per
// layer (fast kernels):
//
//   x   = rmsnorm(h)                          rmsnorm_fast
//   qkv = x · [Wq; Wk; Wv]ᵀ                   one matmul (weights fused at load)
//   q   = rope(q); cache <- rope(k), v        rope_store_kv (one dispatch)
//   a   = attention(q, cache)                 attention_fast
//   h   = h + a · Woᵀ                         matmul with residual epilogue
//   x   = rmsnorm(h)
//   m   = silu(x · Wgᵀ) * (x · Wuᵀ)           one matvec kernel at decode
//   h   = h + m · Wdᵀ                         matmul with residual epilogue
//
// then the final norm and the LM head on each sequence's last row only. With
// Impl::kNaive every op uses its naive kernel instead (the fused QKV weight
// and rope_store_kv are shared: they are plumbing, not compute).
//
// The KV cache is F32, [layer][sequence][position][kv_head][head_dim], as in
// minillm, so attention reads the same values the CPU engine's does.

#ifndef MINILLM_METAL_GPU_MODEL_H
#define MINILLM_METAL_GPU_MODEL_H

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "metal/device.h"
#include "metal/ops.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"

namespace minillm::metal {

class GpuModel {
 public:
  /// Uploads `weights` as they are stored (F32, BF16 or Q8_0 projections and
  /// embedding, F32 norms), checking the checkpoint against `cfg` the way
  /// minillm::Model does, before uploading anything. The KV cache holds
  /// max_seq_len positions for each of max_batch sequences. Throws
  /// std::runtime_error, as minillm::Model does, on a missing or misshapen
  /// tensor, on a tensor the config does not account for (e.g. a 30-layer
  /// checkpoint read as 28 layers), and, with tie_word_embeddings, on an
  /// lm_head.weight that is not bit for bit embed_tokens in the same dtype;
  /// std::invalid_argument on a bad size.
  GpuModel(Device& device, ModelConfig cfg, const Weights& weights, std::int64_t max_seq_len,
           std::int64_t max_batch = 1, ops::Impl impl = ops::Impl::kFast);
  ~GpuModel();
  GpuModel(GpuModel&&) noexcept;
  GpuModel& operator=(GpuModel&&) noexcept;

  /// Loads a model directory like minillm::Model::from_dir, converting the
  /// weights to `weight_dtype` (F32, BF16 or Q8_0) with minillm's own
  /// conversions before upload.
  static GpuModel from_dir(Device& device, const std::filesystem::path& model_dir,
                           std::int64_t max_seq_len, DType weight_dtype, std::int64_t max_batch = 1,
                           ops::Impl impl = ops::Impl::kFast);

  /// One sequence: minillm::Model::forward's contract. Returns the last
  /// token's logits [vocab], valid until the next call.
  std::span<const float> forward(std::span<const std::int32_t> tokens, std::int64_t start_pos);

  /// n_seqs sequences of tokens.size() / n_seqs tokens each, sequence-major,
  /// all starting at start_pos. Returns logits [n_seqs, vocab] (each
  /// sequence's last token), valid until the next call. Throws
  /// std::invalid_argument on an empty or ragged batch, an id out of range, a
  /// start_pos past the cached length or a pass that does not fit.
  std::span<const float> forward_batch(std::span<const std::int32_t> tokens, std::int64_t n_seqs,
                                       std::int64_t start_pos);

  /// Positions cached so far (every sequence of a batch has the same).
  std::int64_t seq_len() const;
  void reset();
  const ModelConfig& config() const;
  ops::Impl impl() const;

  /// The hidden-state observer of minillm::Model, same indices. Installing
  /// one makes forward() commit once per layer (so the host can read each
  /// state): use it to check correctness, never to time.
  void set_hidden_state_hook(Model::HiddenStateHook hook);

  /// What the last forward pass cost.
  struct PassStats {
    std::size_t dispatches = 0;  ///< kernels recorded
    double gpu_seconds = 0;      ///< sum of its command buffers' GPU execution times (gaps between them excluded)
    double wall_seconds = 0;     ///< forward() call to return, host clock
  };
  const PassStats& last_pass() const;

  /// Bytes of weights resident on the GPU.
  std::size_t weight_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace minillm::metal

#endif  // MINILLM_METAL_GPU_MODEL_H
