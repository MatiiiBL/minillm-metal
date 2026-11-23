// minillm-metal — params.h
//
// The parameter block of every kernel, shared by both sides: the C++
// launchers (src/metal/ops.cpp) include this file, and the run-time MSL
// compile embeds it ahead of the kernels. One definition, so the host and the
// kernel can never disagree about a layout. Only 32-bit fields: they have the
// same size and alignment in C++ and MSL.

#ifndef MINILLM_METAL_PARAMS_H
#define MINILLM_METAL_PARAMS_H

#ifndef __METAL_VERSION__
#include <cstdint>
namespace minillm::metal {
#endif

/// out[m, n] = x[m, k] · w[n, k]ᵀ, all contiguous.
struct MatmulParams {
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

/// Row-wise over [m, k].
struct RmsnormParams {
  uint32_t m;
  uint32_t k;
  float eps;
};

/// Row-wise over [m, n], in place.
struct SoftmaxParams {
  uint32_t m;
  uint32_t n;
};

/// In place on [n_tokens, n_heads, head_dim]. inv_freq (head_dim / 2 floats)
/// is computed on the host exactly as minillm's reference does and passed
/// alongside; positions are an int32 buffer of n_tokens entries.
struct RopeParams {
  uint32_t n_tokens;
  uint32_t n_heads;
  uint32_t head_dim;
};

/// The fast RoPE kernel rotates q [n_tokens, n_q_heads, head_dim] and k
/// [n_tokens, n_k_heads, head_dim] in one dispatch; n_k_heads = 0 rotates q
/// alone.
struct RopeFastParams {
  uint32_t n_tokens;
  uint32_t n_q_heads;
  uint32_t n_k_heads;
  uint32_t head_dim;
};

/// Causal GQA attention over n_seqs independent sequences, each with
/// n_tokens query rows starting at absolute position start_pos.
///   q, out   [n_seqs * n_tokens, n_q_heads, head_dim], contiguous
///   k, v     sequence s starts at element s * kv_seq_stride; position j of
///            it is a [n_kv_heads, head_dim] run at j * n_kv_heads * head_dim
/// Row t attends to positions [0, start_pos + t].
struct AttentionParams {
  uint32_t n_seqs;
  uint32_t n_tokens;
  uint32_t n_q_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t start_pos;
  uint32_t kv_seq_stride;
  float scale;
};

/// out[t, :] = table[ids[t], :] for t in [0, n_tokens).
struct EmbeddingParams {
  uint32_t n_tokens;
  uint32_t hidden;
  uint32_t vocab;
};

/// n elements.
struct ElementwiseParams {
  uint32_t n;
};

#ifndef __METAL_VERSION__
}  // namespace minillm::metal
#endif

#endif  // MINILLM_METAL_PARAMS_H
