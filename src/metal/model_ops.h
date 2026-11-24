// minillm-metal — model_ops.h: the two kernels only the forward pass uses.

#ifndef MINILLM_METAL_MODEL_OPS_H
#define MINILLM_METAL_MODEL_OPS_H

#include <cstdint>

#include "metal/device.h"
#include "metal/gtensor.h"

namespace minillm::metal::ops {

/// The QKV epilogue of one layer, fused: given qkv [n_seqs * n_tokens,
/// (n_q_heads + 2 n_kv_heads) * head_dim] (each row q | k | v), writes
/// RoPE(q) to q_out [n_seqs * n_tokens, n_q_heads, head_dim], and RoPE(k)
/// and v to k_cache / v_cache [n_seqs, max_seq, n_kv_heads, head_dim] at
/// positions start_pos + t. Equivalent to minillm's rope() on q and k
/// followed by KVCache stores, with the same inv_freq and angle arithmetic.
void rope_store_kv(Device& d, Batch& b, const GTensor& qkv, const GTensor& q_out,
                   const GTensor& k_cache, const GTensor& v_cache, std::int64_t n_tokens,
                   std::int64_t start_pos, float theta);

/// out[r, :] = x[r * stride + offset, :] for r in [0, out rows). x [*, w],
/// out [rows, w].
void gather_rows(Device& d, Batch& b, const GTensor& x, const GTensor& out, std::int64_t stride,
                 std::int64_t offset);

}  // namespace minillm::metal::ops

#endif  // MINILLM_METAL_MODEL_OPS_H
