// minillm-metal — ops.h
//
// GPU versions of the ops in minillm/ops.h. Same semantics, same shapes, same
// aliasing rules and the same up-front validation (std::invalid_argument
// naming the op and the shapes), so a test can run a GPU op and minillm's
// ref:: op on the same inputs and compare. Differences:
//
//   * Each op RECORDS dispatches into a Batch; nothing runs until the batch
//     is committed. Outputs are GTensors (handles), so they are const&.
//   * Token ids and positions are int32 buffers (GInts).
//   * Every op exists in two implementations, chosen by Impl:
//       kNaive — one thread per output element or row, minillm's reference
//                loops in the same order (kernels/naive.metal)
//       kFast  — the optimized kernel (threadgroup tiling, SIMD-group
//                reductions and matrix ops, vector loads, dequantization in
//                the kernel)
//     Both are held to the same tolerances against ref::.
//
// Weights (matmul's w, embedding's table) may be F32, BF16 or Q8_0, exactly as
// minillm stores them; everything else is F32.

#ifndef MINILLM_METAL_OPS_H
#define MINILLM_METAL_OPS_H

#include <cstdint>

#include "metal/device.h"
#include "metal/gtensor.h"

namespace minillm::metal::ops {

enum class Impl { kNaive, kFast };
const char* impl_name(Impl impl);

/// out[i, :] = table[ids[i], :]. table [vocab, hidden] F32/BF16/Q8_0, out
/// [n, hidden]. Ids are NOT range-checked on the GPU (they live in GPU
/// memory); callers validate them before upload, as GpuModel does.
void embedding(Device& d, Batch& b, const GTensor& table, const GInts& ids, const GTensor& out,
               Impl impl = Impl::kFast);

/// out [m, n] = x [m, k] · w [n, k]ᵀ. w F32/BF16/Q8_0.
void matmul(Device& d, Batch& b, const GTensor& x, const GTensor& w, const GTensor& out,
            Impl impl = Impl::kFast);

/// out = res + x · wᵀ: a matmul with the residual add fused into its
/// epilogue (kFast). res and out [m, n]; res may alias out exactly. scratch
/// [m, n] is used only by the unfused path (kNaive: matmul then add).
void matmul_add(Device& d, Batch& b, const GTensor& x, const GTensor& w, const GTensor& res,
                const GTensor& out, const GTensor& scratch, Impl impl = Impl::kFast);

/// out = silu(x · w_gateᵀ) * (x · w_upᵀ): the SwiGLU MLP's first half. kFast
/// on the matvec path (m <= Tuning::matvec_max_m) runs it as one kernel (both weight rows
/// streamed together, silu in the epilogue); otherwise it is two matmuls and
/// silu_mul, with the up projection in scratch [m, n].
void matmul_swiglu(Device& d, Batch& b, const GTensor& x, const GTensor& w_gate,
                   const GTensor& w_up, const GTensor& out, const GTensor& scratch,
                   Impl impl = Impl::kFast);

/// Row-wise RMSNorm over [m, k]. out may alias x exactly.
void rmsnorm(Device& d, Batch& b, const GTensor& x, const GTensor& weight, float eps,
             const GTensor& out, Impl impl = Impl::kFast);

/// out = silu(gate) * up. out may alias gate or up exactly.
void silu_mul(Device& d, Batch& b, const GTensor& gate, const GTensor& up, const GTensor& out,
              Impl impl = Impl::kFast);

/// out = a + b. out may alias a or b exactly.
void add(Device& d, Batch& b, const GTensor& a, const GTensor& bb, const GTensor& out,
         Impl impl = Impl::kFast);

/// Row-wise softmax over the last dimension of [m, n] or [n], in place.
void softmax(Device& d, Batch& b, const GTensor& x, Impl impl = Impl::kFast);

/// RoPE (HF rotate_half), in place on q [n, n_q_heads, head_dim] and, unless
/// k is nullptr, k [n, n_kv_heads, head_dim]. positions: n entries, >= 0.
void rope(Device& d, Batch& b, const GTensor& q, const GTensor* k, const GInts& positions,
          float theta, Impl impl = Impl::kFast);

/// Causal GQA attention, minillm's semantics. q, out [n, n_q_heads, head_dim];
/// k_cache, v_cache [n_kv, n_kv_heads, head_dim] for one sequence, or
/// [n_seqs, max_seq, n_kv_heads, head_dim] for n_seqs independent sequences
/// (then q and out are [n_seqs * n, ...], sequence-major). Row t of each
/// sequence attends to positions [0, start_pos + t].
void attention(Device& d, Batch& b, const GTensor& q, const GTensor& k_cache,
               const GTensor& v_cache, std::int64_t start_pos, float scale, const GTensor& out,
               Impl impl = Impl::kFast);

/// Launch choices of the fast kernels, exposed so benchmarks can sweep them
/// and tests can check every choice. 0 means "the launcher decides". Not
/// thread-safe; set it before recording. Out-of-range values are clamped or
/// fall back to the default; the SIMD-group counts are also capped at what
/// the pipeline can launch (Pipeline::max_threads() / 32), so no value can
/// make a dispatch that silently does nothing.
struct Tuning {
  int matvec_max_m = 0;          ///< m <= this uses the matvec kernels (1..8); default 4, or 8 for n <= 960
  int matvec_simdgroups = 0;     ///< SIMD-groups per matvec threadgroup (default 2; 1..32)
  int mma_tile = 0;              ///< 1: 32x32, 2: 64x32, 3: 64x64
  int attention_simdgroups = 0;  ///< split-K SIMD-groups per attention threadgroup
  int attention_splits = 0;      ///< split-K threadgroups per (row, KV head); 1 = none
  int attention_vblock = 0;      ///< V rows loaded ahead per step: 1, 4 or 8
  int attention_rows = 0;        ///< query rows per attention threadgroup: 1, 2 or 4
  int attention_mma = 0;         ///< MMA (flash) attention: 1 = never, 2 = wherever the kernel applies
};
Tuning& tuning();

}  // namespace minillm::metal::ops

#endif  // MINILLM_METAL_OPS_H
