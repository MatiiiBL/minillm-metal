// minillm-metal — attention_mma.metal: causal GQA attention for prefill on the
// SIMD-group matrix unit (flash-attention style).
//
// attention_fast (attention.metal) is issue-bound in prefill: one
// simd_shuffle and an FMA chain per key per channel. Here both products run
// as 8x8 fp32 MMAs (simdgroup_float8x8, minillm's fp32 compute contract):
//
//   * Rows. For one sequence and one KV head, the G = n_q_heads / n_kv_heads
//     query heads that read it are stacked into the M dimension: channel
//     c = t * G + g is (token t, query head h_kv * G + g), so a pass has
//     n_tokens * G channels per KV head and a threadgroup owns BM = 8 * NSG
//     consecutive ones (tokens need not align with the tile; each row has
//     its own causal limit). Every K and V element staged feeds all BM rows.
//     G is a run-time value: any group size works.
//   * SIMD-group i of the threadgroup owns rows [8 * i, 8 * i + 8) of the
//     tile, one fragment; its q fragments stay in registers for the whole
//     pass. (Two fragments, 16 rows, per SIMD-group measured slower at
//     every prefill size.)
//   * Keys in blocks of BK, staged in threadgroup memory by all threads (K and
//     V rows past the pass's last key are zero-filled, never read). Per block
//     each SIMD-group computes its S = q kᵀ fragments with MMAs, applies the
//     causal mask and the scale, runs the online softmax update (running max
//     m and sum l per row, rescaling the output fragments by exp(m_old -
//     m_new)) and accumulates O += P v with MMAs. P never leaves registers.
//   * Softmax in registers relies on the 8x8 fragment layout of Apple GPUs
//     (the one MLX's steel kernels rely on as well): lane l holds elements
//     (row, col) and (row, col + 1) with
//         row = 4 * l[4] + 2 * l[2] + l[1],   col = 4 * l[3] + 2 * l[0]
//     (l[b] = bit b of the lane id), so a row is spread over the 4 lanes that
//     differ in bits 0 and 3: a row reduction is two simd_shuffle_xor steps,
//     and every fragment element a lane holds belongs to the same row.
//   * A SIMD-group skips a block that lies wholly in its rows' future;
//     threadgroups are launched heaviest (latest rows) first.
//   * Non-finite inputs reach exactly the outputs they reach in ref::. A row
//     whose keys so far all score -inf gives them P = 0 (never exp(-inf -
//     -inf)). A block whose V is not finite at a key in some row's future
//     takes a lane-by-lane P v that skips each row's future keys: an MMA
//     would multiply that row's P = 0 by the inf or NaN.
//
// Instantiated for head_dim 32, 64, 128; the launcher falls back to
// attention_fast otherwise.

/// Row and column of the first of the two elements lane `lane` holds in an
/// 8x8 simdgroup matrix (the second is at column + 1).
inline uint mma_frag_row(uint lane) { return ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1); }
inline uint mma_frag_col(uint lane) { return ((lane >> 3) & 1) * 4 + (lane & 1) * 2; }

template <uint HD, uint BK, uint NSG>
kernel void attention_mma(device const float* q [[buffer(0)]],
                          device const float* k [[buffer(1)]],
                          device const float* v [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant AttentionParams& p [[buffer(4)]],
                          threadgroup float* shmem [[threadgroup(0)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint3 n_tg [[threadgroups_per_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BM = 8 * NSG;  // channel rows per threadgroup
  constexpr uint DF = HD / 8;   // fragments along head_dim
  constexpr uint KF = BK / 8;   // fragments along a key block
  constexpr uint KS = HD + 4;   // padded row stride of the staged K and V, floats
  const uint G = p.n_q_heads / p.n_kv_heads;
  const uint n_ch = p.n_tokens * G;
  const uint tile = n_tg.x - 1 - tg.x;  // heaviest tiles first
  const uint h_kv = tg.y;
  const uint s = tg.z;
  const uint c0 = tile * BM;
  // Keys this threadgroup needs: up to its last valid row's causal limit.
  const uint k_end = p.start_pos + (min(c0 + BM, n_ch) - 1) / G + 1;
  const uint kv_row = p.n_kv_heads * HD;
  device const float* kbase = k + ulong(s) * p.kv_seq_stride + h_kv * HD;
  device const float* vbase = v + ulong(s) * p.kv_seq_stride + h_kv * HD;

  const uint fr = mma_frag_row(lane);
  const uint fc = mma_frag_col(lane);

  // This lane's row c = c0 + 8 * sg + fr. A row past the pass's last channel
  // computes a copy of the last one and is not written.
  const uint sg_c0 = c0 + 8 * sg;
  const uint c = min(sg_c0 + fr, n_ch - 1);
  const uint limit = p.start_pos + c / G + 1;                                  // keys [0, limit)
  const ulong qrow = ((ulong(s) * p.n_tokens + c / G) * p.n_q_heads + h_kv * G + c % G) * HD;  // in q, out
  simdgroup_float8x8 qf[DF];
#pragma clang loop unroll(full)
  for (uint d = 0; d < DF; ++d) {
    const float2 qv = *(device const float2*)(q + qrow + 8 * d + fc);
    thread auto& e = qf[d].thread_elements();
    e[0] = qv.x;
    e[1] = qv.y;
  }
  // Keys this SIMD-group's rows need (0 when it has no valid row), and the
  // smallest causal limit among them (its first row's): a block ending past
  // it holds some row's future. The same for the whole threadgroup.
  const uint sg_end = sg_c0 < n_ch ? p.start_pos + (min(sg_c0 + 8, n_ch) - 1) / G + 1 : 0;
  const uint sg_lim_lo = p.start_pos + min(sg_c0, n_ch - 1) / G + 1;
  const uint tg_lim_lo = p.start_pos + c0 / G + 1;

  float m = -INFINITY;
  float l = 0.0f;  // this lane's share of the row sum; reduced at the end
  simdgroup_float8x8 of[DF];
#pragma clang loop unroll(full)
  for (uint d = 0; d < DF; ++d) of[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  // Staging, software-pipelined: each thread holds PER float4s of K and of V
  // of the next block in registers; their loads are issued before the
  // current block's MMAs, so their latency hides behind the compute.
  constexpr uint NT = 32 * NSG;
  constexpr uint PER = BK * (HD / 4) / NT;
  static_assert(PER * NT == BK * (HD / 4), "a key block must split evenly over the threads");
  float4 kr[PER], vr[PER];
#pragma clang loop unroll(full)
  for (uint u = 0; u < PER; ++u) {
    const uint idx = tid + u * NT;
    const uint j = idx / (HD / 4);
    kr[u] = j < k_end ? ((device const float4*)(kbase + ulong(j) * kv_row))[idx % (HD / 4)] : float4(0.0f);
    vr[u] = j < k_end ? ((device const float4*)(vbase + ulong(j) * kv_row))[idx % (HD / 4)] : float4(0.0f);
  }

  threadgroup float* ks = shmem;            // [BK][KS]
  threadgroup float* vs = shmem + BK * KS;  // [BK][KS]
  threadgroup uint v_bad[NSG];              // per SIMD-group: a non-finite V in its share
  for (uint kb = 0; kb < k_end; kb += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous block is consumed
#pragma clang loop unroll(full)
    for (uint u = 0; u < PER; ++u) {
      const uint idx = tid + u * NT;
      ((threadgroup float4*)(ks + (idx / (HD / 4)) * KS))[idx % (HD / 4)] = kr[u];
      ((threadgroup float4*)(vs + (idx / (HD / 4)) * KS))[idx % (HD / 4)] = vr[u];
    }
    // Only a block that holds some row's future needs to know whether its V
    // is finite (see the P v product below); uniform over the threadgroup.
    const bool tg_partial = kb + BK > tg_lim_lo;
    if (tg_partial) {
      bool bad = false;
#pragma clang loop unroll(full)
      for (uint u = 0; u < PER; ++u) bad = bad || !all(isfinite(vr[u]));
      bad = simd_any(bad);
      if (lane == 0) v_bad[sg] = bad ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The next block; rows past the pass's last key are zero (never read:
    // they may lie past the cache view, and 0 * garbage could be NaN).
    const uint kn = kb + BK;
    if (kn < k_end) {
#pragma clang loop unroll(full)
      for (uint u = 0; u < PER; ++u) {
        const uint idx = tid + u * NT;
        const uint j = kn + idx / (HD / 4);
        kr[u] = j < k_end ? ((device const float4*)(kbase + ulong(j) * kv_row))[idx % (HD / 4)] : float4(0.0f);
        vr[u] = j < k_end ? ((device const float4*)(vbase + ulong(j) * kv_row))[idx % (HD / 4)] : float4(0.0f);
      }
    }
    if (kb >= sg_end) continue;  // wholly in this SIMD-group's future

    // S = q kᵀ: kf[d][j] = k[j][d], loaded transposed.
    simdgroup_float8x8 sf[KF];
#pragma clang loop unroll(full)
    for (uint f = 0; f < KF; ++f) sf[f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
    for (uint d = 0; d < DF; ++d) {
#pragma clang loop unroll(full)
      for (uint f = 0; f < KF; ++f) {
        simdgroup_float8x8 kf;
        simdgroup_load(kf, ks + 8 * f * KS + 8 * d, KS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sf[f], qf[d], kf, sf[f]);
      }
    }

    // Mask, scale, online softmax; sf becomes P.
    float mx = -INFINITY;
#pragma clang loop unroll(full)
    for (uint f = 0; f < KF; ++f) {
      thread auto& e = sf[f].thread_elements();
      const uint j = kb + 8 * f + fc;
      e[0] = j < limit ? e[0] * p.scale : -INFINITY;
      e[1] = j + 1 < limit ? e[1] * p.scale : -INFINITY;
      mx = max(mx, max(e[0], e[1]));
    }
    mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
    mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
    // m_new is -inf while every key the row has seen scores -inf (a -inf in
    // K can do that to a whole block, even block 0): subtract 0 then, so
    // those keys get exp(-inf) = 0, not exp(-inf - -inf) = NaN, and the row
    // matches ref:: once a finite score arrives.
    const float m_new = max(m, mx);
    const float m_sub = m_new == -INFINITY ? 0.0f : m_new;
    const float correction = exp(m - m_sub);
    float sum = 0.0f;
#pragma clang loop unroll(full)
    for (uint f = 0; f < KF; ++f) {
      thread auto& e = sf[f].thread_elements();
      e[0] = exp(e[0] - m_sub);
      e[1] = exp(e[1] - m_sub);
      sum += e[0] + e[1];
    }
    l = l * correction + sum;
    m = m_new;
#pragma clang loop unroll(full)
    for (uint d = 0; d < DF; ++d) {
      thread auto& e = of[d].thread_elements();
      e[0] *= correction;
      e[1] *= correction;
    }

    // O += P v. An MMA multiplies every row's P by every key's V, so a
    // non-finite V at a key in some row's future (P = 0 there) would make
    // that row NaN (0 * inf), where ref:: never reads the key. Such a block
    // (rare: V is finite in any sane model) is accumulated lane by lane
    // instead, each row skipping its future keys.
    bool v_nonfinite = false;
    if (tg_partial && kb + BK > sg_lim_lo) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < NSG; ++i) v_nonfinite = v_nonfinite || v_bad[i] != 0;
    }
    if (!v_nonfinite) {
#pragma clang loop unroll(full)
      for (uint f = 0; f < KF; ++f) {
#pragma clang loop unroll(full)
        for (uint d = 0; d < DF; ++d) {
          simdgroup_float8x8 vf;
          simdgroup_load(vf, vs + 8 * f * KS + 8 * d, KS);
          simdgroup_multiply_accumulate(of[d], sf[f], vf, of[d]);
        }
      }
    } else {
#pragma clang loop unroll(full)
      for (uint f = 0; f < KF; ++f) {
        thread auto& pe = sf[f].thread_elements();
        // (Rolled: this path is rare, and its code must not crowd the MMA loop.)
#pragma clang loop unroll(disable)
        for (uint jj = 0; jj < 8; ++jj) {
          // P of this lane's row at column jj, from the lane that holds it.
          const ushort src = ushort((lane & ~9u) | ((jj >> 2) << 3) | ((jj >> 1) & 1));
          const float pj = simd_shuffle(pe[jj & 1], src);
          if (kb + 8 * f + jj < limit) {
            threadgroup const float* vj = vs + (8 * f + jj) * KS + fc;
#pragma clang loop unroll(full)
            for (uint d = 0; d < DF; ++d) {
              const float2 vv = *(threadgroup const float2*)(vj + 8 * d);
              thread auto& e = of[d].thread_elements();
              e[0] = fma(pj, vv.x, e[0]);
              e[1] = fma(pj, vv.y, e[1]);
            }
          }
        }
      }
    }
  }

  // out = O / l, straight from the fragments.
  l += simd_shuffle_xor(l, ushort(1));
  l += simd_shuffle_xor(l, ushort(8));
  if (sg_c0 + fr >= n_ch) return;
#pragma clang loop unroll(full)
  for (uint d = 0; d < DF; ++d) {
    thread auto& e = of[d].thread_elements();
    *(device float2*)(out + qrow + 8 * d + fc) = float2(e[0], e[1]) / l;
  }
}

// One tile per head_dim: 4 SIMD-groups (32 rows per threadgroup) and BK = 32
// keys per block, 16 at head_dim 128 (32 would need 33 KB of threadgroup
// memory). 16-key blocks or 8 SIMD-groups measured no better at head_dim 64,
// 2 SIMD-groups worse (docs/kernels.md).
#define MM_ATTN_MMA_VARIANT(HD, BK, NSG)                                                        \
  template [[host_name("attention_mma_hd" #HD)]] kernel void attention_mma<HD, BK, NSG>(        \
      device const float*, device const float*, device const float*, device float*,              \
      constant AttentionParams&, threadgroup float*, uint3, uint3, uint, uint, uint);

MM_ATTN_MMA_VARIANT(32, 32, 4)
MM_ATTN_MMA_VARIANT(64, 32, 4)
MM_ATTN_MMA_VARIANT(128, 16, 4)
