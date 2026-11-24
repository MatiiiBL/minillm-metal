// minillm-metal — attention.metal: the fast causal GQA attention kernel.
//
// One threadgroup per (query row, KV head). Design:
//
//   * GQA sharing: the G = n_q_heads / n_kv_heads query heads that read one
//     KV head are processed together, so every K and V element loaded from
//     memory feeds G dot products / G accumulators (SmolLM2: G = 3).
//   * Keys in blocks of 32, lane l owning key base + l: each lane computes
//     its key's G scores with float4 loads of K against q held in threadgroup
//     memory, so no cross-lane reduction is needed per key.
//   * Online softmax (running max m, running sum l, rescaling the
//     accumulators by exp(m_old - m_new)), so scores are never stored and
//     K/V are read exactly once. Masked (future) keys, and keys scoring -inf,
//     get weight exactly 0 (never exp(-inf - -inf)), and no row multiplies a
//     V row past its own causal limit, even by 0 (0 * inf is NaN), so a
//     non-finite K or V only reaches rows that attend to it, as in ref::.
//   * V accumulation: lane l owns output dims l, l + 32, ...; each key's
//     probability is broadcast with simd_shuffle and its V row is read with
//     coalesced loads.
//   * Split-K across SIMD-groups: NSG SIMD-groups take key blocks
//     sg, sg + NSG, ... and combine their (m, l, acc) in threadgroup memory
//     at the end.
//   * Split-K across threadgroups (flash-decoding): a decode step has only
//     n_kv_heads = 3 (row, KV head) pairs, i.e. 3 threadgroups, which can
//     occupy at most 3 of the GPU's 10 cores. The keys are therefore also
//     cut into n_splits chunks, one threadgroup each (grid z); each writes
//     its partial (m, l, unnormalized output) and attention_combine merges
//     them with the same rescaling.
//
// Instantiated for head_dim 32, 64, 128 and G in {1, 2, 3, 4, 8}; anything
// else uses the naive kernel.

template <uint HD, uint G, uint VB, uint R>
kernel void attention_fast(device const float* q [[buffer(0)]],
                           device const float* k [[buffer(1)]],
                           device const float* v [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant AttentionParams& p [[buffer(4)]],
                           constant AttentionSplitParams& sp [[buffer(5)]],
                           device float* partials [[buffer(6)]],
                           threadgroup float* shmem [[threadgroup(0)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint3 tg_size [[threads_per_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint n_sg [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  // A threadgroup owns R consecutive query rows t0 .. t0 + R - 1 of one
  // sequence and one KV head, i.e. C = R * G (row, query head) channels,
  // channel c = i * G + g. Every K and V element it loads feeds all C of
  // them: in prefill the rows of one sequence read the same keys, so R rows
  // per threadgroup cut the K/V traffic (served from L2) R-fold.
  constexpr uint C = R * G;
  constexpr uint DPL = HD / 32;  // output dims per lane
  constexpr uint PART = HD + 2;  // per (SIMD-group, channel) partial: m, l, acc[HD]
  const uint n_threads = tg_size.x;
  const uint h_kv = tg.x;
  const uint groups_per_seq = (p.n_tokens + R - 1) / R;
  const uint s = tg.y / groups_per_seq;
  const uint t0 = (tg.y % groups_per_seq) * R;
  const uint split = tg.z;
  // Keys this threadgroup visits: up to the last valid row's limit.
  const uint t_last = min(t0 + R, p.n_tokens) - 1;
  const uint k_begin = split * sp.chunk;
  const uint k_end = min(p.start_pos + t_last + 1, k_begin + sp.chunk);
  const uint kv_row = p.n_kv_heads * HD;
  device const float* kbase = k + ulong(s) * p.kv_seq_stride + h_kv * HD;
  device const float* vbase = v + ulong(s) * p.kv_seq_stride + h_kv * HD;

  threadgroup float* qs = shmem;               // [C][HD]
  threadgroup float* part = shmem + C * HD;    // [NSG][C][PART]
  for (uint idx = tid; idx < C * HD; idx += n_threads) {
    const uint i = idx / (G * HD);
    const uint t = t0 + i;
    qs[idx] = t < p.n_tokens
                  ? q[((ulong(s) * p.n_tokens + t) * p.n_q_heads + h_kv * G) * HD + idx % (G * HD)]
                  : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Row i sees keys [0, limit[i]): causal, and nothing for a row past the
  // sequence's end (the last group of a sequence may be partial).
  uint limit[R];
#pragma clang loop unroll(full)
  for (uint i = 0; i < R; ++i) limit[i] = t0 + i < p.n_tokens ? min(p.start_pos + t0 + i + 1, k_end) : 0;

  float m[C], l[C], acc[C][DPL];
#pragma clang loop unroll(full)
  for (uint c = 0; c < C; ++c) {
    m[c] = -INFINITY;
    l[c] = 0.0f;
#pragma clang loop unroll(full)
    for (uint d = 0; d < DPL; ++d) acc[c][d] = 0.0f;
  }

  for (uint base = k_begin + sg * 32; base < k_end; base += n_sg * 32) {
    const uint j = base + lane;
    // Scores of this lane's key (a lane past the block reads key `base`,
    // which exists, and ignores the result).
    device const float4* kj = (device const float4*)(kbase + ulong(j < k_end ? j : base) * kv_row);
    // (Not force-unrolled: unrolling the 16-step d4 loop measured 2x slower
    // in prefill, from register pressure.)
    float sc[C];
    for (uint c = 0; c < C; ++c) sc[c] = 0.0f;
    for (uint d4 = 0; d4 < HD / 4; ++d4) {
      const float4 kv4 = kj[d4];
      for (uint c = 0; c < C; ++c) sc[c] += dot(kv4, ((threadgroup const float4*)(qs + c * HD))[d4]);
    }
#pragma clang loop unroll(full)
    for (uint c = 0; c < C; ++c) {
      const bool valid = j < limit[c / G];
      const float score = valid ? sc[c] * p.scale : -INFINITY;
      const float m_new = max(m[c], simd_max(score));
      // m_new is -inf while every key this row has seen so far scored -inf,
      // or while it has seen none (a later SIMD-group's first block can be
      // wholly in a short row's future). Those keys get weight 0, as in ref::
      // (exp(-inf - finite max)), never exp(-inf - -inf) = NaN.
      const bool none_yet = m_new == -INFINITY;  // uniform across the SIMD-group
      const float correction = none_yet ? 1.0f : exp(m[c] - m_new);
      const float pj = valid && !none_yet ? exp(score - m_new) : 0.0f;
      l[c] = l[c] * correction + simd_sum(pj);
#pragma clang loop unroll(full)
      for (uint d = 0; d < DPL; ++d) acc[c][d] *= correction;
      m[c] = m_new;
      sc[c] = pj;
    }
    // The block's V rows, into every channel's accumulator: keys
    // [base, base + n_v), every one of them visible to every row of the group.
    const uint n_block = min(32u, k_end - base);
    uint n_v = n_block;
    // With R > 1 the keys run to the group's LAST row's limit, so the block
    // holding row 0's limit ends with keys an earlier row must not see:
    // their probability for it is 0, but 0 * V is NaN when V is inf or NaN,
    // and ref:: never reads V past a row's limit. There are at most R - 1 of
    // them (the group's limits are consecutive), so they go one at a time,
    // each into only the rows that see it; then their probabilities are
    // zeroed and the plain loop below takes the rest. Uniform across the
    // SIMD-group, and a single compare in every other block.
    if (R > 1 && base + n_block > limit[0]) {
      n_v = limit[0] > base ? limit[0] - base : 0;
      for (uint jj = n_v; jj < n_block; ++jj) {
        device const float* vj = vbase + ulong(base + jj) * kv_row;
        float vt[DPL];
#pragma clang loop unroll(full)
        for (uint d = 0; d < DPL; ++d) vt[d] = vj[lane + 32 * d];
#pragma clang loop unroll(full)
        for (uint c = 0; c < C; ++c) {
          const float pc = simd_shuffle(sc[c], ushort(jj));
          if (base + jj >= limit[c / G]) continue;  // uniform: row c / G does not see this key
#pragma clang loop unroll(full)
          for (uint d = 0; d < DPL; ++d) acc[c][d] = fma(pc, vt[d], acc[c][d]);
        }
      }
#pragma clang loop unroll(full)
      for (uint c = 0; c < C; ++c) sc[c] = lane < n_v ? sc[c] : 0.0f;
    }
    // V rows VB at a time: the VB loads are issued before the FMAs that need
    // them, so their latencies overlap instead of adding up (a key past n_v
    // reads row `base`, which every row sees, with probability 0 from its
    // lane).
    for (uint j0 = 0; j0 < n_v; j0 += VB) {
      float vv[VB][DPL];
#pragma clang loop unroll(full)
      for (uint u = 0; u < VB; ++u) {
        const uint jj = j0 + u < n_v ? j0 + u : 0;
        device const float* vj = vbase + ulong(base + jj) * kv_row;
#pragma clang loop unroll(full)
        for (uint d = 0; d < DPL; ++d) vv[u][d] = vj[lane + 32 * d];
      }
#pragma clang loop unroll(full)
      for (uint u = 0; u < VB; ++u) {
#pragma clang loop unroll(full)
        for (uint c = 0; c < C; ++c) {
          const float pc = simd_shuffle(sc[c], ushort(j0 + u));
#pragma clang loop unroll(full)
          for (uint d = 0; d < DPL; ++d) acc[c][d] = fma(pc, vv[u][d], acc[c][d]);
        }
      }
    }
  }

  // Combine the SIMD-groups' partials. A SIMD-group that saw no key of a
  // row has m = -inf, l = 0 for it and contributes weight 0.
#pragma clang loop unroll(full)
  for (uint c = 0; c < C; ++c) {
    threadgroup float* pc = part + (sg * C + c) * PART;
    if (lane == 0) {
      pc[0] = m[c];
      pc[1] = l[c];
    }
#pragma clang loop unroll(full)
    for (uint d = 0; d < DPL; ++d) pc[2 + lane + 32 * d] = acc[c][d];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < C * HD; idx += n_threads) {
    const uint c = idx / HD;
    const uint d = idx % HD;
    const uint t = t0 + c / G;
    if (t >= p.n_tokens) continue;
    const uint g = c % G;
    const ulong row = ulong(s) * p.n_tokens + t;
    float m_all = -INFINITY;
    for (uint i = 0; i < n_sg; ++i) m_all = max(m_all, part[(i * C + c) * PART]);
    float l_all = 0.0f, o = 0.0f;
    for (uint i = 0; i < n_sg; ++i) {
      threadgroup const float* pi = part + (i * C + c) * PART;
      // A SIMD-group whose keys all had weight 0 (it saw none of this row's,
      // or they all scored -inf) has m = -inf, l = 0 and acc = sum of 0 * V:
      // weight 0, never exp(-inf - -inf) = NaN (m_all is -inf too when no
      // SIMD-group saw a key). Branch-free, so the loads need not wait on it.
      const float w = pi[0] == -INFINITY ? 0.0f : exp(pi[0] - m_all);
      l_all += pi[1] * w;
      o += pi[2 + d] * w;
    }
    if (sp.n_splits == 1) {
      out[(row * p.n_q_heads + h_kv * G + g) * HD + d] = o / l_all;
    } else {
      // A split that saw no key (a causal row shorter than this chunk's
      // start) leaves m = -inf, l = 0, o = 0: weight zero in the combine.
      device float* pp = partials + (((row * p.n_kv_heads + h_kv) * sp.n_splits + split) * G + g) * PART;
      if (d == 0) {
        pp[0] = m_all;
        pp[1] = l_all;
      }
      pp[2 + d] = o;
    }
  }
}

/// Merges attention_fast's per-split partials: one thread per (row, query
/// head, dim).
template <uint HD, uint G>
kernel void attention_combine(device const float* partials [[buffer(0)]],
                              device float* out [[buffer(1)]],
                              constant AttentionParams& p [[buffer(2)]],
                              constant AttentionSplitParams& sp [[buffer(3)]],
                              uint3 gid [[thread_position_in_grid]]) {
  constexpr uint PART = HD + 2;
  const uint d = gid.x;
  const uint h = gid.y;
  const uint row = gid.z;
  if (d >= HD || h >= p.n_q_heads || row >= p.n_seqs * p.n_tokens) return;
  const uint h_kv = h / G;
  const uint g = h % G;
  device const float* base = partials + ((ulong(row) * p.n_kv_heads + h_kv) * sp.n_splits * G + g) * PART;
  float m_all = -INFINITY;
  for (uint s = 0; s < sp.n_splits; ++s) m_all = max(m_all, base[s * G * PART]);
  float l_all = 0.0f, o = 0.0f;
  for (uint s = 0; s < sp.n_splits; ++s) {
    device const float* ps = base + s * G * PART;
    // A split whose keys all had weight 0 (a causal row shorter than its
    // chunk's start, or keys all scoring -inf) has m = -inf and l = 0:
    // weight 0, never exp(-inf - -inf) = NaN when m_all is -inf too.
    const float w = ps[0] == -INFINITY ? 0.0f : exp(ps[0] - m_all);
    l_all += ps[1] * w;
    o += ps[2 + d] * w;
  }
  out[(ulong(row) * p.n_q_heads + h) * HD + d] = o / l_all;
}

#define MM_ATTN_VARIANT(HD, G, VB, R)                                                               \
  template [[host_name("attention_fast_hd" #HD "_g" #G "_vb" #VB "_r" #R)]] kernel void               \
  attention_fast<HD, G, VB, R>(device const float*, device const float*, device const float*,         \
                               device float*, constant AttentionParams&,                              \
                               constant AttentionSplitParams&, device float*, threadgroup float*,     \
                               uint3, uint, uint3, uint, uint, uint);

#define MM_ATTN_INSTANCE(HD, G)                                                                    \
  MM_ATTN_VARIANT(HD, G, 1, 1)                                                                     \
  MM_ATTN_VARIANT(HD, G, 4, 1)                                                                     \
  MM_ATTN_VARIANT(HD, G, 8, 1)                                                                     \
  MM_ATTN_VARIANT(HD, G, 8, 2)                                                                     \
  MM_ATTN_VARIANT(HD, G, 8, 4)                                                                     \
  template [[host_name("attention_combine_hd" #HD "_g" #G)]] kernel void attention_combine<HD, G>(  \
      device const float*, device float*, constant AttentionParams&, constant AttentionSplitParams&, \
      uint3);

#define MM_ATTN_ALL_G(HD) \
  MM_ATTN_INSTANCE(HD, 1) \
  MM_ATTN_INSTANCE(HD, 2) \
  MM_ATTN_INSTANCE(HD, 3) \
  MM_ATTN_INSTANCE(HD, 4) \
  MM_ATTN_INSTANCE(HD, 8)

MM_ATTN_ALL_G(32)
MM_ATTN_ALL_G(64)
MM_ATTN_ALL_G(128)
