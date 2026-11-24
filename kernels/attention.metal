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
//     K/V are read exactly once. Masked (future) keys get no weight.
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

template <uint HD, uint G, uint VB>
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
  constexpr uint DPL = HD / 32;  // output dims per lane
  constexpr uint PART = HD + 2;  // per (SIMD-group, head) partial: m, l, acc[HD]
  const uint n_threads = tg_size.x;
  const uint h_kv = tg.x;
  const uint row = tg.y;  // s * n_tokens + t
  const uint s = row / p.n_tokens;
  const uint t = row % p.n_tokens;
  const uint n_keys = p.start_pos + t + 1;
  const uint split = tg.z;
  const uint k_begin = split * sp.chunk;
  const uint k_end = min(n_keys, k_begin + sp.chunk);
  const uint kv_row = p.n_kv_heads * HD;
  device const float* kbase = k + ulong(s) * p.kv_seq_stride + h_kv * HD;
  device const float* vbase = v + ulong(s) * p.kv_seq_stride + h_kv * HD;

  threadgroup float* qs = shmem;               // [G][HD]
  threadgroup float* part = shmem + G * HD;    // [NSG][G][PART]
  for (uint idx = tid; idx < G * HD; idx += n_threads) {
    qs[idx] = q[(ulong(row) * p.n_q_heads + h_kv * G) * HD + idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m[G], l[G], acc[G][DPL];
  for (uint g = 0; g < G; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
    for (uint d = 0; d < DPL; ++d) acc[g][d] = 0.0f;
  }

  for (uint base = k_begin + sg * 32; base < k_end; base += n_sg * 32) {
    const uint j = base + lane;
    const bool valid = j < k_end;
    // Scores of this lane's key (an invalid lane reads key `base`, which is
    // always valid, and then ignores the result).
    device const float4* kj = (device const float4*)(kbase + ulong(valid ? j : base) * kv_row);
    // (Not force-unrolled: unrolling the 16-step d4 loop measured 2x slower
    // in prefill, from register pressure.)
    float sc[G];
    for (uint g = 0; g < G; ++g) sc[g] = 0.0f;
    for (uint d4 = 0; d4 < HD / 4; ++d4) {
      const float4 kv4 = kj[d4];
      for (uint g = 0; g < G; ++g) sc[g] += dot(kv4, ((threadgroup const float4*)(qs + g * HD))[d4]);
    }
    for (uint g = 0; g < G; ++g) {
      const float score = valid ? sc[g] * p.scale : -INFINITY;
      const float m_new = max(m[g], simd_max(score));  // finite: key `base` is valid
      const float correction = exp(m[g] - m_new);      // exp(-inf) = 0 on the first block
      const float pj = valid ? exp(score - m_new) : 0.0f;
      l[g] = l[g] * correction + simd_sum(pj);
      for (uint d = 0; d < DPL; ++d) acc[g][d] *= correction;
      m[g] = m_new;
      sc[g] = pj;
    }
    // V rows VB at a time: the VB loads are issued before the FMAs that need
    // them, so their latencies overlap instead of adding up (a key past the
    // block reads row `base`, which exists, and gets probability 0 from its
    // lane). Deep batches help a decode step, which has few SIMD-groups to
    // hide latency with; they cost registers, hence occupancy, in prefill.
    const uint n_block = min(32u, k_end - base);
    for (uint j0 = 0; j0 < n_block; j0 += VB) {
      float vv[VB][DPL];
#pragma clang loop unroll(full)
      for (uint u = 0; u < VB; ++u) {
        const uint jj = j0 + u < n_block ? j0 + u : 0;
        device const float* vj = vbase + ulong(base + jj) * kv_row;
#pragma clang loop unroll(full)
        for (uint d = 0; d < DPL; ++d) vv[u][d] = vj[lane + 32 * d];
      }
#pragma clang loop unroll(full)
      for (uint u = 0; u < VB; ++u) {
#pragma clang loop unroll(full)
        for (uint g = 0; g < G; ++g) {
          const float pg = simd_shuffle(sc[g], ushort(j0 + u));
#pragma clang loop unroll(full)
          for (uint d = 0; d < DPL; ++d) acc[g][d] = fma(pg, vv[u][d], acc[g][d]);
        }
      }
    }
  }

  // Combine the SIMD-groups' partials. A SIMD-group that saw no key has
  // m = -inf, l = 0 and contributes exp(-inf) = 0.
  for (uint g = 0; g < G; ++g) {
    threadgroup float* pg = part + (sg * G + g) * PART;
    if (lane == 0) {
      pg[0] = m[g];
      pg[1] = l[g];
    }
    for (uint d = 0; d < DPL; ++d) pg[2 + lane + 32 * d] = acc[g][d];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < G * HD; idx += n_threads) {
    const uint g = idx / HD;
    const uint d = idx % HD;
    float m_all = -INFINITY;
    for (uint i = 0; i < n_sg; ++i) m_all = max(m_all, part[(i * G + g) * PART]);
    float l_all = 0.0f, o = 0.0f;
    for (uint i = 0; i < n_sg; ++i) {
      threadgroup const float* pi = part + (i * G + g) * PART;
      // m_all is -inf only for a split with no keys at all; avoid -inf - -inf.
      const float w = m_all == -INFINITY ? 0.0f : exp(pi[0] - m_all);
      l_all += pi[1] * w;
      o += pi[2 + d] * w;
    }
    if (sp.n_splits == 1) {
      out[(ulong(row) * p.n_q_heads + h_kv * G + g) * HD + d] = o / l_all;
    } else {
      // A split that saw no key (a causal row shorter than this chunk's
      // start) leaves m = -inf, l = 0, o = 0: weight zero in the combine.
      device float* pp = partials + (((ulong(row) * p.n_kv_heads + h_kv) * sp.n_splits + split) * G + g) * PART;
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
    const float w = exp(ps[0] - m_all);
    l_all += ps[1] * w;
    o += ps[2 + d] * w;
  }
  out[(ulong(row) * p.n_q_heads + h) * HD + d] = o / l_all;
}

#define MM_ATTN_VARIANT(HD, G, VB)                                                                  \
  template [[host_name("attention_fast_hd" #HD "_g" #G "_vb" #VB)]] kernel void                       \
  attention_fast<HD, G, VB>(device const float*, device const float*, device const float*,            \
                            device float*, constant AttentionParams&, constant AttentionSplitParams&, \
                            device float*, threadgroup float*, uint3, uint, uint3, uint, uint, uint);

#define MM_ATTN_INSTANCE(HD, G)                                                                    \
  MM_ATTN_VARIANT(HD, G, 1)                                                                        \
  MM_ATTN_VARIANT(HD, G, 4)                                                                        \
  MM_ATTN_VARIANT(HD, G, 8)                                                                        \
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
