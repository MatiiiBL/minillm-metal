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
//     at the end. A decode step (one query row) is otherwise only
//     n_kv_heads threadgroups of work.
//
// Instantiated for head_dim 32, 64, 128 and G in {1, 2, 3, 4, 8}; anything
// else uses the naive kernel.

template <uint HD, uint G>
kernel void attention_fast(device const float* q [[buffer(0)]],
                           device const float* k [[buffer(1)]],
                           device const float* v [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant AttentionParams& p [[buffer(4)]],
                           threadgroup float* shmem [[threadgroup(0)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 tg_size [[threads_per_threadgroup]],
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

  for (uint base = sg * 32; base < n_keys; base += n_sg * 32) {
    const uint j = base + lane;
    const bool valid = j < n_keys;
    // Scores of this lane's key (an invalid lane reads key `base`, which is
    // always valid, and then ignores the result).
    device const float4* kj = (device const float4*)(kbase + ulong(valid ? j : base) * kv_row);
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
    const uint n_block = min(32u, n_keys - base);
    for (uint jj = 0; jj < n_block; ++jj) {
      device const float* vj = vbase + ulong(base + jj) * kv_row;
      float vv[DPL];
      for (uint d = 0; d < DPL; ++d) vv[d] = vj[lane + 32 * d];
      for (uint g = 0; g < G; ++g) {
        const float pg = simd_shuffle(sc[g], ushort(jj));
        for (uint d = 0; d < DPL; ++d) acc[g][d] = fma(pg, vv[d], acc[g][d]);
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
      const float w = exp(pi[0] - m_all);
      l_all += pi[1] * w;
      o += pi[2 + d] * w;
    }
    out[(ulong(row) * p.n_q_heads + h_kv * G + g) * HD + d] = o / l_all;
  }
}

#define MM_ATTN_INSTANCE(HD, G)                                                                  \
  template [[host_name("attention_fast_hd" #HD "_g" #G)]] kernel void attention_fast<HD, G>(      \
      device const float*, device const float*, device const float*, device float*,              \
      constant AttentionParams&, threadgroup float*, uint2, uint, uint2, uint, uint, uint);

#define MM_ATTN_ALL_G(HD) \
  MM_ATTN_INSTANCE(HD, 1) \
  MM_ATTN_INSTANCE(HD, 2) \
  MM_ATTN_INSTANCE(HD, 3) \
  MM_ATTN_INSTANCE(HD, 4) \
  MM_ATTN_INSTANCE(HD, 8)

MM_ATTN_ALL_G(32)
MM_ATTN_ALL_G(64)
MM_ATTN_ALL_G(128)
