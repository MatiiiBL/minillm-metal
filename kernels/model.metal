// minillm-metal — model.metal: kernels that exist only for the forward pass.

/// RoPE on q and k and the KV-cache write, in one dispatch, straight out of
/// the fused QKV projection. One thread per (rotation pair i, head h, row):
/// heads [0, hq) are q's, [hq, hq + hk) k's, [hq + hk, hq + 2 hk) v's
/// (copied, not rotated). Same arithmetic as rope_fast.
kernel void rope_store_kv(device const float* qkv [[buffer(0)]],
                          device float* q_out [[buffer(1)]],
                          device float* k_cache [[buffer(2)]],
                          device float* v_cache [[buffer(3)]],
                          constant float* inv_freq [[buffer(4)]],
                          constant RopeStoreParams& p [[buffer(5)]],
                          uint3 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  const uint h = gid.y;
  const uint row = gid.z;
  const uint half_dim = p.head_dim / 2;
  if (i >= half_dim || h >= p.n_q_heads + 2 * p.n_kv_heads || row >= p.n_seqs * p.n_tokens) return;
  const uint s = row / p.n_tokens;
  const uint pos = p.start_pos + row % p.n_tokens;
  device const float* src = qkv + ulong(row) * p.qkv_stride + h * p.head_dim;
  const float lo = src[i];
  const float hi = src[i + half_dim];
  const uint kv_dim = p.n_kv_heads * p.head_dim;
  const ulong cache_row = (ulong(s) * p.max_seq + pos) * kv_dim;
  if (h >= p.n_q_heads + p.n_kv_heads) {  // v: copy
    device float* dst = v_cache + cache_row + (h - p.n_q_heads - p.n_kv_heads) * p.head_dim;
    dst[i] = lo;
    dst[i + half_dim] = hi;
    return;
  }
  device float* dst = h < p.n_q_heads ? q_out + (ulong(row) * p.n_q_heads + h) * p.head_dim
                                      : k_cache + cache_row + (h - p.n_q_heads) * p.head_dim;
  const float angle = float(pos) * inv_freq[i];
  const float c = cos(angle);
  const float sn = sin(angle);
  dst[i] = lo * c - hi * sn;
  dst[i + half_dim] = hi * c + lo * sn;
}

kernel void gather_rows(device const float* x [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant GatherRowsParams& p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint r = gid.y;
  if (c >= p.width || r >= p.rows) return;
  out[ulong(r) * p.width + c] = x[(ulong(r) * p.stride + p.offset) * p.width + c];
}
