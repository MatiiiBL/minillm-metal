// minillm-metal — rope.metal: the fast RoPE kernel.
//
// One thread per rotation pair (i, i + head_dim/2) instead of one per head,
// and q and k in a single dispatch: heads [0, n_q_heads) are q's, the rest
// k's. Same arithmetic as the reference: angle = float(pos) * inv_freq[i] in
// float (inv_freq from the host, computed exactly as minillm does), precise
// cos and sin.

kernel void rope_fast(device float* q [[buffer(0)]],
                      device float* k [[buffer(1)]],
                      device const int* positions [[buffer(2)]],
                      constant float* inv_freq [[buffer(3)]],
                      constant RopeFastParams& p [[buffer(4)]],
                      uint3 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;  // pair index in [0, head_dim / 2)
  const uint h = gid.y;  // head in [0, n_q_heads + n_k_heads)
  const uint t = gid.z;  // token
  const uint half_dim = p.head_dim / 2;
  if (i >= half_dim || t >= p.n_tokens || h >= p.n_q_heads + p.n_k_heads) return;
  device float* head = h < p.n_q_heads
                           ? q + (ulong(t) * p.n_q_heads + h) * p.head_dim
                           : k + (ulong(t) * p.n_k_heads + (h - p.n_q_heads)) * p.head_dim;
  const float angle = float(positions[t]) * inv_freq[i];
  const float c = cos(angle);
  const float s = sin(angle);
  const float lo = head[i];
  const float hi = head[i + half_dim];
  head[i] = lo * c - hi * s;
  head[i + half_dim] = hi * c + lo * s;
}
