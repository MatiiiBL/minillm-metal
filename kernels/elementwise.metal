// minillm-metal — elementwise.metal: the fast elementwise kernels.
//
// Memory-bound by construction, so the only lever is the access pattern:
// each thread moves four consecutive floats with one 16-byte load or store
// (float4) instead of one 4-byte access. A tail of n % 4 elements is handled
// by the last thread with scalar accesses.

kernel void add_fast(device const float* a [[buffer(0)]],
                     device const float* b [[buffer(1)]],
                     device float* out [[buffer(2)]],
                     constant ElementwiseParams& p [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
  const uint base = i * 4;
  if (base + 4 <= p.n) {
    ((device float4*)out)[i] = ((device const float4*)a)[i] + ((device const float4*)b)[i];
  } else {
    for (uint j = base; j < p.n; ++j) out[j] = a[j] + b[j];
  }
}

inline float silu_times(float g, float u) { return g / (1.0f + exp(-g)) * u; }

kernel void silu_mul_fast(device const float* gate [[buffer(0)]],
                          device const float* up [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant ElementwiseParams& p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
  const uint base = i * 4;
  if (base + 4 <= p.n) {
    const float4 g = ((device const float4*)gate)[i];
    const float4 u = ((device const float4*)up)[i];
    ((device float4*)out)[i] = g / (1.0f + exp(-g)) * u;
  } else {
    for (uint j = base; j < p.n; ++j) out[j] = silu_times(gate[j], up[j]);
  }
}

// Embedding: one thread per four output elements of one token. hidden must
// be a multiple of 4 (the launcher falls back to the naive kernel otherwise);
// a Q8_0 group of four never straddles a block, since 32 is a multiple of 4.

inline float4 row4(device const float* t, uint row, uint c4, uint hidden) {
  return ((device const float4*)(t + ulong(row) * hidden))[c4];
}
inline float4 row4(device const ushort* t, uint row, uint c4, uint hidden) {
  return bf16x4_to_float4(((device const ushort4*)(t + ulong(row) * hidden))[c4]);
}
inline float4 row4(device const block_q8_0* t, uint row, uint c4, uint hidden) {
  device const block_q8_0& b = t[ulong(row) * (hidden / QK8_0) + (c4 * 4) / QK8_0];
  const uint o = (c4 * 4) % QK8_0;
  return float4(b.qs[o], b.qs[o + 1], b.qs[o + 2], b.qs[o + 3]) * float(b.d);
}

template <typename W>
kernel void embedding_fast(device const W* table [[buffer(0)]],
                           device const int* ids [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant EmbeddingParams& p [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const uint c4 = gid.x;
  const uint t = gid.y;
  if (t >= p.n_tokens || c4 * 4 >= p.hidden) return;
  ((device float4*)(out + ulong(t) * p.hidden))[c4] = row4(table, uint(ids[t]), c4, p.hidden);
}

template [[host_name("embedding_fast_f32")]] kernel void embedding_fast<float>(
    device const float*, device const int*, device float*, constant EmbeddingParams&, uint2);
template [[host_name("embedding_fast_bf16")]] kernel void embedding_fast<ushort>(
    device const ushort*, device const int*, device float*, constant EmbeddingParams&, uint2);
template [[host_name("embedding_fast_q8_0")]] kernel void embedding_fast<block_q8_0>(
    device const block_q8_0*, device const int*, device float*, constant EmbeddingParams&, uint2);
