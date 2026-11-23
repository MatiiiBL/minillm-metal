// minillm-metal — naive.metal
//
// The naive kernels: one thread per output element (or per row), the same
// loops in the same order as minillm's scalar reference (src/ops_ref/). No
// threadgroup memory, no SIMD-group cooperation, no vector loads. They exist
// to be obviously right, and to be the baseline the optimized kernels are
// measured against.

// ---- matmul: out[i, j] = sum_p x[i, p] * w[j, p]; one thread per output ----

template <typename W>
kernel void matmul_naive(device const float* x [[buffer(0)]],
                         device const W* w [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant MatmulParams& p [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x;
  const uint i = gid.y;
  if (i >= p.m || j >= p.n) return;
  device const float* xi = x + ulong(i) * p.k;
  float acc = 0.0f;
  for (uint c = 0; c < p.k; ++c) acc += xi[c] * weight_at(w, j, c, p.k);
  out[ulong(i) * p.n + j] = acc;
}

template [[host_name("matmul_naive_f32")]] kernel void matmul_naive<float>(
    device const float*, device const float*, device float*, constant MatmulParams&, uint2);
template [[host_name("matmul_naive_bf16")]] kernel void matmul_naive<ushort>(
    device const float*, device const ushort*, device float*, constant MatmulParams&, uint2);
template [[host_name("matmul_naive_q8_0")]] kernel void matmul_naive<block_q8_0>(
    device const float*, device const block_q8_0*, device float*, constant MatmulParams&, uint2);

// ---- rmsnorm: one thread per row --------------------------------------------

kernel void rmsnorm_naive(device const float* x [[buffer(0)]],
                          device const float* weight [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant RmsnormParams& p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
  if (i >= p.m) return;
  device const float* xi = x + ulong(i) * p.k;
  device float* oi = out + ulong(i) * p.k;
  float sum_sq = 0.0f;
  for (uint j = 0; j < p.k; ++j) sum_sq += xi[j] * xi[j];
  const float inv_rms = 1.0f / sqrt(sum_sq / float(p.k) + p.eps);
  for (uint j = 0; j < p.k; ++j) oi[j] = xi[j] * inv_rms * weight[j];
}

// ---- softmax, in place: one thread per row -----------------------------------

kernel void softmax_naive(device float* x [[buffer(0)]],
                          constant SoftmaxParams& p [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
  if (i >= p.m || p.n == 0) return;
  device float* row = x + ulong(i) * p.n;
  float max_v = row[0];
  for (uint j = 1; j < p.n; ++j) max_v = max(max_v, row[j]);
  float sum = 0.0f;
  for (uint j = 0; j < p.n; ++j) {
    row[j] = exp(row[j] - max_v);
    sum += row[j];
  }
  for (uint j = 0; j < p.n; ++j) row[j] /= sum;
}

// ---- rope, in place: one thread per (token, head) ---------------------------

kernel void rope_naive(device float* x [[buffer(0)]],
                       device const int* positions [[buffer(1)]],
                       constant float* inv_freq [[buffer(2)]],
                       constant RopeParams& p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
  const uint h = gid.x;
  const uint t = gid.y;
  if (t >= p.n_tokens || h >= p.n_heads) return;
  const uint half_dim = p.head_dim / 2;
  device float* head = x + (ulong(t) * p.n_heads + h) * p.head_dim;
  const float pos = float(positions[t]);
  for (uint i = 0; i < half_dim; ++i) {
    const float angle = pos * inv_freq[i];
    const float c = cos(angle);
    const float s = sin(angle);
    const float lo = head[i];
    const float hi = head[i + half_dim];
    head[i] = lo * c - hi * s;
    head[i + half_dim] = hi * c + lo * s;
  }
}

// ---- attention: one thread per (query row, head) ------------------------------
//
// No scratch array for the scores, so three passes over the keys, each
// recomputing the dot products: the max, the softmax denominator, then the
// weighted sum of V accumulated straight into out. As slow as it sounds.

kernel void attention_naive(device const float* q [[buffer(0)]],
                            device const float* k [[buffer(1)]],
                            device const float* v [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant AttentionParams& p [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
  const uint h = gid.x;
  const uint row = gid.y;  // s * n_tokens + t
  if (h >= p.n_q_heads || row >= p.n_seqs * p.n_tokens) return;
  const uint s = row / p.n_tokens;
  const uint t = row % p.n_tokens;
  const uint h_kv = h / (p.n_q_heads / p.n_kv_heads);
  const uint n_keys = p.start_pos + t + 1;
  const uint kv_row = p.n_kv_heads * p.head_dim;
  device const float* qh = q + (ulong(row) * p.n_q_heads + h) * p.head_dim;
  device const float* ks = k + ulong(s) * p.kv_seq_stride + h_kv * p.head_dim;
  device const float* vs = v + ulong(s) * p.kv_seq_stride + h_kv * p.head_dim;
  device float* oh = out + (ulong(row) * p.n_q_heads + h) * p.head_dim;

  float max_v = -INFINITY;
  for (uint j = 0; j < n_keys; ++j) {
    float dot = 0.0f;
    for (uint d = 0; d < p.head_dim; ++d) dot += qh[d] * ks[ulong(j) * kv_row + d];
    max_v = max(max_v, dot * p.scale);
  }
  float sum = 0.0f;
  for (uint j = 0; j < n_keys; ++j) {
    float dot = 0.0f;
    for (uint d = 0; d < p.head_dim; ++d) dot += qh[d] * ks[ulong(j) * kv_row + d];
    sum += exp(dot * p.scale - max_v);
  }
  for (uint d = 0; d < p.head_dim; ++d) oh[d] = 0.0f;
  for (uint j = 0; j < n_keys; ++j) {
    float dot = 0.0f;
    for (uint d = 0; d < p.head_dim; ++d) dot += qh[d] * ks[ulong(j) * kv_row + d];
    const float weight = exp(dot * p.scale - max_v) / sum;
    for (uint d = 0; d < p.head_dim; ++d) oh[d] += weight * vs[ulong(j) * kv_row + d];
  }
}

// ---- elementwise: one thread per element -------------------------------------

kernel void silu_mul_naive(device const float* gate [[buffer(0)]],
                           device const float* up [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant ElementwiseParams& p [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  const float g = gate[i];
  out[i] = g / (1.0f + exp(-g)) * up[i];
}

kernel void add_naive(device const float* a [[buffer(0)]],
                      device const float* b [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant ElementwiseParams& p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
  if (i >= p.n) return;
  out[i] = a[i] + b[i];
}

// ---- embedding: one thread per output element ---------------------------------

template <typename W>
kernel void embedding_naive(device const W* table [[buffer(0)]],
                            device const int* ids [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant EmbeddingParams& p [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x;
  const uint t = gid.y;
  if (t >= p.n_tokens || j >= p.hidden) return;
  out[ulong(t) * p.hidden + j] = weight_at(table, uint(ids[t]), j, p.hidden);
}

template [[host_name("embedding_naive_f32")]] kernel void embedding_naive<float>(
    device const float*, device const int*, device float*, constant EmbeddingParams&, uint2);
template [[host_name("embedding_naive_bf16")]] kernel void embedding_naive<ushort>(
    device const ushort*, device const int*, device float*, constant EmbeddingParams&, uint2);
template [[host_name("embedding_naive_q8_0")]] kernel void embedding_naive<block_q8_0>(
    device const block_q8_0*, device const int*, device float*, constant EmbeddingParams&, uint2);
