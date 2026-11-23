// minillm-metal — norm.metal: the fast row reductions, RMSNorm and softmax.
//
// One threadgroup per row instead of one thread per row: the row is read
// with coalesced, strided loads by every thread, each thread reduces its
// share, SIMD-groups reduce with simd_sum / simd_max (no threadgroup memory),
// and the per-SIMD-group partials meet in a 32-entry threadgroup array.

constant constexpr uint kMaxSimdgroups = 32;  // 1024 threads / 32 lanes

/// Sum over the whole threadgroup; every thread gets the result.
inline float threadgroup_sum(float v, threadgroup float* scratch, uint sg, uint lane, uint n_sg) {
  v = simd_sum(v);
  if (lane == 0) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = lane < n_sg ? scratch[lane] : 0.0f;
  total = simd_sum(total);
  threadgroup_barrier(mem_flags::mem_threadgroup);  // scratch is reused next
  return total;
}

inline float threadgroup_max(float v, threadgroup float* scratch, uint sg, uint lane, uint n_sg) {
  v = simd_max(v);
  if (lane == 0) scratch[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = lane < n_sg ? scratch[lane] : -INFINITY;
  total = simd_max(total);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

/// RMSNorm, one threadgroup per row. With k % 4 == 0 (VEC4) each thread
/// moves float4s. out may alias x: every element is read before the barrier
/// inside threadgroup_sum and written after it.
template <bool VEC4>
kernel void rmsnorm_fast(device const float* x [[buffer(0)]],
                         device const float* weight [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant RmsnormParams& p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint n_threads [[threads_per_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float scratch[kMaxSimdgroups];
  device const float* xr = x + ulong(row) * p.k;
  device float* outr = out + ulong(row) * p.k;
  float sum_sq = 0.0f;
  if (VEC4) {
    for (uint c = tid; c < p.k / 4; c += n_threads) {
      const float4 v = ((device const float4*)xr)[c];
      sum_sq += dot(v, v);
    }
  } else {
    for (uint c = tid; c < p.k; c += n_threads) sum_sq += xr[c] * xr[c];
  }
  sum_sq = threadgroup_sum(sum_sq, scratch, sg, lane, n_sg);
  const float inv_rms = 1.0f / sqrt(sum_sq / float(p.k) + p.eps);
  if (VEC4) {
    for (uint c = tid; c < p.k / 4; c += n_threads) {
      ((device float4*)outr)[c] = ((device const float4*)xr)[c] * inv_rms * ((device const float4*)weight)[c];
    }
  } else {
    for (uint c = tid; c < p.k; c += n_threads) outr[c] = xr[c] * inv_rms * weight[c];
  }
}

template [[host_name("rmsnorm_fast")]] kernel void rmsnorm_fast<false>(
    device const float*, device const float*, device float*, constant RmsnormParams&, uint, uint,
    uint, uint, uint, uint);
template [[host_name("rmsnorm_fast_vec4")]] kernel void rmsnorm_fast<true>(
    device const float*, device const float*, device float*, constant RmsnormParams&, uint, uint,
    uint, uint, uint, uint);

/// Softmax in place, one threadgroup per row: max, then exp and its sum
/// (writing exp(x - max) back), then the scale.
kernel void softmax_fast(device float* x [[buffer(0)]],
                         constant SoftmaxParams& p [[buffer(1)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint n_threads [[threads_per_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint n_sg [[simdgroups_per_threadgroup]]) {
  threadgroup float scratch[kMaxSimdgroups];
  device float* xr = x + ulong(row) * p.n;
  float m = -INFINITY;
  for (uint c = tid; c < p.n; c += n_threads) m = max(m, xr[c]);
  m = threadgroup_max(m, scratch, sg, lane, n_sg);
  float sum = 0.0f;
  for (uint c = tid; c < p.n; c += n_threads) {
    const float e = exp(xr[c] - m);
    xr[c] = e;
    sum += e;
  }
  sum = threadgroup_sum(sum, scratch, sg, lane, n_sg);
  const float inv = 1.0f / sum;
  for (uint c = tid; c < p.n; c += n_threads) xr[c] *= inv;
}
