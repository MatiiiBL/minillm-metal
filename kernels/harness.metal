// minillm-metal — harness.metal
//
// The smallest kernel that proves the pipeline works end to end: embedded
// source -> run-time compilation -> dispatch -> result in shared memory.

kernel void harness_axpy(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         constant float& a [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
  if (i < n) y[i] = fma(a, x[i], y[i]);
}
