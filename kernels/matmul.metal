// minillm-metal — matmul.metal: out [m, n] = x [m, k] · w [n, k]ᵀ for larger m.
//
// The prefill-shaped matmul, tiled for the SIMD-group matrix unit:
//
//   * A threadgroup of 4 SIMD-groups (128 threads) owns a BM x BN output
//     tile. The SIMD-groups form a 2 x 2 grid; each accumulates a
//     (BM/2) x (BN/2) quadrant as 8x8 simdgroup_float8x8 fragments held in
//     registers for the whole k loop.
//   * k advances 32 at a time. Per step the threadgroup cooperatively stages
//     the x tile [BM, 32] and the weight tile [BN, 32] in threadgroup memory,
//     with 16-byte vector loads. The weight is dequantized on the way in
//     (BF16 widened by a shift, Q8_0 multiplied by its block scale: one Q8_0
//     block is exactly one 32-wide k step), so the MMA always runs in fp32 —
//     minillm's compute contract — and each weight byte is read from device
//     memory once per BM rows of x.
//   * Rows are padded by 4 floats in threadgroup memory to spread them over
//     banks.
//   * The fragments are staged back through threadgroup memory and written
//     with bounds checks, which also makes the residual epilogue
//     (out = res + x·wᵀ, res may alias out) free.
//
// Requires k % 32 == 0; the launcher uses the naive kernel otherwise.

constant constexpr uint kTileK = 32;
constant constexpr uint kTileStride = kTileK + 4;  // padded row, floats
constant constexpr uint kMmaThreads = 128;

/// x rows [m0, m0 + BM), columns [kb, kb + 32) -> As[BM][kTileStride]; rows
/// past m read as zero.
template <uint BM>
inline void stage_x(device const float* x, threadgroup float* As, uint m0, uint kb,
                    constant MatmulParams& p, uint tid) {
  for (uint idx = tid; idx < BM * (kTileK / 4); idx += kMmaThreads) {
    const uint r = idx / (kTileK / 4);
    const uint c4 = idx % (kTileK / 4);
    const uint row = m0 + r;
    const float4 v = row < p.m ? ((device const float4*)(x + ulong(row) * p.k + kb))[c4] : float4(0.0f);
    ((threadgroup float4*)(As + r * kTileStride))[c4] = v;
  }
}

/// Weight rows [n0, n0 + BN), columns [kb, kb + 32), dequantized to float ->
/// Bs[BN][kTileStride]; rows past n read as zero.
template <uint BN>
inline void stage_w(device const float* w, threadgroup float* Bs, uint n0, uint kb,
                    constant MatmulParams& p, uint tid) {
  for (uint idx = tid; idx < BN * (kTileK / 4); idx += kMmaThreads) {
    const uint r = idx / (kTileK / 4);
    const uint c4 = idx % (kTileK / 4);
    const uint row = n0 + r;
    const float4 v = row < p.n ? ((device const float4*)(w + ulong(row) * p.k + kb))[c4] : float4(0.0f);
    ((threadgroup float4*)(Bs + r * kTileStride))[c4] = v;
  }
}
template <uint BN>
inline void stage_w(device const ushort* w, threadgroup float* Bs, uint n0, uint kb,
                    constant MatmulParams& p, uint tid) {
  for (uint idx = tid; idx < BN * (kTileK / 4); idx += kMmaThreads) {
    const uint r = idx / (kTileK / 4);
    const uint c4 = idx % (kTileK / 4);
    const uint row = n0 + r;
    const float4 v = row < p.n
                         ? bf16x4_to_float4(((device const ushort4*)(w + ulong(row) * p.k + kb))[c4])
                         : float4(0.0f);
    ((threadgroup float4*)(Bs + r * kTileStride))[c4] = v;
  }
}
template <uint BN>
inline void stage_w(device const block_q8_0* w, threadgroup float* Bs, uint n0, uint kb,
                    constant MatmulParams& p, uint tid) {
  // One block per row per step; each thread expands a quarter block (8 values).
  for (uint idx = tid; idx < BN * 4; idx += kMmaThreads) {
    const uint r = idx / 4;
    const uint quarter = idx % 4;
    const uint row = n0 + r;
    float4 lo = float4(0.0f), hi = float4(0.0f);
    if (row < p.n) {
      device const block_q8_0& b = w[ulong(row) * (p.k / QK8_0) + kb / QK8_0];
      device const packed_char4* q = (device const packed_char4*)(b.qs + 8 * quarter);
      const float d = float(b.d);
      lo = float4(char4(q[0])) * d;
      hi = float4(char4(q[1])) * d;
    }
    threadgroup float4* dst = (threadgroup float4*)(Bs + r * kTileStride + 8 * quarter);
    dst[0] = lo;
    dst[1] = hi;
  }
}

template <typename W, uint BM, uint BN, bool ADD>
inline void matmul_mma_body(device const float* x, device const W* w, device float* out,
                            constant MatmulParams& p, device const float* res, threadgroup float* shmem,
                            uint2 tg, uint tid, uint sg) {
  constexpr uint FM = BM / 16;  // fragments per SIMD-group along m
  constexpr uint FN = BN / 16;  // ... and along n
  threadgroup float* As = shmem;
  threadgroup float* Bs = shmem + BM * kTileStride;
  const uint m0 = tg.y * BM;
  const uint n0 = tg.x * BN;
  const uint sm = sg / 2;  // this SIMD-group's quadrant
  const uint sn = sg % 2;

  // Every loop over the fragment arrays is fully unrolled: an array of
  // simdgroup matrices indexed by a runtime value lives in memory, not
  // registers (measured: the 64x64 tile ran 4x slower without the pragmas).
  simdgroup_float8x8 acc[FM][FN];
#pragma clang loop unroll(full)
  for (uint i = 0; i < FM; ++i)
#pragma clang loop unroll(full)
    for (uint j = 0; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0; kb < p.k; kb += kTileK) {
    stage_x<BM>(x, As, m0, kb, p, tid);
    stage_w<BN>(w, Bs, n0, kb, p, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (uint kk = 0; kk < kTileK; kk += 8) {
      simdgroup_float8x8 a[FM];
      simdgroup_float8x8 b[FN];
#pragma clang loop unroll(full)
      for (uint i = 0; i < FM; ++i) simdgroup_load(a[i], As + (sm * (BM / 2) + i * 8) * kTileStride + kk, kTileStride);
      // b[p][j] = w[j][p]: load the weight tile transposed.
#pragma clang loop unroll(full)
      for (uint j = 0; j < FN; ++j)
        simdgroup_load(b[j], Bs + (sn * (BN / 2) + j * 8) * kTileStride + kk, kTileStride, ulong2(0, 0), true);
#pragma clang loop unroll(full)
      for (uint i = 0; i < FM; ++i)
#pragma clang loop unroll(full)
        for (uint j = 0; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Stage the tile (BM * BN floats fit in the A and B tiles' memory), then
  // write it with bounds checks.
  threadgroup float* Cs = shmem;
#pragma clang loop unroll(full)
  for (uint i = 0; i < FM; ++i)
#pragma clang loop unroll(full)
    for (uint j = 0; j < FN; ++j)
      simdgroup_store(acc[i][j], Cs + (sm * (BM / 2) + i * 8) * BN + sn * (BN / 2) + j * 8, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < BM * BN; idx += kMmaThreads) {
    const uint i = m0 + idx / BN;
    const uint j = n0 + idx % BN;
    if (i < p.m && j < p.n) {
      const ulong o = ulong(i) * p.n + j;
      out[o] = ADD ? res[o] + Cs[idx] : Cs[idx];
    }
  }
}

template <typename W, uint BM, uint BN>
kernel void matmul_mma(device const float* x [[buffer(0)]],
                       device const W* w [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant MatmulParams& p [[buffer(3)]],
                       threadgroup float* shmem [[threadgroup(0)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  matmul_mma_body<W, BM, BN, false>(x, w, out, p, nullptr, shmem, tg, tid, sg);
}

template <typename W, uint BM, uint BN>
kernel void matmul_mma_add(device const float* x [[buffer(0)]],
                           device const W* w [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant MatmulParams& p [[buffer(3)]],
                           device const float* res [[buffer(4)]],
                           threadgroup float* shmem [[threadgroup(0)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  matmul_mma_body<W, BM, BN, true>(x, w, out, p, res, shmem, tg, tid, sg);
}

#define MM_MMA_INSTANCES(W, WNAME, BM, BN)                                                          \
  template [[host_name("matmul_mma_" WNAME "_" #BM "x" #BN)]] kernel void matmul_mma<W, BM, BN>(    \
      device const float*, device const W*, device float*, constant MatmulParams&,                  \
      threadgroup float*, uint2, uint, uint);                                                       \
  template [[host_name("matmul_mma_add_" WNAME "_" #BM "x" #BN)]] kernel void                       \
  matmul_mma_add<W, BM, BN>(device const float*, device const W*, device float*,                    \
                            constant MatmulParams&, device const float*, threadgroup float*, uint2, \
                            uint, uint);

#define MM_MMA_ALL_TILES(W, WNAME)     \
  MM_MMA_INSTANCES(W, WNAME, 32, 32)   \
  MM_MMA_INSTANCES(W, WNAME, 64, 32)   \
  MM_MMA_INSTANCES(W, WNAME, 64, 64)

MM_MMA_ALL_TILES(float, "f32")
MM_MMA_ALL_TILES(ushort, "bf16")
MM_MMA_ALL_TILES(block_q8_0, "q8_0")
