// minillm-metal — matvec.metal: out [m, n] = x [m, k] · w [n, k]ᵀ for small m.
//
// The decode-shaped matmul: m (tokens, or sequences in a batch) is 1 to 8,
// so every weight is used m times at most and the kernel is bound by how
// fast it can stream w. Design:
//
//   * One SIMD-group computes R = 4 consecutive output columns (rows of w)
//     for NM rows of x. Each of its 32 lanes walks the k dimension in chunks
//     of 8 elements (lane, lane + 32, ...), so a SIMD-group's loads of one w
//     row are contiguous and fully coalesced: 32 lanes x 8 elements.
//   * Each 8-element chunk is one vector load per lane: two float4 (F32,
//     32 bytes), two ushort4 widened by a shift (BF16, 16 bytes), or two
//     packed_char4 times the block scale (Q8_0, 8 bytes + the shared 2-byte
//     scale). Dequantization happens in registers, never in memory.
//   * x chunks are loaded once per chunk and reused across the R rows; each
//     w chunk is reused across the NM rows of x.
//   * Partial dot products are reduced across the SIMD-group with simd_sum:
//     no threadgroup memory, no barriers.
//
// Epilogues fuse the op that follows each matmul in the forward pass:
//   matvec_fast_*    out = x·wᵀ
//   matvec_add_*     out = res + x·wᵀ        (residual; res may alias out)
//   matvec_swiglu_*  out = silu(x·wᵀ) * (x·w2ᵀ)   (gate and up in one pass)
//
// Requires k % 8 == 0 (the launcher falls back to the naive kernel
// otherwise; Q8_0 always qualifies, k being a multiple of 32).

constant constexpr uint kMatvecRows = 4;  // R: output columns per SIMD-group

/// Elements [8c, 8c + 8) of row `row` of a [rows, k] weight, as two float4.
inline void load8(device const float* w, uint row, uint c, uint k, thread float4& lo, thread float4& hi) {
  device const float4* p = (device const float4*)(w + ulong(row) * k) + 2 * c;
  lo = p[0];
  hi = p[1];
}
inline void load8(device const ushort* w, uint row, uint c, uint k, thread float4& lo, thread float4& hi) {
  device const ushort4* p = (device const ushort4*)(w + ulong(row) * k) + 2 * c;
  lo = bf16x4_to_float4(p[0]);
  hi = bf16x4_to_float4(p[1]);
}
inline void load8(device const block_q8_0* w, uint row, uint c, uint k, thread float4& lo, thread float4& hi) {
  device const block_q8_0& b = w[ulong(row) * (k / QK8_0) + c / 4];
  device const packed_char4* q = (device const packed_char4*)(b.qs + 8 * (c % 4));
  const float d = float(b.d);
  lo = float4(char4(q[0])) * d;
  hi = float4(char4(q[1])) * d;
}

/// acc[i][r] = dot(x row m0 + i, w row row0 + r), reduced across the SIMD-group
/// (every lane holds the result). Rows past m or n are clamped to the last
/// valid one; their results are computed and discarded.
template <typename W, int NM>
inline void matvec_core(device const float* x, device const W* w, constant MatmulParams& p,
                        uint row0, uint m0, uint lane, thread float (&acc)[NM][kMatvecRows]) {
  // Loops over the register arrays are fully unrolled so the arrays stay in
  // registers (see the note in matmul.metal).
#pragma clang loop unroll(full)
  for (int i = 0; i < NM; ++i)
#pragma clang loop unroll(full)
    for (uint r = 0; r < kMatvecRows; ++r) acc[i][r] = 0.0f;
  uint rows[kMatvecRows];
#pragma clang loop unroll(full)
  for (uint r = 0; r < kMatvecRows; ++r) rows[r] = min(row0 + r, p.n - 1);
  uint xs[NM];
#pragma clang loop unroll(full)
  for (int i = 0; i < NM; ++i) xs[i] = min(m0 + uint(i), p.m - 1);

  const uint n_chunks = p.k / 8;
  for (uint c = lane; c < n_chunks; c += 32) {
    float4 xl[NM], xh[NM];
#pragma clang loop unroll(full)
    for (int i = 0; i < NM; ++i) {
      device const float4* xp = (device const float4*)(x + ulong(xs[i]) * p.k) + 2 * c;
      xl[i] = xp[0];
      xh[i] = xp[1];
    }
#pragma clang loop unroll(full)
    for (uint r = 0; r < kMatvecRows; ++r) {
      float4 wl, wh;
      load8(w, rows[r], c, p.k, wl, wh);
#pragma clang loop unroll(full)
      for (int i = 0; i < NM; ++i) acc[i][r] += dot(xl[i], wl) + dot(xh[i], wh);
    }
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < NM; ++i)
#pragma clang loop unroll(full)
    for (uint r = 0; r < kMatvecRows; ++r) acc[i][r] = simd_sum(acc[i][r]);
}

// Grid: x = ceil(n / (4 * SIMD-groups per threadgroup)) threadgroups,
// y = ceil(m / NM). Lane r < R writes column row0 + r, so the stores of one
// SIMD-group are contiguous.

template <typename W, int NM>
kernel void matvec_fast(device const float* x [[buffer(0)]],
                        device const W* w [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant MatmulParams& p [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint n_sg [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (tg.x * n_sg + sg) * kMatvecRows;
  const uint m0 = tg.y * NM;
  if (row0 >= p.n) return;
  float acc[NM][kMatvecRows];
  matvec_core<W, NM>(x, w, p, row0, m0, lane, acc);
  for (int i = 0; i < NM; ++i) {
    for (uint r = 0; r < kMatvecRows; ++r) {
      if (lane == r && m0 + i < p.m && row0 + r < p.n) out[ulong(m0 + i) * p.n + row0 + r] = acc[i][r];
    }
  }
}

template <typename W, int NM>
kernel void matvec_add(device const float* x [[buffer(0)]],
                       device const W* w [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant MatmulParams& p [[buffer(3)]],
                       device const float* res [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint n_sg [[simdgroups_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (tg.x * n_sg + sg) * kMatvecRows;
  const uint m0 = tg.y * NM;
  if (row0 >= p.n) return;
  float acc[NM][kMatvecRows];
  matvec_core<W, NM>(x, w, p, row0, m0, lane, acc);
  for (int i = 0; i < NM; ++i) {
    for (uint r = 0; r < kMatvecRows; ++r) {
      if (lane == r && m0 + i < p.m && row0 + r < p.n) {
        const ulong o = ulong(m0 + i) * p.n + row0 + r;
        out[o] = res[o] + acc[i][r];
      }
    }
  }
}

template <typename W, int NM>
kernel void matvec_swiglu(device const float* x [[buffer(0)]],
                          device const W* w [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant MatmulParams& p [[buffer(3)]],
                          device const W* w2 [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint n_sg [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (tg.x * n_sg + sg) * kMatvecRows;
  const uint m0 = tg.y * NM;
  if (row0 >= p.n) return;
  float g[NM][kMatvecRows];
  float u[NM][kMatvecRows];
  matvec_core<W, NM>(x, w, p, row0, m0, lane, g);
  matvec_core<W, NM>(x, w2, p, row0, m0, lane, u);
  for (int i = 0; i < NM; ++i) {
    for (uint r = 0; r < kMatvecRows; ++r) {
      if (lane == r && m0 + i < p.m && row0 + r < p.n) {
        out[ulong(m0 + i) * p.n + row0 + r] = g[i][r] / (1.0f + exp(-g[i][r])) * u[i][r];
      }
    }
  }
}

#define MM_MATVEC_INSTANCES(W, WNAME, NM)                                                        \
  template [[host_name("matvec_fast_" WNAME "_m" #NM)]] kernel void matvec_fast<W, NM>(           \
      device const float*, device const W*, device float*, constant MatmulParams&, uint2, uint,   \
      uint, uint);                                                                                \
  template [[host_name("matvec_add_" WNAME "_m" #NM)]] kernel void matvec_add<W, NM>(             \
      device const float*, device const W*, device float*, constant MatmulParams&,                \
      device const float*, uint2, uint, uint, uint);                                              \
  template [[host_name("matvec_swiglu_" WNAME "_m" #NM)]] kernel void matvec_swiglu<W, NM>(       \
      device const float*, device const W*, device float*, constant MatmulParams&, device const W*, \
      uint2, uint, uint, uint);

#define MM_MATVEC_ALL_M(W, WNAME)  \
  MM_MATVEC_INSTANCES(W, WNAME, 1) \
  MM_MATVEC_INSTANCES(W, WNAME, 2) \
  MM_MATVEC_INSTANCES(W, WNAME, 4) \
  MM_MATVEC_INSTANCES(W, WNAME, 8)

MM_MATVEC_ALL_M(float, "f32")
MM_MATVEC_ALL_M(ushort, "bf16")
MM_MATVEC_ALL_M(block_q8_0, "q8_0")
