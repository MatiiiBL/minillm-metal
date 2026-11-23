// minillm-metal — common.metal
//
// Compiled right after params.h, in the same translation unit as every other
// kernel file (see Device::kernel), so everything here is visible to all of
// them.
//
// Weight formats. A weight matrix w is [rows, k], row-major, in one of:
//   float       F32
//   ushort      BF16 bits; widening is a 16-bit shift, exact
//   block_q8_0  Q8_0: 32 int8 values and an f16 scale per block, 34 bytes,
//               byte-compatible with minillm's BlockQ8_0 (and llama.cpp's)
// Dequantizing a Q8_0 element is float(q) * float(d): an 8-bit integer times
// an 11-bit significand fits a float exactly, so this is bit for bit
// minillm's convert_to_f32.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define QK8_0 32

struct block_q8_0 {
  half d;
  int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must match minillm's BlockQ8_0");

inline float bf16_to_float(ushort v) { return as_type<float>(uint(v) << 16); }

inline float4 bf16x4_to_float4(ushort4 v) { return as_type<float4>(uint4(v) << 16); }

/// Element (row, col) of a [rows, k] weight matrix, as float.
inline float weight_at(device const float* w, uint row, uint col, uint k) {
  return w[ulong(row) * k + col];
}
inline float weight_at(device const ushort* w, uint row, uint col, uint k) {
  return bf16_to_float(w[ulong(row) * k + col]);
}
inline float weight_at(device const block_q8_0* w, uint row, uint col, uint k) {
  device const block_q8_0& b = w[ulong(row) * (k / QK8_0) + col / QK8_0];
  return float(b.qs[col % QK8_0]) * float(b.d);
}
