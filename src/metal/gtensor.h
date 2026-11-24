// minillm-metal — gtensor.h
//
// GTensor: a typed view into a shared Metal buffer — the GPU counterpart of
// minillm::Tensor, with the same Shape and DType. Always contiguous. Because
// the buffer is in shared memory, host() is a minillm::Tensor over the very
// same bytes: tests hand GPU outputs straight to minillm's ref:: and
// allclose, with no copy.

#ifndef MINILLM_METAL_GTENSOR_H
#define MINILLM_METAL_GTENSOR_H

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "metal/device.h"
#include "minillm/tensor.h"

namespace minillm::metal {

struct GTensor {
  Buffer buffer;
  std::size_t offset = 0;  ///< bytes from the start of buffer
  Shape shape;
  DType dtype = DType::F32;

  bool empty() const { return buffer.empty() || shape.ndim() == 0; }
  int ndim() const { return shape.ndim(); }
  std::int64_t dim(int i) const { return shape[i]; }
  std::int64_t numel() const { return shape.numel(); }
  std::size_t nbytes() const { return dtype_nbytes(dtype, numel()); }

  /// A minillm::Tensor over the same shared-memory bytes (no copy). Reading
  /// it is only meaningful once the GPU work writing it has completed.
  Tensor host() const;

  /// Same bytes, another shape with the same element count.
  GTensor reshape(const Shape& new_shape) const;
  /// Rows [start, start + count) along dimension 0, rank preserved.
  GTensor rows(std::int64_t start, std::int64_t count) const;

  std::string to_string() const;
};

/// A zero-filled F32/BF16/Q8_0 tensor in a buffer of its own. Throws
/// std::invalid_argument for a Q8_0 shape whose last dimension is not a
/// multiple of 32 (minillm's rule).
GTensor gpu_zeros(const Device& device, const Shape& shape, DType dtype = DType::F32);
/// A copy of a contiguous minillm::Tensor (any dtype) in a buffer of its own.
GTensor gpu_upload(const Device& device, const Tensor& t);

/// An int32 vector on the GPU: token ids or positions.
struct GInts {
  Buffer buffer;
  std::size_t offset = 0;
  std::int64_t n = 0;
  std::int32_t* data() const;
};
GInts gpu_ints(const Device& device, std::span<const std::int32_t> values);

}  // namespace minillm::metal

#endif  // MINILLM_METAL_GTENSOR_H
