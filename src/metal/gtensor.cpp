#include "metal/gtensor.h"

#include <cstring>
#include <stdexcept>

namespace minillm::metal {

Tensor GTensor::host() const {
  if (empty()) throw std::invalid_argument("GTensor::host: empty tensor");
  return Tensor::wrap(static_cast<std::byte*>(buffer.data()) + offset, shape, dtype);
}

GTensor GTensor::reshape(const Shape& new_shape) const {
  if (new_shape.numel() != numel()) {
    throw std::invalid_argument("GTensor::reshape: " + shape.to_string() + " -> " +
                                new_shape.to_string() + " changes the element count");
  }
  if (dtype == DType::Q8_0 && new_shape[new_shape.ndim() - 1] % kQ8_0Block != 0) {
    throw std::invalid_argument("GTensor::reshape: a Q8_0 row must be a whole number of blocks");
  }
  GTensor out = *this;
  out.shape = new_shape;
  return out;
}

GTensor GTensor::rows(std::int64_t start, std::int64_t count) const {
  if (ndim() < 1 || start < 0 || count < 0 || start + count > dim(0)) {
    throw std::out_of_range("GTensor::rows: [" + std::to_string(start) + ", " +
                            std::to_string(start + count) + ") of " + shape.to_string());
  }
  GTensor out = *this;
  out.shape[0] = count;
  const std::int64_t row_elems = numel() / (dim(0) == 0 ? 1 : dim(0));
  out.offset += dtype_nbytes(dtype, start * row_elems);
  return out;
}

std::string GTensor::to_string() const {
  return std::string(dtype_name(dtype)) + shape.to_string() + " (gpu)";
}

GTensor gpu_zeros(const Device& device, const Shape& shape, DType dtype) {
  // minillm's Q8_0 rule (Tensor::zeros and Tensor::wrap enforce it too, so
  // host() can always wrap the result): rows are whole blocks.
  if (dtype == DType::Q8_0 && (shape.ndim() < 1 || shape[shape.ndim() - 1] % kQ8_0Block != 0)) {
    throw std::invalid_argument("gpu_zeros: q8_0" + shape.to_string() +
                                " needs a last dimension that is a multiple of " + std::to_string(kQ8_0Block));
  }
  GTensor t;
  t.shape = shape;
  t.dtype = dtype;
  t.buffer = device.alloc(dtype_nbytes(dtype, shape.numel()));
  return t;
}

GTensor gpu_upload(const Device& device, const Tensor& t) {
  if (!t.is_contiguous()) throw std::invalid_argument("gpu_upload: tensor is not contiguous");
  GTensor g;
  g.shape = t.shape();
  g.dtype = t.dtype();
  g.buffer = device.upload(t.data(), t.nbytes());
  return g;
}

std::int32_t* GInts::data() const {
  return reinterpret_cast<std::int32_t*>(static_cast<std::byte*>(buffer.data()) + offset);
}

GInts gpu_ints(const Device& device, std::span<const std::int32_t> values) {
  GInts g;
  g.n = static_cast<std::int64_t>(values.size());
  g.buffer = device.upload(values.data(), values.size_bytes());
  return g;
}

}  // namespace minillm::metal
