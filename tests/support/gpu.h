// Shared helpers for the GPU tests: one Device per process, uploads from
// minillm tensors and oracle arrays, and a one-shot run of a recorded batch.

#ifndef MINILLM_METAL_TESTS_SUPPORT_GPU_H
#define MINILLM_METAL_TESTS_SUPPORT_GPU_H

#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/oracle.h"
#include "metal/device.h"
#include "metal/gtensor.h"
#include "metal/ops.h"
#include "minillm/tensor.h"

namespace minillm::metal::test {

/// The process-wide device; its kernel library is compiled once.
inline Device& device() {
  static Device d;
  return d;
}

inline GTensor up(const Tensor& t) { return gpu_upload(device(), t); }

inline GTensor zeros(const Shape& shape, DType dtype = DType::F32) {
  return gpu_zeros(device(), shape, dtype);
}

inline GInts ints(std::span<const std::int32_t> v) { return gpu_ints(device(), v); }

/// Records with `record(device, batch)`, runs, waits; returns GPU seconds.
template <class F>
double run(F&& record) {
  Batch b = device().batch();
  std::forward<F>(record)(device(), b);
  b.run();
  return b.gpu_seconds();
}

/// int64 positions (as minillm takes them) narrowed to the GPU's int32.
inline std::vector<std::int32_t> narrow(std::span<const std::int64_t> v) {
  std::vector<std::int32_t> out;
  out.reserve(v.size());
  for (const std::int64_t x : v) out.push_back(static_cast<std::int32_t>(x));
  return out;
}

inline const char* label(ops::Impl impl) { return ops::impl_name(impl); }

}  // namespace minillm::metal::test

#endif  // MINILLM_METAL_TESTS_SUPPORT_GPU_H
