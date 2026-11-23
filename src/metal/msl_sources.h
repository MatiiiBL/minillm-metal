// minillm-metal — msl_sources.h
//
// The kernels in kernels/*.metal, embedded in the binary at build time by
// cmake/embed_msl.cmake (generated/msl_sources.cpp). Device::kernel()
// compiles them, common.metal first, as one MSL translation unit.

#ifndef MINILLM_METAL_MSL_SOURCES_H
#define MINILLM_METAL_MSL_SOURCES_H

#include <cstddef>
#include <span>

namespace minillm::metal::msl {

struct File {
  const char* name;  ///< "matmul.metal"
  const char* data;  ///< the file's bytes, NOT NUL-terminated at size
  std::size_t size;  ///< bytes
};

/// Every embedded file: common.metal first, then the rest by name.
const std::span<const File> files();

}  // namespace minillm::metal::msl

#endif  // MINILLM_METAL_MSL_SOURCES_H
