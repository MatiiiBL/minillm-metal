// minillm-metal — build_info.h
//
// What a binary was built from, generated on every build by
// cmake/build_info.cmake. Benchmarks print it next to every number.

#ifndef MINILLM_METAL_BUILD_INFO_H
#define MINILLM_METAL_BUILD_INFO_H

namespace minillm::metal {

struct BuildInfo {
  const char* commit;          ///< this repo's HEAD, or "unknown"
  const char* dirty;           ///< "true" if tracked files differ from HEAD
  const char* minillm_commit;  ///< MINILLM_DIR's HEAD
  const char* minillm_dirty;
  const char* build_type;      ///< CMAKE_BUILD_TYPE
  const char* sanitizer;       ///< "none" or "address"
  const char* compiler;        ///< e.g. "AppleClang-21.0.0.21000123"
};

const BuildInfo& build_info();

}  // namespace minillm::metal

#endif  // MINILLM_METAL_BUILD_INFO_H
