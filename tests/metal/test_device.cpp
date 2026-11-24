// The Metal harness: run-time compilation, dispatch, errors, timing.

#include <doctest/doctest.h>
#include <mach/mach.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "metal/build_info.h"
#include "metal/device.h"

using minillm::metal::Batch;
using minillm::metal::Buffer;
using minillm::metal::Device;
using minillm::metal::Error;
using minillm::metal::Size3;

namespace {

Device& device() {
  static Device d;
  return d;
}

/// This process's physical footprint (what Activity Monitor calls Memory),
/// in bytes. Shared MTLBuffers count toward it.
double footprint_bytes() {
  task_vm_info_data_t info;
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &n) != KERN_SUCCESS) return 0;
  return static_cast<double>(info.phys_footprint);
}

}  // namespace

TEST_CASE("a buffer's memory is returned when its last handle goes, also after a batch used it") {
  // A plain C++ program has no autorelease pool; an object Metal autoreleases
  // would live until exit. mm_bench_kernels allocates ~200 MB per case and
  // relies on getting it back.
  Device& d = device();
  constexpr std::size_t kBytes = std::size_t{64} << 20;
  { Buffer warm = d.alloc(1 << 20); }
  const double before = footprint_bytes();
  for (int i = 0; i < 8; ++i) {
    Buffer buf = d.alloc(kBytes);  // alloc zero-fills: every page touched
    Batch b = d.batch();
    b.set_buffer(0, buf);
    b.run();
  }
  const double grown = footprint_bytes() - before;
  MESSAGE("footprint grew " << grown / 1e6 << " MB over 8 x 64 MB allocated and dropped");
  CHECK(grown < static_cast<double>(kBytes));  // a leak would be 8 x 64 MB
}

TEST_CASE("the default device is an Apple GPU with unified memory limits we can use") {
  Device& d = device();
  MESSAGE("device: " << d.name() << ", max working set "
                     << static_cast<double>(d.max_working_set_bytes()) / (1 << 30) << " GiB");
  CHECK(d.name().find("Apple") != std::string::npos);
  CHECK(d.max_working_set_bytes() > (std::uint64_t{1} << 30));
  CHECK(d.max_threadgroup_memory_bytes() >= 32768);
}

TEST_CASE("an embedded kernel compiles at run time and computes the right answer") {
  Device& d = device();
  const std::uint32_t n = 1000;  // not a multiple of the group size: tail check
  std::vector<float> x(n), y(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    x[i] = 0.5f * static_cast<float>(i) - 7.0f;
    y[i] = 3.0f - 0.25f * static_cast<float>(i);
  }
  Buffer bx = d.upload(x.data(), n * sizeof(float));
  Buffer by = d.upload(y.data(), n * sizeof(float));
  const float a = 1.5f;

  Batch b = d.batch();
  b.set_pipeline(d.kernel("harness_axpy"));
  b.set_buffer(0, bx);
  b.set_buffer(1, by);
  b.set_value(2, a);
  b.set_value(3, n);
  b.dispatch_threads(Size3{n, 1, 1}, Size3{256, 1, 1});
  CHECK(b.dispatches() == 1);
  b.run();

  // One fused multiply-add per element: the GPU must match std::fma exactly.
  const float* got = by.data_as<float>();
  int wrong = 0;
  for (std::uint32_t i = 0; i < n; ++i) {
    if (got[i] != std::fma(a, x[i], y[i])) ++wrong;
  }
  CHECK(wrong == 0);
  CHECK(b.gpu_seconds() > 0.0);
  CHECK(d.kernel_library_compile_seconds() > 0.0);
  MESSAGE("embedded library compiled in " << d.kernel_library_compile_seconds() * 1e3 << " ms");
}

TEST_CASE("pipelines are cached by name") {
  Device& d = device();
  const auto& a = d.kernel("harness_axpy");
  const auto& b = d.kernel("harness_axpy");
  CHECK(&a == &b);
  CHECK(a.simd_width() == 32);
  CHECK(a.max_threads() >= 256);
}

TEST_CASE("MSL that does not compile throws with the compiler's diagnostics") {
  Device& d = device();
  try {
    d.compile("kernel void broken(device float* x [[buffer(0)]]) { x[0] = undeclared; }");
    FAIL("compiled invalid MSL");
  } catch (const Error& e) {
    const std::string what = e.what();
    CHECK(what.find("undeclared") != std::string::npos);
  }
}

TEST_CASE("asking for a kernel that does not exist throws, naming it") {
  Device& d = device();
  try {
    d.kernel("no_such_kernel");
    FAIL("found a kernel that does not exist");
  } catch (const Error& e) {
    CHECK(std::string(e.what()).find("no_such_kernel") != std::string::npos);
  }
}

TEST_CASE("a batch logs the pipeline of each dispatch, only while asked to") {
  Device& d = device();
  Buffer x = d.alloc(64 * sizeof(float));
  Buffer y = d.alloc(64 * sizeof(float));
  const float a = 2.0f;
  const std::uint32_t n = 64;
  auto axpy = [&](Batch& b) {
    b.set_buffer(0, x);
    b.set_buffer(1, y);
    b.set_value(2, a);
    b.set_value(3, n);
    b.dispatch_threads(Size3{n, 1, 1}, Size3{64, 1, 1});
  };
  Batch b = d.batch();
  b.set_pipeline(d.kernel("harness_axpy"));
  axpy(b);
  CHECK(b.dispatch_log().empty());  // off by default
  b.log_dispatches();
  axpy(b);                          // the pipeline set before logging began
  b.dispatch_groups(Size3{0, 1, 1}, Size3{64, 1, 1});  // an empty grid is no dispatch
  b.set_pipeline(d.kernel("harness_axpy"));
  axpy(b);
  b.log_dispatches(false);
  axpy(b);
  CHECK(b.dispatches() == 4);
  CHECK(b.dispatch_log() == std::vector<std::string>{"harness_axpy", "harness_axpy"});
  b.run();
}

TEST_CASE("a committed batch refuses further recording") {
  Device& d = device();
  Batch b = d.batch();
  b.run();
  CHECK_THROWS_AS(b.set_pipeline(d.kernel("harness_axpy")), Error);
  CHECK_THROWS_AS(b.commit(), Error);
}

TEST_CASE("a batch refuses what Metal rejects or silently skips: an offset at the end, null bytes, an oversized threadgroup") {
  Device& d = device();
  const Buffer buf = d.alloc(64);
  Batch b = d.batch();
  // Metal requires offset < length: the last word binds, the end does not.
  b.set_buffer(0, buf, 60);
  CHECK_THROWS_AS(b.set_buffer(0, buf, 64), Error);
  // setBytes refuses nil even for 0 bytes.
  CHECK_THROWS_AS(b.set_bytes(1, nullptr, 0), Error);
  // A threadgroup over the pipeline's maxTotalThreadsPerThreadgroup runs no
  // kernel at all outside the debug layer, and the command buffer still
  // completes: it must throw, naming the pipeline, even on an empty grid.
  const auto& p = d.kernel("harness_axpy");
  b.set_pipeline(p);
  const std::uint64_t max = p.max_threads();
  CHECK_THROWS_AS(b.dispatch_groups(Size3{1, 1, 1}, Size3{max + 32, 1, 1}), std::invalid_argument);
  CHECK_THROWS_AS(b.dispatch_groups(Size3{1, 1, 1}, Size3{max, 2, 1}), std::invalid_argument);
  CHECK_THROWS_AS(b.dispatch_threads(Size3{max + 32, 1, 1}, Size3{max + 32, 1, 1}), std::invalid_argument);
  CHECK_THROWS_AS(b.dispatch_groups(Size3{0, 1, 1}, Size3{max + 32, 1, 1}), std::invalid_argument);
  CHECK_THROWS_AS(b.dispatch_threads(Size3{1, 1, 1}, Size3{0, 1, 1}), std::invalid_argument);
  try {
    b.dispatch_groups(Size3{1, 1, 1}, Size3{max + 32, 1, 1});
    FAIL("an oversized threadgroup was recorded");
  } catch (const std::invalid_argument& e) {
    CHECK(std::string(e.what()).find("harness_axpy") != std::string::npos);
  }
  CHECK(b.dispatches() == 0);
  // The limit itself is fine.
  b.dispatch_groups(Size3{0, 1, 1}, Size3{max, 1, 1});
}

TEST_CASE("build info names a commit for this repo and for minillm") {
  const auto& info = minillm::metal::build_info();
  CHECK(std::string(info.commit).size() == 40);
  CHECK(std::string(info.minillm_commit).size() == 40);
  MESSAGE("built from " << std::string(info.commit) << " (dirty " << std::string(info.dirty)
                        << "), minillm " << std::string(info.minillm_commit) << " (dirty "
                        << std::string(info.minillm_dirty) << "), " << std::string(info.build_type)
                        << ", sanitizer " << std::string(info.sanitizer));
}
