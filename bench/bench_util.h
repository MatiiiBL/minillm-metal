// minillm-metal — bench_util.h: what every benchmark binary shares.
//
//   * require_release_build(): refuse to time anything from a sanitizer or
//     unoptimized build (exit 2). Numbers are quoted from `release` only.
//   * Machine and build provenance, printed as one META line before any
//     number: Mac model, CPU, core counts, memory, macOS, GPU and its core
//     count, both commits with dirty flags, and the thermal state (this is a
//     fanless MacBook Air; a run that ends "serious" or "critical" was
//     throttled and is flagged as such).
//   * Stats over samples (median, min, max) and BENCH lines, one JSON object
//     per measurement, in the same shape minillm's bench uses.

#ifndef MINILLM_METAL_BENCH_UTIL_H
#define MINILLM_METAL_BENCH_UTIL_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace minillm::metal::bench {

/// Exits with status 2 unless this is an optimized, sanitizer-free build.
void require_release_build(const char* program);

struct Machine {
  std::string model;       ///< hw.model, e.g. "Mac16,12"
  std::string cpu;         ///< machdep.cpu.brand_string
  int perf_cores = 0;      ///< hw.perflevel0.physicalcpu
  int eff_cores = 0;       ///< hw.perflevel1.physicalcpu
  double memory_gib = 0;   ///< hw.memsize
  std::string os;          ///< kern.osproductversion
  std::string gpu;         ///< MTLDevice name
  int gpu_cores = 0;       ///< IORegistry "gpu-core-count", 0 if unknown
};
Machine machine();

/// "nominal", "fair", "serious" or "critical" (NSProcessInfo.thermalState).
std::string thermal_state();

/// Prints the META line: machine, build, thermal state at start.
void print_meta(const char* program);

struct Stats {
  double median = 0, min = 0, max = 0;
  int samples = 0;
};

inline Stats stats_of(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.samples = static_cast<int>(v.size());
  s.min = v.front();
  s.max = v.back();
  const std::size_t n = v.size();
  s.median = n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  return s;
}

/// One measurement as a machine-readable line:
///   BENCH {"name":...,"value":...,"unit":...,"samples":..,"min":..,"max":..<extra>}
/// `extra` is appended verbatim inside the object: ",\"key\":value,...".
void emit(const std::string& name, double value, const std::string& unit, const Stats& s,
          const std::string& extra = "");

}  // namespace minillm::metal::bench

#endif  // MINILLM_METAL_BENCH_UTIL_H
