// minillm-metal — bench_util.h: what every benchmark binary shares.
//
//   * require_release_build(): refuse to time anything from a sanitizer or
//     unoptimized build (exit 2). Numbers are quoted from `release` only.
//   * Machine and build provenance, printed as one META line before any
//     number: Mac model, CPU, core counts, memory, macOS, GPU and its core
//     count, both commits with dirty flags (true, false, or "unknown" when
//     git could not tell), and the thermal state. A dirty or unknown tree,
//     this repo's or minillm's (the CPU baseline is built from it), prints a
//     warning on stderr.
//   * The closing META line: the thermal state at the end. This is a fanless
//     MacBook Air; a run that ends "serious" or "critical" was throttled, is
//     marked "throttled":true and prints a warning on stderr.
//   * The ops::Tuning knobs every benchmark accepts on its command line, as
//     one table (kTuningKnobs): one line per knob.
//   * Stats over samples (median, min, max) and BENCH lines, one JSON object
//     per measurement, in the same shape minillm's bench uses.

#ifndef MINILLM_METAL_BENCH_UTIL_H
#define MINILLM_METAL_BENCH_UTIL_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "metal/ops.h"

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

/// Prints the META line: machine, build, thermal state at start. Warns on
/// stderr if either tree was dirty or its state unknown.
void print_meta(const char* program);

/// This process's physical memory footprint in bytes (task_info
/// phys_footprint; shared MTLBuffers count toward it).
double footprint_bytes();

/// True for the thermal states in which macOS throttles: serious, critical.
bool throttled(const std::string& thermal_state);

/// Prints the closing META line, {"program":..,"thermal_state_end":..,
/// "throttled":..<extra>}, and warns on stderr if the run ended throttled.
/// `extra` is appended verbatim inside the object: ",\"key\":value,...".
void print_end_meta(const char* program, const std::string& extra = "");

/// One ops::Tuning field a benchmark can override from the command line.
/// 0 means "the launcher decides".
struct TuningKnob {
  const char* flag;  ///< "--mma-tile"
  const char* key;   ///< its name in META's "tuning" object
  int ops::Tuning::*field;
  const char* help;
};
// One line per knob; both mm_bench_kernels and mm_bench_model accept them all.
inline constexpr TuningKnob kTuningKnobs[] = {
    {"--matvec-max-m", "matvec_max_m", &ops::Tuning::matvec_max_m, "m <= N runs the matvec kernels (1..8; default 4, or 8 when n <= 960)"},
    {"--matvec-simdgroups", "matvec_simdgroups", &ops::Tuning::matvec_simdgroups, "SIMD-groups per matvec threadgroup"},
    {"--mma-tile", "mma_tile", &ops::Tuning::mma_tile, "MMA tile: 1 = 32x32, 2 = 64x32, 3 = 64x64"},
    {"--attention-simdgroups", "attention_simdgroups", &ops::Tuning::attention_simdgroups, "split-K SIMD-groups per attention threadgroup"},
    {"--attention-splits", "attention_splits", &ops::Tuning::attention_splits, "split-K threadgroups per (row, KV head)"},
    {"--attention-vblock", "attention_vblock", &ops::Tuning::attention_vblock, "V rows loaded ahead: 1, 4 or 8"},
    {"--attention-rows", "attention_rows", &ops::Tuning::attention_rows, "query rows per attention threadgroup: 1, 2 or 4"},
    {"--attention-mma", "attention_mma", &ops::Tuning::attention_mma, "MMA attention: 1 = never, 2 = wherever it applies"},
};

/// If argv[i] is a knob's flag followed by a value, sets ops::tuning()'s
/// field, advances i past the value and returns true.
bool parse_tuning_flag(int argc, char** argv, int& i);
/// "  --mma-tile N  MMA tile: ...\n" for every knob.
std::string tuning_usage();
/// {"matvec_max_m":4,...}: the current value of every knob.
std::string tuning_json();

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
///   BENCH {"name":...,"value":...,"unit":...,"samples":..,"min":..,"max":..<extra>,"thermal_state":..}
/// `extra` is appended verbatim inside the object: ",\"key\":value,...".
/// thermal_state is the machine's when the line is printed, at the end of
/// the measurement's samples.
void emit(const std::string& name, double value, const std::string& unit, const Stats& s,
          const std::string& extra = "");

}  // namespace minillm::metal::bench

#endif  // MINILLM_METAL_BENCH_UTIL_H
