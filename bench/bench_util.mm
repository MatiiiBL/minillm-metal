#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <sys/sysctl.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "bench_util.h"
#include "metal/build_info.h"

namespace minillm::metal::bench {
namespace {

std::string sysctl_string(const char* name) {
  std::size_t len = 0;
  if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "unknown";
  std::string s(len, '\0');
  if (sysctlbyname(name, s.data(), &len, nullptr, 0) != 0) return "unknown";
  while (!s.empty() && s.back() == '\0') s.pop_back();
  return s;
}

long long sysctl_int(const char* name) {
  long long v = 0;
  std::size_t len = sizeof(v);
  if (sysctlbyname(name, &v, &len, nullptr, 0) != 0) return 0;
  if (len == sizeof(int)) return *reinterpret_cast<int*>(&v);
  return v;
}

int gpu_core_count() {
  int cores = 0;
  io_iterator_t it = 0;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) !=
      KERN_SUCCESS) {
    return 0;
  }
  for (io_object_t obj = IOIteratorNext(it); obj != 0; obj = IOIteratorNext(it)) {
    CFTypeRef v = IORegistryEntryCreateCFProperty(obj, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (v != nullptr) {
      if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue(static_cast<CFNumberRef>(v), kCFNumberIntType, &cores);
      CFRelease(v);
    }
    IOObjectRelease(obj);
  }
  IOObjectRelease(it);
  return cores;
}

std::string json_escape(const std::string& s) {
  std::string out;
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

/// A BuildInfo dirty flag as JSON: true, false, or the string itself
/// (build_info.cmake writes "unknown" when git status fails).
std::string json_flag(const char* v) {
  const std::string s = v;
  if (s == "true" || s == "false") return s;
  return "\"" + json_escape(s) + "\"";
}

}  // namespace

void require_release_build(const char* program) {
  const BuildInfo& b = build_info();
  const bool optimized = std::string(b.build_type) == "Release";
#ifdef NDEBUG
  const bool ndebug = true;
#else
  const bool ndebug = false;
#endif
  if (!optimized || !ndebug || std::string(b.sanitizer) != "none") {
    std::fprintf(stderr,
                 "%s: refusing to benchmark a %s build (sanitizer %s). Timings are quoted from the "
                 "release preset only:\n  cmake --preset release && cmake --build --preset release\n",
                 program, b.build_type, b.sanitizer);
    std::exit(2);
  }
}

Machine machine() {
  Machine m;
  m.model = sysctl_string("hw.model");
  m.cpu = sysctl_string("machdep.cpu.brand_string");
  m.perf_cores = static_cast<int>(sysctl_int("hw.perflevel0.physicalcpu"));
  m.eff_cores = static_cast<int>(sysctl_int("hw.perflevel1.physicalcpu"));
  m.memory_gib = static_cast<double>(sysctl_int("hw.memsize")) / (1024.0 * 1024.0 * 1024.0);
  m.os = sysctl_string("kern.osproductversion");
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    m.gpu = dev != nil ? std::string(dev.name.UTF8String) : "none";
  }
  m.gpu_cores = gpu_core_count();
  return m;
}

std::string thermal_state() {
  switch ([NSProcessInfo processInfo].thermalState) {
    case NSProcessInfoThermalStateNominal:
      return "nominal";
    case NSProcessInfoThermalStateFair:
      return "fair";
    case NSProcessInfoThermalStateSerious:
      return "serious";
    case NSProcessInfoThermalStateCritical:
      return "critical";
  }
  return "unknown";
}

void print_meta(const char* program) {
  const Machine m = machine();
  const BuildInfo& b = build_info();
  std::printf(
      "META {\"program\":\"%s\",\"machine\":\"%s\",\"cpu\":\"%s\",\"perf_cores\":%d,"
      "\"eff_cores\":%d,\"memory_gib\":%.0f,\"macos\":\"%s\",\"gpu\":\"%s\",\"gpu_cores\":%d,"
      "\"commit\":\"%s\",\"dirty\":%s,\"minillm_commit\":\"%s\",\"minillm_dirty\":%s,"
      "\"build_type\":\"%s\",\"compiler\":\"%s\",\"thermal_state\":\"%s\"}\n",
      json_escape(program).c_str(), json_escape(m.model).c_str(), json_escape(m.cpu).c_str(),
      m.perf_cores, m.eff_cores, m.memory_gib, json_escape(m.os).c_str(), json_escape(m.gpu).c_str(),
      m.gpu_cores, json_escape(b.commit).c_str(), json_flag(b.dirty).c_str(),
      json_escape(b.minillm_commit).c_str(), json_flag(b.minillm_dirty).c_str(), json_escape(b.build_type).c_str(),
      json_escape(b.compiler).c_str(), thermal_state().c_str());
  std::fflush(stdout);
  const struct {
    const char* what;
    const char* dirty;
  } trees[] = {{"this repo", b.dirty}, {"minillm (the CPU baseline's source)", b.minillm_dirty}};
  for (const auto& t : trees) {
    const std::string d = t.dirty;
    if (d == "false") continue;
    std::fprintf(stderr, "%s: WARNING: %s %s; do not quote these numbers\n", program, t.what,
                 d == "true" ? "was a dirty tree at build time" : "had an unknown tree state (git status failed)");
  }
}

double footprint_bytes() {
  task_vm_info_data_t info;
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &n) != KERN_SUCCESS) return 0;
  return static_cast<double>(info.phys_footprint);
}

bool throttled(const std::string& thermal_state) {
  return thermal_state == "serious" || thermal_state == "critical";
}

void print_end_meta(const char* program, const std::string& extra) {
  const std::string state = thermal_state();
  const bool hot = throttled(state);
  std::printf("META {\"program\":\"%s\",\"thermal_state_end\":\"%s\",\"throttled\":%s%s}\n",
              json_escape(program).c_str(), state.c_str(), hot ? "true" : "false", extra.c_str());
  std::fflush(stdout);
  std::fprintf(stderr, "%s: thermal state at end: %s\n", program, state.c_str());
  if (hot) {
    std::fprintf(stderr,
                 "%s: WARNING: the run ended with thermal state %s, so the machine was throttling; do not "
                 "quote these numbers\n",
                 program, state.c_str());
  }
}

bool parse_tuning_flag(int argc, char** argv, int& i) {
  const std::string a = argv[i];
  for (const TuningKnob& k : kTuningKnobs) {
    if (a == k.flag && i + 1 < argc) {
      ops::tuning().*k.field = std::atoi(argv[++i]);
      return true;
    }
  }
  return false;
}

std::string tuning_usage() {
  std::string out;
  for (const TuningKnob& k : kTuningKnobs) {
    char line[256];
    std::snprintf(line, sizeof(line), "  %-26s %s\n", (std::string(k.flag) + " N").c_str(), k.help);
    out += line;
  }
  return out;
}

std::string tuning_json() {
  std::string out = "{";
  for (const TuningKnob& k : kTuningKnobs) {
    if (out.size() > 1) out += ",";
    out += "\"" + std::string(k.key) + "\":" + std::to_string(ops::tuning().*k.field);
  }
  return out + "}";
}

void emit(const std::string& name, double value, const std::string& unit, const Stats& s,
          const std::string& extra) {
  std::printf("BENCH {\"name\":\"%s\",\"value\":%.6g,\"unit\":\"%s\",\"samples\":%d,\"min\":%.6g,"
              "\"max\":%.6g%s,\"thermal_state\":\"%s\"}\n",
              json_escape(name).c_str(), value, json_escape(unit).c_str(), s.samples, s.min, s.max,
              extra.c_str(), thermal_state().c_str());
  std::fflush(stdout);
}

}  // namespace minillm::metal::bench
