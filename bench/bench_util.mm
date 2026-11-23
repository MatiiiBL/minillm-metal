#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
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
      m.gpu_cores, b.commit, b.dirty, b.minillm_commit, b.minillm_dirty, b.build_type, b.compiler,
      thermal_state().c_str());
  if (std::string(b.dirty) != "false") {
    std::fprintf(stderr, "%s: WARNING: built from a dirty tree; do not quote these numbers\n", program);
  }
  std::fflush(stdout);
}

void emit(const std::string& name, double value, const std::string& unit, const Stats& s,
          const std::string& extra) {
  std::printf("BENCH {\"name\":\"%s\",\"value\":%.6g,\"unit\":\"%s\",\"samples\":%d,\"min\":%.6g,"
              "\"max\":%.6g%s}\n",
              json_escape(name).c_str(), value, json_escape(unit).c_str(), s.samples, s.min, s.max,
              extra.c_str());
  std::fflush(stdout);
}

}  // namespace minillm::metal::bench
