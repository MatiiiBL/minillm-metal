// mm_thermal_state — prints the machine's thermal state (NSProcessInfo:
// nominal, fair, serious or critical) and exits. tools/quiet_gate.sh waits
// for "nominal" before every benchmark run: this MacBook Air is fanless, and
// minillm's CPU engine runs up to 40% slower after a few minutes of load.

#include <cstdio>

#include "bench_util.h"

int main() {
  std::printf("%s\n", minillm::metal::bench::thermal_state().c_str());
  return 0;
}
