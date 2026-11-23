// Placeholder: the ceilings microbenchmark (milestone 4).
#include "bench_util.h"
int main() {
  minillm::metal::bench::require_release_build("mm_ceilings");
  minillm::metal::bench::print_meta("mm_ceilings");
  return 0;
}
