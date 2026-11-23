# Benchmarks. Every binary refuses to run outside the release preset
# (bench_util: require_release_build) and prints a META line with the machine
# and both commits before any number.

add_library(mm_bench_util STATIC bench_util.mm)
target_include_directories(mm_bench_util PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(mm_bench_util PUBLIC mm_metal "-framework IOKit" "-framework CoreFoundation")
mm_target(mm_bench_util)

# mm_ceilings: the M4's measured memory-bandwidth and compute ceilings, the
# roof of the roofline. Its kernels are compiled from source inside the
# binary, independent of kernels/*.metal.
add_executable(mm_ceilings ceilings.cpp)
target_link_libraries(mm_ceilings PRIVATE mm_bench_util)
mm_target(mm_ceilings)
