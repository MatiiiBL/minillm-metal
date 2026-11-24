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

# mm_bench_kernels: every kernel at SmolLM2's shapes, naive vs fast vs
# minillm's CPU ops, with achieved GB/s and GFLOP/s.
add_executable(mm_bench_kernels kernels.cpp)
target_link_libraries(mm_bench_kernels PRIVATE mm_bench_util minillm_attention minillm_loader)
mm_target(mm_bench_kernels)

# mm_bench_model: prefill and decode tok/s, minillm's CPU engine against the
# GPU, at several prompt lengths, weight formats and batch sizes.
add_executable(mm_bench_model model.cpp)
target_link_libraries(mm_bench_model PRIVATE mm_bench_util mm_model)
target_compile_definitions(mm_bench_model PRIVATE MM_MODELS_DIR="${MINILLM_MODELS_DIR}")
mm_target(mm_bench_model)

# mm_thermal_state: prints the thermal state, for tools/quiet_gate.sh.
add_executable(mm_thermal_state thermal_state.cpp)
target_link_libraries(mm_thermal_state PRIVATE mm_bench_util)
mm_target(mm_thermal_state)
