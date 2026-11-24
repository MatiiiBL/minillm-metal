# Tests. The shared harness — .npy reader, allclose with its error report,
# oracle paths with loud skips, and tolerances.h — is minillm's own
# tests/common/, compiled here unchanged, so the GPU kernels are held to
# exactly the tolerance policy the CPU kernels are.

add_library(mm_test_common STATIC
  "${MINILLM_DIR}/tests/common/npy.cpp"
  "${MINILLM_DIR}/tests/common/allclose.cpp"
  "${MINILLM_DIR}/tests/common/oracle.cpp")
target_include_directories(mm_test_common PUBLIC
  "${MINILLM_DIR}/tests"          # "common/tolerances.h", "common/allclose.h", ...
  "${CMAKE_CURRENT_SOURCE_DIR}")  # "support/..."
target_link_libraries(mm_test_common PUBLIC minillm_tensor doctest::doctest)
target_compile_definitions(mm_test_common PUBLIC
  MINILLM_ORACLE_DIR="${MINILLM_ORACLE_DIR}"
  MINILLM_MODELS_DIR="${MINILLM_MODELS_DIR}")
mm_target(mm_test_common)

# mm_add_test(<name> SOURCES ... LIBS ...): executable test_<name>, ctest <name>.
# Under the asan preset the tests also run with Metal's API validation and
# shader validation, which catches out-of-bounds device memory accesses inside
# kernels: ASan for the GPU side.
#
# A skipped check FAILS the ctest run. A missing checkpoint or oracle file
# makes a doctest case return early with no assertions, which doctest counts
# as passed and the binary exits 0; minillm's shared main then prints
# "[minillm] <n> check(s) skipped:" with the reasons (on stderr, which ctest
# captures). Matching that line turns the skip into a failure, and
# outputOnFailure shows the reasons. Running one binary by hand still skips
# and prints the summary, as minillm's tests do.
function(mm_add_test name)
  cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
  add_executable(test_${name} ${ARG_SOURCES} "${MINILLM_DIR}/tests/common/doctest_main.cpp")
  target_link_libraries(test_${name} PRIVATE mm_test_common ${ARG_LIBS})
  mm_target(test_${name})
  add_test(NAME ${name} COMMAND test_${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 1200
    FAIL_REGULAR_EXPRESSION "\\[minillm\\] [0-9]+ check\\(s\\) skipped")
  if(MINILLM_SANITIZER STREQUAL "address")
    set_tests_properties(${name} PROPERTIES
      ENVIRONMENT "MTL_DEBUG_LAYER=1;MTL_SHADER_VALIDATION=1")
  endif()
endfunction()

mm_add_test(device
  SOURCES metal/test_device.cpp
  LIBS mm_metal)

# One executable per kernel family. minillm_ops brings minillm's ref:: (the
# oracle) and minillm_loader its convert_to_f32 / quantize_q8_0, which define
# what a BF16 or Q8_0 weight stands for.
foreach(family matmul norm rope attention elementwise)
  mm_add_test(${family}
    SOURCES kernels/test_${family}.cpp
    LIBS mm_metal minillm_ops minillm_loader)
endforeach()

# The whole model: hidden states and greedy ids against torch, greedy ids
# against minillm's CPU engine, batching. Without the checkpoint every one of
# its checks skips, and so the ctest run fails; say so at configure time.
if(NOT EXISTS "${MINILLM_MODELS_DIR}/SmolLM2-135M/model.safetensors")
  message(WARNING "minillm-metal: no checkpoint at ${MINILLM_MODELS_DIR}/SmolLM2-135M: "
                  "test_gpu_model will skip and ctest will fail. See README: Getting the "
                  "model, or pass -DMINILLM_MODELS_DIR=<dir holding SmolLM2-135M/>.")
endif()
mm_add_test(gpu_model
  SOURCES model/test_gpu_model.cpp
  LIBS mm_model minillm_tokenizer)
