# minillm-metal — a Metal GPU backend for minillm.
#
# minillm itself is NOT vendored or modified. It is built out of tree, from
# MINILLM_DIR, into this build directory: we reuse its loader, its frozen
# scalar reference (minillm::ref, the oracle every GPU kernel is checked
# against), its CPU engine (the baseline every speed-up is measured against)
# and its test harness and tolerance file (so the tolerance policy is the same
# one, not a copy that could drift).

cmake_minimum_required(VERSION 3.24)
project(minillm_metal VERSION 0.1.0 LANGUAGES CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "minillm-metal needs macOS: it is a Metal backend")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# minillm, out of tree
# ---------------------------------------------------------------------------
set(MINILLM_DIR "$ENV{HOME}/Projects/LLMInferenceEngine"
    CACHE PATH "minillm source tree (read only; built into this build directory)")
if(NOT EXISTS "${MINILLM_DIR}/include/minillm/ops.h")
  message(FATAL_ERROR "MINILLM_DIR='${MINILLM_DIR}' is not a minillm checkout "
                      "(no include/minillm/ops.h). Pass -DMINILLM_DIR=<path>.")
endif()

# Shared with minillm's own CMakeLists: one sanitizer setting for both, so an
# ASan build instruments minillm's code too.
set(MINILLM_SANITIZER "none" CACHE STRING "Sanitizer: none | address")
set_property(CACHE MINILLM_SANITIZER PROPERTY STRINGS none address)
set(MINILLM_BUILD_TESTS OFF CACHE BOOL "minillm's own tests (not built here)" FORCE)
set(MINILLM_BUILD_BENCH OFF CACHE BOOL "minillm's own bench (not built here)" FORCE)
# The PyTorch golden data comes from minillm's oracle/data/. The checkpoint
# lives in this repo's models/ (gitignored; see README).
set(MINILLM_ORACLE_DIR "${MINILLM_DIR}/oracle/data"
    CACHE PATH "Directory holding minillm's generated oracle .npy files")
set(MINILLM_MODELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/models"
    CACHE PATH "Directory holding the SmolLM2-135M checkpoint")
add_subdirectory("${MINILLM_DIR}" "${CMAKE_BINARY_DIR}/minillm" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# Compile options for our own targets. Warnings are errors here; minillm's
# targets keep minillm's settings.
# ---------------------------------------------------------------------------
add_library(mm_common INTERFACE)
target_compile_features(mm_common INTERFACE cxx_std_20)
target_compile_options(mm_common INTERFACE
  -Wall -Wextra -Wpedantic
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
if(MINILLM_SANITIZER STREQUAL "address")
  target_compile_options(mm_common INTERFACE
    -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -g)
  target_link_options(mm_common INTERFACE -fsanitize=address,undefined)
elseif(NOT MINILLM_SANITIZER STREQUAL "none")
  message(FATAL_ERROR "minillm-metal: unknown MINILLM_SANITIZER '${MINILLM_SANITIZER}'")
endif()

# mm_target(<target>): our warning policy on a target we own.
function(mm_target target)
  target_link_libraries(${target} PRIVATE mm_common)
  set_target_properties(${target} PROPERTIES COMPILE_WARNING_AS_ERROR ON)
endfunction()

# ---------------------------------------------------------------------------
# doctest — the only third-party dependency of this repo. Same pin as minillm.
# ---------------------------------------------------------------------------
include(FetchContent)
FetchContent_Declare(doctest
  URL           https://github.com/doctest/doctest/archive/refs/tags/v2.4.12.tar.gz
  URL_HASH      SHA256=73381c7aa4dee704bd935609668cf41880ea7f19fa0504a200e13b74999c2d70
  SOURCE_SUBDIR doctest
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(doctest)
add_library(doctest INTERFACE)
target_include_directories(doctest SYSTEM INTERFACE "${doctest_SOURCE_DIR}")
add_library(doctest::doctest ALIAS doctest)

# ---------------------------------------------------------------------------
# Generated sources
#   msl_sources.cpp — kernels/*.metal as byte arrays. There is no offline
#                     `metal` compiler on this machine, so the MSL is compiled
#                     at run time with MTLDevice newLibraryWithSource.
#   build_info.cpp  — this repo's and minillm's commits, regenerated on every
#                     build so a benchmark always records what it ran.
# ---------------------------------------------------------------------------
set(MM_GENERATED_DIR "${CMAKE_BINARY_DIR}/generated")
add_custom_target(mm_build_info_gen
  BYPRODUCTS "${MM_GENERATED_DIR}/build_info.cpp"
  COMMAND "${CMAKE_COMMAND}"
          -DREPO_DIR=${CMAKE_CURRENT_SOURCE_DIR}
          -DMINILLM_DIR=${MINILLM_DIR}
          -DBUILD_TYPE=${CMAKE_BUILD_TYPE}
          -DSANITIZER=${MINILLM_SANITIZER}
          -DCOMPILER=${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}
          -DOUT=${MM_GENERATED_DIR}/build_info.cpp
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_info.cmake"
  VERBATIM)

add_subdirectory(src)

enable_testing()
add_subdirectory(tests)
add_subdirectory(bench)

message(STATUS "minillm-metal: build type ${CMAKE_BUILD_TYPE}, sanitizer ${MINILLM_SANITIZER}")
message(STATUS "minillm-metal: minillm    ${MINILLM_DIR}")
message(STATUS "minillm-metal: oracle dir ${MINILLM_ORACLE_DIR}")
message(STATUS "minillm-metal: models dir ${MINILLM_MODELS_DIR}")
