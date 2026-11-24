# kernels/*.metal -> generated/msl_sources.cpp (defined here, next to its only
# consumer, so the build rule is attached to mm_metal).
file(GLOB MM_MSL_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/kernels/*.metal")
add_custom_command(
  OUTPUT "${MM_GENERATED_DIR}/msl_sources.cpp"
  COMMAND "${CMAKE_COMMAND}"
          -DKERNEL_DIR=${PROJECT_SOURCE_DIR}/kernels
          -DOUT=${MM_GENERATED_DIR}/msl_sources.cpp
          -P "${PROJECT_SOURCE_DIR}/cmake/embed_msl.cmake"
  DEPENDS ${MM_MSL_SOURCES} "${PROJECT_SOURCE_DIR}/kernels/params.h"
          "${PROJECT_SOURCE_DIR}/cmake/embed_msl.cmake"
  COMMENT "Embedding kernels/*.metal"
  VERBATIM)

# mm_metal: the Metal runtime (device.mm), the embedded MSL, and build info.
add_library(mm_metal STATIC
  metal/device.mm
  metal/gtensor.cpp
  metal/ops.cpp
  metal/model_ops.cpp
  "${MM_GENERATED_DIR}/msl_sources.cpp"
  "${MM_GENERATED_DIR}/build_info.cpp")
add_dependencies(mm_metal mm_build_info_gen)
target_include_directories(mm_metal PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}")
target_link_libraries(mm_metal PUBLIC minillm_tensor "-framework Metal" "-framework Foundation")
mm_target(mm_metal)

# mm_model: SmolLM2 (any Llama-architecture checkpoint minillm loads) on the
# GPU. Links minillm_model for the config, the loader and the BF16 / Q8_0
# weight conversions, so both engines run exactly the same weights.
add_library(mm_model STATIC model/gpu_model.cpp)
target_link_libraries(mm_model PUBLIC mm_metal minillm_model)
mm_target(mm_model)
