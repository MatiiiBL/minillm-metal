// minillm-metal — common.metal
//
// Compiled first, in the same translation unit as every other kernel file
// (see Device::kernel), so everything here is visible to all of them.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
