// matmul on the GPU: every implementation and weight format against
// minillm's ref::matmul (on convert_to_f32 of the weight, as minillm's own
// contract defines the BF16 and Q8_0 cases) and against torch's golden data.

#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/tolerances.h"
#include "minillm/loader.h"
#include "minillm/ops.h"
#include "support/gpu.h"

namespace mt = minillm::test;
namespace tol = minillm::test::tol;
using minillm::DType;
using minillm::Shape;
using minillm::Tensor;
using minillm::metal::GTensor;
using minillm::metal::ops::Impl;
using minillm::metal::Device;
using namespace minillm::metal::test;

namespace {

constexpr Impl kImpls[] = {Impl::kNaive};

/// A weight in `dtype`, and the F32 matrix it stands for.
struct Weight {
  Tensor stored;
  Tensor as_f32;
};

Weight make_weight(std::int64_t n, std::int64_t k, DType dtype, std::uint64_t seed) {
  const Tensor w = mt::random_tensor(Shape{n, k}, seed);
  Weight out;
  if (dtype == DType::F32) out.stored = w;
  if (dtype == DType::BF16) out.stored = minillm::convert_to_bf16(w);
  if (dtype == DType::Q8_0) out.stored = minillm::quantize_q8_0(w);
  out.as_f32 = minillm::convert_to_f32(out.stored);
  return out;
}

void check_random(std::int64_t m, std::int64_t n, std::int64_t k, DType dtype, Impl impl,
                  std::uint64_t seed) {
  const Tensor x = mt::random_tensor(Shape{m, k}, seed);
  const Weight w = make_weight(n, k, dtype, seed + 1);
  Tensor expected = Tensor::empty(Shape{m, n});
  minillm::ref::matmul(x, w.as_f32, expected);

  const GTensor gx = up(x);
  const GTensor gw = up(w.stored);
  const GTensor gout = zeros(Shape{m, n});
  run([&](auto& d, auto& b) { minillm::metal::ops::matmul(d, b, gx, gw, gout, impl); });
  mt::assert_allclose(gout.host(), expected, tol::kMatmul,
                      std::string("matmul ") + label(impl) + " " + minillm::dtype_name(dtype) +
                          " m=" + std::to_string(m) + " n=" + std::to_string(n) +
                          " k=" + std::to_string(k));
}

}  // namespace

TEST_CASE("matmul matches ref:: for every weight format, at model shapes and awkward ones") {
  struct Case {
    std::int64_t m, n, k;
  };
  // The model's shapes (decode m = 1, small batches, prefill lengths), plus
  // m and n that are not multiples of any tile size.
  const Case cases[] = {{1, 576, 576},  {1, 192, 576},   {1, 1536, 576}, {1, 576, 1536},
                        {2, 576, 576},  {4, 1536, 576},  {8, 576, 1536}, {5, 96, 64},
                        {17, 40, 96},   {33, 576, 576},  {64, 192, 576}, {79, 1536, 576},
                        {128, 576, 1536}, {3, 1, 32},    {1, 33, 32}};
  for (const Impl impl : kImpls) {
    for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
      std::uint64_t seed = 100;
      for (const Case& c : cases) check_random(c.m, c.n, c.k, dtype, impl, seed += 7);
    }
  }
}

TEST_CASE("matmul handles a k that is not a multiple of 4 (f32 and bf16)") {
  for (const Impl impl : kImpls) {
    for (const DType dtype : {DType::F32, DType::BF16}) {
      check_random(3, 10, 7, dtype, impl, 5);
      check_random(1, 70, 13, dtype, impl, 6);
      check_random(9, 33, 37, dtype, impl, 7);
    }
  }
}

TEST_CASE("matmul over the LM head shape: 49152 rows") {
  for (const Impl impl : kImpls) {
    for (const DType dtype : {DType::BF16, DType::Q8_0}) check_random(1, 49152, 576, dtype, impl, 77);
  }
}

TEST_CASE("matmul matches torch on the golden data") {
  for (const char* name : {"small", "qkv", "kv", "mlp_up", "mlp_down", "lm_head"}) {
    const std::string base = std::string("ops/matmul_") + name + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "x.npy", base + "w.npy", base + "out.npy"});
    const Tensor x = mt::oracle_npy(base + "x.npy").to_tensor();
    const Tensor w = mt::oracle_npy(base + "w.npy").to_tensor();
    const Tensor expected = mt::oracle_npy(base + "out.npy").to_tensor();
    for (const Impl impl : kImpls) {
      const GTensor gout = zeros(expected.shape());
      const GTensor gx = up(x);
      const GTensor gw = up(w);
      run([&](auto& d, auto& b) { minillm::metal::ops::matmul(d, b, gx, gw, gout, impl); });
      const mt::CloseResult r = mt::compare(gout.host(), expected, tol::kMatmul);
      MESSAGE("matmul " << std::string(label(impl)) << " " << std::string(name)
                        << " vs torch: max abs " << r.max_abs_error);
      mt::assert_allclose(gout.host(), expected, tol::kMatmul,
                          std::string("matmul ") + label(impl) + " " + name + " vs torch");
    }
  }
}

TEST_CASE("matmul validates shapes and dtypes before recording anything") {
  const GTensor x = zeros(Shape{2, 64});
  const GTensor w = zeros(Shape{32, 64});
  const GTensor out = zeros(Shape{2, 32});
  for (const Impl impl : kImpls) {
    minillm::metal::Batch b = device().batch();
    Device& d = device();
    CHECK_THROWS_AS(minillm::metal::ops::matmul(d, b, x, zeros(Shape{32, 63}), out, impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(minillm::metal::ops::matmul(d, b, x, w, zeros(Shape{2, 31}), impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(minillm::metal::ops::matmul(d, b, x, w, zeros(Shape{3, 32}), impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(minillm::metal::ops::matmul(d, b, zeros(Shape{2, 64}, DType::BF16), w, out, impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(minillm::metal::ops::matmul(d, b, x, zeros(Shape{32, 64}, DType::F16), out, impl),
                    std::invalid_argument);
    CHECK(b.dispatches() == 0);
  }
}
