// rmsnorm and softmax on the GPU against minillm's ref:: and torch.

#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/tolerances.h"
#include "minillm/ops.h"
#include "support/gpu.h"

namespace mt = minillm::test;
namespace tol = minillm::test::tol;
namespace gops = minillm::metal::ops;
using minillm::Shape;
using minillm::Tensor;
using minillm::metal::GTensor;
using minillm::metal::ops::Impl;
using namespace minillm::metal::test;

namespace {

constexpr Impl kRmsnormImpls[] = {Impl::kNaive, Impl::kFast};
constexpr Impl kSoftmaxImpls[] = {Impl::kNaive, Impl::kFast};

std::string shape_str(std::int64_t m, std::int64_t k) {
  return "[" + std::to_string(m) + ", " + std::to_string(k) + "]";
}

}  // namespace

TEST_CASE("rmsnorm matches ref:: on random rows, in place and out of place") {
  const std::int64_t shapes[][2] = {{1, 576}, {8, 576}, {5, 7}, {3, 1536}, {130, 576}, {1, 4096}};
  for (const Impl impl : kRmsnormImpls) {
    std::uint64_t seed = 1;
    for (const auto& s : shapes) {
      const Tensor x = mt::random_tensor(Shape{s[0], s[1]}, ++seed);
      const Tensor w = mt::random_tensor_uniform(Shape{s[1]}, ++seed, 0.5f, 1.5f);
      Tensor expected = Tensor::empty(x.shape());
      minillm::ref::rmsnorm(x, w, 1e-5f, expected);

      const GTensor gx = up(x);
      const GTensor gw = up(w);
      const GTensor gout = zeros(x.shape());
      run([&](auto& d, auto& b) { gops::rmsnorm(d, b, gx, gw, 1e-5f, gout, impl); });
      mt::assert_allclose(gout.host(), expected, tol::kReduction,
                          std::string("rmsnorm ") + label(impl) + " " + shape_str(s[0], s[1]));

      const GTensor inplace = up(x);
      run([&](auto& d, auto& b) { gops::rmsnorm(d, b, inplace, gw, 1e-5f, inplace, impl); });
      mt::assert_allclose(inplace.host(), expected, tol::kReduction,
                          std::string("rmsnorm in place ") + label(impl) + " " +
                              shape_str(s[0], s[1]));
    }
  }
}

TEST_CASE("rmsnorm matches torch on the golden data") {
  for (const char* name : {"small", "model"}) {
    const std::string base = std::string("ops/rmsnorm_") + name + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "x.npy", base + "weight.npy", base + "eps.npy", base + "out.npy"});
    const Tensor x = mt::oracle_npy(base + "x.npy").to_tensor();
    const Tensor w = mt::oracle_npy(base + "weight.npy").to_tensor();
    const float eps = mt::oracle_npy(base + "eps.npy").as_f32().at(0);
    const Tensor expected = mt::oracle_npy(base + "out.npy").to_tensor();
    for (const Impl impl : kRmsnormImpls) {
      const GTensor gx = up(x);
      const GTensor gw = up(w);
      const GTensor gout = zeros(x.shape());
      run([&](auto& d, auto& b) { gops::rmsnorm(d, b, gx, gw, eps, gout, impl); });
      mt::assert_allclose(gout.host(), expected, tol::kReduction,
                          std::string("rmsnorm ") + label(impl) + " " + name + " vs torch");
    }
  }
}

TEST_CASE("softmax matches ref:: on random rows, including a full vocabulary row") {
  const std::int64_t shapes[][2] = {{4, 8}, {9, 128}, {1, 49152}, {3, 1000}, {64, 33}, {2, 1}};
  for (const Impl impl : kSoftmaxImpls) {
    std::uint64_t seed = 10;
    for (const auto& s : shapes) {
      Tensor x = mt::random_tensor(Shape{s[0], s[1]}, ++seed);
      // Logit-sized values, so the max subtraction matters.
      for (std::int64_t i = 0; i < x.numel(); ++i) x.f32()[i] *= 8.0f;
      const GTensor g = up(x);
      minillm::ref::softmax(x);
      run([&](auto& d, auto& b) { gops::softmax(d, b, g, impl); });
      mt::assert_allclose(g.host(), x, tol::kReduction,
                          std::string("softmax ") + label(impl) + " " + shape_str(s[0], s[1]));
    }
  }
}

TEST_CASE("softmax is shift invariant: logits near 1000 give the same result as near 0") {
  for (const Impl impl : kSoftmaxImpls) {
    const Tensor base = mt::random_tensor(Shape{3, 300}, 99);
    Tensor shifted = mt::random_tensor(Shape{3, 300}, 99);
    for (std::int64_t i = 0; i < shifted.numel(); ++i) shifted.f32()[i] += 1000.0f;
    const GTensor g0 = up(base);
    const GTensor g1 = up(shifted);
    run([&](auto& d, auto& b) {
      gops::softmax(d, b, g0, impl);
      gops::softmax(d, b, g1, impl);
    });
    // Adding 1000 rounds each logit to a multiple of 2^-14, so the inputs are
    // not exactly shifted copies; the outputs agree to that rounding.
    mt::assert_allclose(g1.host(), g0.host(), tol::kReduction,
                        std::string("softmax shift ") + label(impl));
  }
}

TEST_CASE("softmax matches torch on the golden data") {
  for (const char* name : {"small", "model", "wide"}) {
    const std::string base = std::string("ops/softmax_") + name + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "x.npy", base + "out.npy"});
    const Tensor x = mt::oracle_npy(base + "x.npy").to_tensor();
    const Tensor expected = mt::oracle_npy(base + "out.npy").to_tensor();
    for (const Impl impl : kSoftmaxImpls) {
      const GTensor g = up(x);
      run([&](auto& d, auto& b) { gops::softmax(d, b, g, impl); });
      mt::assert_allclose(g.host(), expected, tol::kReduction,
                          std::string("softmax ") + label(impl) + " " + name + " vs torch");
    }
  }
}

TEST_CASE("rmsnorm and softmax validate their arguments") {
  minillm::metal::Device& d = device();
  minillm::metal::Batch b = d.batch();
  for (const Impl impl : kRmsnormImpls) {
    CHECK_THROWS_AS(gops::rmsnorm(d, b, zeros(Shape{2, 8}), zeros(Shape{7}), 1e-5f, zeros(Shape{2, 8}), impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(gops::rmsnorm(d, b, zeros(Shape{2, 8}), zeros(Shape{8}), 1e-5f, zeros(Shape{3, 8}), impl),
                    std::invalid_argument);
  }
  for (const Impl impl : kSoftmaxImpls) {
    CHECK_THROWS_AS(gops::softmax(d, b, zeros(Shape{2, 2, 2}), impl), std::invalid_argument);
  }
  CHECK(b.dispatches() == 0);
}
