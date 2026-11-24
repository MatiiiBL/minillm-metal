// RoPE on the GPU against minillm's ref:: and torch, with minillm's
// position-dependent tolerance (tests/common/tolerances.h: rope_tolerance).

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/tolerances.h"
#include "metal/model_ops.h"
#include "minillm/ops.h"
#include "support/gpu.h"

namespace mt = minillm::test;
namespace gops = minillm::metal::ops;
using minillm::Shape;
using minillm::Tensor;
using minillm::metal::GInts;
using minillm::metal::GTensor;
using minillm::metal::ops::Impl;
using namespace minillm::metal::test;

namespace {

constexpr Impl kImpls[] = {Impl::kNaive, Impl::kFast};

void check_random(std::int64_t n, std::int64_t hq, std::int64_t hk, std::int64_t hd,
                  std::vector<std::int64_t> positions, float theta, Impl impl, std::uint64_t seed,
                  bool with_k = true) {
  Tensor q = mt::random_tensor(Shape{n, hq, hd}, seed);
  Tensor k = mt::random_tensor(Shape{n, hk, hd}, seed + 1);
  const GTensor gq = up(q);
  const GTensor gk = up(k);
  const std::vector<std::int32_t> pos32 = narrow(positions);
  const GInts gpos = ints(pos32);
  minillm::ref::rope(q, with_k ? &k : nullptr, positions, theta);
  run([&](auto& d, auto& b) { gops::rope(d, b, gq, with_k ? &gk : nullptr, gpos, theta, impl); });
  const std::int64_t max_pos = *std::max_element(positions.begin(), positions.end());
  const mt::Tolerance t = mt::rope_tolerance(max_pos);
  const std::string what = std::string("rope ") + label(impl) + " n=" + std::to_string(n) +
                           " hd=" + std::to_string(hd) + " max_pos=" + std::to_string(max_pos);
  mt::assert_allclose(gq.host(), q, t, what + " q");
  mt::assert_allclose(gk.host(), k, t, what + " k");
}

}  // namespace

TEST_CASE("rope matches ref:: at small and large positions, for q and k") {
  for (const Impl impl : kImpls) {
    check_random(5, 9, 3, 64, {0, 1, 2, 3, 4}, 100000.0f, impl, 1);
    check_random(3, 2, 1, 8, {7, 100, 4000}, 10000.0f, impl, 2);
    check_random(4, 9, 3, 64, {8188, 8189, 8190, 8191}, 100000.0f, impl, 3);
    check_random(1, 9, 3, 128, {300}, 500000.0f, impl, 4);
    // Positions need not be sorted or distinct.
    check_random(4, 4, 2, 16, {5, 5, 0, 2}, 10000.0f, impl, 5);
  }
}

TEST_CASE("rope with k = nullptr rotates q alone") {
  for (const Impl impl : kImpls) {
    Tensor q = mt::random_tensor(Shape{2, 3, 8}, 11);
    const Tensor k_before = mt::random_tensor(Shape{2, 1, 8}, 12);
    const GTensor gq = up(q);
    const GTensor gk = up(k_before);
    const std::vector<std::int32_t> pos = {3, 9};
    const GInts gpos = ints(pos);
    const std::vector<std::int64_t> pos64 = {3, 9};
    minillm::ref::rope(q, nullptr, pos64, 10000.0f);
    run([&](auto& d, auto& b) { gops::rope(d, b, gq, nullptr, gpos, 10000.0f, impl); });
    mt::assert_allclose(gq.host(), q, mt::rope_tolerance(9), std::string("rope q only ") + label(impl));
    mt::assert_allclose(gk.host(), k_before, mt::tol::kElementwise, "k untouched");
  }
}

TEST_CASE("rope matches torch on the golden data") {
  for (const char* name : {"small", "model", "offset"}) {
    const std::string base = std::string("ops/rope_") + name + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "q.npy", base + "k.npy", base + "positions.npy",
                                 base + "theta.npy", base + "q_out.npy", base + "k_out.npy"});
    const Tensor q = mt::oracle_npy(base + "q.npy").to_tensor();
    const Tensor k = mt::oracle_npy(base + "k.npy").to_tensor();
    const std::vector<std::int64_t> positions = mt::oracle_npy(base + "positions.npy").as_i64();
    const float theta = mt::oracle_npy(base + "theta.npy").as_f32().at(0);
    const Tensor q_out = mt::oracle_npy(base + "q_out.npy").to_tensor();
    const Tensor k_out = mt::oracle_npy(base + "k_out.npy").to_tensor();
    const std::int64_t max_pos = *std::max_element(positions.begin(), positions.end());
    for (const Impl impl : kImpls) {
      const GTensor gq = up(q);
      const GTensor gk = up(k);
      const std::vector<std::int32_t> pos32 = narrow(positions);
      const GInts gpos = ints(pos32);
      run([&](auto& d, auto& b) { gops::rope(d, b, gq, &gk, gpos, theta, impl); });
      const std::string what = std::string("rope ") + label(impl) + " " + name + " vs torch";
      mt::assert_allclose(gq.host(), q_out, mt::rope_tolerance(max_pos), what + " q");
      mt::assert_allclose(gk.host(), k_out, mt::rope_tolerance(max_pos), what + " k");
    }
  }
}

TEST_CASE("rope and rope_store_kv with head_dim 0 are no-ops, as ref::rope is") {
  // head_dim 0 is even, so it passes validation; ref::rope does nothing with
  // it. The launchers must not bind inv_freq's null data (setBytes refuses
  // nil, and the debug layer aborts on it).
  Tensor q = Tensor::zeros(Shape{2, 3, 0});
  Tensor k = Tensor::zeros(Shape{2, 1, 0});
  const std::vector<std::int64_t> pos64 = {0, 1};
  minillm::ref::rope(q, &k, pos64, 10000.0f);
  minillm::metal::Device& d = device();
  const std::vector<std::int32_t> pos = {0, 1};
  const GInts gpos = ints(pos);
  for (const Impl impl : kImpls) {
    minillm::metal::Batch b = d.batch();
    const GTensor gq = zeros(Shape{2, 3, 0});
    const GTensor gk = zeros(Shape{2, 1, 0});
    CHECK_NOTHROW(gops::rope(d, b, gq, &gk, gpos, 10000.0f, impl));
    CHECK_NOTHROW(gops::rope(d, b, gq, nullptr, gpos, 10000.0f, impl));
    CHECK(b.dispatches() == 0);
    b.run();
  }
  // The forward pass's fused form: 2 tokens of 3 q heads and 1 KV head.
  minillm::metal::Batch b = d.batch();
  const GTensor qkv = zeros(Shape{2, 0});
  const GTensor q_out = zeros(Shape{2, 3, 0});
  const GTensor k_cache = zeros(Shape{1, 4, 1, 0});
  const GTensor v_cache = zeros(Shape{1, 4, 1, 0});
  CHECK_NOTHROW(gops::rope_store_kv(d, b, qkv, q_out, k_cache, v_cache, 2, 0, 10000.0f));
  CHECK(b.dispatches() == 0);
  b.run();
}

TEST_CASE("rope validates its arguments") {
  minillm::metal::Device& d = device();
  minillm::metal::Batch b = d.batch();
  const std::vector<std::int32_t> pos = {0, 1};
  const GInts gpos = ints(pos);
  for (const Impl impl : kImpls) {
    const GTensor odd = zeros(Shape{2, 1, 7});
    CHECK_THROWS_AS(gops::rope(d, b, odd, nullptr, gpos, 10000.0f, impl), std::invalid_argument);
    const GTensor three = zeros(Shape{3, 1, 8});
    CHECK_THROWS_AS(gops::rope(d, b, three, nullptr, gpos, 10000.0f, impl), std::invalid_argument);
    const GTensor q = zeros(Shape{2, 1, 8});
    const GTensor k = zeros(Shape{2, 1, 16});
    CHECK_THROWS_AS(gops::rope(d, b, q, &k, gpos, 10000.0f, impl), std::invalid_argument);
    CHECK_THROWS_AS(gops::rope(d, b, q, nullptr, gpos, 0.0f, impl), std::invalid_argument);
  }
  CHECK(b.dispatches() == 0);
}
