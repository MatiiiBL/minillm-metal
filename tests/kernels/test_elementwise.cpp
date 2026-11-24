// silu_mul, add and embedding on the GPU against minillm's ref:: and torch.

#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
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
namespace gops = minillm::metal::ops;
using minillm::DType;
using minillm::Shape;
using minillm::Tensor;
using minillm::metal::GInts;
using minillm::metal::GTensor;
using minillm::metal::ops::Impl;
using namespace minillm::metal::test;

namespace {

constexpr Impl kImpls[] = {Impl::kNaive, Impl::kFast};

/// Bit-for-bit equality, for ops that are a copy or a conversion.
void check_identical(const Tensor& actual, const Tensor& expected, const std::string& what) {
  REQUIRE(actual.shape() == expected.shape());
  CHECK_MESSAGE(std::memcmp(actual.data(), expected.data(), expected.nbytes()) == 0, what);
}

}  // namespace

TEST_CASE("silu_mul and add match ref:: in and out of place") {
  const std::int64_t shapes[][2] = {{1, 1536}, {8, 1536}, {3, 7}, {130, 1536}, {1, 1}};
  for (const Impl impl : kImpls) {
    std::uint64_t seed = 1;
    for (const auto& s : shapes) {
      Tensor a = mt::random_tensor(Shape{s[0], s[1]}, ++seed);
      const Tensor bt = mt::random_tensor(Shape{s[0], s[1]}, ++seed);
      for (std::int64_t i = 0; i < a.numel(); ++i) a.f32()[i] *= 6.0f;  // reach exp's tails
      const std::string shape = "[" + std::to_string(s[0]) + ", " + std::to_string(s[1]) + "]";

      Tensor silu_expected = Tensor::empty(a.shape());
      minillm::ref::silu_mul(a, bt, silu_expected);
      Tensor add_expected = Tensor::empty(a.shape());
      minillm::ref::add(a, bt, add_expected);

      const GTensor ga = up(a), gb = up(bt), gout = zeros(a.shape());
      const GTensor g_alias_gate = up(a), g_alias_add = up(bt);
      run([&](auto& d, auto& b) {
        gops::silu_mul(d, b, ga, gb, gout, impl);
        gops::silu_mul(d, b, g_alias_gate, gb, g_alias_gate, impl);
        gops::add(d, b, ga, g_alias_add, g_alias_add, impl);
      });
      mt::assert_allclose(gout.host(), silu_expected, tol::kElementwise,
                          std::string("silu_mul ") + label(impl) + " " + shape);
      mt::assert_allclose(g_alias_gate.host(), silu_expected, tol::kElementwise,
                          std::string("silu_mul out=gate ") + label(impl) + " " + shape);
      mt::assert_allclose(g_alias_add.host(), add_expected, tol::kElementwise,
                          std::string("add out=b ") + label(impl) + " " + shape);
    }
  }
}

TEST_CASE("silu_mul and add match torch on the golden data") {
  for (const char* name : {"small", "model"}) {
    const std::string sb = std::string("ops/silu_mul_") + name + "_";
    const std::string ab = std::string("ops/add_") + name + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({sb + "gate.npy", sb + "up.npy", sb + "out.npy", ab + "a.npy",
                                 ab + "b.npy", ab + "out.npy"});
    const Tensor gate = mt::oracle_npy(sb + "gate.npy").to_tensor();
    const Tensor upt = mt::oracle_npy(sb + "up.npy").to_tensor();
    const Tensor silu_out = mt::oracle_npy(sb + "out.npy").to_tensor();
    const Tensor a = mt::oracle_npy(ab + "a.npy").to_tensor();
    const Tensor bt = mt::oracle_npy(ab + "b.npy").to_tensor();
    const Tensor add_out = mt::oracle_npy(ab + "out.npy").to_tensor();
    for (const Impl impl : kImpls) {
      const GTensor gg = up(gate), gu = up(upt), gs = zeros(gate.shape());
      const GTensor ga = up(a), gb = up(bt), gsum = zeros(a.shape());
      run([&](auto& d, auto& b) {
        gops::silu_mul(d, b, gg, gu, gs, impl);
        gops::add(d, b, ga, gb, gsum, impl);
      });
      mt::assert_allclose(gs.host(), silu_out, tol::kElementwise,
                          std::string("silu_mul ") + label(impl) + " " + name + " vs torch");
      mt::assert_allclose(gsum.host(), add_out, tol::kElementwise,
                          std::string("add ") + label(impl) + " " + name + " vs torch");
    }
  }
}

TEST_CASE("embedding is bit for bit ref:: on convert_to_f32(table), for every format") {
  const Tensor table = mt::random_tensor(Shape{300, 96}, 5);
  const std::vector<std::int32_t> ids = {0, 299, 17, 17, 150, 3, 298};
  for (const Impl impl : kImpls) {
    for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
      const Tensor stored = dtype == DType::F32    ? table
                            : dtype == DType::BF16 ? minillm::convert_to_bf16(table)
                                                   : minillm::quantize_q8_0(table);
      Tensor expected = Tensor::empty(Shape{static_cast<std::int64_t>(ids.size()), 96});
      minillm::ref::embedding(minillm::convert_to_f32(stored), ids, expected);
      const GTensor gt = up(stored);
      const GInts gids = ints(ids);
      const GTensor gout = zeros(expected.shape());
      run([&](auto& d, auto& b) { gops::embedding(d, b, gt, gids, gout, impl); });
      check_identical(gout.host(), expected,
                      std::string("embedding ") + label(impl) + " " + minillm::dtype_name(dtype));
    }
  }
}

TEST_CASE("embedding matches torch on the golden data") {
  for (const char* name : {"small", "model"}) {
    const std::string base = std::string("ops/embedding_") + name + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "table.npy", base + "ids.npy", base + "out.npy"});
    const Tensor table = mt::oracle_npy(base + "table.npy").to_tensor();
    const std::vector<std::int32_t> ids = mt::oracle_npy(base + "ids.npy").as_i32_narrowing();
    const Tensor expected = mt::oracle_npy(base + "out.npy").to_tensor();
    for (const Impl impl : kImpls) {
      const GTensor gt = up(table);
      const GInts gids = ints(ids);
      const GTensor gout = zeros(expected.shape());
      run([&](auto& d, auto& b) { gops::embedding(d, b, gt, gids, gout, impl); });
      check_identical(gout.host(), expected, std::string("embedding ") + label(impl) + " " + name);
    }
  }
}

TEST_CASE("embedding refuses a q8_0 table whose rows are not whole blocks, and binds nothing for zero ids") {
  minillm::metal::Device& d = device();
  // A hand-built table (GTensor is an aggregate; gpu_zeros refuses this
  // shape): 10 rows of 48 are 15 whole blocks of bytes, but row r would be
  // read from block r * (48 / 32) = r, overlapping row r - 1.
  GTensor table;
  table.buffer = d.alloc(minillm::dtype_nbytes(DType::Q8_0, 10 * 48));
  table.shape = Shape{10, 48};
  table.dtype = DType::Q8_0;
  const std::vector<std::int32_t> ids = {1, 2};
  const GInts gids = ints(ids);
  // Zero ids into a zero-row view at the very end of its buffer: its offset
  // equals the buffer's length, which Metal does not let us bind.
  const GTensor small = zeros(Shape{10, 8});
  const GInts none = ints(std::vector<std::int32_t>{});
  const GTensor tail = zeros(Shape{4, 8}).rows(4, 0);
  for (const Impl impl : kImpls) {
    minillm::metal::Batch b = d.batch();
    CHECK_THROWS_AS(gops::embedding(d, b, table, gids, zeros(Shape{2, 48}), impl), std::invalid_argument);
    CHECK_NOTHROW(gops::embedding(d, b, small, none, tail, impl));
    CHECK(b.dispatches() == 0);
    b.run();
  }
}

TEST_CASE("elementwise ops validate shapes") {
  minillm::metal::Device& d = device();
  minillm::metal::Batch b = d.batch();
  const std::vector<std::int32_t> ids = {1, 2};
  const GInts gids = ints(ids);
  for (const Impl impl : kImpls) {
    CHECK_THROWS_AS(gops::add(d, b, zeros(Shape{2, 3}), zeros(Shape{3, 2}), zeros(Shape{2, 3}), impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(gops::silu_mul(d, b, zeros(Shape{4}), zeros(Shape{4}), zeros(Shape{5}), impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(gops::embedding(d, b, zeros(Shape{10, 4}), gids, zeros(Shape{3, 4}), impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(gops::embedding(d, b, zeros(Shape{10, 4}), gids, zeros(Shape{2, 5}), impl),
                    std::invalid_argument);
  }
  CHECK(b.dispatches() == 0);
}
