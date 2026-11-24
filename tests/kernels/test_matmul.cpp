// matmul on the GPU: every implementation and weight format against
// minillm's ref::matmul (on convert_to_f32 of the weight, as minillm's own
// contract defines the BF16 and Q8_0 cases) and against torch's golden data.

#include <doctest/doctest.h>

#include <cmath>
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
using minillm::metal::Batch;
using minillm::metal::Device;
using namespace minillm::metal::test;

namespace {

constexpr Impl kImpls[] = {Impl::kNaive, Impl::kFast};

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

std::string shape_label(std::int64_t m, std::int64_t n, std::int64_t k, DType dtype) {
  return std::string(minillm::dtype_name(dtype)) + " m=" + std::to_string(m) + " n=" + std::to_string(n) +
         " k=" + std::to_string(k);
}

/// One random matmul, uploaded, with ref::matmul's result. The sweep below
/// makes each once and checks it at every launch choice: nothing here
/// depends on the choice.
struct MatmulCase {
  std::string what;
  GTensor gx, gw;
  Tensor expected;
};

MatmulCase make_case(std::int64_t m, std::int64_t n, std::int64_t k, DType dtype, std::uint64_t seed) {
  const Tensor x = mt::random_tensor(Shape{m, k}, seed);
  const Weight w = make_weight(n, k, dtype, seed + 1);
  MatmulCase c{shape_label(m, n, k, dtype), up(x), up(w.stored), Tensor::empty(Shape{m, n})};
  minillm::ref::matmul(x, w.as_f32, c.expected);
  return c;
}

void check_case(const MatmulCase& c, Impl impl) {
  const GTensor gout = zeros(c.expected.shape());
  run([&](auto& d, auto& b) { minillm::metal::ops::matmul(d, b, c.gx, c.gw, gout, impl); });
  mt::assert_allclose(gout.host(), c.expected, tol::kMatmul,
                      std::string("matmul ") + label(impl) + " " + c.what);
}

void check_random(std::int64_t m, std::int64_t n, std::int64_t k, DType dtype, Impl impl,
                  std::uint64_t seed) {
  check_case(make_case(m, n, k, dtype, seed), impl);
}

/// matmul_add's and matmul_swiglu's inputs, uploaded, with their ref::
/// compositions: res + x · wᵀ, and silu(x · wᵀ) * (x · w_upᵀ).
struct FusedCase {
  std::string what;
  Tensor res;
  GTensor gx, gw, gwu;
  Tensor add_expected, swiglu_expected;
};

FusedCase make_fused_case(std::int64_t m, std::int64_t n, std::int64_t k, DType dtype,
                          std::uint64_t seed) {
  // x scaled by 1/sqrt(k), so the projections come out O(1) as they do in
  // the model. With N(0, 1) x they are ~sqrt(k) ~ 39, and silu(g) * u
  // multiplies g's (tolerated) matmul error by |u|; plain matmul is held to
  // kMatmul at N(0, 1) by the tests above.
  Tensor x = mt::random_tensor(Shape{m, k}, seed);
  const float x_scale = 1.0f / std::sqrt(static_cast<float>(k));
  for (std::int64_t i = 0; i < x.numel(); ++i) x.f32()[i] *= x_scale;
  const Tensor res = mt::random_tensor(Shape{m, n}, seed + 1);
  const Weight w = make_weight(n, k, dtype, seed + 2);
  const Weight w_up = make_weight(n, k, dtype, seed + 3);

  Tensor xw = Tensor::empty(Shape{m, n});
  minillm::ref::matmul(x, w.as_f32, xw);
  Tensor add_expected = Tensor::empty(Shape{m, n});
  minillm::ref::add(res, xw, add_expected);
  Tensor up_xw = Tensor::empty(Shape{m, n});
  minillm::ref::matmul(x, w_up.as_f32, up_xw);
  Tensor swiglu_expected = Tensor::empty(Shape{m, n});
  minillm::ref::silu_mul(xw, up_xw, swiglu_expected);
  return FusedCase{shape_label(m, n, k, dtype), res, up(x), up(w.stored), up(w_up.stored),
                   add_expected, swiglu_expected};
}

/// Runs both fused ops, matmul_add with the residual aliasing its output.
void check_fused(const FusedCase& c, Impl impl) {
  const Shape shape = c.res.shape();
  const GTensor h = up(c.res);  // residual, updated in place
  const GTensor swiglu = zeros(shape);
  const GTensor scratch = zeros(shape);
  const GTensor scratch2 = zeros(shape);
  run([&](auto& d, auto& b) {
    minillm::metal::ops::matmul_add(d, b, c.gx, c.gw, h, h, scratch, impl);
    minillm::metal::ops::matmul_swiglu(d, b, c.gx, c.gw, c.gwu, swiglu, scratch2, impl);
  });
  // A matmul result feeds one more rounding (the add, or silu times up),
  // so the matmul tolerance carries over.
  const std::string what = std::string(label(impl)) + " " + c.what;
  mt::assert_allclose(h.host(), c.add_expected, tol::kMatmul, "matmul_add " + what);
  mt::assert_allclose(swiglu.host(), c.swiglu_expected, tol::kMatmul, "matmul_swiglu " + what);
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

namespace {

namespace gops = minillm::metal::ops;

/// Restores the default launch choices when a test that sweeps them ends.
struct TuningGuard {
  gops::Tuning saved = gops::tuning();
  ~TuningGuard() { gops::tuning() = saved; }
};

}  // namespace

TEST_CASE("every fast launch choice is correct: MMA tiles, matvec cutoff, SIMD-groups per group") {
  TuningGuard guard;
  struct Case {
    std::int64_t m, n, k;
  };
  // matmul, matmul_add and matmul_swiglu, each at every launch choice. With
  // matvec_max_m 1..8, m = 1, 2, 3-4 and 5-8 reach the matvec kernels' NM =
  // 1, 2, 4 and 8 instances (m = 3, 5, 6, 7 with a partial row group), and
  // each m <= 8 also reaches the MMA tiles once max_m is below it; m > 8
  // runs only the MMA tiles; max_m 0 is the launcher's own rule (8 for n <=
  // 960, else 4). k = 40, 48, 88 (8, 16, 24 mod 32) rule the MMA
  // kernels out, so there m <= 8 takes the matvec kernels at any max_m (f32
  // and bf16 only: a Q8_0 row is whole 32-element blocks).
  const Case cases[] = {{1, 576, 576}, {3, 96, 64},    {8, 1536, 576}, {9, 576, 576},
                        {17, 40, 96},  {64, 192, 576}, {79, 576, 1536}, {130, 200, 64},
                        {2, 200, 64},  {6, 72, 576},   {4, 40, 96},    {2, 33, 40},
                        {5, 72, 48},   {8, 100, 88},   {7, 20, 40}};
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    std::uint64_t seed = 900;
    for (const Case& c : cases) {
      seed += 5;
      if (dtype == DType::Q8_0 && c.k % 32 != 0) continue;
      const MatmulCase plain = make_case(c.m, c.n, c.k, dtype, seed);
      const FusedCase fused = make_fused_case(c.m, c.n, c.k, dtype, seed + 1000);
      for (const int tile : {1, 2, 3}) {
        for (const int max_m : {0, 1, 2, 3, 4, 5, 6, 7, 8}) {
          for (const int sgs : {1, 2, 4, 8}) {
            gops::tuning().mma_tile = tile;
            gops::tuning().matvec_max_m = max_m;
            gops::tuning().matvec_simdgroups = sgs;
            INFO("tile " << tile << ", matvec_max_m " << max_m << ", simdgroups " << sgs);
            check_case(plain, Impl::kFast);
            check_fused(fused, Impl::kFast);
          }
        }
      }
    }
  }
}

TEST_CASE("the fast launchers dispatch matvec up to matvec_max_m and SIMD-group MMA above it") {
  // What the benchmarks attribute a measurement to (docs/benchmarks.md): at
  // SmolLM2's k = 576 the default cutoff sends m = 5..8 to the MMA kernel for
  // a wide weight (n = 1536) and to matvec for a narrow one (n = 576).
  const auto kernels = [](std::int64_t m, const std::string& op, std::int64_t n = 1536) {
    const GTensor x = zeros(Shape{m, 576});
    const GTensor w = zeros(Shape{n, 576}, DType::BF16);
    const GTensor out = zeros(Shape{m, n});
    const GTensor scratch = zeros(Shape{m, n});
    Batch b = device().batch();
    b.log_dispatches();
    if (op == "matmul") gops::matmul(device(), b, x, w, out);
    if (op == "add") gops::matmul_add(device(), b, x, w, out, out, scratch);
    if (op == "swiglu") gops::matmul_swiglu(device(), b, x, w, w, out, scratch);
    b.run();
    return b.dispatch_log();
  };
  using V = std::vector<std::string>;
  CHECK(gops::tuning().matvec_max_m == 0);
  CHECK(kernels(1, "matmul") == V{"matvec_fast_bf16_m1"});
  CHECK(kernels(4, "matmul") == V{"matvec_fast_bf16_m4"});
  CHECK(kernels(5, "matmul") == V{"matmul_mma_bf16_32x32"});
  CHECK(kernels(8, "matmul") == V{"matmul_mma_bf16_32x32"});
  CHECK(kernels(1, "add") == V{"matvec_add_bf16_m1"});
  CHECK(kernels(8, "add") == V{"matmul_mma_add_bf16_32x32"});
  CHECK(kernels(1, "swiglu") == V{"matvec_swiglu_bf16_m1"});
  CHECK(kernels(8, "swiglu") == V{"matmul_mma_bf16_32x32", "matmul_mma_bf16_32x32", "silu_mul_fast"});
  CHECK(kernels(5, "matmul", 576) == V{"matvec_fast_bf16_m8"});
  CHECK(kernels(8, "matmul", 960) == V{"matvec_fast_bf16_m8"});
  CHECK(kernels(8, "add", 576) == V{"matvec_add_bf16_m8"});
  CHECK(kernels(9, "add", 576) == V{"matmul_mma_add_bf16_32x32"});
  CHECK(kernels(8, "matmul", 992) == V{"matmul_mma_bf16_32x32"});
}

TEST_CASE("matmul_add and matmul_swiglu match ref:: compositions, residual aliasing out") {
  struct Case {
    std::int64_t m, n, k;
  };
  const Case cases[] = {{1, 576, 576}, {1, 1536, 576}, {4, 576, 1536}, {8, 96, 64},
                        {9, 576, 576}, {33, 1536, 576}, {128, 576, 1536}, {5, 10, 7}};
  for (const Impl impl : kImpls) {
    for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
      std::uint64_t seed = 300;
      for (const Case& c : cases) {
        if (dtype == DType::Q8_0 && c.k % 32 != 0) continue;
        check_fused(make_fused_case(c.m, c.n, c.k, dtype, seed += 11), impl);
      }
    }
  }
}

TEST_CASE("an out-of-range matvec_simdgroups is bounded, never a dispatch that silently computes nothing") {
  // Over 32 SIMD-groups (1024 threads) a threadgroup exceeds every matvec
  // pipeline's limit; Metal then skips the kernel without an error and the
  // output keeps whatever it held (zeros here).
  TuningGuard guard;
  for (const int sgs : {33, 64, 1000, -3}) {
    gops::tuning().matvec_simdgroups = sgs;
    std::uint64_t seed = 950;
    for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
      for (const std::int64_t m : {1, 4}) {
        INFO("matvec_simdgroups " << sgs);
        check_random(m, 576, 576, dtype, Impl::kFast, seed += 5);
      }
    }
  }
}

TEST_CASE("a q8_0 weight whose rows are not whole blocks is refused, not misread") {
  // minillm's rule: a Q8_0 tensor's last dimension is a multiple of 32.
  CHECK_THROWS_AS(zeros(Shape{2, 48}, DType::Q8_0), std::invalid_argument);
  // GTensor is an aggregate, so such a weight can still reach the launchers:
  // 2 rows of 48 are 3 whole blocks of bytes, but row 1 would be read from
  // block 1, the second half of row 0.
  GTensor w;
  w.buffer = device().alloc(minillm::dtype_nbytes(DType::Q8_0, 96));
  w.shape = Shape{2, 48};
  w.dtype = DType::Q8_0;
  const GTensor x = zeros(Shape{1, 48});
  const GTensor out = zeros(Shape{1, 2});
  const GTensor scratch = zeros(Shape{1, 2});
  for (const Impl impl : kImpls) {
    minillm::metal::Batch b = device().batch();
    Device& d = device();
    CHECK_THROWS_AS(gops::matmul(d, b, x, w, out, impl), std::invalid_argument);
    CHECK_THROWS_AS(gops::matmul_add(d, b, x, w, out, out, scratch, impl), std::invalid_argument);
    CHECK_THROWS_AS(gops::matmul_swiglu(d, b, x, w, w, out, scratch, impl), std::invalid_argument);
    CHECK(b.dispatches() == 0);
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
