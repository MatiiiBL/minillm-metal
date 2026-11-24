// Causal GQA attention on the GPU against minillm's ref:: and torch:
// prefill, decode, prefill chunks that start mid-cache, cache views longer
// than needed, logits large enough to need the max subtraction, the batched
// form (several sequences, each with its own cache), and keys whose score or
// value is not finite. Every check runs on the naive kernel, on the fast
// kernel with the MMA (flash-attention) path off and forced on, and with the
// launcher's own choice.

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <string>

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

/// One way of running attention: an implementation and Tuning::attention_mma
/// (1 = the SIMD-group kernel, 2 = the MMA kernel wherever it applies, 0 =
/// the launcher decides).
struct Path {
  Impl impl;
  int mma;
  const char* name;
};
constexpr Path kNaive = {Impl::kNaive, 0, "naive"};
constexpr Path kSimd = {Impl::kFast, 1, "fast (no mma)"};
constexpr Path kMma = {Impl::kFast, 2, "fast (mma)"};
constexpr Path kDefault = {Impl::kFast, 0, "fast (default)"};
constexpr Path kPaths[] = {kNaive, kSimd, kMma, kDefault};

void use(const Path& path) { gops::tuning().attention_mma = path.mma; }

/// Restores ops::tuning() when a test case ends, pass or fail.
struct TuningGuard {
  gops::Tuning saved = gops::tuning();
  ~TuningGuard() { gops::tuning() = saved; }
};

struct Case {
  std::int64_t n_tokens, n_q_heads, n_kv_heads, head_dim, start_pos, n_kv;
  float logit_gain;  ///< scales q, to push the logits up
};

std::string describe(const Case& c) {
  return "n=" + std::to_string(c.n_tokens) + " hq=" + std::to_string(c.n_q_heads) +
         " hk=" + std::to_string(c.n_kv_heads) + " hd=" + std::to_string(c.head_dim) +
         " start=" + std::to_string(c.start_pos) + " n_kv=" + std::to_string(c.n_kv);
}

/// GPU attention of (q, k, v) on `path` against ref::attention.
void check(const Case& c, const Path& path, const Tensor& q, const Tensor& k, const Tensor& v,
           const std::string& what = {}) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
  Tensor expected = Tensor::empty(q.shape());
  minillm::ref::attention(q, k, v, c.start_pos, scale, expected);

  const GTensor gq = up(q), gk = up(k), gv = up(v);
  const GTensor gout = zeros(q.shape());
  use(path);
  run([&](auto& d, auto& b) { gops::attention(d, b, gq, gk, gv, c.start_pos, scale, gout, path.impl); });
  mt::assert_allclose(gout.host(), expected, tol::kAttention,
                      std::string("attention ") + path.name + " " + describe(c) + what);
}

void check_random(const Case& c, const Path& path, std::uint64_t seed) {
  Tensor q = mt::random_tensor(Shape{c.n_tokens, c.n_q_heads, c.head_dim}, seed);
  for (std::int64_t i = 0; i < q.numel(); ++i) q.f32()[i] *= c.logit_gain;
  const Tensor k = mt::random_tensor(Shape{c.n_kv, c.n_kv_heads, c.head_dim}, seed + 1);
  const Tensor v = mt::random_tensor(Shape{c.n_kv, c.n_kv_heads, c.head_dim}, seed + 2);
  check(c, path, q, k, v);
}

/// Elements of `t` that are not finite.
std::int64_t count_nonfinite(const Tensor& t) {
  std::int64_t n = 0;
  for (std::int64_t i = 0; i < t.numel(); ++i) n += std::isfinite(t.f32()[i]) ? 0 : 1;
  return n;
}

// Shapes for the MMA path's edges: channel counts (n_tokens * group) that are
// not a multiple of any tile, chunks that start mid-cache, cache views longer
// than the pass, many key blocks, every supported head_dim, group sizes the
// SIMD-group kernel has no variant for.
const Case kMmaCases[] = {
    {300, 9, 3, 64, 0, 300, 1.0f},    // many key blocks, 900 channels per KV head
    {50, 9, 3, 64, 37, 120, 1.0f},    // chunk mid-cache, longer cache view
    {64, 9, 3, 64, 0, 64, 12.0f},     // logits near 100 across whole tiles
    {12, 4, 2, 64, 0, 12, 1.0f},      // group size 2
    {20, 10, 2, 64, 3, 30, 1.0f},     // group size 5
    {17, 4, 4, 64, 0, 17, 1.0f},      // MHA
    {24, 6, 1, 32, 0, 24, 1.0f},      // MQA, group 6, head_dim 32
    {10, 16, 1, 64, 5, 20, 1.0f},     // group size 16
    {40, 8, 2, 128, 10, 60, 1.0f},    // head_dim 128
    {9, 6, 2, 96, 4, 20, 1.0f},       // head_dim 96: no MMA variant, falls back
    {3, 9, 3, 64, 100, 103, 1.0f},    // a short chunk late in a long cache
    {1, 9, 3, 64, 0, 1, 1.0f},        // one token, one key
};

}  // namespace

TEST_CASE("attention matches ref:: for prefill, decode and chunked prefill") {
  const TuningGuard guard;
  const Case cases[] = {
      {8, 9, 3, 64, 0, 8, 1.0f},       // SmolLM2 prefill
      {1, 9, 3, 64, 16, 17, 1.0f},     // SmolLM2 decode
      {1, 9, 3, 64, 299, 300, 1.0f},   // decode over a long context
      {5, 9, 3, 64, 11, 40, 1.0f},     // chunk mid-cache, longer cache view
      {33, 9, 3, 64, 0, 33, 1.0f},     // prefill not a multiple of any tile
      {128, 9, 3, 64, 0, 128, 1.0f},   // longer prefill
      {2, 4, 2, 8, 4, 6, 1.0f},        // toy GQA (head_dim 8: naive kernel under kFast too)
      {3, 4, 4, 16, 0, 3, 1.0f},       // MHA (head_dim 16: naive kernel under kFast too)
      {7, 8, 1, 32, 2, 9, 1.0f},       // MQA (one KV head)
      {4, 9, 3, 64, 3, 7, 12.0f},      // logits near 100: needs the max shift
      {1, 9, 3, 128, 50, 51, 1.0f},    // head_dim 128
  };
  for (const Path& path : kPaths) {
    std::uint64_t seed = 1;
    for (const Case& c : cases) check_random(c, path, seed += 3);
    for (const Case& c : kMmaCases) check_random(c, path, seed += 3);
  }
}

TEST_CASE("fast attention is correct at every split-K width, within and across threadgroups") {
  const TuningGuard guard;
  // The splits are capped at one per 64 keys, so only the 1024-key decode
  // step reaches more than 5 of them (11 by default, 16 at the 64 asked).
  const Case cases[] = {{1, 9, 3, 64, 299, 300, 1.0f}, {1, 9, 3, 64, 0, 1, 1.0f},
                        {6, 9, 3, 64, 40, 50, 4.0f},   {1, 8, 1, 32, 95, 96, 1.0f},
                        {2, 9, 3, 128, 70, 72, 1.0f},  {40, 9, 3, 64, 0, 40, 1.0f},
                        {33, 9, 3, 64, 5, 38, 2.0f},   {7, 8, 1, 32, 3, 10, 1.0f},
                        {1, 9, 3, 64, 1023, 1024, 1.0f}};
  // These knobs steer the SIMD-group kernel only.
  for (const int rows : {1, 2, 4}) {
    for (const int vb : {1, 4, 8}) {
      for (const int splits : {0, 1, 2, 5, 64}) {
        for (const int nsg : {1, 2, 3, 8, 32}) {
          gops::tuning().attention_simdgroups = nsg;
          gops::tuning().attention_splits = splits;
          gops::tuning().attention_vblock = vb;
          gops::tuning().attention_rows = rows;
          std::uint64_t seed = 70;
          for (const Case& c : cases) {
            INFO("attention_simdgroups " << nsg << ", attention_splits " << splits << ", attention_vblock " << vb
                                         << ", attention_rows " << rows);
            check_random(c, kSimd, seed += 3);
          }
        }
      }
    }
  }
}

// Scores of -inf: dimension 0 of K is -inf at keys [0, n_neg) and q is
// positive there, so those keys score -inf for every row, and a row's first
// key blocks (every kernel's block 0 included) can score -inf throughout.
// ref:: gives such keys weight 0; a row that sees nothing else is NaN (its
// max is -inf, exp(-inf - -inf)), on the GPU as in ref::.
TEST_CASE("attention gives keys that score -inf weight 0") {
  const TuningGuard guard;
  struct NegCase {
    Case c;
    std::int64_t n_neg;
    bool some_nan;  ///< whether some rows see only -inf keys
  };
  const NegCase cases[] = {
      {{48, 9, 3, 64, 0, 48, 1.0f}, 40, true},     // rows 0..39 see only -inf keys
      {{20, 9, 3, 64, 40, 70, 1.0f}, 40, false},   // each row sees a finite key past them
      {{30, 8, 2, 128, 33, 70, 1.0f}, 33, false},  // head_dim 128
      {{26, 8, 1, 32, 32, 64, 1.0f}, 50, true},    // head_dim 32, MQA
      {{70, 9, 3, 64, 20, 90, 1.0f}, 17, false},   // -inf keys within block 0 only
  };
  std::uint64_t seed = 300;
  for (const NegCase& nc : cases) {
    const Case& c = nc.c;
    Tensor q = mt::random_tensor(Shape{c.n_tokens, c.n_q_heads, c.head_dim}, seed += 3);
    Tensor k = mt::random_tensor(Shape{c.n_kv, c.n_kv_heads, c.head_dim}, seed + 1);
    const Tensor v = mt::random_tensor(Shape{c.n_kv, c.n_kv_heads, c.head_dim}, seed + 2);
    for (std::int64_t i = 0; i < c.n_tokens * c.n_q_heads; ++i) {
      q.f32()[i * c.head_dim] = std::abs(q.f32()[i * c.head_dim]) + 0.5f;
    }
    for (std::int64_t i = 0; i < nc.n_neg * c.n_kv_heads; ++i) k.f32()[i * c.head_dim] = -INFINITY;
    Tensor expected = Tensor::empty(q.shape());
    minillm::ref::attention(q, k, v, c.start_pos, 1.0f / std::sqrt(static_cast<float>(c.head_dim)), expected);
    REQUIRE((count_nonfinite(expected) > 0) == nc.some_nan);  // the case tests what it claims
    for (const Path& path : kPaths) check(c, path, q, k, v, " with -inf scores");
  }
}

// A non-finite V at a key that later rows see and earlier rows of the same
// tile do not: ref:: never reads it for the earlier rows, which stay finite;
// a later row is inf or NaN in that dimension. A NaN in K at such a key must
// likewise reach only the rows that see it.
TEST_CASE("attention: a non-finite K or V reaches only the rows that see its key") {
  const TuningGuard guard;
  const Case cases[] = {
      {40, 9, 3, 64, 0, 40, 1.0f},    // SmolLM2 prefill
      {30, 9, 3, 64, 20, 60, 1.0f},   // chunk mid-cache
      {24, 8, 2, 128, 0, 30, 1.0f},   // head_dim 128
      {33, 8, 1, 32, 3, 40, 1.0f},    // head_dim 32, MQA
      {90, 9, 3, 64, 0, 90, 1.0f},    // several key blocks before the non-finite keys
  };
  std::uint64_t seed = 400;
  for (const Case& c : cases) {
    const Tensor q = mt::random_tensor(Shape{c.n_tokens, c.n_q_heads, c.head_dim}, seed += 3);
    Tensor k = mt::random_tensor(Shape{c.n_kv, c.n_kv_heads, c.head_dim}, seed + 1);
    Tensor v = mt::random_tensor(Shape{c.n_kv, c.n_kv_heads, c.head_dim}, seed + 2);
    const auto at = [&](Tensor& t, std::int64_t pos, std::int64_t h, std::int64_t d) -> float& {
      return t.f32()[(pos * c.n_kv_heads + h) * c.head_dim + d];
    };
    const std::int64_t s = c.start_pos, n = c.n_tokens, last = c.n_kv_heads - 1;
    at(v, s + n / 3, 0, 5) = INFINITY;
    at(v, s + n / 2, last, 7) = NAN;
    at(v, s + n - 2, 0, 0) = -INFINITY;
    if (c.n_kv_heads > 2) at(k, s + n / 4, 1, 3) = NAN;
    Tensor expected = Tensor::empty(q.shape());
    minillm::ref::attention(q, k, v, c.start_pos, 1.0f / std::sqrt(static_cast<float>(c.head_dim)), expected);
    // The case tests what it claims: some outputs are not finite, most are.
    REQUIRE(count_nonfinite(expected) > 0);
    REQUIRE(count_nonfinite(expected) < expected.numel() / 2);
    for (const Path& path : kPaths) check(c, path, q, k, v, " with non-finite K and V");
  }
}

TEST_CASE("batched attention: each sequence reads only its own cache") {
  // n = 5 is not a multiple of 2 or 4, so with several rows per threadgroup
  // the last group of each sequence is partial. The longer contexts split
  // the keys across threadgroups at R = 1 (by default into 3, 2, 2 and 5
  // splits; up to 3, 3, 3 and 10 as asked), each split at least two 32-key
  // blocks, so the per-split partials of rows s * n + t and their combine
  // run for s > 0. The two single-token shapes after the first are steps of
  // mm_bench_model's batched decode at context 128, B = 2 and 8. n = 37 gives
  // each sequence several MMA tiles (111 channels per KV head), the last one
  // partial; the last two shapes are head_dim 32 and 128 with G = 4.
  struct BatchCase {
    std::int64_t n_seqs, n, hq, hk, hd, start, max_seq;
  };
  const BatchCase shapes[] = {{3, 5, 9, 3, 64, 5, 16},     {2, 1, 9, 3, 64, 150, 151}, {8, 1, 9, 3, 64, 130, 131},
                              {4, 3, 9, 3, 64, 150, 160},  {3, 1, 9, 3, 64, 600, 601}, {3, 37, 9, 3, 64, 5, 48},
                              {2, 20, 8, 2, 32, 0, 24},    {2, 19, 8, 2, 128, 7, 30}};
  const TuningGuard guard;
  std::uint64_t seed = 31;
  for (const BatchCase& bc : shapes) {
    const std::int64_t n_seqs = bc.n_seqs, n = bc.n, start = bc.start, max_seq = bc.max_seq;
    const float scale = 1.0f / std::sqrt(static_cast<float>(bc.hd));
    seed += 10;
    const Tensor q = mt::random_tensor(Shape{n_seqs * n, bc.hq, bc.hd}, seed);
    const Tensor k = mt::random_tensor(Shape{n_seqs, max_seq, bc.hk, bc.hd}, seed + 1);
    const Tensor v = mt::random_tensor(Shape{n_seqs, max_seq, bc.hk, bc.hd}, seed + 2);
    std::vector<Tensor> expected;
    for (std::int64_t s = 0; s < n_seqs; ++s) {
      const Tensor qs = q.slice(0, s * n, n).copy_contiguous();
      expected.push_back(Tensor::empty(qs.shape()));
      minillm::ref::attention(qs, k.row(s), v.row(s), start, scale, expected.back());
    }
    const GTensor gq = up(q), gk = up(k), gv = up(v);
    for (const int splits : {0, 1, 2, 3, 8, 64}) {
      for (const int rows : {1, 2, 4}) {
        gops::tuning().attention_rows = rows;
        gops::tuning().attention_splits = splits;
        INFO("n_seqs " << n_seqs << ", n " << n << ", hd " << bc.hd << ", start " << start << ", attention_rows "
                       << rows << ", attention_splits " << splits);
        for (const Path& path : kPaths) {
          const GTensor gout = zeros(q.shape());
          use(path);
          run([&](auto& d, auto& b) { gops::attention(d, b, gq, gk, gv, start, scale, gout, path.impl); });
          for (std::int64_t s = 0; s < n_seqs; ++s) {
            const Tensor got = gout.host().slice(0, s * n, n);
            mt::assert_allclose(got, expected[static_cast<std::size_t>(s)], tol::kAttention,
                                std::string("batched attention ") + path.name + " sequence " + std::to_string(s));
          }
        }
      }
    }
  }
}

namespace {

/// Runs the SIMD-group attention kernel (the MMA path off: these tests sweep
/// its knobs) on host q, k, v and checks rows [0, n_rows) of its output
/// against ref::attention's: finite, and within kAttention.
void check_rows(const Tensor& q, const Tensor& k, const Tensor& v, std::int64_t start_pos, std::int64_t n_rows,
                const std::string& what) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(q.shape()[2]));
  Tensor expected = Tensor::empty(q.shape());
  minillm::ref::attention(q, k, v, start_pos, scale, expected);
  const GTensor gq = up(q), gk = up(k), gv = up(v);
  const GTensor gout = zeros(q.shape());
  use(kSimd);
  run([&](auto& d, auto& b) { gops::attention(d, b, gq, gk, gv, start_pos, scale, gout, Impl::kFast); });
  const Tensor got = gout.host().slice(0, 0, n_rows);
  const Tensor want = expected.slice(0, 0, n_rows);
  const auto count_non_finite = [](const Tensor& t) {
    std::int64_t n = 0;
    for (std::int64_t i = 0; i < t.numel(); ++i) n += std::isfinite(t.f32()[i]) ? 0 : 1;
    return n;
  };
  REQUIRE_MESSAGE(count_non_finite(want) == 0, what << ": the reference itself is not finite");
  const std::int64_t non_finite = count_non_finite(got);
  CHECK_MESSAGE(non_finite == 0, what << ": " << non_finite << " of " << got.numel() << " outputs not finite");
  mt::assert_allclose(got, want, tol::kAttention, what);
}

}  // namespace

TEST_CASE("fast attention stays finite when a SIMD-group's or a split's first keys all score -inf") {
  // Keys [0, n_inf) of KV head 0 score -inf for every query head (k[.][0] =
  // -inf against q[.][0] = 1); the later keys are finite, so every row's max
  // is finite and ref:: gives those keys weight exp(-inf) = 0. The online
  // softmax must too, rather than exp(-inf - -inf) = NaN while its running
  // max is still -inf.
  struct Shape6 {
    std::int64_t n_tokens, start_pos, n_kv, n_inf;
  };
  const Shape6 shapes[] = {{1, 63, 64, 32},     // decode: SIMD-group 0 owns keys 0-31 by default
                           {16, 48, 64, 32},    // a prefill chunk: R = 2 by default
                           {1, 255, 256, 128},  // decode with splits: whole chunks of -inf keys
                           {5, 40, 45, 33}};    // -inf past a block boundary
  const TuningGuard guard;
  std::uint64_t seed = 500;
  for (const Shape6& s : shapes) {
    Tensor q = mt::random_tensor(Shape{s.n_tokens, 9, 64}, seed += 3);
    Tensor k = mt::random_tensor(Shape{s.n_kv, 3, 64}, seed + 1);
    const Tensor v = mt::random_tensor(Shape{s.n_kv, 3, 64}, seed + 2);
    for (std::int64_t t = 0; t < s.n_tokens; ++t) {
      for (std::int64_t h = 0; h < 9; ++h) q.f32()[(t * 9 + h) * 64] = 1.0f;
    }
    for (std::int64_t j = 0; j < s.n_inf; ++j) k.f32()[j * 3 * 64] = -INFINITY;
    for (const int rows : {0, 1, 2, 4}) {
      for (const int splits : {0, 1, 2, 4}) {
        for (const int nsg : {0, 1, 2, 8}) {
          gops::tuning().attention_rows = rows;
          gops::tuning().attention_splits = splits;
          gops::tuning().attention_simdgroups = nsg;
          check_rows(q, k, v, s.start_pos, s.n_tokens,
                     "n=" + std::to_string(s.n_tokens) + " start=" + std::to_string(s.start_pos) + " -inf keys [0, " +
                         std::to_string(s.n_inf) + "), attention_rows " + std::to_string(rows) +
                         ", attention_splits " + std::to_string(splits) + ", attention_simdgroups " +
                         std::to_string(nsg));
        }
      }
    }
  }
}

TEST_CASE("with several rows per threadgroup, no row reads V past its own causal limit") {
  // A group of R rows reads keys up to its last row's limit. V at position
  // p is +inf: every row before p must still come out finite and match
  // ref::, which never reads V past a row's limit (0 * inf would be NaN).
  struct Case4 {
    std::int64_t n_tokens, n_q_heads, n_kv_heads, head_dim, start_pos, n_kv;
    std::vector<std::int64_t> inf_positions;
  };
  const Case4 cases[] = {{16, 9, 3, 64, 0, 16, {1, 2, 3, 15}},  // the SmolLM2 prefill repro: row 0 vs V[1]
                         {8, 9, 3, 64, 29, 40, {31, 32, 33, 36}},  // mid-cache, across a 32-key block boundary
                         {6, 4, 4, 128, 0, 6, {1, 3, 5}},          // head_dim 128, MHA
                         {9, 8, 1, 32, 60, 69, {63, 64, 66}}};     // head_dim 32, MQA
  const TuningGuard guard;
  std::uint64_t seed = 600;
  for (const Case4& c : cases) {
    const Tensor q = mt::random_tensor(Shape{c.n_tokens, c.n_q_heads, c.head_dim}, seed += 3);
    const Tensor k = mt::random_tensor(Shape{c.n_kv, c.n_kv_heads, c.head_dim}, seed + 1);
    for (const std::int64_t p : c.inf_positions) {
      Tensor v = mt::random_tensor(Shape{c.n_kv, c.n_kv_heads, c.head_dim}, seed + 2);
      const std::int64_t row = c.n_kv_heads * c.head_dim;
      for (std::int64_t i = 0; i < row; ++i) v.f32()[p * row + i] = INFINITY;
      for (const int rows : {0, 1, 2, 4}) {
        for (const int nsg : {0, 1, 2}) {
          gops::tuning().attention_rows = rows;
          gops::tuning().attention_simdgroups = nsg;
          check_rows(q, k, v, c.start_pos, p - c.start_pos,
                     "n=" + std::to_string(c.n_tokens) + " hd=" + std::to_string(c.head_dim) + " start=" +
                         std::to_string(c.start_pos) + " V[" + std::to_string(p) + "] = inf, attention_rows " +
                         std::to_string(rows) + ", attention_simdgroups " + std::to_string(nsg));
        }
      }
    }
  }
}

TEST_CASE("attention matches torch on the golden data") {
  const TuningGuard guard;
  for (const char* name : {"small", "model_prefill", "model_decode"}) {
    const std::string base = std::string("ops/attention_") + name + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "q.npy", base + "k.npy", base + "v.npy", base + "scale.npy",
                                 base + "start_pos.npy", base + "out.npy"});
    const Tensor q = mt::oracle_npy(base + "q.npy").to_tensor();
    const Tensor k = mt::oracle_npy(base + "k.npy").to_tensor();
    const Tensor v = mt::oracle_npy(base + "v.npy").to_tensor();
    const float scale = mt::oracle_npy(base + "scale.npy").as_f32().at(0);
    const std::int64_t start = mt::oracle_npy(base + "start_pos.npy").as_i64().at(0);
    const Tensor expected = mt::oracle_npy(base + "out.npy").to_tensor();
    for (const Path& path : kPaths) {
      const GTensor gq = up(q), gk = up(k), gv = up(v);
      const GTensor gout = zeros(q.shape());
      use(path);
      run([&](auto& d, auto& b) { gops::attention(d, b, gq, gk, gv, start, scale, gout, path.impl); });
      mt::assert_allclose(gout.host(), expected, tol::kAttention,
                          std::string("attention ") + path.name + " " + name + " vs torch");
    }
  }
}

TEST_CASE("attention refuses a batched cache of zero sequences before dividing by it") {
  const TuningGuard guard;
  minillm::metal::Device& d = device();
  for (const Path& path : kPaths) {
    use(path);
    minillm::metal::Batch b = d.batch();
    const GTensor kv = zeros(Shape{0, 6, 2, 8});
    CHECK_THROWS_AS(gops::attention(d, b, zeros(Shape{0, 4, 8}), kv, kv, 0, 1.0f, zeros(Shape{0, 4, 8}), path.impl),
                    std::invalid_argument);
    CHECK_THROWS_AS(gops::attention(d, b, zeros(Shape{4, 4, 8}), kv, kv, 0, 1.0f, zeros(Shape{4, 4, 8}), path.impl),
                    std::invalid_argument);
    CHECK(b.dispatches() == 0);
  }
}

TEST_CASE("attention validates its arguments") {
  const TuningGuard guard;
  minillm::metal::Device& d = device();
  minillm::metal::Batch b = d.batch();
  for (const Path& path : kPaths) {
    use(path);
    const GTensor q = zeros(Shape{2, 4, 8});
    const GTensor kv = zeros(Shape{6, 2, 8});
    const GTensor out = zeros(Shape{2, 4, 8});
    CHECK_THROWS_AS(gops::attention(d, b, q, kv, kv, 5, 1.0f, out, path.impl), std::invalid_argument);
    CHECK_THROWS_AS(gops::attention(d, b, q, kv, kv, -1, 1.0f, out, path.impl), std::invalid_argument);
    const GTensor kv3 = zeros(Shape{6, 3, 8});
    CHECK_THROWS_AS(gops::attention(d, b, q, kv3, kv3, 0, 1.0f, out, path.impl), std::invalid_argument);
    CHECK_THROWS_AS(gops::attention(d, b, q, kv, kv, 0, 1.0f, zeros(Shape{2, 4, 4}), path.impl),
                    std::invalid_argument);
  }
  CHECK(b.dispatches() == 0);
}

TEST_CASE("fast attention runs every GQA group size at every fast head_dim") {
  // The fast kernel has instances for head_dim 32, 64, 128 and G = 1 (MHA),
  // 2, 3, 4, 8 (other shapes fall back to the naive kernel, as the head_dim
  // 8 and 16 cases above do). Each pair runs at every R and V-block choice:
  // a prefill (R = 2 and 4 with a partial last group), a chunk in the middle
  // of the cache, and a long decode step split across threadgroups
  // (attention_combine). R = 4 at head_dim 128, G = 8 does not fit in
  // threadgroup memory; the launcher runs R = 2 there. The MMA kernel's group
  // sizes are covered by kMmaCases above.
  const TuningGuard guard;
  for (const std::int64_t hd : {32, 64, 128}) {
    for (const std::int64_t g : {1, 2, 3, 4, 8}) {
      const std::int64_t hk = 2, hq = hk * g;
      const Case cases[] = {{19, hq, hk, hd, 0, 19, 1.0f}, {6, hq, hk, hd, 40, 50, 3.0f},
                            {1, hq, hk, hd, 200, 201, 1.0f}};
      for (const int rows : {1, 2, 4}) {
        for (const int vb : {1, 4, 8}) {
          gops::tuning().attention_rows = rows;
          gops::tuning().attention_vblock = vb;
          INFO("attention_rows " << rows << ", attention_vblock " << vb);
          std::uint64_t seed = 500;
          for (const Case& c : cases) check_random(c, kSimd, seed += 3);
        }
      }
    }
  }
}
