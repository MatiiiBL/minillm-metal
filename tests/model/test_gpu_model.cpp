// SmolLM2-135M end to end on the GPU.
//
//   1. Every hidden state and the last-row logits against torch, layer by
//      layer, at minillm's kHiddenState / kLogits (F32 and BF16 against the
//      fp32 oracle, Q8_0 against oracle/data/model_q8_0/, torch run on the
//      same rounded weights), for the naive and the fast kernels.
//   2. Greedy generation against torch's 64 ids, id for id.
//   3. Greedy generation against minillm's CPU engine (minillm::Model, same
//      weights), token for token, on a fixed prompt set: the three oracle
//      prompts plus six text prompts, for every weight format.
//   4. Batched decoding: sequences run together produce exactly the tokens
//      each produces alone.
//   5. Prefill-then-decode against a one-shot prefill, argument validation,
//      reset().
//   6. The logits forward() returns with no hook installed (the path every
//      caller runs; test 1 needs the hook) against torch at kLogits, alone
//      and as each sequence of a batch.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/tolerances.h"
#include "minillm/model.h"
#include "minillm/ops.h"
#include "minillm/tokenizer.h"
#include "model/gpu_model.h"
#include "support/gpu.h"

namespace fs = std::filesystem;
namespace mt = minillm::test;
namespace tol = minillm::test::tol;
using minillm::DType;
using minillm::Model;
using minillm::ModelConfig;
using minillm::Shape;
using minillm::Tensor;
using minillm::Weights;
using minillm::metal::GpuModel;
using minillm::metal::ops::Impl;
using namespace minillm::metal::test;

namespace {

const char* const kModel = "SmolLM2-135M";
constexpr std::int64_t kMaxSeq = 256;

bool skip_without_checkpoint() {
  for (const char* name : {"config.json", "model.safetensors", "tokenizer.json"}) {
    const fs::path file = mt::models_dir() / kModel / name;
    if (!fs::is_regular_file(file)) {
      const std::string reason = "missing model file " + file.string() + " — see README: Getting the model";
      mt::note_skip(reason);
      MESSAGE("SKIP: " << reason);
      return true;
    }
  }
  return false;
}

const ModelConfig& config() {
  static const ModelConfig cfg = ModelConfig::from_json_file(mt::models_dir() / kModel / "config.json");
  return cfg;
}

const Weights& weights(DType dtype) {
  static const Weights f32 = minillm::load_checkpoint(mt::models_dir() / kModel);
  static const Weights bf16 = [] {
    Weights w = f32;
    minillm::convert_weights_bf16(w, config());
    return w;
  }();
  static const Weights q8 = [] {
    Weights w = f32;
    minillm::quantize_weights_q8_0(w, config());
    return w;
  }();
  return dtype == DType::BF16 ? bf16 : dtype == DType::Q8_0 ? q8 : f32;
}

GpuModel gpu_model(DType dtype, Impl impl, std::int64_t max_batch = 1) {
  return GpuModel(device(), config(), weights(dtype), kMaxSeq, max_batch, impl);
}

const char* section(DType dtype) { return dtype == DType::Q8_0 ? "model_q8_0" : "model"; }

std::string prompt_file(int p, const std::string& what, const std::string& sec) {
  return sec + "/p" + std::to_string(p) + "_" + what + ".npy";
}

std::int32_t argmax_of(std::span<const float> logits) {
  const Tensor t = Tensor::wrap(const_cast<float*>(logits.data()),
                                Shape{static_cast<std::int64_t>(logits.size())});
  return minillm::ref::argmax(t);
}

/// The worst element's share of the tolerance, max |a - e| / (atol + rtol |e|):
/// 1.0 is the edge of failing. minillm reports its CPU engine the same way.
double tolerance_use(std::span<const float> a, std::span<const float> e, mt::Tolerance t) {
  double worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double bound = t.atol + t.rtol * std::fabs(static_cast<double>(e[i]));
    worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - static_cast<double>(e[i])) / bound);
  }
  return worst;
}

std::span<const float> span_of(const Tensor& t) {
  return {t.data_as<float>(), static_cast<std::size_t>(t.numel())};
}

std::string fmt(DType dtype, Impl impl) {
  return std::string(minillm::dtype_name(dtype)) + " " + label(impl);
}

/// The gap between the best and second-best logit: how close a greedy step
/// was to a tie.
double top2_gap(std::span<const float> logits) {
  float a = -INFINITY, b = -INFINITY;
  for (const float v : logits) {
    if (v > a) {
      b = a;
      a = v;
    } else if (v > b) {
      b = v;
    }
  }
  return static_cast<double>(a) - static_cast<double>(b);
}

/// The fixed prompt set: the three oracle prompts (ids) and six text
/// prompts, tokenized with minillm's tokenizer.
struct Prompt {
  std::string name;
  std::vector<std::int32_t> ids;
  bool oracle = false;  ///< one of the oracle prompts, not a text prompt
};

/// A missing oracle prompt is a skip like any other (and fails ctest), not a
/// smaller set.
std::vector<Prompt> prompt_set() {
  std::vector<Prompt> prompts;
  for (int p = 0; p < 3; ++p) {
    const std::string f = prompt_file(p, "input_ids", "model");
    if (!mt::oracle_has(f)) {
      const std::string reason = "missing oracle data: " + f + " — the prompt set runs without oracle p" +
                                 std::to_string(p) + "; run `python oracle/generate.py`";
      mt::note_skip(reason);
      MESSAGE("SKIP: " << reason);
      continue;
    }
    prompts.push_back({"oracle p" + std::to_string(p), mt::oracle_npy(f).as_i32_narrowing(), true});
  }
  const minillm::Tokenizer tok = minillm::Tokenizer::from_dir(mt::models_dir() / kModel);
  const char* const texts[] = {
      "The capital of France is",
      "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
      "Once upon a time, in a small village by the sea, there lived an old fisherman who",
      "The theory of general relativity describes gravity as",
      "1, 1, 2, 3, 5, 8, 13, 21,",
      "Q: What is the boiling point of water at sea level?\nA:",
  };
  for (const char* t : texts) prompts.push_back({std::string("\"") + t + "\"", tok.encode(t), false});
  return prompts;
}

template <class M>
std::vector<std::int32_t> greedy(M& model, const std::vector<std::int32_t>& prompt, std::int64_t n_new,
                                 std::vector<double>* gaps = nullptr) {
  model.reset();
  std::span<const float> logits = model.forward(prompt, 0);
  std::vector<std::int32_t> out;
  for (std::int64_t i = 0; i < n_new; ++i) {
    const std::int32_t next = argmax_of(logits);
    if (gaps != nullptr) gaps->push_back(top2_gap(logits));
    out.push_back(next);
    if (i + 1 < n_new) {
      const std::int64_t pos = static_cast<std::int64_t>(prompt.size()) + i;
      logits = model.forward(std::span<const std::int32_t>(&next, 1), pos);
    }
  }
  return out;
}

}  // namespace

TEST_CASE("every hidden state and the logits match torch, for each format and implementation") {
  if (skip_without_checkpoint()) return;
  const std::int64_t n_layers = config().num_hidden_layers;
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    for (const Impl impl : {Impl::kNaive, Impl::kFast}) {
      GpuModel model = gpu_model(dtype, impl);
      for (int p = 0; p < 3; ++p) {
        const std::string sec = section(dtype);
        std::vector<std::string> files = {prompt_file(p, "input_ids", sec), prompt_file(p, "logits", sec)};
        for (std::int64_t j = 0; j <= n_layers; ++j) files.push_back(prompt_file(p, "hidden_" + std::to_string(j), sec));
        MINILLM_SKIP_WITHOUT_ORACLE((files));
        const std::vector<std::int32_t> ids = mt::oracle_npy(files[0]).as_i32_narrowing();
        const auto n = static_cast<std::int64_t>(ids.size());
        const std::string what = fmt(dtype, impl) + " p" + std::to_string(p);

        std::vector<Tensor> states;
        model.set_hidden_state_hook([&](std::int64_t, const Tensor& h) { states.push_back(h.copy_contiguous()); });
        model.reset();
        const std::span<const float> logits = model.forward(ids, 0);
        model.set_hidden_state_hook({});
        REQUIRE(states.size() == static_cast<std::size_t>(n_layers + 1));

        double worst_abs = 0, worst_use = 0;
        for (std::int64_t j = 0; j <= n_layers; ++j) {
          const Tensor expected = mt::oracle_npy(files[static_cast<std::size_t>(2 + j)]).to_tensor();
          const Tensor& actual = states[static_cast<std::size_t>(j)];
          const mt::CloseResult r = mt::compare(actual, expected, tol::kHiddenState);
          worst_abs = std::max(worst_abs, r.max_abs_error);
          worst_use = std::max(worst_use, tolerance_use(span_of(actual), span_of(expected), tol::kHiddenState));
          if (!r.ok) {
            mt::assert_allclose(states[static_cast<std::size_t>(j)], expected, tol::kHiddenState,
                                what + ": hidden state " + std::to_string(j) + " is the first to drift");
            break;
          }
        }
        const std::vector<float> all = mt::oracle_npy(files[1]).as_f32();
        const std::int64_t vocab = config().vocab_size;
        const std::span<const float> expected(all.data() + (n - 1) * vocab, static_cast<std::size_t>(vocab));
        const mt::CloseResult lr = mt::compare(logits, expected, tol::kLogits);
        mt::assert_allclose(logits, expected, tol::kLogits, what + ": last-row logits");
        MESSAGE(what << ": hidden states max abs " << worst_abs << " (" << 100 * worst_use
                     << "% of kHiddenState); logits max abs " << lr.max_abs_error << " ("
                     << 100 * tolerance_use(logits, expected, tol::kLogits) << "% of kLogits)");
      }
    }
  }
}

TEST_CASE("64 greedy tokens reproduce torch's, id for id, for every prompt and format") {
  if (skip_without_checkpoint()) return;
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    for (const Impl impl : {Impl::kNaive, Impl::kFast}) {
      GpuModel model = gpu_model(dtype, impl);
      for (int p = 0; p < 3; ++p) {
        const std::string sec = section(dtype);
        MINILLM_SKIP_WITHOUT_ORACLE({prompt_file(p, "input_ids", sec), prompt_file(p, "greedy_ids", sec)});
        const std::vector<std::int32_t> ids = mt::oracle_npy(prompt_file(p, "input_ids", sec)).as_i32_narrowing();
        const std::vector<std::int32_t> expected =
            mt::oracle_npy(prompt_file(p, "greedy_ids", sec)).as_i32_narrowing();
        const std::vector<std::int32_t> got = greedy(model, ids, static_cast<std::int64_t>(expected.size()));
        mt::assert_equal(got, expected, fmt(dtype, impl) + " p" + std::to_string(p) + " greedy ids vs torch");
      }
    }
  }
}

TEST_CASE("greedy output matches minillm's CPU engine token for token on the fixed prompt set") {
  if (skip_without_checkpoint()) return;
  constexpr std::int64_t kNew = 96;
  const std::vector<Prompt> prompts = prompt_set();
  REQUIRE(prompts.size() >= 6);
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    Model cpu(config(), weights(dtype), kMaxSeq);
    GpuModel gpu = gpu_model(dtype, Impl::kFast);
    for (const Prompt& pr : prompts) {
      std::vector<double> gaps;
      const std::vector<std::int32_t> want = greedy(cpu, pr.ids, kNew, &gaps);
      const std::vector<std::int32_t> got = greedy(gpu, pr.ids, kNew);
      const std::string what = std::string(minillm::dtype_name(dtype)) + " " + pr.name + " (" +
                               std::to_string(pr.ids.size()) + " prompt tokens)";
      mt::assert_equal(got, want, what + ": GPU vs CPU greedy ids");
      MESSAGE(what << ": " << kNew << " tokens identical; smallest top-2 logit gap on the CPU "
                   << *std::min_element(gaps.begin(), gaps.end()));
    }
  }
}

TEST_CASE("batched decoding: sequences decoded together match each decoded alone") {
  if (skip_without_checkpoint()) return;
  constexpr std::int64_t kNew = 32;
  // Equal-length prompts: the text prompts, cut to the shortest one's length.
  std::vector<Prompt> prompts = prompt_set();
  std::erase_if(prompts, [](const Prompt& p) { return p.oracle; });  // text prompts only
  std::size_t len = prompts.front().ids.size();
  for (const Prompt& p : prompts) len = std::min(len, p.ids.size());
  for (Prompt& p : prompts) p.ids.resize(len);
  const auto n_seqs = static_cast<std::int64_t>(prompts.size());
  MESSAGE("batch of " << n_seqs << " text prompts, cut to " << len << " tokens");

  for (const DType dtype : {DType::BF16, DType::Q8_0}) {
    for (const Impl impl : {Impl::kNaive, Impl::kFast}) {
      GpuModel single = gpu_model(dtype, impl);
      GpuModel batched = gpu_model(dtype, impl, n_seqs);
      std::vector<std::vector<std::int32_t>> want;
      for (const Prompt& p : prompts) want.push_back(greedy(single, p.ids, kNew));

      std::vector<std::int32_t> tokens;
      for (const Prompt& p : prompts) tokens.insert(tokens.end(), p.ids.begin(), p.ids.end());
      std::vector<std::vector<std::int32_t>> got(prompts.size());
      std::span<const float> logits = batched.forward_batch(tokens, n_seqs, 0);
      const std::int64_t vocab = config().vocab_size;
      for (std::int64_t i = 0; i < kNew; ++i) {
        std::vector<std::int32_t> next(prompts.size());
        for (std::int64_t s = 0; s < n_seqs; ++s) {
          next[static_cast<std::size_t>(s)] =
              argmax_of(logits.subspan(static_cast<std::size_t>(s * vocab), static_cast<std::size_t>(vocab)));
          got[static_cast<std::size_t>(s)].push_back(next[static_cast<std::size_t>(s)]);
        }
        if (i + 1 < kNew) logits = batched.forward_batch(next, n_seqs, static_cast<std::int64_t>(len) + i);
      }
      for (std::int64_t s = 0; s < n_seqs; ++s) {
        mt::assert_equal(got[static_cast<std::size_t>(s)], want[static_cast<std::size_t>(s)],
                         fmt(dtype, impl) + " batch of " + std::to_string(n_seqs) + ", sequence " + std::to_string(s));
      }
    }
  }
}

TEST_CASE("prefill then one decode step agrees with a one-shot prefill") {
  if (skip_without_checkpoint()) return;
  const std::vector<Prompt> prompts = prompt_set();
  for (const DType dtype : {DType::F32, DType::Q8_0}) {
    GpuModel stepped = gpu_model(dtype, Impl::kFast);
    GpuModel oneshot = gpu_model(dtype, Impl::kFast);
    for (const Prompt& pr : prompts) {
      stepped.reset();
      const std::int32_t next = argmax_of(stepped.forward(pr.ids, 0));
      const std::span<const float> d = stepped.forward(std::span<const std::int32_t>(&next, 1),
                                                       static_cast<std::int64_t>(pr.ids.size()));
      const std::vector<float> decoded(d.begin(), d.end());
      std::vector<std::int32_t> longer = pr.ids;
      longer.push_back(next);
      oneshot.reset();
      const std::span<const float> once = oneshot.forward(longer, 0);
      mt::assert_allclose(decoded, once, tol::kLogits,
                          std::string(minillm::dtype_name(dtype)) + " " + pr.name + " decode vs one-shot");
    }
  }
}

TEST_CASE("the constructor refuses the checkpoints minillm::Model refuses") {
  if (skip_without_checkpoint()) return;
  // Both engines must accept and refuse the same (config, checkpoint)
  // pairs; each case here makes minillm::Model throw std::runtime_error.
  const auto both_refuse = [](const ModelConfig& cfg, const Weights& w, const std::string& what) {
    INFO(what);
    CHECK_THROWS_AS(Model(cfg, w, kMaxSeq), std::runtime_error);
    CHECK_THROWS_AS(GpuModel(device(), cfg, w, kMaxSeq), std::runtime_error);
  };
  REQUIRE(config().tie_word_embeddings);  // SmolLM2-135M ties its LM head
  const Weights& base = weights(DType::F32);
  const Tensor& embed = base.get("model.embed_tokens.weight");

  // A config with fewer layers than the checkpoint: 2 layers' tensors are
  // left over (a 30-layer checkpoint read as 28 runs, and is garbage).
  ModelConfig fewer = config();
  fewer.num_hidden_layers -= 2;
  both_refuse(fewer, base, "num_hidden_layers " + std::to_string(fewer.num_hidden_layers));

  // A tensor nothing uses, such as a saved rotary inv_freq buffer.
  Weights extra = base;
  extra.insert("model.rotary_emb.inv_freq", Tensor::zeros(Shape{config().head_dim / 2}));
  both_refuse(config(), extra, "an unused tensor");

  // Tied, with a stray lm_head.weight one value away from embed_tokens.
  Tensor differing = embed.copy_contiguous();
  differing.f32()[12345] += 1.0f;
  Weights tied_differs = base;
  tied_differs.insert("lm_head.weight", differing);
  both_refuse(config(), tied_differs, "a tied lm_head.weight that differs from embed_tokens");

  // Tied, with a stray lm_head.weight of the same values in another dtype.
  Weights tied_bf16 = base;
  tied_bf16.insert("lm_head.weight", minillm::convert_to_bf16(embed));
  both_refuse(config(), tied_bf16, "a tied lm_head.weight in another dtype");

  // An exact copy, in the same dtype, is accepted by both (BF16 here, to
  // upload half as much).
  Weights tied_equal = weights(DType::BF16);
  tied_equal.insert("lm_head.weight", tied_equal.get("model.embed_tokens.weight").copy_contiguous());
  CHECK_NOTHROW(Model(config(), tied_equal, kMaxSeq));
  CHECK_NOTHROW(GpuModel(device(), config(), tied_equal, kMaxSeq));
}

TEST_CASE("forward validates its arguments and reset() starts over") {
  if (skip_without_checkpoint()) return;
  GpuModel model = gpu_model(DType::BF16, Impl::kFast, 2);
  const std::vector<std::int32_t> ids = {1, 2, 3};
  CHECK_THROWS_AS(model.forward(std::span<const std::int32_t>(), 0), std::invalid_argument);
  const std::vector<std::int32_t> bad = {1, static_cast<std::int32_t>(config().vocab_size)};
  CHECK_THROWS_AS(model.forward(bad, 0), std::invalid_argument);
  CHECK_THROWS_AS(model.forward(ids, 1), std::invalid_argument);  // past the cached length
  CHECK_THROWS_AS(model.forward_batch(ids, 2, 0), std::invalid_argument);  // ragged
  CHECK_THROWS_AS(model.forward_batch(ids, 3, 0), std::invalid_argument);  // over max_batch
  std::vector<std::int32_t> long_prompt(static_cast<std::size_t>(kMaxSeq + 1), 5);
  CHECK_THROWS_AS(model.forward(long_prompt, 0), std::invalid_argument);

  const std::vector<float> first = [&] {
    const std::span<const float> l = model.forward(ids, 0);
    return std::vector<float>(l.begin(), l.end());
  }();
  CHECK(model.seq_len() == 3);
  const std::vector<std::int32_t> other = {7, 8, 9, 10};
  model.forward(other, 3);
  CHECK(model.seq_len() == 7);
  CHECK_THROWS_AS(model.forward_batch(std::vector<std::int32_t>{1, 2}, 2, 7), std::invalid_argument);
  model.reset();
  // A pass at start_pos 0 is accepted at any cached length and gives the
  // same logits either way, so check that the cache was really emptied.
  CHECK(model.seq_len() == 0);
  CHECK_THROWS_AS(model.forward(ids, 1), std::invalid_argument);  // nothing left to continue
  const std::span<const float> again = model.forward(ids, 0);
  CHECK(std::equal(again.begin(), again.end(), first.begin()));
}

TEST_CASE("the logits forward() returns without a hook match torch, alone and batched") {
  // With a hidden-state hook (test 1) the final norm runs on every row and
  // the last row is gathered from the result; without one, forward()
  // gathers each sequence's last row and norms only that, in place. Every
  // caller runs the second path, so it is held to kLogits too: one prompt
  // alone, then the same prompt as both sequences of a batch (two LM-head
  // rows).
  if (skip_without_checkpoint()) return;
  const std::int64_t vocab = config().vocab_size;
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    for (const Impl impl : {Impl::kNaive, Impl::kFast}) {
      GpuModel model = gpu_model(dtype, impl, 2);
      for (int p = 0; p < 3; ++p) {
        const std::string sec = section(dtype);
        MINILLM_SKIP_WITHOUT_ORACLE({prompt_file(p, "input_ids", sec), prompt_file(p, "logits", sec)});
        const std::vector<std::int32_t> ids = mt::oracle_npy(prompt_file(p, "input_ids", sec)).as_i32_narrowing();
        const std::vector<float> all = mt::oracle_npy(prompt_file(p, "logits", sec)).as_f32();
        const auto n = static_cast<std::int64_t>(ids.size());
        const std::span<const float> expected(all.data() + (n - 1) * vocab, static_cast<std::size_t>(vocab));
        const std::string what = fmt(dtype, impl) + " p" + std::to_string(p);

        model.reset();
        const std::span<const float> alone = model.forward(ids, 0);
        mt::assert_allclose(alone, expected, tol::kLogits, what + ": last-row logits, no hook");
        const double use = tolerance_use(alone, expected, tol::kLogits);

        std::vector<std::int32_t> twice = ids;
        twice.insert(twice.end(), ids.begin(), ids.end());
        model.reset();
        const std::span<const float> both = model.forward_batch(twice, 2, 0);
        for (std::size_t s = 0; s < 2; ++s) {
          mt::assert_allclose(both.subspan(s * static_cast<std::size_t>(vocab), static_cast<std::size_t>(vocab)),
                              expected, tol::kLogits, what + ": batch of 2, sequence " + std::to_string(s));
        }
        MESSAGE(what << ": no-hook logits use " << 100 * use << "% of kLogits");
      }
    }
  }
}
