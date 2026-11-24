// mm_bench_model — SmolLM2-135M end to end: minillm's CPU engine against
// the GPU, prefill and decode, at several prompt lengths, weight formats and
// batch sizes.
//
// Method (see docs/benchmarks.md):
//   * Prefill: one forward() over an n-token prompt from an empty cache.
//     tok/s = n / wall time of the call. Each timed call follows an untimed
//     one of the same work: interleaving (below) leaves the GPU idle, and
//     clocked down, for the whole of each CPU sample, and a 10-70 ms GPU pass
//     would otherwise be timed partly at its idle clock (measured: 20-25%
//     fewer tok/s at n = 128-512 than back-to-back GPU passes). The CPU gets
//     the same untimed pass, so both engines are timed warm.
//   * Decode: after a prefill of `ctx` tokens, 32 greedy one-token steps.
//     tok/s = steps / wall time of the steps (argmax included, as in real
//     generation). Batched GPU decode runs B sequences per forward_batch()
//     and counts B tokens per step.
//   * minillm has no batched API, so the CPU at batch B is B independent
//     Models stepped round-robin, one token each per round: what you would
//     do with the CPU engine to serve B sequences. Its aggregate tok/s is
//     measured, not assumed.
//   * Wall clock for both engines (std::chrono::steady_clock): the GPU's
//     includes recording the command buffer, submitting it and waiting, as
//     a user of forward() would experience. GPU execution time alone is
//     reported alongside.
//   * CPU and GPU samples are interleaved (CPU, GPU, CPU, GPU, ...) so slow
//     drift within one measurement hits both alike. Heat is not that kind of
//     drift: after a few minutes of sustained load this fanless machine
//     slows minillm's CPU engine by up to 40% and the GPU by a few percent
//     (docs/benchmarks.md). So tools/run_benchmarks.sh runs one weight format
//     per process (--dtype), each from a cool, quiet machine, in an order
//     that rotates between runs, and every BENCH line records the thermal
//     state at the end of its samples.
//     Median of --samples samples (default 7), with min and max. --no-cpu
//     skips the CPU engine, for interleaved A/B runs of GPU variants.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "bench_util.h"
#include "metal/device.h"
#include "minillm/model.h"
#include "minillm/ops.h"
#include "minillm/runtime.h"
#include "metal/ops.h"
#include "model/gpu_model.h"

namespace {

namespace bench = minillm::metal::bench;
using minillm::DType;
using minillm::Model;
using minillm::ModelConfig;
using minillm::Shape;
using minillm::Tensor;
using minillm::Weights;
using minillm::metal::Device;
using minillm::metal::GpuModel;
using minillm::metal::ops::Impl;
using Clock = std::chrono::steady_clock;

struct Options {
  std::filesystem::path model_dir = MM_MODELS_DIR "/SmolLM2-135M";
  std::string filter;
  std::vector<DType> dtypes = {DType::BF16, DType::Q8_0, DType::F32};
  int samples = 7;
  int decode_steps = 32;
  bool cpu = true;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (bench::parse_tuning_flag(argc, argv, i)) continue;  // the knob table, bench_util.h
    if (a == "--model" && i + 1 < argc) {
      o.model_dir = argv[++i];
    } else if (a == "--filter" && i + 1 < argc) {
      o.filter = argv[++i];
    } else if (a == "--dtype" && i + 1 < argc) {
      o.dtypes.clear();
      std::string list = argv[++i];
      for (std::size_t pos = 0; pos <= list.size();) {
        const std::size_t end = std::min(list.find(',', pos), list.size());
        const std::string d = list.substr(pos, end - pos);
        if (d == "bf16") {
          o.dtypes.push_back(DType::BF16);
        } else if (d == "q8_0") {
          o.dtypes.push_back(DType::Q8_0);
        } else if (d == "f32") {
          o.dtypes.push_back(DType::F32);
        } else {
          std::fprintf(stderr, "mm_bench_model: unknown --dtype '%s' (bf16, q8_0, f32)\n", d.c_str());
          std::exit(1);
        }
        pos = end + 1;
      }
    } else if (a == "--samples" && i + 1 < argc) {
      o.samples = std::max(3, std::atoi(argv[++i]));
    } else if (a == "--decode-steps" && i + 1 < argc) {
      o.decode_steps = std::max(4, std::atoi(argv[++i]));
    } else if (a == "--no-cpu") {
      o.cpu = false;
    } else {
      const bool help = a == "--help" || a == "-h";
      std::fprintf(help ? stdout : stderr,
                   "usage: mm_bench_model [--model DIR] [--dtype LIST] [--filter SUBSTRING[$]] [--samples N] "
                   "[--decode-steps N] [--no-cpu] [tuning overrides]\n"
                   "  --dtype LIST  weight formats to run, in this order (default bf16,q8_0,f32)\n"
                   "  --filter S    rows whose name contains S; a trailing $ anchors S at the end\n"
                   "                (decode.bf16.ctx128.b1$ is that row alone, not ...b16 too)\n"
                   "  --no-cpu      GPU rows only (for interleaved A/B runs of GPU variants)\n"
                   "tuning overrides (ops::Tuning; 0 = the launcher's default), for sweeps:\n%s",
                   bench::tuning_usage().c_str());
      std::exit(help ? 0 : 1);
    }
  }
  return o;
}

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::int32_t argmax_of(std::span<const float> logits) {
  const Tensor t = Tensor::wrap(const_cast<float*>(logits.data()), Shape{static_cast<std::int64_t>(logits.size())});
  return minillm::ops::argmax(t);
}

/// A deterministic synthetic prompt of n token ids (any ids work: the cost
/// of a forward pass does not depend on them).
std::vector<std::int32_t> prompt(std::int64_t n, std::int32_t vocab, std::uint32_t seed) {
  std::vector<std::int32_t> ids(static_cast<std::size_t>(n));
  std::uint32_t s = seed * 2654435761u + 7;
  for (std::int32_t& id : ids) {
    s = s * 1664525u + 1013904223u;
    id = static_cast<std::int32_t>((s >> 8) % static_cast<std::uint32_t>(vocab));
  }
  return ids;
}

// One sample of each measurement, for each engine. Each returns seconds.

double cpu_prefill(Model& m, const std::vector<std::int32_t>& ids) {
  m.reset();
  m.forward(ids, 0);  // untimed: the same work, so the timed pass runs warm
  m.reset();
  const auto t0 = Clock::now();
  m.forward(ids, 0);
  return seconds_since(t0);
}

double gpu_prefill(GpuModel& g, const std::vector<std::int32_t>& ids, double* gpu_sec) {
  g.reset();
  g.forward(ids, 0);  // untimed: brings the GPU to its working clock
  g.reset();
  const auto t0 = Clock::now();
  g.forward(ids, 0);
  const double wall = seconds_since(t0);
  *gpu_sec = g.last_pass().gpu_seconds;
  return wall;
}

/// B CPU models, each prefilled with its own prompt, then `steps` rounds of
/// one greedy token per model. Returns the decode seconds.
double cpu_decode(std::vector<Model>& models, const std::vector<std::vector<std::int32_t>>& prompts, int steps) {
  std::vector<std::int32_t> next(models.size());
  for (std::size_t s = 0; s < models.size(); ++s) {
    models[s].reset();
    next[s] = argmax_of(models[s].forward(prompts[s], 0));
  }
  const auto pos0 = static_cast<std::int64_t>(prompts[0].size());
  const auto t0 = Clock::now();
  for (int i = 0; i < steps; ++i) {
    for (std::size_t s = 0; s < models.size(); ++s) {
      next[s] = argmax_of(models[s].forward(std::span<const std::int32_t>(&next[s], 1), pos0 + i));
    }
  }
  return seconds_since(t0);
}

double gpu_decode(GpuModel& g, const std::vector<std::vector<std::int32_t>>& prompts, int steps, double* gpu_sec,
                  std::size_t* dispatches) {
  const auto n_seqs = static_cast<std::int64_t>(prompts.size());
  const std::int64_t vocab = g.config().vocab_size;
  std::vector<std::int32_t> tokens;
  for (const auto& p : prompts) tokens.insert(tokens.end(), p.begin(), p.end());
  g.reset();
  std::span<const float> logits = g.forward_batch(tokens, n_seqs, 0);
  std::vector<std::int32_t> next(static_cast<std::size_t>(n_seqs));
  const auto pos0 = static_cast<std::int64_t>(prompts[0].size());
  double gpu = 0;
  const auto t0 = Clock::now();
  for (int i = 0; i < steps; ++i) {
    for (std::int64_t s = 0; s < n_seqs; ++s) {
      next[static_cast<std::size_t>(s)] =
          argmax_of(logits.subspan(static_cast<std::size_t>(s * vocab), static_cast<std::size_t>(vocab)));
    }
    logits = g.forward_batch(next, n_seqs, pos0 + i);
    gpu += g.last_pass().gpu_seconds;
  }
  const double wall = seconds_since(t0);
  *gpu_sec = gpu;
  *dispatches = g.last_pass().dispatches;
  return wall;
}

bool selected(const Options& o, const std::string& name) {
  if (o.filter.empty()) return true;
  if (o.filter.back() == '$') {
    const std::string tail = o.filter.substr(0, o.filter.size() - 1);
    return name.size() >= tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
  }
  return name.find(o.filter) != std::string::npos;
}

void report(const std::string& name, const std::string& engine, const std::string& dtype, std::int64_t tokens,
            const std::vector<double>& seconds, const std::string& extra) {
  std::vector<double> tps;
  for (const double s : seconds) tps.push_back(static_cast<double>(tokens) / s);
  const bench::Stats st = bench::stats_of(tps);
  bench::emit(name, st.median, "tok/s", st,
              ",\"engine\":\"" + engine + "\",\"dtype\":\"" + dtype + "\",\"tokens\":" + std::to_string(tokens) + extra);
  std::fprintf(stderr, "%-36s %-4s %-5s %10.1f tok/s  [%9.1f, %9.1f]\n", name.c_str(), engine.c_str(),
               dtype.c_str(), st.median, st.min, st.max);
}

}  // namespace

int main(int argc, char** argv) {
  bench::require_release_build("mm_bench_model");
  const Options opt = parse(argc, argv);
  if (!std::filesystem::is_regular_file(opt.model_dir / "model.safetensors")) {
    std::fprintf(stderr, "mm_bench_model: no checkpoint at %s (see README: Getting the model)\n",
                 opt.model_dir.c_str());
    return 2;
  }
  bench::print_meta("mm_bench_model");
  Device dev;
  const ModelConfig cfg = ModelConfig::from_json_file(opt.model_dir / "config.json");
  const Weights f32 = minillm::load_checkpoint(opt.model_dir);
  const auto vocab = static_cast<std::int32_t>(cfg.vocab_size);
  const std::vector<std::int64_t> prefill_lengths = {16, 64, 128, 256, 512};
  const std::vector<std::int64_t> decode_contexts = {16, 128, 512};
  const std::vector<std::int64_t> batch_sizes = {1, 2, 4, 8, 16, 32};
  constexpr std::int64_t kMaxSeq = 1024;
  constexpr std::int64_t kMaxSeqBatch = 256;  // ctx 128 + the decode steps; keeps 32 CPU caches small

  for (const DType dtype : opt.dtypes) {
    const std::string dn = minillm::dtype_name(dtype);
    Weights w = f32;
    if (dtype == DType::BF16) minillm::convert_weights_bf16(w, cfg);
    if (dtype == DType::Q8_0) minillm::quantize_weights_q8_0(w, cfg);
    Model cpu(cfg, w, kMaxSeq);
    GpuModel gpu(dev, cfg, w, kMaxSeq, 1, Impl::kFast);

    // ---- prefill ---------------------------------------------------------
    for (const std::int64_t n : prefill_lengths) {
      const std::string name = "model.prefill." + dn + ".n" + std::to_string(n);
      if (!selected(opt, name)) continue;
      const std::vector<std::int32_t> ids = prompt(n, vocab, static_cast<std::uint32_t>(n));
      double gsec = 0;
      if (opt.cpu) cpu_prefill(cpu, ids);  // warm-up (and the GPU's scratch allocation)
      gpu_prefill(gpu, ids, &gsec);
      std::vector<double> c, g, gk;
      for (int s = 0; s < opt.samples; ++s) {
        if (opt.cpu) c.push_back(cpu_prefill(cpu, ids));
        g.push_back(gpu_prefill(gpu, ids, &gsec));
        gk.push_back(gsec);
      }
      const std::string extra = ",\"gpu_exec_ms\":" + std::to_string(bench::stats_of(gk).median * 1e3) +
                                ",\"dispatches\":" + std::to_string(gpu.last_pass().dispatches);
      if (opt.cpu) report(name, "cpu", dn, n, c, ",\"threads\":" + std::to_string(minillm::num_threads()));
      report(name, "gpu", dn, n, g, extra);
    }

    // ---- decode, one sequence, several context lengths --------------------
    for (const std::int64_t ctx : decode_contexts) {
      const std::string name = "model.decode." + dn + ".ctx" + std::to_string(ctx) + ".b1";
      if (!selected(opt, name)) continue;
      const std::vector<std::vector<std::int32_t>> prompts = {prompt(ctx, vocab, 99)};
      std::vector<Model> cpus;
      if (opt.cpu) cpus.emplace_back(cfg, w, kMaxSeq);
      double gsec = 0;
      std::size_t disp = 0;
      if (opt.cpu) cpu_decode(cpus, prompts, 4);
      gpu_decode(gpu, prompts, 4, &gsec, &disp);
      std::vector<double> c, g, gk;
      for (int s = 0; s < opt.samples; ++s) {
        if (opt.cpu) c.push_back(cpu_decode(cpus, prompts, opt.decode_steps));
        g.push_back(gpu_decode(gpu, prompts, opt.decode_steps, &gsec, &disp));
        gk.push_back(gsec / opt.decode_steps);
      }
      if (opt.cpu) report(name, "cpu", dn, opt.decode_steps, c, ",\"threads\":" + std::to_string(minillm::num_threads()));
      report(name, "gpu", dn, opt.decode_steps, g,
             ",\"gpu_exec_ms_per_step\":" + std::to_string(bench::stats_of(gk).median * 1e3) +
                 ",\"dispatches\":" + std::to_string(disp));
    }

    // ---- batched decode: B sequences at context 128 ------------------------
    if (dtype == DType::F32) continue;  // batching is shown for the two compact formats
    for (const std::int64_t b : batch_sizes) {
      const std::string name = "model.decode." + dn + ".ctx128.b" + std::to_string(b);
      if (b == 1 || !selected(opt, name)) continue;
      std::vector<std::vector<std::int32_t>> prompts;
      for (std::int64_t s = 0; s < b; ++s) prompts.push_back(prompt(128, vocab, static_cast<std::uint32_t>(1000 + s)));
      GpuModel gb(dev, cfg, w, kMaxSeqBatch, b, Impl::kFast);
      std::vector<Model> cpus;
      for (std::int64_t s = 0; opt.cpu && s < b; ++s) cpus.emplace_back(cfg, w, kMaxSeqBatch);
      double gsec = 0;
      std::size_t disp = 0;
      if (opt.cpu) cpu_decode(cpus, prompts, 2);
      gpu_decode(gb, prompts, 4, &gsec, &disp);
      std::vector<double> c, g, gk;
      for (int s = 0; s < opt.samples; ++s) {
        if (opt.cpu) c.push_back(cpu_decode(cpus, prompts, opt.decode_steps));
        g.push_back(gpu_decode(gb, prompts, opt.decode_steps, &gsec, &disp));
        gk.push_back(gsec / opt.decode_steps);
      }
      const std::int64_t tokens = b * opt.decode_steps;
      if (opt.cpu) report(name, "cpu", dn, tokens, c, ",\"batch\":" + std::to_string(b) + ",\"threads\":" + std::to_string(minillm::num_threads()));
      report(name, "gpu", dn, tokens, g,
             ",\"batch\":" + std::to_string(b) + ",\"gpu_exec_ms_per_step\":" +
                 std::to_string(bench::stats_of(gk).median * 1e3) + ",\"dispatches\":" + std::to_string(disp));
    }
  }
  char extra[128];
  std::snprintf(extra, sizeof(extra), ",\"cpu_threads\":%d,\"kernel_library_compile_ms\":%.1f",
                minillm::num_threads(), dev.kernel_library_compile_seconds() * 1e3);
  std::string dtypes;
  for (const DType d : opt.dtypes) dtypes += (dtypes.empty() ? "" : ",") + std::string(minillm::dtype_name(d));
  bench::print_end_meta("mm_bench_model",
                        extra + (",\"dtypes\":\"" + dtypes + "\",\"tuning\":" + bench::tuning_json()));
  return 0;
}
