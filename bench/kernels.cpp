// mm_bench_kernels — every GPU kernel at the shapes SmolLM2-135M runs it
// with: time per call, achieved bandwidth and FLOP/s, naive against fast, F32
// against BF16 against Q8_0, and minillm's CPU kernels (ops::) at the same
// shapes for comparison.
//
// Method (see docs/benchmarks.md):
//   * A sample is one command buffer holding N back-to-back calls of the
//     kernel; time per call = GPU time of the buffer / N. N is calibrated so
//     a sample takes >= 4 ms of GPU time, so launch latency is amortized but
//     the serial encoder's gap between dependent dispatches is included, as
//     it is in the forward pass.
//   * Cold weights: consecutive calls cycle through distinct copies of the
//     weight totalling >= 192 MB, far past the GPU's caches, so each call
//     streams its weight from DRAM as each of the 30 layers does in a
//     forward pass. Without this a 0.7 MB decode projection is served from
//     cache and its "bandwidth" is fiction.
//   * Bytes and FLOPs are algorithmic minimums: every input read once,
//     every output written once, 2 FLOPs per multiply-add. Achieved GB/s and
//     GFLOP/s are those over the measured time; the roofline plots them.
//   * Median of --samples samples (default 7), with min and max.
//   * CPU rows time minillm::ops (its optimized, multi-threaded kernels,
//     default thread count) with the same cold-weight rotation, by wall
//     clock.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "bench_util.h"
#include "metal/device.h"
#include "metal/gtensor.h"
#include "metal/ops.h"
#include "minillm/loader.h"
#include "minillm/ops.h"
#include "minillm/runtime.h"

namespace {

using minillm::DType;
using minillm::Shape;
using minillm::Tensor;
using minillm::metal::Batch;
using minillm::metal::Device;
using minillm::metal::GInts;
using minillm::metal::GTensor;
using minillm::metal::ops::Impl;
namespace gops = minillm::metal::ops;
namespace bench = minillm::metal::bench;

constexpr double kColdBytes = 192e6;

struct Options {
  std::string filter;
  int samples = 7;
  bool cpu = true;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--filter" && i + 1 < argc) {
      o.filter = argv[++i];
    } else if (a == "--samples" && i + 1 < argc) {
      o.samples = std::max(3, std::atoi(argv[++i]));
    } else if (a == "--no-cpu") {
      o.cpu = false;
    } else if (a == "--mma-tile" && i + 1 < argc) {
      gops::tuning().mma_tile = std::atoi(argv[++i]);
    } else if (a == "--matvec-max-m" && i + 1 < argc) {
      gops::tuning().matvec_max_m = std::atoi(argv[++i]);
    } else if (a == "--matvec-simdgroups" && i + 1 < argc) {
      gops::tuning().matvec_simdgroups = std::atoi(argv[++i]);
    } else if (a == "--attention-simdgroups" && i + 1 < argc) {
      gops::tuning().attention_simdgroups = std::atoi(argv[++i]);
    } else if (a == "--attention-splits" && i + 1 < argc) {
      gops::tuning().attention_splits = std::atoi(argv[++i]);
    } else if (a == "--attention-vblock" && i + 1 < argc) {
      gops::tuning().attention_vblock = std::atoi(argv[++i]);
    } else if (a == "--attention-rows" && i + 1 < argc) {
      gops::tuning().attention_rows = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr,
                   "usage: mm_bench_kernels [--filter SUBSTRING] [--samples N] [--no-cpu]\n"
                   "                        [--mma-tile 1|2|3] [--matvec-max-m N] [--matvec-simdgroups N]\n"
                   "                        [--attention-simdgroups N] [--attention-splits N]\n"
                   "                        [--attention-vblock 1|4|8] [--attention-rows 1|2|4]\n"
                   "  --filter   only cases whose name contains SUBSTRING (e.g. decode.matmul)\n"
                   "  the others override ops::Tuning (0 = the launcher's default), for sweeps\n");
      std::exit(argc > 1 && (a == "--help" || a == "-h") ? 0 : 1);
    }
  }
  return o;
}

Tensor random_tensor(const Shape& shape, std::uint32_t seed, float scale = 1.0f) {
  Tensor t = Tensor::empty(shape);
  std::uint32_t s = seed * 2654435761u + 1;
  float* p = t.f32();
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    s = s * 1664525u + 1013904223u;
    p[i] = scale * (static_cast<float>(s >> 8) / 16777216.0f * 2.0f - 1.0f);
  }
  return t;
}

Tensor as_dtype(const Tensor& f32, DType dtype) {
  if (dtype == DType::BF16) return minillm::convert_to_bf16(f32);
  if (dtype == DType::Q8_0) return minillm::quantize_q8_0(f32);
  return f32;
}

int copies_for(double bytes) {
  return static_cast<int>(std::clamp(std::ceil(kColdBytes / std::max(bytes, 1.0)), 1.0, 256.0));
}

/// One benchmark case: record(batch, i) records call i.
struct Case {
  std::string name;
  std::string op;
  std::string impl;  ///< "naive", "fast" or "cpu"
  std::string dtype;
  std::int64_t m = 0, n = 0, k = 0;
  double bytes = 0;
  double flops = 0;
  std::function<void(Batch&, int)> record;  ///< GPU cases
  std::function<void(int)> cpu;             ///< CPU cases
};

bool selected(const Options& o, const std::string& name) {
  return o.filter.empty() || name.find(o.filter) != std::string::npos;
}

void report(const Case& c, const bench::Stats& s) {
  const double sec = s.median * 1e-6;
  const double gbps = c.bytes / sec / 1e9;
  const double gflops = c.flops / sec / 1e9;
  char extra[512];
  std::snprintf(extra, sizeof(extra),
                ",\"op\":\"%s\",\"impl\":\"%s\",\"dtype\":\"%s\",\"m\":%lld,\"n\":%lld,\"k\":%lld,"
                "\"bytes\":%.0f,\"flops\":%.0f,\"gbps\":%.4g,\"gflops\":%.4g",
                c.op.c_str(), c.impl.c_str(), c.dtype.c_str(), static_cast<long long>(c.m),
                static_cast<long long>(c.n), static_cast<long long>(c.k), c.bytes, c.flops, gbps, gflops);
  bench::emit("kernel." + c.name, s.median, "us", s, extra);
  std::fprintf(stderr, "%-44s %-5s %-5s %10.2f us  [%8.2f, %8.2f]  %8.1f GB/s  %8.1f GFLOP/s\n",
               c.name.c_str(), c.impl.c_str(), c.dtype.c_str(), s.median, s.min, s.max, gbps, gflops);
}

bench::Stats time_gpu(Device& dev, const Case& c, int samples) {
  // Calibrate N so one sample is >= 4 ms of GPU time.
  int n = 4;
  for (;;) {
    Batch b = dev.batch();
    for (int i = 0; i < n; ++i) c.record(b, i);
    b.run();
    if (b.gpu_seconds() >= 4e-3 || n >= 4096) break;
    n *= 2;
  }
  std::vector<double> per_call;
  for (int s = 0; s < samples; ++s) {
    Batch b = dev.batch();
    for (int i = 0; i < n; ++i) c.record(b, i + s * n);
    b.run();
    per_call.push_back(b.gpu_seconds() / n * 1e6);
  }
  return bench::stats_of(per_call);
}

bench::Stats time_cpu(const Case& c, int samples) {
  using Clock = std::chrono::steady_clock;
  int n = 1;
  for (;;) {
    const auto t0 = Clock::now();
    for (int i = 0; i < n; ++i) c.cpu(i);
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    if (sec >= 20e-3 || n >= 4096) break;
    n *= 2;
  }
  std::vector<double> per_call;
  for (int s = 0; s < samples; ++s) {
    const auto t0 = Clock::now();
    for (int i = 0; i < n; ++i) c.cpu(i + s * n);
    per_call.push_back(std::chrono::duration<double>(Clock::now() - t0).count() / n * 1e6);
  }
  return bench::stats_of(per_call);
}

const char* dname(DType d) { return minillm::dtype_name(d); }

// ---------------------------------------------------------------------------
// Case builders. Each owns its buffers through the lambdas' captures.
// ---------------------------------------------------------------------------

struct MatmulShape {
  const char* name;
  std::int64_t n, k;
};
// SmolLM2-135M's projections; kv stands for k_proj and v_proj each.
const MatmulShape kProjections[] = {{"q_proj", 576, 576},   {"kv_proj", 192, 576},
                                    {"o_proj", 576, 576},   {"gate_up", 1536, 576},
                                    {"down_proj", 576, 1536}, {"lm_head", 49152, 576}};

void add_matmul(std::vector<Case>& cases, Device& dev, const std::string& regime, const MatmulShape& s,
                std::int64_t m, DType dtype, const Options& opt) {
  const double w_bytes = static_cast<double>(minillm::dtype_nbytes(dtype, s.n * s.k));
  const double bytes = w_bytes + 4.0 * static_cast<double>(m * s.k + m * s.n);
  const double flops = 2.0 * static_cast<double>(m * s.n * s.k);
  const std::string full = regime + ".matmul." + s.name + ".m" + std::to_string(m);
  const bool want_gpu = selected(opt, full + ".fast") || selected(opt, full + ".naive");
  const bool want_cpu = opt.cpu && selected(opt, full + ".cpu");
  if (!want_gpu && !want_cpu) return;

  const int copies = copies_for(w_bytes);
  std::vector<Tensor> host_w;
  for (int i = 0; i < copies; ++i) host_w.push_back(as_dtype(random_tensor(Shape{s.n, s.k}, 17 + i, 0.05f), dtype));
  const Tensor x = random_tensor(Shape{m, s.k}, 3);

  if (want_gpu) {
    std::vector<GTensor> gw;
    for (const Tensor& w : host_w) gw.push_back(minillm::metal::gpu_upload(dev, w));
    const GTensor gx = minillm::metal::gpu_upload(dev, x);
    const GTensor gout = minillm::metal::gpu_zeros(dev, Shape{m, s.n});
    for (const Impl impl : {Impl::kNaive, Impl::kFast}) {
      // The naive kernel at prefill sizes takes seconds per call; one size
      // shows the gap.
      if (impl == Impl::kNaive && m > 128) continue;
      Case c;
      c.name = full;
      c.op = "matmul";
      c.impl = gops::impl_name(impl);
      c.dtype = dname(dtype);
      c.m = m;
      c.n = s.n;
      c.k = s.k;
      c.bytes = bytes;
      c.flops = flops;
      c.record = [&dev, gw, gx, gout, impl](Batch& b, int i) {
        gops::matmul(dev, b, gx, gw[static_cast<std::size_t>(i) % gw.size()], gout, impl);
      };
      if (selected(opt, full + "." + c.impl)) cases.push_back(std::move(c));
    }
  }
  if (want_cpu) {
    Case c;
    c.name = full;
    c.op = "matmul";
    c.impl = "cpu";
    c.dtype = dname(dtype);
    c.m = m;
    c.n = s.n;
    c.k = s.k;
    c.bytes = bytes;
    c.flops = flops;
    auto out = std::make_shared<Tensor>(Tensor::empty(Shape{m, s.n}));
    c.cpu = [host_w, x, out](int i) {
      minillm::ops::matmul(x, host_w[static_cast<std::size_t>(i) % host_w.size()], *out);
    };
    cases.push_back(std::move(c));
  }
}

void add_attention(std::vector<Case>& cases, Device& dev, const std::string& regime,
                   std::int64_t n_tokens, std::int64_t context, const Options& opt) {
  // SmolLM2: 9 query heads, 3 KV heads, head_dim 64. Rows attend to
  // [0, start + t]; start = context - n_tokens.
  const std::int64_t hq = 9, hk = 3, hd = 64;
  const std::int64_t start = context - n_tokens;
  const std::string full = regime + ".attention.ctx" + std::to_string(context) + ".n" + std::to_string(n_tokens);
  double keys_read = 0;  // (query row, key) pairs
  for (std::int64_t t = 0; t < n_tokens; ++t) keys_read += static_cast<double>(start + t + 1);
  const double kv_bytes = 2.0 * 4.0 * static_cast<double>(context * hk * hd);  // K and V once
  const double bytes = kv_bytes + 2.0 * 4.0 * static_cast<double>(n_tokens * hq * hd);
  const double flops = 4.0 * keys_read * static_cast<double>(hq * hd);  // QK and PV
  const bool want_gpu = selected(opt, full + ".fast") || selected(opt, full + ".naive");
  const bool want_cpu = opt.cpu && selected(opt, full + ".cpu");
  if (!want_gpu && !want_cpu) return;

  const int copies = copies_for(kv_bytes);
  std::vector<Tensor> ks, vs;
  for (int i = 0; i < copies; ++i) {
    ks.push_back(random_tensor(Shape{context, hk, hd}, 50 + i));
    vs.push_back(random_tensor(Shape{context, hk, hd}, 90 + i));
  }
  const Tensor q = random_tensor(Shape{n_tokens, hq, hd}, 7);
  const float scale = 0.125f;
  if (want_gpu) {
    std::vector<GTensor> gk, gv;
    for (int i = 0; i < copies; ++i) {
      gk.push_back(minillm::metal::gpu_upload(dev, ks[static_cast<std::size_t>(i)]));
      gv.push_back(minillm::metal::gpu_upload(dev, vs[static_cast<std::size_t>(i)]));
    }
    const GTensor gq = minillm::metal::gpu_upload(dev, q);
    const GTensor gout = minillm::metal::gpu_zeros(dev, q.shape());
    for (const Impl impl : {Impl::kNaive, Impl::kFast}) {
      if (impl == Impl::kNaive && keys_read > 2e5) continue;  // seconds per call
      Case c;
      c.name = full;
      c.op = "attention";
      c.impl = gops::impl_name(impl);
      c.dtype = "f32";
      c.m = n_tokens;
      c.n = context;
      c.k = hd;
      c.bytes = bytes;
      c.flops = flops;
      c.record = [&dev, gk, gv, gq, gout, start, scale, impl](Batch& b, int i) {
        const std::size_t j = static_cast<std::size_t>(i) % gk.size();
        gops::attention(dev, b, gq, gk[j], gv[j], start, scale, gout, impl);
      };
      if (selected(opt, full + "." + c.impl)) cases.push_back(std::move(c));
    }
  }
  if (want_cpu) {
    Case c;
    c.name = full;
    c.op = "attention";
    c.impl = "cpu";
    c.dtype = "f32";
    c.m = n_tokens;
    c.n = context;
    c.k = hd;
    c.bytes = bytes;
    c.flops = flops;
    auto out = std::make_shared<Tensor>(Tensor::empty(q.shape()));
    c.cpu = [ks, vs, q, out, start, scale](int i) {
      const std::size_t j = static_cast<std::size_t>(i) % ks.size();
      minillm::ops::attention(q, ks[j], vs[j], start, scale, *out);
    };
    cases.push_back(std::move(c));
  }
}

/// rmsnorm, rope, silu_mul, add, embedding at [m, ...]: small, memory-bound,
/// mostly launch-bound at decode.
void add_small_ops(std::vector<Case>& cases, Device& dev, const std::string& regime, std::int64_t m,
                   const Options& opt) {
  const std::int64_t hidden = 576, inter = 1536, hq = 9, hk = 3, hd = 64;
  const GTensor x = minillm::metal::gpu_upload(dev, random_tensor(Shape{m, hidden}, 1));
  const GTensor w = minillm::metal::gpu_upload(dev, random_tensor(Shape{hidden}, 2));
  const GTensor xo = minillm::metal::gpu_zeros(dev, Shape{m, hidden});
  const GTensor g = minillm::metal::gpu_upload(dev, random_tensor(Shape{m, inter}, 3));
  const GTensor u = minillm::metal::gpu_upload(dev, random_tensor(Shape{m, inter}, 4));
  const GTensor go = minillm::metal::gpu_zeros(dev, Shape{m, inter});
  const GTensor q = minillm::metal::gpu_upload(dev, random_tensor(Shape{m, hq, hd}, 5, 0.1f));
  const GTensor kk = minillm::metal::gpu_upload(dev, random_tensor(Shape{m, hk, hd}, 6, 0.1f));
  std::vector<std::int32_t> pos(static_cast<std::size_t>(m));
  for (std::int64_t i = 0; i < m; ++i) pos[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i);
  const GInts gpos = minillm::metal::gpu_ints(dev, pos);
  const std::string sm = ".m" + std::to_string(m);

  for (const Impl impl : {Impl::kNaive, Impl::kFast}) {
    const std::string in = gops::impl_name(impl);
    auto push = [&](const std::string& op, double bytes, double flops, std::function<void(Batch&, int)> rec) {
      Case c;
      c.name = regime + "." + op + sm;
      c.op = op;
      c.impl = in;
      c.dtype = "f32";
      c.m = m;
      c.bytes = bytes;
      c.flops = flops;
      c.record = std::move(rec);
      if (selected(opt, c.name + "." + in)) cases.push_back(std::move(c));
    };
    const double mh = static_cast<double>(m * hidden), mi = static_cast<double>(m * inter);
    push("rmsnorm", 4.0 * (2 * mh + hidden), 4.0 * mh,
         [&dev, x, w, xo, impl](Batch& b, int) { gops::rmsnorm(dev, b, x, w, 1e-5f, xo, impl); });
    push("silu_mul", 4.0 * 3 * mi, 5.0 * mi,
         [&dev, g, u, go, impl](Batch& b, int) { gops::silu_mul(dev, b, g, u, go, impl); });
    push("add", 4.0 * 3 * mh, mh, [&dev, x, xo, impl](Batch& b, int) { gops::add(dev, b, x, xo, xo, impl); });
    const double rope_elems = static_cast<double>(m * (hq + hk) * hd);
    push("rope", 4.0 * 2 * rope_elems, 3.0 * rope_elems,
         [&dev, q, kk, gpos, impl](Batch& b, int) { gops::rope(dev, b, q, &kk, gpos, 100000.0f, impl); });
  }
}

}  // namespace

int main(int argc, char** argv) {
  bench::require_release_build("mm_bench_kernels");
  const Options opt = parse(argc, argv);
  bench::print_meta("mm_bench_kernels");
  Device dev;

  std::vector<Case> cases;
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    for (const MatmulShape& s : kProjections) add_matmul(cases, dev, "decode", s, 1, dtype, opt);
    // Batched decode (m sequences, one token each) and prefill (m tokens).
    for (const std::int64_t m : {2, 4, 6, 8, 12, 16, 32, 64}) {
      add_matmul(cases, dev, "batch", kProjections[3], m, dtype, opt);
    }
    for (const std::int64_t m : {128, 512}) {
      for (const MatmulShape& s : kProjections) {
        if (std::string(s.name) != "lm_head") add_matmul(cases, dev, "prefill", s, m, dtype, opt);
      }
    }
  }
  for (const std::int64_t ctx : {128, 512, 2048}) add_attention(cases, dev, "decode", 1, ctx, opt);
  for (const std::int64_t n : {128, 512}) add_attention(cases, dev, "prefill", n, n, opt);
  add_small_ops(cases, dev, "decode", 1, opt);
  add_small_ops(cases, dev, "prefill", 128, opt);

  std::fprintf(stderr, "mm_bench_kernels: %zu cases\n", cases.size());
  for (const Case& c : cases) {
    const bench::Stats s = c.cpu ? time_cpu(c, opt.samples) : time_gpu(dev, c, opt.samples);
    report(c, s);
  }
  std::fprintf(stderr, "mm_bench_kernels: thermal state at end: %s; CPU kernels ran with %d threads\n",
               bench::thermal_state().c_str(), minillm::num_threads());
  const gops::Tuning& t = gops::tuning();
  std::printf("META {\"program\":\"mm_bench_kernels\",\"thermal_state_end\":\"%s\",\"cpu_threads\":%d,"
              "\"tuning\":{\"mma_tile\":%d,\"matvec_max_m\":%d,\"matvec_simdgroups\":%d,"
              "\"attention_simdgroups\":%d,\"attention_splits\":%d,\"attention_vblock\":%d,\"attention_rows\":%d}}\n",
              bench::thermal_state().c_str(), minillm::num_threads(), t.mma_tile, t.matvec_max_m,
              t.matvec_simdgroups, t.attention_simdgroups, t.attention_splits, t.attention_vblock, t.attention_rows);
  return 0;
}
