# minillm-metal

A Metal GPU backend for [minillm](#minillm), a small C++20 LLM inference
engine. It implements every kernel of SmolLM2-135M's forward pass (Llama
architecture, F32/BF16/Q8_0 weights, fp32 compute) in MSL. Each kernel is
checked against minillm's scalar reference and against PyTorch, and is
measured against the M4's own memory-bandwidth and compute ceilings, which
the repo also measures.

**Headline: on an M4 MacBook Air, the GPU runs a 512-token prefill 3.5x
faster than minillm's 10-thread CPU engine (BF16: 8,616 against 2,450
tok/s), at 55% of the GPU's measured fp32 matrix-unit ceiling.**
Single-sequence decode is a tie (261 against 251 tok/s). Both engines
stream the same 269 MB of weights per token from the same unified memory,
whose measured ceiling is 114 GB/s for the GPU and 116 GB/s for the CPU.
The GPU's faster kernels lose most of their lead to about 0.55 ms per token
of command-buffer and host round-trip overhead. With 32 sequences decoded
together the GPU does 2,719 tok/s. minillm has no batched API, so that is
11x what the CPU engine gets running 32 copies in turn.

Every number in this README comes from the release build of commit
`ced6f62` on an Apple M4 MacBook Air (Mac16,12, 10-core GPU, 4P + 6E CPU,
16 GB, macOS 27.0.1). They are generated from the raw benchmark output in
`results/` by `tools/results_summary.py` and `tools/roofline.py`. The
machine, both commits, the thermal state of every run and what the
contention watcher saw are in those files' `META` lines.

## Results

Three runs of each benchmark, merged by the median run
(`results/summary.md`; the analysis is in
[docs/roofline.md](docs/roofline.md)).

| workload | CPU tok/s (minillm, 10 threads) | GPU tok/s | GPU / CPU | GPU against its roof |
| --- | ---: | ---: | ---: | ---: |
| prefill, 512 tokens, BF16 | 2,450 | 8,616 | **3.52x** | 55% of MMA (2.00 TFLOP/s) |
| prefill, 512 tokens, Q8_0 | 1,786 | 8,689 | 4.86x | 55% of MMA |
| prefill, 512 tokens, F32 | 1,319 | 8,212 | 6.23x | 52% of MMA |
| prefill, 16 tokens, BF16 | 1,811 | 1,885 | 1.04x | 12% of MMA |
| decode, batch 1, context 128, BF16 | 251 | 261 | **1.04x** | 63% of DRAM |
| decode, batch 1, context 128, Q8_0 | 358 | 380 | 1.06x | 50% of DRAM |
| decode, batch 1, context 16, Q8_0 | 368 | 362 | 0.98x | 46% of DRAM |
| decode, batch 1, context 128, F32 | 110 | 150 | 1.37x | 71% of DRAM |
| decode, batch 32, context 128, BF16 | 242 \* | 2,719 | 11.2x \* | 36% of DRAM |

\* minillm has no batched API: the CPU figure is 32 `minillm::Model`s
stepped round-robin, each reading the weights for itself. A batched CPU
engine would gain from batching too.

Measured ceilings: DRAM read 114.3 GB/s (GPU) and 115.7 GB/s (CPU, 10
threads); fp32 SIMD-group MMA 3.64 TFLOP/s; fp32 FMA 3.54 TFLOP/s.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/roofline-dark.png">
  <img alt="Roofline of 153 GPU kernel measurements against the measured DRAM bandwidth and MMA/FMA ceilings: decode matvecs near the bandwidth slope, prefill matmuls and attention at about 2 TFLOP/s under the 3.64 TFLOP/s MMA ceiling." src="docs/roofline.png">
</picture>

In short ([docs/roofline.md](docs/roofline.md) has the details):

- **Decode is memory-bound.** The large matvecs stream at 80–94% of the
  DRAM roof (BF16). The small ones fall short by a fixed ~2 µs per
  dispatch, and a decode step dispatches 273 kernels.
- **Prefill is compute-bound.** The MMA matmuls and the MMA flash attention
  reach 49–58% of the MMA roof at 512 tokens (BF16). The rest goes to staging
  tiles through threadgroup memory and barriers.
- **Where the GPU does not win.** Prefill at 16 tokens is still
  memory-bound, and its matmuls under-occupy the GPU (1.04x). Batch-1 decode
  is a tie, and the GPU loses at a short context with Q8_0 (0.98x).
- **The CPU baseline is the noisy side.** Its compute-bound rows (Q8_0
  especially) moved by up to 40% between runs that both passed the
  contention watcher, while the GPU's numbers held. The quoted run is the
  one with the faster CPU.

## What is in it

- **Kernels** (`kernels/*.metal`, compiled at run time). As in minillm,
  each op has a naive kernel that follows the reference's loops and an
  optimized one:
  - a SIMD-group matvec for decode, with fused residual and SwiGLU
    epilogues;
  - a SIMD-group-matrix (8x8 fp32 MMA) tiled matmul for prefill;
  - an online-softmax GQA attention for decode, with split-K across
    SIMD-groups and threadgroups;
  - a flash-attention kernel on the MMA units for prefill;
  - RMSNorm, RoPE (fused with the KV-cache write), SiLU-mul, add and
    embedding.

  BF16 and Q8_0 weights are dequantized in registers or threadgroup memory.
  [docs/kernels.md](docs/kernels.md)
- **The model** (`src/model/gpu_model.*`): minillm's forward pass, one
  command buffer per pass, with batched decoding of several sequences.
- **Correctness**, at minillm's own tolerances (its `tolerances.h`,
  compiled in unchanged):
  - every kernel against minillm's `ref::` on random inputs, and against
    PyTorch's golden data;
  - the whole model, layer by layer, against PyTorch;
  - greedy generation identical token for token to PyTorch's (3 prompts,
    64 tokens) and to minillm's CPU engine (9 prompts, 96 tokens, all three
    weight formats).

  [docs/testing.md](docs/testing.md)
- **Benchmarks** (release build only):
  - `mm_ceilings`: the ceilings;
  - `mm_bench_kernels`: every kernel the forward pass dispatches, at its
    shapes, with cold data;
  - `mm_bench_model`: the whole model, CPU engine against GPU.

  `tools/run_benchmarks.sh` runs them three times each on a machine it has
  checked is quiet. [docs/benchmarks.md](docs/benchmarks.md)
- **Roofline analysis**: [docs/roofline.md](docs/roofline.md).

## Build, test, run

Requirements:

- macOS on Apple silicon (developed on an M4 MacBook Air, macOS 27)
- CMake >= 3.24, Ninja, AppleClang. The Command Line Tools are enough:
  the MSL kernels are compiled at run time, so no offline `metal` compiler
  is needed.
- a minillm checkout, read-only, at `~/Projects/LLMInferenceEngine` or
  passed as `-DMINILLM_DIR=<path>`. The oracle tests need its
  `oracle/data/` (PyTorch golden data, made by its `oracle/generate.py`).
- Python 3, for the tools; matplotlib for the roofline plot

### Getting the model

The checkpoint is not in git. Put Hugging Face's `HuggingFaceTB/SmolLM2-135M`
in `models/SmolLM2-135M/`:

```sh
python3 -c "from huggingface_hub import snapshot_download; \
  snapshot_download('HuggingFaceTB/SmolLM2-135M', local_dir='models/SmolLM2-135M')"
shasum -a 256 models/SmolLM2-135M/model.safetensors
# 80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1  (the file every number here was measured with)
```

Alternatively, pass `-DMINILLM_MODELS_DIR=<dir>` pointing at a directory
that holds it (minillm's `oracle/generate.py` downloads it into minillm's
`models/`). Without the checkpoint the model tests skip, and a skip fails
`ctest`.

### Test

```sh
cmake --preset asan && cmake --build --preset asan && ctest --preset asan
```

| Preset | What it is |
| --- | --- |
| `asan` | `-O2 -g`, ASan + UBSan; tests also run with Metal API and shader validation. Develop here. |
| `debug` | `-O0 -g`, no sanitizer |
| `release` | `-O3 -DNDEBUG`. The only preset to quote timings from. |

### Benchmark

```sh
tools/run_benchmarks.sh        # release build; refuses a dirty tree; 3 runs each, gated and watched (about an hour)
tools/results_summary.py       # results/summary.md
tools/roofline.py              # docs/roofline.png, docs/roofline-dark.png, results/roofline.md
```

Run them on a quiet machine only, with no other GPU or CPU work. See
[docs/benchmarks.md](docs/benchmarks.md).

## Layout

```
kernels/      MSL kernels (+ params.h, shared with the C++ launchers)
src/metal/    Metal wrapper (device.h/.mm), GPU tensors, op launchers (ops.cpp)
src/model/    GpuModel: the forward pass
tests/        doctest: every kernel vs ref:: and torch, the model vs torch and the CPU engine
bench/        mm_ceilings, mm_bench_kernels, mm_bench_model
tools/        run_benchmarks.sh, merge_runs.py, quiet_gate.sh, watch_contention.sh,
              results_summary.py, roofline.py (+ their tests)
results/      the merged benchmark output the numbers come from; superseded/ earlier runs
docs/         kernels, testing, benchmarks, roofline
```

## minillm

minillm is not vendored. CMake builds it out of tree from `MINILLM_DIR`
into this build directory, with its own compile flags. This repo reuses,
unchanged:

- its loader;
- its frozen scalar reference ops (the oracle every GPU kernel is checked
  against);
- its CPU engine (the baseline);
- its test harness and tolerance file.
