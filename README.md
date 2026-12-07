# minillm-metal

[![tests](https://github.com/MatiiiBL/minillm-metal/actions/workflows/tests.yml/badge.svg)](https://github.com/MatiiiBL/minillm-metal/actions/workflows/tests.yml)

**Hand-written Metal kernels for a 135M-parameter LLM on an Apple M4, measured against the chip's own roofline: 3.5x the CPU engine in 512-token prefill, while batch-1 decode, streaming the same weights from the same memory, ties in BF16, loses in Q8_0 and wins a little in F32 (1.16x).**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/roofline-dark.png">
  <img alt="Roofline of 153 GPU kernel measurements against the measured DRAM bandwidth and MMA/FMA ceilings: decode matvecs near the bandwidth slope, prefill matmuls at 1.3-2.3 TFLOP/s (about 2 at 512 tokens) under the 3.64 TFLOP/s MMA ceiling." src="docs/roofline.png">
</picture>

A Metal GPU backend for [minillm](#minillm), a small C++20 LLM inference
engine. It implements every kernel of SmolLM2-135M's forward pass (Llama
architecture, F32/BF16/Q8_0 weights, fp32 compute) in MSL. Each kernel is
checked against minillm's scalar reference and against PyTorch, and is
measured against the M4's own memory-bandwidth and compute ceilings, which
the repo also measures.

**Headline: on an M4 MacBook Air, the GPU runs a 512-token prefill 3.5x
faster than minillm's CPU engine, whose prefill matmuls use all ten cores
(BF16: 8,582 against 2,465 tok/s), at 55% of the GPU's measured fp32
SIMD-group MMA ceiling (on GPU execution time).** It is 3.5-3.9x in all
three weight formats. Single-sequence decode is another story: a tie in
BF16 (254 against 252 tok/s) and a loss in Q8_0 (383 against 428, 0.89x).
Both engines stream the same weights from the same unified memory, whose
measured ceiling is 114 GB/s for the GPU and 116 GB/s for the CPU (73 GB/s
on 4 threads, where minillm runs all of decode but the LM head), and the
GPU's faster kernels lose their lead to about 0.5 ms per token of
command-buffer and host round-trip overhead (0.48 ms in Q8_0, more than a
third of its 1.3 ms bandwidth floor). With 32 sequences decoded together
the GPU does 2,769 tok/s. minillm has no batched API, so that is 11x what
the CPU engine gets running 32 copies in turn.

Every number in this README comes from the release build of commit
`bcf06ad` on an Apple M4 MacBook Air (Mac16,12, 10-core GPU, 4P + 6E CPU,
16 GB, macOS 27.0.1), each benchmark run three times from a quiet machine
at thermal state nominal, except three kinds. The December performance
pass compares an experimental build against `48b3cd6` (the same
benchmarked code as `bcf06ad`), without the quiet gate; its output is not
committed. The heat figures under "Measured cool" come from the earlier
harness at commit `ced6f62`, in single runs or medians of three, some on a
deliberately warm machine (`results/heat/`,
`results/superseded/20261124T035113Z`). The 16-token Q8_0 spread comes
from three hand-run `bcf06ad` processes (`results/short-prefill/`). The
merged output is in `results/*.jsonl` (the per-run raw files are not
committed), tabulated by `tools/results_summary.py` and
`tools/roofline.py`; the machine, both commits (this repo's and
minillm's), the thermal state of every run and what the contention watcher saw are in those files' `META` lines.

## Results

Three runs of each benchmark, each weight format in its own process
(`results/summary.md`; the analysis is in
[docs/roofline.md](docs/roofline.md)). GPU / CPU is the median of the three
runs' own ratios.

| workload | CPU tok/s (minillm) † | GPU tok/s | GPU / CPU | GPU against its roof ‡ |
| --- | ---: | ---: | ---: | ---: |
| prefill, 512 tokens, BF16 | 2,465 | 8,582 | **3.48x** | 55% of MMA (1.99 TFLOP/s) |
| prefill, 512 tokens, Q8_0 | 2,309 | 8,894 | 3.85x | 57% of MMA |
| prefill, 512 tokens, F32 | 2,174 | 8,435 | 3.88x | 54% of MMA |
| prefill, 16 tokens, BF16 | 1,826 | 1,832 | 1.01x | 29% of DRAM (12% of MMA) |
| decode, batch 1, context 128, BF16 | 252 | 254 | **1.01x** | 61% of DRAM (68%) |
| decode, batch 1, context 128, Q8_0 | 428 | 383 | **0.89x** | 50% of DRAM (59%) |
| decode, batch 1, context 16, Q8_0 | 452 | 342 | 0.76x | 43% of DRAM (56%) |
| decode, batch 1, context 128, F32 | 133 | 155 | 1.16x | 74% of DRAM (79%) |
| decode, batch 32, context 128, BF16 | 245 \* | 2,769 | 11.3x \* | 36% of DRAM (38%) |

† minillm's defaults: calls of at least 2^20 multiply-adds on all 10
threads (prefill's matmuls, its attention at 512 tokens, the LM head);
every smaller call, and every call that gives no work size (norms, RoPE,
elementwise ops), on at most its 4 performance-core threads. That puts all
of decode but the LM head on 4 (its own tuning found all-core decode
slower).
‡ Prefill on GPU execution time, against min(MMA ceiling, the pass's
FLOP/byte x DRAM bandwidth), so a 16-token pass is judged against
bandwidth. Decode on wall clock, which includes the host round trip; in
parentheses, on GPU execution time.
\* minillm has no batched API: the CPU figure is 32 `minillm::Model`s
stepped round-robin, each reading the weights for itself. A batched CPU
engine would gain from batching too. One of this row's three runs ended at
thermal state fair; its 2,769 tok/s lies between the other two (2,738 and
2,780).

Measured ceilings: DRAM read 114.4 GB/s (GPU) and 115.9 GB/s (CPU, 10
threads; 73.4 with 4); fp32 SIMD-group MMA 3.64 TFLOP/s; fp32 FMA 3.54
TFLOP/s. The roofline figure at the top plots every kernel against these ceilings.

In short ([docs/roofline.md](docs/roofline.md) has the details):

- **Decode is memory-bound.** The large matvecs stream at 82-94% of the
  DRAM roof (BF16). The small ones fall short by a fixed 2-3 µs per
  dispatch (fitted; 0.74 µs of it is the measured empty-dispatch gap),
  and a decode step dispatches 274 kernels.
- **Prefill is compute-bound.** The MMA matmuls and the MMA flash attention
  reach 49-58% of the MMA roof at 512 tokens (BF16). The rest is
  attributed, by elimination (not timed separately), to staging tiles
  through threadgroup memory and barriers.
- **Where the GPU does not win.** Batch-1 decode: a tie in BF16 (1.01x;
  0.97x at context 16), a loss in Q8_0 (0.89x; 0.76x at context 16), a
  small win in F32 (1.16x); longer contexts help the GPU (context 512:
  1.08x, 1.04x, 1.22x). Prefill at 16 tokens is memory-bound and its
  matmuls under-occupy the GPU: about even (1.01x BF16; Q8_0's 0.92x moves
  to 1.3-1.4x between processes, because the GPU's short passes are
  bimodal).
- **Measured cool.** On this fanless Air a few minutes of sustained load
  slow the CPU engine by up to ~50% (F32 prefill at 128 tokens: 1,109
  tok/s after BF16 and Q8_0, 2,258 alone) while the GPU loses 0-3% in
  prefill of 128 tokens or more and in batch-1 decode (12-14% in Q8_0
  decode at batch 32; the GPU's bimodal 16- and 64-token passes move too
  much between processes to tell). An earlier harness measured Q8_0 and F32 on a hot CPU and overstated their ratios
  (6.2x for F32 prefill; Q8_0 decode a GPU "win"); every format now runs
  in its own process from thermal state nominal
  ([docs/benchmarks.md](docs/benchmarks.md), "Heat"; `results/heat/`).
  Under sustained load the GPU's lead is larger than these numbers say,
  except in batched decode, where the GPU slowed about as much.

### Performance pass, December 2026: where the decode overhead is not

The table above puts about 0.4 ms per batch-1 decode step at context
128 outside GPU execution, the host's part of the ~0.5 ms overhead (the
rest is gaps between kernels inside the command buffer). A profile of one Q8_0 step at context 128 (release build,
host clock around each phase) found encoding the 274 dispatches takes
~105 us, committing ~4 us, and the wait ~270 us longer than the GPU's own
execution time. A natural fix is to commit one command buffer per layer,
so the GPU starts on layer 0 while the host encodes the rest. It was
implemented (`15b320a`), passed the full ASan + Metal-validation suite,
and was then measured against `48b3cd6`, both binaries interleaved, GPU
only, 3 runs x 5 samples each, median of runs:

| workload (GPU tok/s) | before | after | change |
| --- | ---: | ---: | ---: |
| decode b1, ctx 16, Q8_0 | 388.1 | 393.7 | +1.4% |
| decode b1, ctx 128, Q8_0 | 387.0 | 391.8 | +1.2% |
| decode b1, ctx 512, Q8_0 | 365.7 | 364.8 | -0.2% |
| decode b1, ctx 16, BF16 | 267.4 | 262.3 | -1.9% |
| decode b1, ctx 128, BF16 | 257.9 | 259.4 | +0.5% |
| decode b1, ctx 512, BF16 | 241.6 | 246.2 | +1.9% |
| prefill 16, BF16 | 2,006 | 1,958 | -2.4% |
| prefill 128, BF16 | 7,165 | 7,136 | -0.4% |
| prefill 512, BF16 | 8,471 | 8,416 | -0.7% |

Within noise for decode and, if anything, slightly worse for prefill, so it was
reverted (`bc5f43c`). An earlier, larger saving (150-500 us per step) was
measured at load average 8-10 and is a contention effect, not a property
of the code. What is left of the overhead is the wait itself (command
buffer completion and wake-up), which encoding order cannot hide. These
runs did not use the quiet gate of `tools/run_benchmarks.sh` (load
average 1.8-2.2), so they are A/B comparisons, not headline numbers.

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
  - `mm_bench_kernels`: every kernel the forward pass dispatches except
    `gather_rows` (a row copy), at its shapes, with cold data;
  - `mm_bench_model`: the whole model, CPU engine against GPU.

  `tools/run_benchmarks.sh` runs them three times each on a machine it has
  checked is quiet and cool, one weight format per model process.
  [docs/benchmarks.md](docs/benchmarks.md)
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
tools/run_benchmarks.sh        # release build; refuses a dirty tree; 3 runs each, gated and watched (about 50 minutes)
tools/results_summary.py       # results/summary.md
tools/roofline.py              # docs/roofline.png, docs/roofline-dark.png, results/roofline.md
```

Run them on a quiet, cool machine only, with no other GPU or CPU work; the
script waits for one. See [docs/benchmarks.md](docs/benchmarks.md).

## Tech stack

- **GPU:** Metal Shading Language kernels, compiled at run time; Metal API
  from Objective-C++ (`src/metal/device.mm`)
- **Host:** C++20, CMake + Ninja presets (`asan`, `debug`, `release`),
  AppleClang
- **Tests:** doctest, ASan + UBSan, Metal API and shader validation;
  PyTorch golden data from minillm's oracle
- **Tools:** Python 3 (benchmark merging, summary tables), matplotlib
  (roofline plot), shell scripts for the quiet-machine gate and contention
  watcher
- **Hardware:** Apple M4 MacBook Air (10-core GPU, 16 GB unified memory)

## Layout

```
kernels/      MSL kernels (+ params.h, shared with the C++ launchers)
src/metal/    Metal wrapper (device.h/.mm), GPU tensors, op launchers (ops.cpp)
src/model/    GpuModel: the forward pass
tests/        doctest: every kernel vs ref:: and torch, the model vs torch and the CPU engine
bench/        mm_ceilings, mm_bench_kernels, mm_bench_model, mm_thermal_state
tools/        run_benchmarks.sh, merge_runs.py, quiet_gate.sh, watch_contention.sh,
              results_summary.py, roofline.py (+ test_run_benchmarks.sh,
              test_merge_runs.py, test_roofline.py, test_results_summary.py)
results/      the merged benchmark output the numbers come from; superseded/ earlier runs;
              heat/ and short-prefill/ the runs behind two measurement caveats
docs/         kernels, testing, benchmarks, roofline
```

## minillm

minillm is public at
[MatiiiBL/LLM-inference-engine](https://github.com/MatiiiBL/LLM-inference-engine);
everything in `results/` was measured with its commit `bb17595`. It is not
vendored. CMake builds it out of tree from `MINILLM_DIR`
into this build directory, with its own compile flags. This repo reuses,
unchanged:

- its loader;
- its frozen scalar reference ops (the oracle every GPU kernel is checked
  against);
- its CPU engine (the baseline);
- its test harness and tolerance file.
