# Workflow: benchmarking

Numbers are quoted from the `release` preset only. Every benchmark binary
refuses to run from any other build (exit status 2) and prints a `META` line
before its first number: Mac model, CPU and core split, memory, macOS, GPU
and GPU core count, this repo's commit and minillm's, each with a dirty flag
(untracked files count), the compiler, and the thermal state. A run from a
dirty tree prints a warning and must not be quoted.

```sh
cmake --preset release && cmake --build --preset release
tools/run_benchmarks.sh            # all three, into results/raw/<timestamp>/
tools/roofline.py                  # plot + table from results/*.jsonl
```

Run nothing else on the machine meanwhile, GPU or CPU: two benchmarks
running at once make each other's numbers meaningless (this was observed
during development: medians 3-10x off their minimum). The machine is a
fanless MacBook Air: the binaries record the thermal state at start and end,
and a run that ends `serious` or `critical` was throttled.

## The three binaries

### `mm_ceilings` — the roof

What this M4 can actually do, measured rather than quoted from a datasheet:

| Line | What |
| --- | --- |
| `ceiling.gpu.read_bw` | streaming read of a buffer far larger than the GPU's caches, best launch configuration, GB/s |
| `ceiling.gpu.copy_bw`, `write_bw` | the same for copy (read + write bytes) and write |
| `bw.gpu.read.<bytes>` | read bandwidth against working-set size: where the caches end |
| `ceiling.gpu.fma_f32` | peak fp32 FMA throughput, GFLOP/s (2 per FMA) |
| `ceiling.gpu.mma_f32` | peak `simdgroup_multiply_accumulate` throughput on `simdgroup_float8x8`, GFLOP/s |
| `gpu.dispatch_overhead` | GPU time per back-to-back dispatch of an empty kernel in one serial encoder, µs |
| `gpu.commit_wait_latency` | host time to record, commit and wait for a one-dispatch command buffer, µs |
| `ceiling.cpu.read_bw` | CPU streaming read at 1, 4 (P-cores) and 10 threads, for the CPU baseline's context |

### `mm_bench_kernels` — every kernel at SmolLM2's shapes

Naive and fast GPU kernels, and minillm's optimized CPU kernels
(`minillm::ops`, default thread count), at the shapes the forward pass runs
them with: decode (m = 1), batched decode (m = 2..64), prefill (m = 128,
512), attention at contexts 128 to 2048, and the small ops.

- A GPU sample is one command buffer with N back-to-back calls; time per call
  = GPU time / N, N calibrated so a sample is >= 4 ms. Launch latency is
  amortized, but the serial encoder's gap between dependent dispatches is
  included, because the forward pass pays it too.
- **Cold weights.** Consecutive calls cycle through distinct copies of the
  weight (>= 192 MB in total), so each call streams its weight from DRAM, as
  each layer does in a real pass. A repeated 0.7 MB decode projection would
  otherwise be served from cache and its bandwidth would be fiction.
- Bytes and FLOPs are algorithmic minimums (inputs read once, outputs written
  once, 2 FLOPs per multiply-add); GB/s and GFLOP/s are those divided by the
  measured time.
- Median of 7 samples, with min and max.

### `mm_bench_model` — the whole model, CPU against GPU

minillm's CPU engine (`minillm::Model`, its default threading) against
`GpuModel` (fast kernels), BF16, Q8_0 and F32 weights:

- prefill: one `forward()` over an n-token prompt, n = 16 to 512;
- decode: 32 greedy steps after a prefill of 16, 128 or 512 tokens;
- batched decode: B = 2 to 32 sequences at context 128. minillm has no
  batched API, so the CPU at batch B is B `Model`s stepped round-robin; its
  throughput is measured, not assumed.

Wall clock for both, including for the GPU recording, submitting and waiting
on the command buffer; the GPU's execution time is reported next to it. CPU
and GPU samples alternate so drift (heat) hits both. Median of 5.
