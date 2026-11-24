# Roofline analysis

Every kernel the forward pass dispatches, measured against the M4's
own memory and compute ceilings, measured on the same machine in the
same session. All numbers come from the release build of commit
`ced6f62` on an Apple M4 MacBook Air (Mac16,12, 10-core GPU, 4P + 6E CPU,
16 GB, macOS 27.0.1), each benchmark three runs merged
(docs/benchmarks.md). They are generated, never typed in:

- `results/summary.md` (`tools/results_summary.py`): ceilings, CPU against
  GPU for the whole model, the pass rebuilt from its kernels, and one
  decode step broken down;
- `results/roofline.md` and the plot (`tools/roofline.py`): every fast
  kernel's intensity, throughput, roof, and share of the roof.

Every figure below is quoted from those two files (some divided or
subtracted, as stated). The provenance of each run (both commits, thermal
state, and what the contention watcher saw) is in `results/summary.md`.

## The ceilings

| | measured | per run |
| --- | ---: | --- |
| GPU DRAM read (`ceiling.gpu.read_bw`) | 114.3 GB/s | 114.2–114.9 |
| GPU fp32 FMA (`ceiling.gpu.fma_f32`) | 3.54 TFLOP/s | 3.542–3.544 |
| GPU fp32 SIMD-group MMA (`ceiling.gpu.mma_f32`) | 3.64 TFLOP/s | 3.639–3.641 |
| ridge point (MMA ceiling / DRAM read) | 31.8 FLOP/byte | |
| empty dispatch, back to back in one encoder | 0.68 µs | |
| record + commit + wait, one-dispatch command buffer | 160 µs | 159–164 |
| CPU read, 10 threads (`ceiling.cpu.read_bw`) | 115.7 GB/s | 115.0–116.2 |

Three things in this table shape everything below.

1. **The CPU and the GPU share one memory, and one ceiling**: 115.7 GB/s
   from ten CPU threads, 114.3 GB/s from the GPU. Anything bound by DRAM
   bandwidth has the same roof on both engines.
2. **The MMA ceiling is only 3% above the FMA ceiling.** On this GPU, fp32
   `simdgroup_multiply_accumulate` peaks at the same throughput as plain
   FMAs. What MMA buys a kernel is data reuse in registers (an 8x8 fragment
   is shared by a SIMD-group), not extra FLOPs.
3. **Every dispatch has a fixed cost.** The empty dispatch takes 0.68 µs, and
   a real kernel adds memory latency at its start and its last
   threadgroups' tail at its end. A decode step dispatches 273 kernels.

The read bandwidth against working-set size (`bw.gpu.read.*` in
`results/ceilings.jsonl`) measures ~1 TB/s up to 64 KB, ~595 GB/s from
256 KB to 2 MB, ~145 GB/s at 4–8 MB, and DRAM's 114 GB/s from 16 MB on. One
layer's weights (7.1 MB in BF16) and the whole model (269 MB) are far past
the caches, so the kernel benchmark rotates every case through at least
192 MB to time it cold, as the forward pass sees it.

## The plot

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="roofline-dark.png">
  <img alt="Roofline: achieved GFLOP/s against arithmetic intensity for 153 GPU kernel measurements. Decode matvecs sit near the DRAM slope at 1-8 FLOP/byte; MMA matmuls and MMA attention at prefill sizes sit at 80-290 FLOP/byte, at about 2 TFLOP/s, under the 3.64 TFLOP/s MMA ceiling; small decode ops (rmsnorm, rope) sit far below the slope." src="roofline.png">
</picture>

Each point is one `fast` row of `mm_bench_kernels`: one op at one shape
the forward pass uses, placed at its algorithmic intensity (minimum bytes,
2 FLOPs per multiply-add) and its achieved GFLOP/s over the median cold
call. The roof drawn is the measured DRAM read slope, then the measured
MMA and FMA ceilings. The labelled points are the extremes of each family.
The full table, with every point's share of its own roof, is
`results/roofline.md`; the 24 embedding rows have no FLOPs and are only in
the table.

## Decode is memory-bound

At one token, a matvec does 2 FLOPs per weight element: 1 FLOP/byte in
BF16, 0.5 in F32, 1.9 in Q8_0. That is 16 to 60 times left of the ridge,
so the roof is bandwidth.

**How close each kernel gets** (share of the DRAM roof, one token, cold):

| op (weight size in BF16) | BF16 | Q8_0 | F32 |
| --- | ---: | ---: | ---: |
| `lm_head` (56.6 MB) | 94% | 97% | 88% |
| `swiglu` (gate + up, 3.5 MB) | 88% | 76% | 90% |
| `down_proj` (1.8 MB, residual fused) | 81% | 75% | 86% |
| `qkv` (1.1 MB) | 80% | 67% | 78% |
| `o_proj` (0.66 MB, residual fused) | 72% | 54% | 80% |
| `attention`, context 128 / 512 / 2048 (f32 KV) | 17% / 42% / 66% | | |
| `rmsnorm`, `rope_store_kv` (one row) | 3%, 4% | | |

**Why the small ones fall short: a fixed cost per dispatch.** A
least-squares fit of the five BF16 decode matvecs' times gives
t ≈ 2.2 µs + bytes / 108 GB/s (over the four projections alone,
2.0 µs + bytes / 106 GB/s). The streaming part runs at 93–94% of the
measured ceiling. The ~2 µs is the dispatch gap plus memory latency
before the first bytes arrive and the tail of the last threadgroups. The
LM head reads 56.6 MB in 530 µs and hides it; `o_proj`'s 0.66 MB would
take 5.9 µs at the roof and takes 8.2. A Q8_0 weight has half a BF16
weight's bytes, so the same fixed cost is a bigger share, which is why
every Q8_0 projection sits lower than its BF16 counterpart while the Q8_0
LM head, large enough, reaches 97%. (A Q8_0 layout with aligned quants was
built and measured; it did not move these numbers: docs/kernels.md, "A
Q8_0 layout that did not pay".)

The one-row `rmsnorm`, `rope_store_kv` and `embedding` dispatches are pure
fixed cost: 1.4–2.2 µs on the GPU for work the CPU does in 0.2–0.3 µs.
Decode attention at context 128 reads 197 KB of K and V in two dispatches
(split-K, then combine) and takes 10.6 µs, against the CPU's 7.2. At
context 512 the GPU is ahead (16.5 against 27.4 µs), and at 2048 well
ahead (41.8 against 107.8).

### One decode step, and why batch 1 is a tie

From `results/summary.md`, "One decode step", context 128, batch 1, ms per
token:

| | roof | GPU kernels (sum) | GPU exec | GPU wall | CPU ops (sum) | CPU wall | GPU / CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 2.41 | 3.28 | 3.43 | 3.83 | 3.92 | 3.99 | 1.04x |
| Q8_0 | 1.31 | 2.16 | 2.22 | 2.63 | 2.85 | 2.79 | 1.06x |
| F32 | 4.76 | 5.96 | 6.20 | 6.67 | 7.20 | 9.11 | 1.37x |

(Roof: the step's bytes at the GPU's measured 114.3 GB/s. The CPU's
ceiling is the same within 1.2%.)

Reading the BF16 row:

- **Both engines stream the same 269 MB from the same memory.** The roof
  is 2.41 ms, 415 tok/s, for either. The GPU gets 63% of it (3.83 ms) and
  the CPU engine 60% (3.99 ms).
- **The GPU's kernels are faster than the CPU's ops**: 3.28 ms against
  3.92 ms for the same work, 16% less.
- **Then the GPU pays twice for being a separate device.** First, the
  command buffer's own gaps: 3.43 ms of execution, 0.15 ms more than its
  kernels' sum. Second, 0.40 ms per token on the host: recording 273
  dispatches, committing, waiting (160 µs even for an empty buffer), and
  reading the logits back for the argmax. The CPU engine pays none of
  that, and its fixed cost per op is about a tenth of a dispatch.
- Net: 3.83 against 3.99 ms, **1.04x**. Q8_0 is the same story at 1.06x,
  and at context 16 the GPU is behind (0.98x). F32 is the exception, at
  1.37x: its 538 MB of weights make the fixed costs a smaller share, and
  minillm's F32 engine streams at 59 GB/s, below its own op sum (7.20 ms
  against 9.11 measured; not investigated, because the CPU engine is
  minillm's and read-only here).

Longer contexts move the ratio towards the GPU, because the GPU's attention
scales better: at context 512 the ratio is 1.14x (BF16), 1.21x (Q8_0) and
1.50x (F32).

What is left, not done: fusing the one-row ops into their neighbours
(`rmsnorm` into the next matvec, `rope_store_kv` into `qkv`'s epilogue)
would remove 90 of the 273 dispatches, about 0.18 ms of kernel time at
their measured 1.7–2.1 µs each. Keeping the argmax and the next embedding
on the GPU and queueing steps ahead would take most of the host's 0.40 ms
out of the step. Together, roughly 3.4 ms of execution becomes about
3.25 ms a token, about 1.2x the CPU. That is an estimate from the
measured parts above, not a measurement. No change to the kernels can
take a step below the 2.41 ms roof.

### Batched decode

With B sequences, every weight read is used B times, so the intensity
grows with B:

| B (BF16, context 128) | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU tok/s | 261 | 496 | 873 | 1,116 | 1,665 | 2,719 |
| CPU tok/s | 251 | 251 | 252 | 246 | 244 | 242 |
| GPU / CPU | 1.04x | 1.98x | 3.47x | 4.54x | 6.81x | 11.24x |
| GPU step bytes at wall-clock rate, share of DRAM roof | 63% | 61% | 56% | 39% | 34% | 36% |

**The CPU column is not a batched CPU engine.** minillm has no batched
API, so the CPU at batch B is B independent `minillm::Model`s stepped
round-robin, and each reads every weight again for its own token. A
batched CPU engine would gain from batching too. The 11.2x is this GPU
backend against minillm as it is, not GPU hardware against CPU hardware.

Up to B = 4 the step stays on the matvec kernels and near the bandwidth
roof. From B = 8, the narrow projections leave the GPU under-occupied.
`o_proj` and `down_proj` have 576 output rows, so an MMA call at m = 16
or 32 is one row of 32x32 tiles: 18 threadgroups for 10 cores, each
walking all of k alone. `batch.o_proj.m16.bf16` runs at 20% of its roof
and `batch.down_proj.m32.bf16` at 18%. Splitting k across threadgroups is
the fix; it is not done (docs/kernels.md, "matvec or MMA").

## Prefill is compute-bound

A 512-token prefill does 118 GFLOP against 269 MB of BF16 weights; its
matmuls run at 70–293 FLOP/byte, far right of the 31.8 ridge. Their roof
is the MMA ceiling.

| n = 512, share of the 3.64 TFLOP/s MMA roof | BF16 | Q8_0 | F32 |
| --- | ---: | ---: | ---: |
| `qkv` | 58% | 47% | 57% |
| `swiglu` (two matmuls + `silu_mul`) | 56% | 57% | 56% |
| `down_proj` | 55% | 57% | 55% |
| `o_proj` | 49% | 51% | 33% |
| `attention` (MMA flash attention, 512 x 512 causal) | 53% | | |
| the whole pass, GPU execution time | 55% (2.00 TFLOP/s) | 55% (2.02) | 52% (1.91) |

**Why about 55%.** Memory is not the limit: the intensities are 2–9x past
the ridge. Nor is dequantization: the two biggest matmuls, `swiglu` and
`down_proj`, land at 2.01–2.08 TFLOP/s in all three formats, though F32,
BF16 and Q8_0 weights differ 3.8x in bytes and each needs different
dequantization. The limit is what the kernel does besides MMAs. The
ceiling kernel (`mma_chains` in bench/ceilings.cpp) issues nothing but
`simdgroup_multiply_accumulate` on 16 register-resident accumulators per
SIMD-group. The 64x64-tile matmul keeps the same 16 accumulators (a 32x32
quadrant per SIMD-group), but for every 32 of k it stages the x and
weight tiles through threadgroup memory between two barriers, and each
8-wide k step loads 8 fragments from threadgroup memory to feed 16 MMAs
(kernels/matmul.metal). Those loads and barriers take the other ~45%. That
attribution is by elimination; the parts were not timed separately. Known
ways to close the gap are double-buffered staging (loads of the next tile
overlapping this tile's MMAs) and fewer barriers per k step. Neither is
done.

At n = 128 the same matmuls reach 37–50%, on the 64x32 tile the launcher
picks there so the GPU gets enough threadgroups. That tile holds 8
accumulators per SIMD-group, so a k step is 8 MMAs for 6 fragment loads
instead of 16 for 8. `o_proj` and `down_proj` still get only 36
threadgroups for 10 cores. At n = 16, prefill is not compute-bound at
all: the whole pass does 12.9 FLOP/byte in BF16, left of the ridge, so it
must read all 269 MB (2.35 ms at the roof) for 16 tokens of work. Its
m = 16 matmuls are the same under-occupied single row of tiles as batched
decode.

**Prefill, CPU against GPU:**

| n | 16 | 64 | 128 | 256 | 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1.04x | 2.25x | 2.84x | 3.17x | 3.52x |
| Q8_0 | 1.46x | 2.86x | 4.35x | 4.25x | 4.86x |
| F32 | 1.02x | 4.24x | 5.24x | 5.49x | 6.23x |

**At 16 tokens the GPU does not beat the CPU** in BF16 or F32 (1.04x,
1.02x): both are reading the same weights from the same memory, and the
GPU's small-m matmuls are under-occupied. From 64 tokens on, the GPU's
compute shows. At 512 tokens the CPU engine does the same 118 GFLOP at
0.56 TFLOP/s (BF16), 0.41 (Q8_0) and 0.30 (F32), and the GPU at 2.0. The
Q8_0 and F32 ratios are higher because the CPU engine is slower on those
formats, not because the GPU is faster.

## Does the sum of the kernels explain the pass?

Yes, within 7%. `results/summary.md`, "One forward pass, kernel by kernel",
rebuilds each pass from the kernels' cold per-call times:

| pass | BF16 | Q8_0 | F32 |
| --- | ---: | ---: | ---: |
| decode, context 128: kernel sum / measured GPU time | 0.96 | 0.98 | 0.96 |
| prefill, n = 128 | 1.07 | 1.06 | 1.06 |
| prefill, n = 512 | 1.05 | 1.07 | 1.06 |

In decode, the 2–4% the sum misses is the command buffer's gaps between
dependent dispatches beyond the benchmark's. In prefill the sum
overshoots by 5–7%, because in the model a layer's activations are still
in cache when the next kernel reads them, and the benchmark makes every
call cold. No part of either pass is unaccounted for. The per-kernel
shares above describe where the model's time goes.

## How stable the CPU baseline is

The GPU's numbers repeat from run to run. The CPU engine's compute-bound
numbers do not. In the run quoted here, Q8_0 decode on the CPU measured
368, 396 and 304 tok/s at context 16 in its three runs. The third model
run was contended in all three attempts (the watcher saw a Python daemon
above 25% CPU). The median over three runs keeps a run's value only where
it falls between the other two, which run 3's did in 13 of 68 rows, each
time between two uncontended values.

A full repeat of the model benchmark right after it
(`results/superseded/20261124T050007Z/`) passed the watcher in all three
runs. Its CPU Q8_0 decode at context 128 came out at 208–271 tok/s,
against 358 here (runs 1 and 2: 361 and 358). Its BF16 CPU decode at
batch 1 agreed within 0.4%, and 24 of its 34 GPU rows within 3% (the
widest: Q8_0 prefill at 16 and 64 tokens, 16% and 10%). The quoted run is
the one with the faster CPU, so every ratio quoted from it is the less
favourable one for the GPU. Ratios that rest on the CPU's compute-bound
rows (Q8_0 everywhere, F32 and Q8_0 prefill) carry that uncertainty. The
BF16 decode ratios are the stable ones.

## Regenerating

```sh
tools/run_benchmarks.sh        # release build, clean trees, quiet machine; about an hour
tools/results_summary.py       # results/summary.md
tools/roofline.py              # docs/roofline.png, docs/roofline-dark.png, results/roofline.md
```
