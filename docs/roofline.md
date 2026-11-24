# Roofline analysis

Every kernel the forward pass dispatches, measured against the M4's own
memory and compute ceilings, measured on the same machine in the same
session. The measurements are the release build of commit `bcf06ad` on an
Apple M4 MacBook Air (Mac16,12, 10-core GPU, 4P + 6E CPU, 16 GB, macOS
27.0.1), each benchmark three runs merged, every run from a quiet machine at
thermal state nominal (docs/benchmarks.md). They are in `results/*.jsonl`,
tabulated by two generated files:

- `results/summary.md` (`tools/results_summary.py`): ceilings, CPU against
  GPU for the whole model, the pass rebuilt from its kernels, and one
  decode step broken down;
- `results/roofline.md` and the plot (`tools/roofline.py`): every fast
  kernel's intensity, throughput, roof, share of the roof, and how much its
  three runs disagreed.

Figures below are quoted from those two files or from `results/*.jsonl`
(CPU kernel times, per-run values); derived figures (fits, sums,
differences) are computed as stated. The provenance of each run (both
commits, thermal state, what the contention watcher saw) is in
`results/summary.md`. Earlier runs, and why they are not quoted, are in
`results/superseded/README.md`.

## The ceilings

| | measured | per run |
| --- | ---: | --- |
| GPU DRAM read (`ceiling.gpu.read_bw`) | 114.4 GB/s | 114.1–114.9 |
| GPU fp32 FMA (`ceiling.gpu.fma_f32`) | 3.54 TFLOP/s | 3.543–3.545 |
| GPU fp32 SIMD-group MMA (`ceiling.gpu.mma_f32`) | 3.64 TFLOP/s | 3.640–3.641 |
| ridge point (MMA ceiling / DRAM read) | 31.8 FLOP/byte | |
| empty dispatch, back to back in one encoder | 0.74 µs | 0.68–0.74 |
| record + commit + wait, one-dispatch command buffer | 163 µs | 162–182 |
| CPU read, 10 threads (`ceiling.cpu.read_bw`) | 115.9 GB/s | 115.6–116.2 |
| CPU read, 4 threads | 73.4 GB/s | 73.4–73.4 |

Three things in this table shape everything below.

1. **The CPU and the GPU share one memory.** Ten CPU threads read it at
   115.9 GB/s, the GPU at 114.4 (the CPU 1.3% higher), so on the hardware anything
   bound by DRAM bandwidth has the same roof on both engines. minillm,
   though, runs every call below 2^20 multiply-adds (every per-layer matvec
   of SmolLM2's decode) and every call without a work size (norms, RoPE,
   elementwise ops) on at most its 4 performance-core threads, measured here
   at 73.4 GB/s with 4 threads, and only the LM head and prefill's larger
   calls (its matmuls; its attention at 512 tokens, not at 16) on all 10:
   its own tuning found decode slower on every core
   (`src/runtime/thread_pool.cpp` in minillm).
2. **The MMA ceiling is only 3% above the FMA ceiling.** On this GPU, fp32
   `simdgroup_multiply_accumulate` peaks at the same throughput as plain
   FMAs. What MMA buys a kernel is data reuse in registers (an 8x8 fragment
   is shared by a SIMD-group), not extra FLOPs.
3. **Every dispatch has a fixed cost.** The empty dispatch takes 0.74 µs, and
   a real kernel most likely adds memory latency at its start and its last
   threadgroups' tail at its end (not timed separately). A decode step at context 128 dispatches
   274 kernels (244 at context 16, where attention needs no split-K
   combine).

The read bandwidth against working-set size (`bw.gpu.read.*` in
`results/ceilings.jsonl`) measures ~1 TB/s up to 64 KB, ~595 GB/s from
256 KB to 2 MB, ~145 GB/s at 4–8 MB, and DRAM's 112–114 GB/s from 16 MB on.
The whole model (269 MB in BF16) is far past the caches. One BF16 layer
(7.1 MB) would fit the ~145 GB/s level on its own, but the forward pass
reads it again only after the rest of the model's 262 MB (the other 29
layers' 205 MB and the 56.6 MB LM head), so it reads it cold;
the kernel benchmark rotates every case through at least 192 MB to time it
cold too.

## The plot

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="roofline-dark.png">
  <img alt="Roofline: achieved GFLOP/s against arithmetic intensity for 153 GPU kernel measurements. Decode matvecs sit near the DRAM slope at 0.5-2 FLOP/byte (batched ones up to 14); prefill MMA matmuls at 38-293 FLOP/byte reach 1.3-2.3 TFLOP/s, about 2 TFLOP/s at 512 tokens; MMA attention reaches 1.9 TFLOP/s only in the 512-token prefill and the 128-token chunk at context 2048; all under the 3.64 TFLOP/s MMA ceiling; small decode ops (rmsnorm, rope) sit far below the slope." src="roofline.png">
</picture>

Each point is one `fast` row of `mm_bench_kernels`: one op at one shape
the forward pass uses, placed at its algorithmic intensity (minimum bytes,
2 FLOPs per multiply-add) and its achieved GFLOP/s over the median cold
call. The roof drawn is the measured DRAM read slope, then the measured
MMA and FMA ceilings. The labelled points are the most and least efficient
BF16 or F32 point of each family. The full table, with every point's share
of its own roof, each run's share, and the spread of its three runs, is
`results/roofline.md`; the 24 embedding rows have no FLOPs and are only in
the table. 54 of the 177 rows have run medians more than 1.15x apart (‡ in
that table): something fixed when a case starts (where its memory lands,
most likely) sets its speed for the whole case (docs/benchmarks.md, "Three runs, merged"), so
for those rows the median of three is the number, and the shares below give
the per-run range where it matters.

## Decode is memory-bound

At one token, a matvec does 2 FLOPs per weight element: 1 FLOP/byte in
BF16, 0.5 in F32, 1.9 in Q8_0. That is 17 to 64 times left of the ridge,
so the roof is bandwidth.

**How close each kernel gets** (share of the DRAM roof, one token, cold;
median of three runs, with the runs' range where they disagree):

| op (weight size in BF16) | BF16 | Q8_0 | F32 |
| --- | ---: | ---: | ---: |
| `lm_head` (56.6 MB) | 94% | 96% | 92% |
| `swiglu` (gate + up, 3.5 MB) | 88% | 80% (65–83%) | 90% |
| `down_proj` (1.8 MB, residual fused) | 82% | 75% | 86% |
| `qkv` (1.1 MB) | 65% (51–80%) | 67% (50–67%) | 78% |
| `o_proj` (0.66 MB, residual fused) | 64% (63–72%) | 54% | 81% |
| `attention`, context 128 / 512 / 2048 (f32 KV) | 17% / 42% / 66% | | |
| `rmsnorm`, `rope_store_kv` (one row) | 3%, 4% | | |

**Why the small ones fall short: a fixed cost per dispatch.** A
least-squares fit of each format's five decode matvec times against their
bytes gives a fixed 2.2–3.2 µs plus the bytes at 106–111 GB/s, 92–97% of
the measured ceiling (from the medians or from each row's fastest run; the
intercept moves with the scatter of the small kernels, BF16 `qkv` measuring
12.2, 15.1 and 19.1 µs in the three runs). Of the fixed part, 0.74 µs is
the measured empty-dispatch gap; the rest is most likely memory latency
before the first bytes arrive and the tail of the last threadgroups, which
were not timed separately. The LM head reads 56.6 MB in 527 µs and hides
it; `o_proj`'s 0.66 MB would take 5.8 µs at the roof and takes 9.2. A Q8_0
weight has about half a BF16 weight's bytes, so the same fixed cost is a
bigger share, which is why Q8_0's `swiglu`, `down_proj` and `o_proj` sit
7–10 points below their BF16 counterparts (`qkv`'s BF16 runs scatter
51–80%, too wide to compare) while the Q8_0 LM head, large enough, reaches
96%. (A Q8_0
layout with aligned quants was built and measured; it did not move these
numbers: docs/kernels.md, "A Q8_0 layout that did not pay".)

The one-row `rmsnorm`, `rope_store_kv` and `embedding` dispatches are pure
fixed cost: 1.4–2.4 µs on the GPU for work the CPU does in 0.15–0.38 µs.
Decode attention at context 128 reads 197 KB of K and V in two dispatches
(split-K, then combine) and takes 10.6 µs, against the CPU's 7.2. At
context 512 the GPU is ahead (16.3 against 27.4 µs), and at 2048 well
ahead (41.8 against 108.1).

### One decode step: a tie in BF16, a loss in Q8_0

From `results/summary.md`, "One decode step", context 128, batch 1, ms per
token:

| | roof | GPU kernels (sum) | GPU exec | GPU wall | CPU ops (sum) | CPU wall | GPU / CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 2.41 | 3.38 | 3.53 | 3.94 | 3.91 | 3.96 | 1.01x |
| Q8_0 | 1.31 | 2.13 | 2.21 | 2.61 | 2.43 | 2.34 | 0.89x |
| F32 | 4.76 | 5.90 | 6.04 | 6.45 | 7.21 | 7.51 | 1.16x |

(Roof: the step's bytes, 269 MB of BF16 weights plus 6.7 MB of K/V, at the
GPU's measured 114.4 GB/s. The CPU's 10-thread ceiling is 1.3% higher.)

Reading the BF16 row:

- **Both engines stream the same weights from the same memory.** The roof
  is 2.41 ms, 415 tok/s, for either. The GPU gets 61% of it (3.94 ms) and
  the CPU engine 61% (3.96 ms).
- **The GPU's kernels are faster than the CPU's ops**: 3.38 ms against
  3.91 ms for the same work, 14% less.
- **Then the GPU pays twice for being a separate device.** First, the
  command buffer's own gaps: 3.53 ms of execution, 0.16 ms more than its
  kernels' sum. Second, 0.40 ms per token on the host: recording 274
  dispatches, committing, waiting (163 µs even for an empty buffer), and
  reading the logits back for the argmax. The CPU engine pays none of
  that, and its fixed cost per op is about a tenth of a dispatch.
- Net: 3.94 against 3.96 ms, **1.01x**.

**Q8_0 is where the GPU loses (0.89x).** Its weights are 143 MB, so the
roof is only 1.31 ms, and the same ~0.5 ms of gaps and host time is a
third of it. The GPU's kernels are still faster than the CPU's ops (2.13
against 2.43 ms), and minillm's Q8_0 engine runs 4% faster than the sum of
its ops (2.34 ms). At context 16 the GPU is further behind (0.76x), and in
BF16 too (0.97x). **F32 is the GPU's best case (1.16x)**: its 538 MB of
weights make the fixed costs a smaller share.

Measured against what minillm's own thread policy can stream (per-layer
matvecs on 4 threads at 73.4 GB/s, the LM head on 10 at 115.9: 3.47 ms a
step in BF16, 1.89 in Q8_0, 6.85 in F32), the CPU engine runs at 88%, 81%
and 91% of it. That roof is an estimate from the measured 4-thread
ceiling, not a measured limit of minillm.

Longer contexts move the ratio towards the GPU, because the GPU's
attention scales better: at context 512 the ratio is 1.08x (BF16), 1.04x
(Q8_0) and 1.22x (F32).

What is left, not done: fusing the one-row ops into their neighbours
(`rmsnorm` into the next matvec, `rope_store_kv` into `qkv`'s epilogue)
would remove 90 of the 274 dispatches, about 0.18 ms of kernel time at
their measured 1.7–2.1 µs each. Keeping the argmax and the next embedding
on the GPU and queueing steps ahead would take most or all of the host's
0.40 ms out of the step. Together, BF16's 3.94 ms a token would become
about 3.4–3.5 ms, 1.15–1.18x the CPU, and Q8_0's 2.61 ms about 2.0–2.1 ms,
1.10–1.15x. That is an estimate from the measured parts above, not a
measurement. No change to the kernels can take a step below the roof.

### Batched decode

With B sequences, every weight read is used B times, so the intensity
grows with B:

| B (BF16, context 128) | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU tok/s | 254 | 494 | 870 | 1,119 | 1,662 | 2,769 |
| CPU tok/s | 252 | 252 | 252 | 247 | 247 | 245 |
| GPU / CPU | 1.01x | 1.96x | 3.47x | 4.51x | 6.75x | 11.32x |
| GPU step bytes, share of DRAM roof (wall clock) | 61% | 61% | 56% | 39% | 34% | 36% |

(One of the three B = 32 runs ended at thermal state fair; the three runs'
ratios are 11.17–11.32x.) Q8_0 at B = 32: 3,022 against 340 tok/s, 8.9x.

**The CPU column is not a batched CPU engine.** minillm has no batched
API, so the CPU at batch B is B independent `minillm::Model`s stepped
round-robin, and each reads every weight again for its own token. A
batched CPU engine would gain from batching too. The 11.3x is this GPU
backend against minillm as it is, not GPU hardware against CPU hardware.

Up to B = 4 every matmul is a matvec, and the step holds 56–61% of the
bandwidth roof. At B = 8 it falls to 39%: `qkv`, `o_proj` and `down_proj`
are still matvecs (the launcher keeps m <= 8 on matvec when the weight has
at most 960 rows), but the m = 8 matvecs reach only 29–44% of their roof
(`batch.qkv.m8.bf16` 29%, `batch.o_proj.m8.bf16` 34%,
`batch.down_proj.m8.bf16` 44%), and `swiglu` and the LM head move to 32x32
MMA tiles, three-quarters empty at m = 8 (40% and 60%). From B = 16,
`o_proj` and `down_proj` are MMA calls too, and with 576 output rows an MMA
call at m = 16 or 32 is one row of 32x32 tiles: 18 threadgroups for 10
cores, each walking all of k alone. `batch.o_proj.m16.bf16` runs at 20% of
its roof and `batch.down_proj.m32.bf16` at 18%. Splitting k across
threadgroups would give these calls more threadgroups, but it is neither
built nor measured (docs/kernels.md, "matvec or MMA"); the same 32x32 BF16
tiles with 1,536 threadgroups (`batch.lm_head.m16.bf16`) reach only 60% of
their roof, so occupancy alone may not close the gap.

## Prefill is compute-bound

A 512-token prefill does 118 GFLOP against 269 MB of BF16 weights; its
BF16 matmuls run at 81–231 FLOP/byte (70–293 across the three formats), far
right of the 31.8 ridge. Their roof is the MMA ceiling.

| n = 512, share of the 3.64 TFLOP/s MMA roof | BF16 | Q8_0 | F32 |
| --- | ---: | ---: | ---: |
| `qkv` | 58% | 64% | 57% |
| `swiglu` (two matmuls + `silu_mul`) | 57% | 57% | 56% |
| `down_proj` | 55% | 57% | 55% |
| `o_proj` | 49% | 51% | 49% (runs 36–49%) |
| `attention` (MMA flash attention, 512 x 512 causal) | 53% | | |
| the whole pass, GPU execution time | 55% (1.99 TFLOP/s) | 57% (2.06) | 54% (1.95) |

**Why about 55%.** Memory is not the limit: the intensities are 2–9x past
the ridge. Nor is dequantization: the two biggest matmuls, `swiglu` and
`down_proj`, land at 2.01–2.09 TFLOP/s in all three formats, though F32,
BF16 and Q8_0 weights differ 3.8x in bytes and each needs different
dequantization. The limit is what the kernel does besides MMAs. The
ceiling kernel (`mma_chains` in bench/ceilings.cpp) issues nothing but
`simdgroup_multiply_accumulate` on 16 register-resident accumulators per
SIMD-group. The 64x64-tile matmul keeps the same 16 accumulators (a 32x32
quadrant per SIMD-group), but for every 32 of k it stages the x and
weight tiles through threadgroup memory between two barriers, and each
8-wide k step loads 8 fragments from threadgroup memory to feed 16 MMAs
(kernels/matmul.metal). Those loads and barriers are what is left to take
the other ~45%. That attribution is by elimination; the parts were not
timed separately. Known ways to close the gap are double-buffered staging
(loads of the next tile overlapping this tile's MMAs) and fewer barriers
per k step. Neither is done.

At n = 128 the same matmuls reach 37–50%, on the 64x32 tile the launcher
picks there so the GPU gets enough threadgroups. That tile holds 8
accumulators per SIMD-group, so a k step is 8 MMAs for 6 fragment loads
instead of 16 for 8. `o_proj` and `down_proj` still get only 36
threadgroups for 10 cores. At n = 16, prefill is not compute-bound at
all: the whole pass does 12.8 FLOP/byte in BF16, left of the ridge, so it
must read all 269 MB (2.35 ms at the roof) for 16 tokens of work; the GPU
reaches 29% of that bandwidth roof. Its m = 16 matmuls are the same
under-occupied single row of tiles as batched decode.

**Prefill, CPU against GPU** (median of the three runs' ratios):

| n | 16 | 64 | 128 | 256 | 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1.01x | 2.20x | 2.78x | 3.11x | 3.48x |
| Q8_0 | 0.92x \* | 2.59x \* | 3.51x | 3.66x | 3.85x |
| F32 | 1.05x | 2.43x | 2.98x | 3.39x | 3.88x |

From 128 tokens on, the GPU is 2.8–3.9x faster, in every format alike: the
CPU engine does a 512-token pass at 0.57 (BF16), 0.53 (Q8_0) and 0.50
(F32) TFLOP/s, the GPU at 1.99, 2.06 and 1.95, and neither cares much what
format its weights are in.

**At 16 tokens the GPU gains nothing**: 1.01x (BF16), 1.05x (F32), and
0.92x for Q8_0 in the quoted run. Both engines are reading the same
weights from the same memory, and the GPU's small-m matmuls are
under-occupied. \* The GPU's 16- and 64-token passes, 7–12 ms of work, are
bimodal from sample to sample (Q8_0 at n = 16: 1,487–2,294 tok/s within
one process, results/short-prefill/, and 1,434–2,299 over the quoted run's
three), so their medians move between processes: three later processes
on the same build measured Q8_0 at n = 16 at 1.34–1.41x the CPU, and two
at n = 64 at 2.2x and 3.0x (results/short-prefill/). Read the
short-prefill ratios as "about even" (n = 16) and "about 2–3x" (n = 64).
The CPU rows, and the GPU's from 128 tokens on, repeat within a few
percent.

## Does the sum of the kernels explain the pass?

For batch-1 decode and prefill, yes: the GPU's kernel sums come within 7%
of its execution time, and the CPU engine's wall time within 10% of its op
sums. `results/summary.md`, "One
forward pass, kernel by kernel", rebuilds each pass from the kernels' cold
per-call times, for the GPU (`fast` rows against the command buffer's
execution time) and for the CPU (`minillm::ops` rows against
`minillm::Model`'s wall time):

| pass | BF16 | Q8_0 | F32 |
| --- | ---: | ---: | ---: |
| decode, context 128: GPU kernel sum / measured | 0.96 | 0.96 | 0.98 |
| prefill, n = 128 | 1.07 | 1.07 | 1.07 |
| prefill, n = 512 | 1.04 | 1.04 | 1.04 |
| decode, context 128: CPU wall / op sum | 1.01 | 0.96 | 1.04 |
| prefill, n = 128 | 0.92 | 1.02 | 0.93 |
| prefill, n = 512 | 0.90 | 0.95 | 0.93 |

In decode, the 2–4% the GPU sum misses is probably the command buffer's
gaps between dependent dispatches beyond the benchmark's, plus attention
over 129–160 keys rather than the benchmark's 128. In prefill the GPU sum
overshoots by 4–7% (n = 128, BF16: 18.68 ms of kernels against 17.44 ms of
execution and 17.87 ms of wall time). A likely cause is that in the model a
layer's activations are still in cache when the next kernel reads them,
while the benchmark makes every call cold; that is untested. The CPU engine
is within 10% of its ops everywhere. (Under the old single-process harness
its Q8_0 prefills and its F32 passes took 1.19–1.69x their op sums; Q8_0
decode, slowed as well, took 0.98x, because its op sum was 17% higher than
now, 2.85 ms against 2.43. The heat bias itself was found by an independent
reproduction: results/superseded/README.md.) This check is not made for
batched decode: the batched kernel rows scatter too much between runs
(`batch.swiglu.m4.bf16`: 61, 118 and 150 µs).

## How stable the numbers are

With each weight format in its own process from a cool, quiet machine, the
model benchmark repeats well: every CPU row's three run medians are within
3.5% of each other (32 of 34 within 3%), and every GPU row's within 5%
except Q8_0 prefill at 64 tokens (14%), for the reason above. Every ratio
in `results/summary.md` comes with the range of the three runs' own ratios;
outside the 16- and 64-token prefills, no row's three ratios are more than
5% apart.

The kernel benchmark is the noisy one, per process rather than per
sample: 54 of its 177 fast rows and 18 of its 177 CPU rows have run
medians more than 1.15x apart. The model's own passes do not show it, and
the kernel sums above, built from the medians, agree with them.

Heat is the condition that matters most on this machine. A few minutes of
sustained load slow minillm's CPU engine by up to ~50% (F32 prefill at 128
tokens: 1,109 tok/s after BF16 and Q8_0, 2,258 alone) while the GPU loses
0–3% in prefill and batch-1 decode; its Q8_0 decode at B = 32 lost 12–14%,
about as much as the CPU there, in processes that also had background load
(docs/benchmarks.md, "Heat"; results/heat/). An earlier harness ran all
three formats in one 4-minute process and measured Q8_0 and F32 on a hot
CPU: it reported batch-1 Q8_0 decode as a GPU win (1.06x; cool, 0.89x) and
512-token prefill at 4.86x (Q8_0) and 6.23x (F32) instead of 3.85x and
3.88x (results/superseded/20261124T035113Z). The numbers here are
cool-machine numbers, the condition a short interactive job sees; on a
workload that keeps the CPU busy for minutes, the CPU engine falls further
behind the GPU than these ratios say, except in batched decode at B = 32,
where the GPU slowed about as much (Q8_0: 9.1x hot, 8.9x cool).

## Regenerating

```sh
tools/run_benchmarks.sh        # release build, clean trees, quiet and cool machine; about 50 minutes
tools/results_summary.py       # results/summary.md
tools/roofline.py              # docs/roofline.png, docs/roofline-dark.png, results/roofline.md
```
