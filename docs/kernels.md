# Kernels

Every op exists twice, as in minillm: a naive kernel that follows the scalar
reference's loops (`kernels/naive.metal`) and an optimized one. Both run the
same tests. This file says what each optimized kernel does and why; the
roofline analysis (`docs/roofline.md`) says how close each one gets.

All arithmetic is fp32, as in minillm. BF16 and Q8_0 are weight *storage*
formats: they are widened (BF16, a 16-bit shift) or scaled (Q8_0,
`float(q) * float(d)`) in registers or threadgroup memory, never in device
memory, and both conversions are exact in fp32, so a GPU kernel computes with
exactly the matrix minillm's CPU kernels compute with.

The MSL is compiled at run time (`newLibraryWithSource`, MSL 3.2, safe math,
precise math functions); see `src/metal/device.h` for why.

## matvec — the decode-shaped matmul (`kernels/matvec.metal`)

`out [m, n] = x [m, k] · w [n, k]ᵀ` with m <= 8 (one token, or one token
for each of up to 8 sequences). Each weight is used at most m times, so this
is a streaming problem: the kernel is fast exactly when it keeps the memory
system busy.

- One SIMD-group per 4 output columns (rows of `w`); 2 SIMD-groups per
  threadgroup by default (`Tuning::matvec_simdgroups`).
- The 32 lanes walk k in chunks of 8 elements, lane `l` taking chunks
  `l, l + 32, ...`, so one SIMD-group's reads of a weight row are contiguous
  and fully coalesced.
- One vector load per chunk: 32 bytes for F32, 16 for BF16, 8 (+ the shared
  2-byte scale) for Q8_0.
- x chunks are loaded once and reused across the 4 rows; each weight chunk is
  reused across the m rows of x (template parameter NM = 1, 2, 4, 8).
- `simd_sum` reduces each dot product: no threadgroup memory, no barriers.
- Fused epilogues: `matvec_add` (residual: `out = res + x·wᵀ`, `res` may alias
  `out`) for `o_proj` and `down_proj`, and `matvec_swiglu`
  (`silu(x·Wgᵀ) * (x·Wuᵀ)`, both weight rows streamed in one pass) for the
  MLP's first half. Each saves a dispatch and a round trip of the activation
  through memory.

### matvec or MMA

Up to m = 4 the matvec kernels win everywhere. For m = 5..8 it depends on
the weight's width: an MMA call is then one row of 32x32 tiles, n / 32
threadgroups, and a narrow weight cannot fill the 10-core GPU with them.
Measured at m = 8 with cold weights (`mm_bench_kernels --filter m8.`, BF16,
median µs, 4 interleaved rounds, release, quiet machine). These are the
development A/B measurements at commit `c6b33b6`, which chose the cutoff;
the kernels have not changed since. The quoted matvec times at m = 8 are
in results/kernels.jsonl (`batch.{qkv,o_proj,down_proj}.m8.bf16`; swiglu
and the LM head run MMA at m = 8). Their medians differ from these by up
to 25% (down_proj: 37.1 against 29.7), and single runs differ more (‡ in
results/roofline.md):

| op (n x k) | MMA | matvec |
| --- | ---: | ---: |
| o_proj (576 x 576), with the residual | 32.2 | 16.8 |
| down_proj (576 x 1536), with the residual | 82.9 | 29.7 |
| qkv (960 x 576) | 32.5 | 32.5 |
| swiglu (2 x 1536 x 576) | 83.2 | 103.2 |
| lm_head (49152 x 576) | 874 | 1124 |

F32 and Q8_0 follow the same pattern. So the launcher takes matvec up to
m = 8 when n <= 960 and up to m = 4 otherwise (`matmul_path`,
`Tuning::matvec_max_m` = 0); an explicit `matvec_max_m` is a plain cutoff.
The same under-occupation remains for m = 9..32 on o_proj and down_proj
(batched decode at B = 16 and 32), where the matvec kernels do not reach;
splitting k across threadgroups would raise the threadgroup count, but it
is neither built nor measured.

### A Q8_0 layout that did not pay

minillm stores Q8_0 as 34-byte blocks (an f16 scale, then 32 int8), so
8-byte quant loads are only 2-byte aligned, and Q8_0 decode matvecs stream at
fewer GB/s than BF16 ones. A split layout (every row's quants contiguous and
32-byte aligned, the scales in a separate array, repacked at upload,
lossless) was built with every Q8_0 kernel in both layouts and tested
bit-identical. Measured against blocks (interleaved, 4 rounds, quiet
machine), it won nowhere at the kernel level: the decode matvecs moved
-6% to +12% with mixed signs, inside the noise. End to end, Q8_0 decode tok/s
moved 0.95x to 1.08x. The GB/s gap is a size effect instead: in the same
runs every format's matvec gets more GB/s the larger its weight (a Q8_0
projection is half a BF16 one). So the GPU keeps minillm's bytes unchanged,
and the split layout is not merged (branch `worktree-wf_766cf9af-2d0-8`).

## matmul — the prefill-shaped matmul (`kernels/matmul.metal`)

For m > 8: tiled for the SIMD-group matrix unit.

- 4 SIMD-groups (128 threads) per BM x BN output tile (32x32, 64x32 or 64x64,
  chosen so the 10-core GPU gets enough threadgroups; `Tuning::mma_tile`).
  The SIMD-groups form a 2x2 grid, each accumulating its quadrant as
  `simdgroup_float8x8` fragments that stay in registers for the whole k loop.
- k advances 32 at a time. The threadgroup stages the x tile and the weight
  tile in threadgroup memory with 16-byte loads, dequantizing the weight on
  the way in. A 32-wide k step is exactly one Q8_0 block per row.
- `simdgroup_multiply_accumulate` in fp32; the weight fragment is loaded
  transposed (`w` is `[n, k]`, the product needs `wᵀ`).
- Rows padded by 4 floats in threadgroup memory to spread banks.
- The result goes back through threadgroup memory and is written with bounds
  checks (m and n need not be tile multiples), which makes the residual
  epilogue free.

## attention (`kernels/attention.metal`, `kernels/attention_mma.metal`)

Causal grouped-query attention over the KV cache, minillm's semantics: row t
attends to positions `[0, start_pos + t]`, no mask tensor. Two fast kernels;
the launcher picks one per call (below).

### The SIMD-group kernel (`attention_fast`): decode and short chunks

One threadgroup per (R query rows, KV head).

- The G query heads that share a KV head (G = 3 for SmolLM2) are processed
  together, so every K and V element read feeds G heads; R = 2 rows per
  threadgroup in prefill, 1 in decode.
- Keys go in blocks of 32, one per lane: each lane computes its key's G scores
  with float4 loads against q held in threadgroup memory.
- Online softmax (running max, running sum, rescaled accumulators): scores are
  never stored and K and V are each read once. Future keys get no weight.
- V: lane `l` owns output dimensions `l, l + 32, ...`; each key's probability
  is broadcast with `simd_shuffle` and its V row read with coalesced loads.
- Split-K: NSG SIMD-groups share a threadgroup, taking key blocks
  `sg, sg + NSG, ...`, and combine their (max, sum, accumulator) partials in
  threadgroup memory; in decode the keys are also split across threadgroups
  (flash-decoding) and merged by `attention_combine`. Decode has only
  n_kv_heads = 3 (row, KV head) pairs of work, so this is where its
  parallelism comes from.

It is issue-bound in prefill: per key and per (row, head) channel it spends
a `simd_shuffle` and a chain of FMAs, and nothing runs on the matrix unit.
Cutting its K/V traffic does not help (R = 4 rows per threadgroup, a quarter
of the loads, was 21-38% slower than R = 1: each extra row is more of the
same instructions). At prefill n = 512 it does the 0.30 GFLOP of QK and PV
in ~570 µs, 0.53 TFLOP/s, 15% of the M4's measured fp32 FMA peak.

### The MMA kernel (`attention_mma`): prefill

Flash attention on `simdgroup_float8x8`, fp32 throughout.

- **Rows.** For one sequence and one KV head, the G query heads that read it
  are stacked into the M dimension: channel `c = t * G + g` is (token t,
  query head `h_kv * G + g`). A threadgroup owns 32 consecutive channels,
  8 per SIMD-group (one fragment's rows); tokens need not align with the
  tile, each row has its own causal limit, and G can be anything. Every K
  and V element staged feeds all 32 rows. A SIMD-group's q fragments stay
  in registers for the whole pass.
- **Keys** in blocks of 32 (16 at head_dim 128, where 32 would need 33 KB of
  threadgroup memory), staged in threadgroup memory with rows padded by 4
  floats; each thread's loads of the next block are issued before the
  current block's MMAs. Rows past the pass's last key are zero-filled, never
  read.
- **Both products are MMAs**: `S = q kᵀ` (k loaded transposed) and
  `O += P v`. The online softmax runs on the S fragments in registers: in an
  8x8 fragment lane `l` holds row `4 l[4] + 2 l[2] + l[1]`, columns
  `4 l[3] + 2 l[0]` and `+ 1` (`l[b]` = bit b of the lane id; the layout
  MLX's steel kernels use too), so a row's 8 elements sit on the 4 lanes
  that differ in bits 0 and 3, and its max and sum are two
  `simd_shuffle_xor` steps. P never leaves registers.
- A SIMD-group skips a block wholly in its rows' future; threadgroups are
  launched heaviest (latest rows) first.
- **Non-finite inputs** reach exactly the outputs they reach in
  `ref::attention`. A row whose keys so far all score -inf (a -inf in K can
  do that to a whole first block) subtracts 0 instead of its -inf max, so
  those keys get P = 0, never `exp(-inf - -inf)` = NaN. And an MMA
  multiplies every row's P by every key's V, so a non-finite V at a key in
  some row's future would make that row NaN (P = 0 times inf) where
  `ref::` never reads the key: a block whose V is not finite (checked only
  in blocks that hold some row's future) does its `P v` lane by lane
  instead, each row skipping its future keys. The check is free within the
  benchmarks' noise. The SIMD-group kernel handles both cases too (a -inf
  running max gives probability 0; with R > 1, the at most R - 1 keys in
  the last block that an earlier row of the group must not see are
  accumulated only into the rows that see them), and `test_attention`
  checks both cases on all three kernels.

One tile per head_dim. At head_dim 64, 16-key blocks or 8 SIMD-groups were no
better than 32 keys and 4 SIMD-groups; 2 SIMD-groups, or two fragments (16
rows) per SIMD-group, were slower at every prefill size.

### Which kernel

`ops::attention` uses the MMA kernel when a (sequence, KV head) has at least
72 query channels (`n_tokens * G`, 24 tokens for SmolLM2), or at least 48
(16 tokens) when the pass has at most 256 keys (`start_pos + n_tokens`);
never for decode; for head_dim 32, 64 and 128 and views aligned for its
float2 / float4 accesses. Otherwise the SIMD-group kernel runs.
`Tuning::attention_mma` overrides it (1 = never, 2 = wherever the kernel
applies) for sweeps and tests.

Development measurements at commit `09b0abb`, which chose the rule: the
M4, release build, interleaved runs on a GPU shared with other jobs; minimum
over 7 rounds (11 for the n = 16 chunks and ctx 2048 n = 24), µs. The
kernels have not changed since; the quoted times (median over three runs,
quiet machine) are in results/kernels.jsonl (`prefill.attention.*`,
`chunk.attention.*`) and run higher than these minimums at some sizes:

| prefill, n = ctx | 16 | 64 | 128 | 256 | 512 |
| --- | --- | --- | --- | --- | --- |
| SIMD-group kernel | 11.3 | 18.6 | 46.3 | 155 | 569 |
| MMA kernel | 5.8 | 9.8 | 17.7 | 48.4 | 154 |

| chunk: n new rows, MMA / SIMD-group | ctx 128 | ctx 512 | ctx 2048 |
| --- | --- | --- | --- |
| n = 16 | 16.3 / 15.4 | 55.8 / 48.2 | 206 / 151 |
| n = 24 | 15.3 / 18.7 | 51.8 / 63.9 | 195 / 196 |
| n = 32 | 15.7 / 22.6 | 52.2 / 75.1 | 201 / 256 |
| n = 64 | 16.0 / 37.6 | 54.7 / 123 | 213 / 529 |
| n = 128 | | 75.7 / 222 | 338 / 1020 |

In prefill the MMA kernel is 1.9-3.7x faster; at n = 512 it does the 0.30
GFLOP in 154-187 µs (best and median run), 1.6-2.0 TFLOP/s, 44-54% of the
measured MMA peak. In the forward pass (`mm_bench_model`, BF16, median of 8
interleaved rounds, at `09b0abb`, before the benchmark timed each prefill
after an untimed one) prefill GPU time dropped from 84 to 70 ms at 512
tokens and from 42 to 35 ms at 256; below that the difference was within
the noise. (The quoted run, timed warm, has 59 ms at 512 tokens:
results/summary.md.)

With few channels it loses because it has few threadgroups
(`ceil(n * G / 32) * n_kv_heads * n_seqs`: 6 for a 16-token chunk of SmolLM2)
and each walks all its keys block after block: its time is flat in n there
(about 52 µs at ctx 512, 200 µs at ctx 2048, for n up to 32, and at n = 64
by the fastest run; single runs at n = 64 scatter widely), a
latency-bound chain, while the SIMD-group kernel splits the keys across
threadgroups and SIMD-groups and costs in proportion to channels times keys.
With few keys the chain is short and the MMA kernel's lower overhead wins
(2x at 16-token prefill). The rule counts channels because they are what
fills the 32-row tiles and what the SIMD-group kernel's cost scales with; it
was measured at G = 3 only.

## rmsnorm, softmax (`kernels/norm.metal`)

One threadgroup per row instead of one thread per row: coalesced strided
loads (float4 when the width allows), `simd_sum` / `simd_max` within
SIMD-groups, a 32-entry threadgroup array across them.

## rope, rope_store_kv (`kernels/rope.metal`, `kernels/model.metal`)

One thread per rotation pair `(i, i + head_dim/2)` instead of one per head,
q and k in one dispatch. `inv_freq` is computed on the host exactly as
minillm's reference (and transformers) does: float32 exponent, `powf`,
reciprocal. The kernel evaluates `angle = float(pos) * inv_freq[i]` in float
and precise `cos`/`sin`.

The forward pass uses `rope_store_kv`, which does the same rotation straight
out of the fused QKV projection and writes K and V into the cache: one
dispatch instead of a rope and two copies.

## Elementwise (`kernels/elementwise.metal`)

`add`, `silu_mul`, `embedding`: float4 per thread. They are memory-bound and
tiny at decode, where they are pure launch overhead; in the forward pass `add`
disappears into the matmul epilogues and `silu_mul` into `matvec_swiglu`.
