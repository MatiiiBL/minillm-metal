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

## attention (`kernels/attention.metal`)

Causal grouped-query attention over the KV cache; one threadgroup per
(query row, KV head).

- The G query heads that share a KV head (G = 3 for SmolLM2) are processed
  together, so every K and V element read feeds G heads.
- Keys go in blocks of 32, one per lane: each lane computes its key's G scores
  with float4 loads against q held in threadgroup memory.
- Online softmax (running max, running sum, rescaled accumulators): scores are
  never stored and K and V are each read once. Future keys get no weight;
  there is no mask tensor, as in minillm.
- V: lane `l` owns output dimensions `l, l + 32, ...`; each key's probability
  is broadcast with `simd_shuffle` and its V row read with coalesced loads.
- Split-K: NSG SIMD-groups share a threadgroup, taking key blocks
  `sg, sg + NSG, ...`, and combine their (max, sum, accumulator) partials in
  threadgroup memory. Decode has only n_kv_heads = 3 threadgroups of work, so
  this is where its parallelism comes from.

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
