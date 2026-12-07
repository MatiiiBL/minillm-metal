# Workflow: correctness

Correctness comes before speed here, and every GPU result is held to
minillm's own tolerance policy: its `tests/common/` (the `.npy` reader,
`allclose` with its error report, oracle paths with loud skips, and
`tolerances.h`) is compiled into this repo's tests unchanged, from
`MINILLM_DIR`. There is no second copy of a tolerance that could drift.

## What is checked against what

| Level | Test | Reference | Tolerance |
| --- | --- | --- | --- |
| Harness | `test_device` | `std::fma` | exact |
| Each kernel, random inputs | `test_matmul`, `test_norm`, `test_rope`, `test_attention`, `test_elementwise` | minillm `ref::` (its frozen scalar oracle) | the op's category in `tolerances.h` |
| Each kernel, golden data | same | every file in minillm's `oracle/data/ops/` (PyTorch) | same |
| BF16 / Q8_0 weights | `test_matmul`, `test_elementwise` | `ref::` on `convert_to_f32(w)`, which is what minillm defines a BF16 or Q8_0 weight to mean | `kMatmul`; embedding bit for bit |
| Whole model, layer by layer | `test_gpu_model` | `oracle/data/model/` (F32, BF16) and `model_q8_0/` (torch on the rounded weights) | `kHiddenState`, `kLogits` |
| Logits as `forward()` returns them (no hook), alone and as both sequences of a batch | `test_gpu_model` | same | `kLogits` |
| Greedy generation | `test_gpu_model` | torch's 64 ids per oracle prompt | exact |
| Greedy generation | `test_gpu_model` | minillm's CPU engine, 96 tokens, 9 prompts, 3 formats | exact |
| Batching | `test_gpu_model` | the same sequences decoded one at a time | exact |
| Benchmark tooling (also in CI, `.github/workflows/tests.yml`) | `tools/test_roofline.py`, `tools/test_merge_runs.py`, `tools/test_results_summary.py`, `tools/test_run_benchmarks.sh` | synthetic results and stub binaries (see docs/benchmarks.md) | exact |
| Benchmark cases | `mm_bench_kernels --check` (any build; under asan with Metal validation) | every case's views in bounds; no data touched twice in a cycle | exact |

Both implementations of every op (`Impl::kNaive`, `Impl::kFast`) run every
check. Where the fast kernel has no instance for a shape (for example
attention at head_dim 8 or 16, or a matmul whose k is not a multiple of 8),
`kFast` runs the naive kernel; the cases that rely on that say so.

The fast kernels' launch choices are exposed in `ops::Tuning`, and the tests
sweep them, so a configuration a benchmark picks is one that has been tested:

- `test_matmul` runs `matmul`, `matmul_add` and `matmul_swiglu` at every
  combination of `mma_tile` 1-3, `matvec_max_m` 0 (the launcher's rule) and
  1-8, and `matvec_simdgroups`
  1, 2, 4, 8, for every weight format, on shapes that reach every MMA tile
  and the matvec kernels' NM = 1, 2, 4, 8 instances (full and partial row
  groups), plus k = 8, 16, 24 mod 32, where m <= 8 takes the matvec kernels
  at any cutoff.
- `test_attention` runs single-sequence attention at every combination of
  `attention_simdgroups` 1, 2, 3, 8, 32, `attention_splits` 0 (default), 1,
  2, 5, 64, `attention_vblock` 1, 4, 8 and `attention_rows` 1, 2, 4, with
  contexts up to 1024 keys (up to 16 splits); batched attention (several
  sequences, a rank-4 cache) at every `attention_rows` and `attention_splits`
  0, 1, 2, 3, 8, 64, with contexts up to 601 keys (up to 10 splits, each
  at least two 32-key blocks); and every head_dim (32, 64, 128) and group size
  (1, 2, 3, 4, 8) the fast kernel has, at every `attention_rows` and
  `attention_vblock`, including a split decode step.
- Every attention check (random shapes, edge shapes, batched, the torch
  golden data, argument validation) runs four ways: the naive kernel, the
  SIMD-group kernel (`attention_mma` = 1), the MMA kernel forced on wherever
  it applies (`attention_mma` = 2) and the launcher's own choice. The MMA
  kernel's edge shapes add group sizes 5, 6 and 16, head_dim 96 (no MMA
  instance: it falls back), and chunks that start mid-cache with partial
  tiles. Keys that score -inf (including rows that see nothing else, which
  are NaN in `ref::` too) and non-finite K and V at keys in an earlier row's
  future must reach exactly the outputs `ref::attention` gives, on all four.

Together the tests dispatch every kernel instance in the library but one:
`attention_fast_hd128_g8_vb8_r4` needs more than the M4's 32 KB of
threadgroup memory, so the launcher runs R = 2 there.

## Running

```sh
cmake --preset asan && cmake --build --preset asan && ctest --preset asan
./build/asan/tests/test_matmul -tc="*golden*"   # one doctest case
```

Under the `asan` preset every test also runs with `MTL_DEBUG_LAYER=1` (Metal
API validation) and `MTL_SHADER_VALIDATION=1`, which bounds-checks device
memory accesses inside the kernels: the GPU-side equivalent of ASan. A kernel
that reads one element past a buffer fails the test even if the result
happens to be right.

`test_gpu_model` needs the checkpoint in `models/SmolLM2-135M/` (a fresh
worktree has none: pass `-DMINILLM_MODELS_DIR=<dir holding SmolLM2-135M/>`
when configuring; configure warns if it is missing). Without it, or without
a file of minillm's `oracle/data/` (an oracle prompt of the fixed prompt set
included), a check skips with a message naming the missing file, and the
binary ends with minillm's skip summary, `[minillm] <n> check(s) skipped:`.
ctest fails any test whose output contains that line
(`FAIL_REGULAR_EXPRESSION` in `tests/CMakeLists.txt`) and shows the reasons,
so a run with skips is red. A binary run by hand still exits 0 on a skip;
read its summary.

## Adding a kernel

1. Write it in `kernels/*.metal`. Parameter blocks go in `kernels/params.h`,
   which both the C++ launcher and the MSL include, so the layouts cannot
   disagree. The file is embedded and compiled at run time; a compile error
   names the `.metal` file and line (the embedder inserts `#line`
   directives).
2. Add the launcher in `src/metal/ops.cpp`: validate first (shapes, dtypes,
   aliasing; `std::invalid_argument` naming the op), then record.
3. Test it against `ref::` on random inputs at the model's shapes and at
   awkward ones (tails that are not a multiple of any tile), against the
   golden data, and for every launch choice it has. Use the tolerance
   category of the op from `tolerances.h`; never a literal.
4. If a tolerance looks too tight, measure first (max abs, max rel, and
   whether the error grows with size). Every loosening in minillm needed that
   evidence; so does every one here. So far none has been needed: the one
   test that needed thought (fused SwiGLU) feeds inputs at the model's
   magnitudes instead, see the comment in `test_matmul.cpp`.
