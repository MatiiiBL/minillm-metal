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
| Greedy generation | `test_gpu_model` | torch's 64 ids per oracle prompt | exact |
| Greedy generation | `test_gpu_model` | minillm's CPU engine, 96 tokens, 9 prompts, 3 formats | exact |
| Batching | `test_gpu_model` | the same sequences decoded one at a time | exact |

Both implementations of every op (`Impl::kNaive`, `Impl::kFast`) run every
check. The fast kernels' launch choices (MMA tile, matvec cutoff, SIMD-groups
per threadgroup, attention split-K width) are exposed in `ops::Tuning`, and
`test_matmul` / `test_attention` sweep every value, so a configuration a
benchmark picks is one that has been tested.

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

`test_gpu_model` needs the checkpoint in `models/SmolLM2-135M/` (see the
README); without it, and without minillm's `oracle/data/`, the oracle checks
skip with a message naming the missing file, and the skip summary at the end
of each test binary lists them. A green run with skips is not a green run.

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
