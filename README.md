# minillm-metal

A Metal GPU backend for [minillm](#minillm), a small C++20 LLM inference
engine, with a roofline analysis of every kernel against the M4's measured
memory-bandwidth and compute ceilings.

> Work in progress. This README is filled in as each milestone lands; every
> number in it is measured on the release build, with the machine and the
> commit it came from.

## Requirements

- macOS on Apple silicon (developed on an M4 MacBook Air, macOS 27)
- CMake >= 3.24, Ninja, AppleClang (Command Line Tools are enough: the MSL
  kernels are compiled at run time, so no offline `metal` compiler is needed)
- a minillm checkout, read-only, at `~/Projects/LLMInferenceEngine` or passed
  as `-DMINILLM_DIR=<path>`

## Build and test

```sh
cmake --preset asan && cmake --build --preset asan && ctest --preset asan
```

| Preset | What it is |
| --- | --- |
| `asan` | `-O2 -g`, ASan + UBSan; tests also run with Metal API and shader validation. Develop here. |
| `debug` | `-O0 -g`, no sanitizer |
| `release` | `-O3 -DNDEBUG`. The only preset to quote timings from. |

## minillm

minillm is not vendored. CMake builds it out of tree from `MINILLM_DIR` into
this build directory and reuses its loader, its frozen scalar reference ops
(the oracle every GPU kernel is checked against), its CPU engine (the
baseline) and its test harness and tolerance file, unchanged.
