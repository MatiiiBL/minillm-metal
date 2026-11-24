# Heat: the evidence

Raw output (META and BENCH lines) of the runs that showed that sustained load
on this fanless MacBook Air (Mac16,12, M4, 16 GB, macOS 27.0.1) slows
minillm's CPU engine much more than the GPU. Every `mm_bench_model` file
here is the release build of commit `ced6f62` (clean), minillm `bb17595`
(clean), whose single-process model benchmark always ran BF16, then Q8_0,
then F32. docs/benchmarks.md ("Heat") has the table; the harness now runs
one weight format per process from a cool, quiet machine.

| directory | what ran | when (UTC, 2026-11-24) |
| --- | --- | --- |
| `alone/` | `mm_bench_model --filter .f32.` and `--filter .q8_0.`, 3 processes each, each after a 60 s pause and the quiet gate; watcher 0, 0, 0 (F32) and 0, 1, 0 (Q8_0) samples | F32 07:39-08:01, Q8_0 08:18-08:27 |
| `after-bf16/` | `--filter .bf16.`, then `--filter .f32.` at once, no pause or gate between; watcher 0 and 0 | 08:35-08:37 |
| `three-in-a-row/` | `--filter .bf16.`, `.q8_0.`, `.f32.` back to back, no pause or gate between; watcher 0, 3 (mediaanalysisd at 35-42%) and 0 samples | 08:38-08:43 |
| `minillm_bench/` | minillm's own `minillm_bench --model-dir models/SmolLM2-135M`, built out of tree with minillm's `release` preset settings from `bb17595`; its whole-model benchmark is F32 only: `--prompt-tokens 128 --decode-tokens 32`, `--prompt-tokens 512 --decode-tokens 32`, and the default 128/64; 3 gated processes each, threads 10 and 4 | 07:30-07:57 |

`alone/` and `minillm_bench/` were run by an independent reviewer; the
other two by the main session to separate heat from anything left over
inside one process. In `minillm_bench/` the model directory's absolute path
was shortened to `models/SmolLM2-135M`; nothing else was edited.

The point of the comparison: three fresh processes in a row reproduce the
old single-process numbers (F32 CPU prefill at 512 tokens: 1,295 tok/s in a
row, 1,319 quoted, 2,194 alone; minillm_bench 2,191), so the cause is the
machine's temperature, not the process. That is shown for F32. The Q8_0
process in `three-in-a-row/` was contended (3 watcher samples, which the
run script now treats as contended and repeats), and `after-bf16/` ran F32
only, so for Q8_0 heat is the likely cause of the slow rows but not
separately shown.
