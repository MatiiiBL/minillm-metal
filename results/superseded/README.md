# Superseded runs

Full runs of `tools/run_benchmarks.sh` whose numbers are not quoted, kept
because the docs cite what they showed. Each directory holds the META and
BENCH lines of one run (one process per benchmark).

- `20261124T025526Z/` — commit `c105a54`. `ceiling.gpu.read_bw` was
  contended (median 91.5 GB/s, samples 82.5-114.7, flagged by mm_ceilings
  itself), and GPU prefill was measured without an untimed pass before each
  timed one, so it ran partly at the idle clock (see docs/benchmarks.md,
  `mm_bench_model`).
- `20261124T030502Z/` — commit `31b8d94`, the same kernel code. Clean, but a
  single run: compared with the first, 10% of the fast-kernel rows moved by
  more than 29% (see docs/benchmarks.md, "Three runs, merged"). The quoted
  numbers come from three merged runs instead.
- `20261124T031842Z/` — commit `e294b9f`, three runs merged. The machine
  was quiet when the run started, but Photos' `mediaanalysisd` (about one
  core, plus the video decoder) resumed during it: mm_ceilings flagged
  contended CPU reads in runs 2 and 3 (one thread: 63.6 and 53.0 GB/s, against
  70.6 in a clean run), and the CPU engine's tok/s fell by 5-45% against the
  clean single run (Q8_0 decode at context 128: 231, 190, 200 tok/s against
  340), which would have inflated every GPU/CPU ratio. The run script now
  waits for a quiet machine before every run, watches every run, and repeats
  a contended one.
- `20261124T050007Z/` — commit `ced6f62`, the quoted commit: the model
  benchmark alone, three runs merged, repeated right after the quoted run
  (`results/model.jsonl`, raw `20261124T035113Z`), whose run 3 had stayed
  contended through all three attempts (a Python daemon). All three runs
  of the repeat passed the watcher (at most 2 samples each). The GPU rows
  agree with the quoted run (24 of 34 within 3%), and so does BF16 CPU
  decode at batch 1 (within 0.4%). The CPU's compute-bound rows do not:
  Q8_0 decode at context 128 measured 208-271 tok/s against 358-361 in the
  quoted run's runs 1 and 2. Not quoted, because the quoted run is the
  pre-declared one and has the faster CPU, so its GPU/CPU ratios are the
  more conservative. Kept as the evidence for how far the CPU baseline
  moves between runs that both look quiet (docs/roofline.md, "How stable
  the CPU baseline is").
