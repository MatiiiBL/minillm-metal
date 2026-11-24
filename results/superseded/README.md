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
