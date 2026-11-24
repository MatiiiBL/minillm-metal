# Superseded runs

Full runs of `tools/run_benchmarks.sh` whose numbers are not quoted, kept
because the docs cite what they showed. Each directory holds the META and
BENCH lines of one session: a single run per benchmark for the first two,
three runs merged by `tools/merge_runs.py` (each run's median in
`run_values`) for the others. Only merged output is committed; the per-run
raw files (`results/raw/`) are not.

Every model benchmark here ran all three weight formats in one ~4-minute
process, always BF16, then Q8_0, then F32, and every one of those processes
ended in thermal state `fair`. On this fanless machine that measured the
CPU engine's Q8_0 and F32 rows on a CPU slowed by heat, by up to ~50%
(F32 prefill at 128 tokens: 1,117 tok/s merged in `20261124T050007Z/`,
1,271 in `20261124T035113Z/`, 2,258 alone), while its BF16 rows and the
GPU's prefill and batch-1 rows were barely affected (its Q8_0 decode at
batch 32 lost about 12%, as much as the CPU there; docs/benchmarks.md,
"Heat"; results/heat/). So none of their Q8_0 or F32 GPU/CPU ratios hold.
The harness now runs one format per process from a cool machine.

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
- `20261124T035113Z/` — commit `ced6f62`, all three benchmarks, three runs
  merged: the numbers quoted until commit `bcf06ad`. An independent
  reproduction measured the same engine alone from a cool machine 8-28%
  faster than its CPU Q8_0 rows and 6-78% faster than its F32 rows (medians
  of three lone runs), and minillm's own `minillm_bench` agreed with the
  lone runs; three fresh processes in a row reproduced the slow numbers
  (results/heat/; cleanly for F32, while the Q8_0 process of the three was
  contended, so for Q8_0 heat is the likely but not separately shown
  cause). It had made batch-1 Q8_0
  decode look like a GPU win (1.06x; measured cool, 0.89x) and inflated the
  Q8_0 and F32 prefill ratios (4.86x and 6.23x at 512 tokens; cool, 3.85x
  and 3.88x). Its model run 3 also stayed contended through all three
  attempts and was merged anyway, which the run script no longer allows.
  Its BF16 rows, measured first in each process, agree with the current
  results within a few percent.
- `20261124T050007Z/` — commit `ced6f62`: the model
  benchmark alone, three runs merged, repeated right after
  `20261124T035113Z/` above (then the quoted run), whose run 3 had stayed
  contended through all three attempts (a Python daemon). All three runs
  of the repeat passed the watcher (at most 2 samples each). The GPU rows
  agree with `20261124T035113Z` (24 of 34 within 3%), and so does BF16 CPU
  decode at batch 1 (within 0.4%). The CPU's compute-bound rows do not:
  Q8_0 decode at context 128 measured 208-271 tok/s against 358-361 in the
  `20261124T035113Z`'s runs 1 and 2, and 428 measured cool. It was taken
  then as evidence that the CPU baseline moves between runs that both look
  quiet. Heat may explain it (the same single-process order, after an hour
  of benchmarking, and the watcher does not see heat), but that was not
  tested: runs 1 and 2 of `20261124T035113Z` had the same order and, like
  these, started `nominal` and ended `fair`, and the hottest Q8_0 run in
  results/heat/ still measured 353 tok/s. What took these runs below that
  is not known; a process under the watcher's 25% threshold would not be
  seen either.
