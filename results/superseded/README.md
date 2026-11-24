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
CPU engine's Q8_0 and F32 rows on a CPU slowed by heat, by up to ~40%,
while its BF16 rows and the GPU were barely affected (docs/benchmarks.md,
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
  reproduction found its CPU Q8_0 rows 8-28% and F32 rows 20-78% slower than
  the same engine measured alone from a cool machine, and minillm's own
  `minillm_bench` agreed with the lone runs; three fresh processes in a row
  reproduced the slow numbers (results/heat/). It had made batch-1 Q8_0
  decode look like a GPU win (1.06x; measured cool, 0.89x) and inflated the
  Q8_0 and F32 prefill ratios (4.86x and 6.23x at 512 tokens; cool, 3.85x
  and 3.88x). Its model run 3 also stayed contended through all three
  attempts and was merged anyway, which the run script no longer allows.
  Its BF16 rows, measured first in each process, agree with the quoted run
  within a few percent.
- `20261124T050007Z/` — commit `ced6f62`: the model
  benchmark alone, three runs merged, repeated right after the quoted run
  (`results/model.jsonl`, raw `20261124T035113Z`), whose run 3 had stayed
  contended through all three attempts (a Python daemon). All three runs
  of the repeat passed the watcher (at most 2 samples each). The GPU rows
  agree with the quoted run (24 of 34 within 3%), and so does BF16 CPU
  decode at batch 1 (within 0.4%). The CPU's compute-bound rows do not:
  Q8_0 decode at context 128 measured 208-271 tok/s against 358-361 in the
  `20261124T035113Z`'s runs 1 and 2, and 427 measured cool. It was taken
  then as evidence that the CPU baseline moves between runs that both look
  quiet. The heat bias above explains it as well: the same single-process
  order, after an hour of benchmarking, and the watcher does not see heat.
