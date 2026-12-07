# Workflow: benchmarking

Numbers are quoted from the `release` preset only. Every benchmark binary
refuses to time anything from any other build (exit status 2) and prints a
`META` line before its first number: Mac model, CPU and core split, memory,
macOS, GPU and GPU core count, this repo's commit and minillm's, each with a
dirty flag (untracked files count; `true`, `false`, or the string
`"unknown"` when git could not tell), the compiler, and the thermal state.
If either tree was dirty or unknown, the binary prints a `WARNING` on
stderr, and the numbers must not be quoted: minillm's tree matters as much
as this one, because the CPU baseline (`minillm::ops`, `minillm::Model`) is
compiled from it.

```sh
cmake --preset release && cmake --build --preset release
tools/run_benchmarks.sh            # all three, 3 runs each, into results/raw/<timestamp>/
tools/roofline.py                  # plot + table from results/*.jsonl
tools/results_summary.py           # results/summary.md: the model tables, ceilings, cross-checks
```

`tools/run_benchmarks.sh` refuses to start unless both trees are clean (this
repo, and `MINILLM_DIR` as the CMake cache names it); `ALLOW_DIRTY=1` makes
it a scratch run, with a warning. It repeats on the terminal every `WARNING`
a benchmark printed into its output file.

**Three runs, merged.** Each benchmark runs `RUNS` times (default 3) as
separate processes, interleaved (ceilings, kernels, model, ceilings, ...)
with a 60 s cool-down before each. The model benchmark is three processes
per run, one per weight format (`mm_bench_model --dtype`), each with its own
cool-down and gate, in an order that rotates from run to run (BF16, Q8_0,
F32; then Q8_0, F32, BF16; then F32, BF16, Q8_0); a run's three outputs are
joined into `model.run<i>.out`. Heat is the reason, below. `tools/merge_runs.py` merges a
benchmark's runs into `results/<bench>.jsonl`: for every row it keeps the
whole row of the run whose median is the median of the run medians (so GB/s
and GFLOP/s stay consistent with its time), widens `min` and `max` to every
sample of every run, and records `runs` and `run_values` (each run's
median). It refuses runs of different commits or dirty flags. The reason:
in two full runs of the same kernel code (results/superseded/), the
median fast-kernel row agreed to 1.2%, but 10% of rows moved by more than
29% and a few small decode kernels by 1.5-4x (BF16 qkv at m = 1: 12.3 then
18.9 µs), while the samples within each run agreed to a few percent. Re-run
alone, that kernel took 12.1, 12.1, 12.2 and 14.8 µs: something fixed when a
case starts (where its arena lands in memory, most likely) sets its speed
for the whole case, so a single process run is not a reproducible number.

**A quiet, cool machine, checked, not assumed.** Before every run the
script waits for `tools/quiet_gate.sh all`: the GPU idle (IORegistry's
device utilization), no process above 20% CPU in `top`'s instantaneous
figures, a load average under 3, and the thermal state `nominal`
(`build/release/bench/mm_thermal_state`, which prints NSProcessInfo's
thermal state), three checks in a row. During the run,
`tools/watch_contention.sh` samples `top` every ~2 s and records any other
process above 25% CPU (anything but the benchmark's own PID, `top` and
`kernel_task`; another worktree's `mm_*` benchmark counts). A run with 3 or
more such samples is set aside (`<unit>.run<i>.contended<k>.out`) and
repeated, up to `MAX_ATTEMPTS` (default 5); a run still contended after that
stops the script. `ALLOW_CONTENDED=1` keeps it instead, marked
`"kept_contended":true`, and `tools/merge_runs.py` refuses such a run unless
given `--allow-contended` (which `ALLOW_CONTENDED=1` passes). Every run's
output ends with a `META {"program":"run_benchmarks",...}` line: what the
watcher saw, and the settings it ran under (`quiet_gate`, `gate_thermal`,
`watch_limit`, `max_attempts`, `cooldown_s`); `results/summary.md` lists the
watcher's count per process and prints a WARNING for a run kept contended or
run without the gate. A gate at the start alone was not enough: macOS's media
analysis daemon paused while the gate looked and resumed minutes into a run,
and the CPU baseline lost 5-45% of its tok/s
(`results/superseded/20261124T031842Z`).

**Heat: why each weight format gets its own process.** This MacBook Air is
fanless, and a few minutes of sustained load slow minillm's CPU engine far
more than they slow the GPU. Up to commit `ced6f62` the model benchmark ran
all three formats in one 4-minute process, always BF16, then Q8_0, then F32,
and every such process ended in thermal state `fair`. An independent
reproduction found the CPU's Q8_0 and F32 rows 6-78% faster when each format
ran alone from a cool machine (medians of three lone runs), and minillm's
own `minillm_bench` (built out of tree from the same minillm commit) agreed
with the lone runs within 2%. Three fresh processes run back to back (BF16,
Q8_0, F32) reproduced the slow numbers, so it is heat, not anything left
over inside the process ([results/heat/](../results/heat/README.md)). That
is shown cleanly for F32; the Q8_0 process of the three was contended (3
watcher samples, a run the script now repeats), so for Q8_0 heat is the
likely cause but not a separately shown one:

| row (`ced6f62`) | engine | alone, cool | right after BF16 (2 min of load) | after BF16 and Q8_0 (4 min) | one process, as quoted before |
| --- | --- | ---: | ---: | ---: | ---: |
| F32 prefill, 512 tokens | CPU | 2,194 | 1,822 | 1,295 | 1,319 |
| | GPU | 8,485 | 8,435 | 8,235 | 8,212 |
| F32 decode, context 128 | CPU | 131.9 | 133.4 | 108.6 | 109.8 |
| | GPU | 151.8 | 151.7 | 149.4 | 149.9 |
| Q8_0 decode, context 128 | CPU | 427.7 | 353.4 \* | | 358.2 |
| | GPU | 379.1 | 376.5 \* | | 379.8 |

(tok/s; each run's value is the median of 7 samples. One run each, except
"one process, as quoted before": the median of the three runs merged in
`results/superseded/20261124T035113Z`, each a process that ran BF16, Q8_0
and F32 in turn. "alone, cool" is the first of the reviewer's three lone
runs, `--filter .f32.` / `--filter .q8_0.`; \* the Q8_0 process of the three
in a row, during which mediaanalysisd ran at 35-42% in 3 watcher samples.)
The GPU lost 0-3% where the CPU lost up to 41% (51% at 128 tokens of F32
prefill, a row not in the table: 1,109 against 2,258 alone). The GPU is not
immune: its Q8_0 decode at batch 32 lost 12-14%, about as much as the CPU
there. Alternating CPU and GPU samples does not make heat fair: both engines
meet the same temperature, but the CPU engine is the one that slows: in
prefill, which runs on all ten cores, and in decode too, where minillm runs
every per-layer matvec on its four performance-core threads and only the LM
head on ten (F32 decode at context 128: 131.9 to 108.6 tok/s). A cool start
per format removes the bias between formats; within one format's 1-2 minutes
the machine can still warm, and every BENCH line records the thermal state
at the end of its samples (`thermal_state`; merged rows keep each run's in
`run_thermal_states`), and `results/summary.md` marks with † a row that any
run measured above `nominal`. The quoted numbers are therefore cool-machine
numbers, the condition a short interactive job sees; a workload that keeps
the CPU busy for minutes on this machine gets less from the CPU engine.

Run nothing else on the machine meanwhile, GPU or CPU: two benchmarks
running at once make each other's numbers meaningless (this was observed
during development: medians 3-10x off their minimum). The machine is a
fanless MacBook Air: each binary ends with a second `META` line carrying
`thermal_state_end` and `"throttled": true|false`, and every BENCH line
carries the `thermal_state` at the end of its samples. A run that ends `serious`
or `critical` was throttled: the binary warns on stderr and `roofline.py`
warns again. Do not quote such a run.

## The three binaries

### `mm_ceilings` — the roof

What this M4 can actually do, measured rather than quoted from a datasheet:

| Line | What |
| --- | --- |
| `ceiling.gpu.read_bw` | streaming read of a buffer far larger than the GPU's caches, best launch configuration, GB/s |
| `ceiling.gpu.copy_bw`, `write_bw` | the best streaming copy (read + write bytes) and write over a narrower launch grid than the read's (threadgroups 256/1024, unroll 4/8): a reference, not an upper bound (a copy-shaped embedding gather reaches 103 GB/s) |
| `bw.gpu.read.<bytes>` | read bandwidth against working-set size: where the caches end |
| `ceiling.gpu.fma_f32` | peak fp32 FMA throughput, GFLOP/s (2 per FMA) |
| `ceiling.gpu.mma_f32` | peak `simdgroup_multiply_accumulate` throughput on `simdgroup_float8x8`, GFLOP/s |
| `gpu.dispatch_overhead` | GPU time per back-to-back dispatch of an empty kernel in one serial encoder, µs |
| `gpu.commit_wait_latency` | host time to record, commit and wait for a one-dispatch command buffer, µs |
| `ceiling.cpu.read_bw` | CPU streaming read at 1, 4 (P-cores) and 10 threads, for the CPU baseline's context |

### `mm_bench_kernels` — the forward pass's kernels, one by one

The ops `GpuModel::forward_batch` (src/model/gpu_model.cpp) dispatches, at
the shapes it dispatches them with, for SmolLM2-135M: hidden 576, 9 query
heads and 3 KV heads of 64, intermediate 1536, vocabulary 49152.

| Op (case name) | GPU call | dtypes | m |
| --- | --- | --- | --- |
| `embedding` | `ops::embedding`, table [49152, 576] | f32, bf16, q8_0 | 1, 2..32, 128, 512 |
| `rmsnorm` | `ops::rmsnorm` on [m, 576] | f32 | 1, 2..32, 128, 512 |
| `qkv` | `ops::matmul` with the fused [960, 576] QKV weight | f32, bf16, q8_0 | 1, 2..32, 128, 512 |
| `rope_store_kv` | `ops::rope_store_kv`: RoPE on q and k out of the qkv rows, k and v into the cache | f32 | 1, 2..32, 128, 512 |
| `attention` | `ops::attention` | f32 | see below |
| `o_proj` | `ops::matmul_add`, w [576, 576], residual in the epilogue, in place | f32, bf16, q8_0 | 1, 2..32, 128, 512 |
| `swiglu` | `ops::matmul_swiglu`, gate and up [1536, 576] | f32, bf16, q8_0 | 1, 2..32, 128, 512 |
| `down_proj` | `ops::matmul_add`, w [576, 1536], residual in place | f32, bf16, q8_0 | 1, 2..32, 128, 512 |
| `lm_head` | `ops::matmul`, w [49152, 576] | f32, bf16, q8_0 | 1, 2..32 |

m is the number of rows in the pass: 1 at decode (`decode.*`), one per
sequence in batched decode (`batch.*`, m = 2, 4, 8, 16, 32), the prompt at
prefill (`prefill.*`, m = 128, 512). The LM head only ever sees one row per
sequence, so prefill's LM head is `decode.lm_head.m1`. Decode and batched
decode `rope_store_kv` write position 127; prefill writes positions 0..m-1.
Which kernel a call becomes depends on m and n (matvec up to m = 4, and up
to m = 8 for a weight of n <= 960 rows; SIMD-group MMA above; see
`matmul_path` in src/metal/ops.cpp; `matmul_swiglu` is one `matvec_swiglu`
dispatch on the matvec path and two MMA matmuls plus `silu_mul` above it),
and every row says which: see "kernels" below.

Attention, f32, SmolLM2's 9/3 heads of 64, `start_pos` = context − n:

| Case | sequences | n (query rows each) | context |
| --- | --- | --- | --- |
| `decode.attention.ctx{128,512,2048}.n1` | 1 | 1 | 128, 512, 2048 |
| `batch.attention.ctx128.n1.b{2,4,8,16,32}` | 2..32 | 1 | 128 each |
| `chunk.attention.ctx{512,2048}.n{4,16,32,64,128}` | 1 | 4..128 | 512, 2048 (chunked prefill; n = 1 is the decode case) |
| `prefill.attention.ctx{16,...,512}.n{16,64,128,256,512}` | 1 | 16..512 | = n |

Each case has a `fast` row, a `naive` row at m = 1 and m = 128 and for
decode and prefill attention (one decode and one prefill size show the gap;
`rope_store_kv` has one implementation), and a `cpu` row: 177 cases, 394
rows (177 fast, 40 naive, 177 cpu). A row's name is `<regime>.<op>.<shape>.<dtype>.<impl>`, e.g.
`batch.swiglu.m8.bf16.fast`; `--filter SUBSTRING` keeps the rows whose name
contains it (`--filter .q8_0.`, `--filter prefill.attention`).
`--list` prints every selected row with its bytes, FLOPs and rotation and
builds nothing; `--check` builds every selected case and runs each row once,
untimed, from any build (under the asan preset with `MTL_DEBUG_LAYER=1
MTL_SHADER_VALIDATION=1` it checks every view the cases bind), proves for
the two special layouts below that a cycle touches no data twice, and
prints the process footprint after each case is freed.

**Method.**

- **One case at a time**, in a fixed order: its memory is allocated, its
  rows (naive, fast, cpu) are timed one after another, and it is freed
  before the next case is built. A run over every case peaks at about
  0.55 GB of process footprint.
- **Cold data.** Each call reads its inputs from, and writes its outputs to,
  a slot of its own: views at distinct offsets of one large buffer, each
  tensor on its own 256-byte boundary, so no two slots share a cache line.
  Consecutive calls take consecutive slots, round robin, and a case has
  `slots = max(2, ceil(192 MB / bytes))` of them, so one cycle touches
  `rotation_bytes = slots × bytes >= 192 MB` (every BENCH line states it)
  before any call sees its data again: far past the GPU's caches and the
  CPU's (16 MB P-cluster L2 plus the SLC), so every call, small ops and
  attention included, streams from DRAM, as each of the 30 layers does in a
  forward pass. The copies hold the same values at distinct addresses;
  caches are indexed by address. Two layouts need more than plain slots:
  the embedding table is replicated (`ceil(slots / (49152 / m))` copies)
  and slot i reads m rows of its own from copy `i / (49152 / m)`, scattered
  by a stride coprime with the vocabulary; `rope_store_kv`'s caches are laid
  out so that every slot's writes land on rows no other slot writes.
  `--check` verifies both: it counts the (copy, row) pairs a cycle's ids
  read, and the cache rows a cycle writes (from NaN-filled caches, GPU and
  CPU each).
- **Warm-up.** Before anything is timed, one pass over every slot runs
  untimed (pages mapped, clocks up); it stops after about 1 s, which only a
  slow naive kernel reaches.
- **GPU timing.** A sample is one command buffer with N back-to-back calls;
  time per call = GPU time / N, N calibrated (4, 8, ..., 4096) so a sample
  is >= 4 ms. Launch latency is amortized, but the serial encoder's gap
  between dependent dispatches is included, because the forward pass pays
  it too.
- **Kernels.** Every GPU row's `kernels` field lists the pipelines one call
  dispatched, in order, from the Batch's dispatch log
  (`Batch::log_dispatches`), and `dispatches` counts them. A number is
  attributed to the kernel that produced it, never inferred from m.
- **CPU rows** time `minillm::ops` (its optimized, multi-threaded kernels,
  default thread count) by wall clock, with the same slots and rotation,
  on the same math as the GPU kernel. Their `cpu_ops` field says exactly
  what they run, because they are *not* `minillm::Model`'s op sequence:
  `qkv` is one `ops::matmul` with the stacked weight (the CPU engine runs
  three), `o_proj` and `down_proj` are `ops::matmul` then `ops::add`
  (minillm has no fused op), `swiglu` is two `ops::matmul` and
  `ops::silu_mul`, `rope_store_kv` copies q and k out of the qkv rows, runs
  `ops::rope`, and copies k and v into the cache, batched attention runs
  `ops::attention` once per sequence.
- Median of 7 samples (`--samples`), with min and max.

**Bytes and FLOPs** are the op's algorithmic minimum: every input read
once, every output written once, 2 FLOPs per multiply-add. W(n, k) is the
weight's size in its format: 4nk bytes (f32), 2nk (bf16), 34nk/32 (q8_0).
GB/s and GFLOP/s are these over the measured time.

| Op | bytes | FLOPs |
| --- | --- | --- |
| `qkv`, `lm_head` (`matmul`, n × k weight) | W(n, k) + 4(mk + mn) | 2mnk |
| `o_proj`, `down_proj` (`matmul_add`) | W(n, k) + 4(mk + 2mn): x, the residual read, out written | 2mnk + mn |
| `swiglu` (`matmul_swiglu`, n = 1536, k = 576) | 2 W(n, k) + 4(mk + mn): both weights | 4mnk + 5mn (silu × up: negate, exp, add, divide, multiply) |
| `rmsnorm` (k = 576) | 4(2mk + k): x, out, the weight | 4mk |
| `rope_store_kv` | 4 · 2 · 960m: the qkv rows read; q, k, v written | 3m(576 + 192): 6 per rotated pair (4 multiplies, 2 adds) |
| `attention` (B sequences, n rows each, context c) | 4(2 · B · c · 192 + 2 · Bn · 576): K and V once, q, out | 4 · 576 · B · Σₜ (start + t + 1): q·k and p·v per (row, key); softmax not counted |
| `embedding` | m(row + 4 + 4 · 576): m table rows (row = 2304, 1152 or 612 bytes), the ids, out | 0 (a gather; Q8_0's scale multiply is not counted) |

The implementation may move more than this (an MMA kernel re-reads x from
cache for every column tile; `matmul_swiglu` above matvec_max_m writes and
re-reads the up projection), which shows as a lower share of the roof, not
as more bytes.

**BENCH fields**: `case`, `op`, `impl` (fast, naive, cpu), `dtype`, `m`,
`n`, `k` (for attention: query rows, context, head_dim; for embedding: rows,
hidden, vocabulary), `bytes`, `flops`, `gbps`, `gflops`, `rotation_bytes`,
`slots`, `arena_bytes`, `kernels` and `dispatches` (GPU rows) or `cpu_ops`
(CPU rows), and `seqs` and `start_pos` for attention and `rope_store_kv`.
The closing `META` line adds `cpu_threads` and the `tuning` in effect.

### `tools/roofline.py` — the plot and the check

Each fast row becomes a point at its algorithmic intensity (FLOPs / bytes)
and achieved GFLOP/s, classified by its `kernels` (MMA if any is
`matmul_mma*`, then `matvec_*`, `attention_*`, other). Its roof is
min(measured DRAM read bandwidth × intensity, compute ceiling): the measured
MMA ceiling for a row that dispatches a kernel on the matrix units (one
whose name contains `mma`, such as `matmul_mma_*`), the measured FMA
ceiling for any other. Rows without FLOPs (embedding) are judged by
bandwidth alone: share = GB/s / DRAM read bandwidth; they are in the table,
not the plot.

It **refuses** (exit status 1, nothing written) when any GPU row, fast or
naive, is more than 3% above its roof, a CPU row streams faster than the
CPU's measured read bandwidth, or a row rotated less than 192 MB (or names
no kernels). Each of these means the accounting or the rotation is wrong,
not that the kernel is good. (The rotation check guards against a binary
built with a smaller `kColdBytes`; that each call's data is distinct is
proved by `--check`, not by this gate.) Its table gives, next to each row's
share of the roof, every run's share and the spread of the run medians, and
marks with ‡ a row whose runs disagree by more than 1.15x: placement between
processes, above, not a property of the kernel. It warns about dirty or unknown trees and
throttled runs. `tools/test_roofline.py` tests these rules on synthetic
results, `tools/test_merge_runs.py` the merge rules,
`tools/test_results_summary.py` the summary tables (and that the committed
results reproduce `results/summary.md`), and
`tools/test_run_benchmarks.sh` the run script's runs and provenance
checks, with stub binaries; none builds or times anything. CI runs all four
on every push to main and every pull request; the kernel and model tests
need the GPU and run locally.

### `mm_bench_model` — the whole model, CPU against GPU

minillm's CPU engine (`minillm::Model`, its default threading) against
`GpuModel` (fast kernels), BF16, Q8_0 and F32 weights:

- prefill: one `forward()` over an n-token prompt, n = 16 to 512, each
  timed call right after an untimed one of the same work;
- decode: 32 greedy steps after a prefill of 16, 128 or 512 tokens;
- batched decode: B = 2 to 32 sequences at context 128. minillm has no
  batched API, so the CPU at batch B is B `Model`s stepped round-robin; its
  throughput is measured, not assumed.

Wall clock for both, including for the GPU recording, submitting and waiting
on the command buffer; the GPU's execution time is reported next to it. CPU
and GPU samples alternate, so slow drift within one measurement is shared;
heat is not shared fairly (above), hence one process per format from a cool
start. Median of 7. `--dtype bf16,q8_0,f32` picks the formats and their
order; `--filter S` keeps rows whose name contains S, and a trailing `$`
anchors it (`--filter 'decode.bf16.ctx128.b1$'` is that row alone, not
`...b16` too). `results/summary.md` gives the GPU/CPU ratio as the median of
the runs' own ratios (each run measures both engines in one process), with
its range.

The untimed prefill pass is there because of that alternation: during each
CPU sample (0.1-0.4 s) the GPU sits idle and clocks down, and a 10-70 ms
GPU prefill timed straight after it runs partly at the idle clock. In the
first full run (results/superseded/20261124T025526Z, without the untimed pass) GPU
prefill was 20-25% slower at n = 128-512 than in back-to-back GPU-only runs
of the same binary, with spreads up to 1.6x and one-forward-pass sums of the
kernel times at 0.70-0.90 of the measured pass. Decode needs no such pass:
its timed steps follow a prefill on the same engine. The CPU gets the same
untimed pass, so both engines are timed warm.

## Tuning overrides

Both `mm_bench_kernels` and `mm_bench_model` take every `ops::Tuning` knob
on the command line (0 = the launcher's default), for sweeps:
`--matvec-max-m`, `--matvec-simdgroups`, `--mma-tile`,
`--attention-simdgroups`, `--attention-splits`, `--attention-vblock`,
`--attention-rows`. They are one table, `kTuningKnobs` in
bench/bench_util.h, one line per knob; a new knob is one more line there,
and it then appears in both binaries' `--help` and in their closing `META`
line's `tuning` object.
