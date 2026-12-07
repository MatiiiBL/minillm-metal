#!/usr/bin/env python3
"""Tests of tools/results_summary.py on small synthetic results.

    python3 tools/test_results_summary.py                                   # tests tools/results_summary.py
    RESULTS_SUMMARY_PY=old/results_summary.py python3 tools/test_results_summary.py   # another copy

Each test writes ceilings.jsonl, model.jsonl (and kernels.jsonl when it is
about the cross-check) the way mm_ceilings, mm_bench_model and
mm_bench_kernels print them, with a SmolLM2-135M-shaped config.json, runs
results_summary.py's main() on them in this process (so a coverage run sees
it), and checks what it wrote. Expected numbers are derived by hand from the
formulas in the script's docstring, in the comments beside them; none is
copied from the script's output.
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import traceback
import unittest
import warnings
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.environ.get("RESULTS_SUMMARY_PY", os.path.join(HERE, "results_summary.py"))
RESULTS = os.path.join(os.path.dirname(HERE), "results")

# The fields of HuggingFaceTB/SmolLM2-135M's config.json that results_summary.py
# reads (the checkpoint is not in git, so tests never need it).
SMOLLM2 = {"hidden_size": 576, "num_hidden_layers": 30, "num_attention_heads": 9, "num_key_value_heads": 3,
           "intermediate_size": 1536, "vocab_size": 49152, "tie_word_embeddings": True}

# SmolLM2-135M by hand: head_dim 576/9 = 64, q = 9*64 = 576, k = v = 3*64 = 192.
# One layer: q 576*576 + k 576*192 + v 576*192 + o 576*576 + gate, up, down 3*576*1536
#          = 331,776 + 110,592 + 110,592 + 331,776 + 2,654,208 = 3,538,944 weights.
# All:     30 * 3,538,944 + the tied LM head 49,152*576 = 106,168,320 + 28,311,552 = 134,479,872.
# Norms:   F32, 576 each, 2 per layer + the final one: 4*576*61 = 140,544 bytes.
WEIGHTS = 134_479_872
NORMS = 140_544
WEIGHT_BYTES = {"f32": 4 * WEIGHTS + NORMS,             # 538,060,032
                "bf16": 2 * WEIGHTS + NORMS,            # 269,100,288
                "q8_0": WEIGHTS * 34 // 32 + NORMS}     # 142,884,864 + 140,544 = 143,025,408

# Round ceilings, so the shares below are easy to derive.
BW, MMA = 100.0, 4000.0  # GB/s, GFLOP/s

_module = None


def module():
    global _module
    if _module is None:
        spec = importlib.util.spec_from_file_location("results_summary_under_test", SCRIPT)
        _module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_module)
    return _module


# ---- what the benchmarks print -------------------------------------------

def start_meta(program, **kw):
    m = {"program": program, "machine": "Mac16,12", "cpu": "Apple M4", "gpu": "Apple M4", "gpu_cores": 10,
         "macos": "27.0.1", "commit": "0123456789abcdef" * 2, "dirty": False, "minillm_commit": "fedcba9876543210" * 2,
         "minillm_dirty": False, "thermal_state": "nominal"}
    m.update(kw)
    return m


def watch_meta(unit, run=1, **kw):
    """The line tools/run_benchmarks.sh appends after each process."""
    m = {"program": "run_benchmarks", "unit": unit, "run": run, "attempt": 1, "contended_samples": 0, "contenders": "",
         "kept_contended": False, "quiet_gate": True, "gate_thermal": True}
    m.update(kw)
    return m


def process(program, unit, run=1, end="nominal", start=None, watch=None):
    """The META lines of one benchmark process: its start, its end, the watcher's."""
    return [start_meta(program, **(start or {})), {"program": program, "thermal_state_end": end, "throttled": False},
            watch_meta(unit, run, **(watch or {}))]


def ceiling(name, value, unit, run_values=None, **kw):
    r = {"name": name, "value": value, "unit": unit, "samples": 7, "min": value, "max": value, **kw}
    if run_values:
        r.update(runs=len(run_values), run_values=run_values, min=min(run_values), max=max(run_values))
    return r


def ceiling_rows():
    return [ceiling("ceiling.gpu.read_bw", BW, "GB/s"), ceiling("ceiling.gpu.mma_f32", MMA, "GFLOP/s")]


def model_row(name, engine, value, run_values=None, thermal="nominal", run_thermal=None, **kw):
    r = {"name": name, "value": value, "unit": "tok/s", "samples": 7, "min": value, "max": value, "engine": engine,
         "dtype": name.split(".")[2], **kw}
    if thermal is not None:
        r["thermal_state"] = thermal
    if run_values is not None:
        r.update(runs=len(run_values), run_values=run_values)
    if run_thermal is not None:
        r["run_thermal_states"] = run_thermal
    return r


def prefill(dtype, n, cpu, gpu, exec_ms, **kw):
    name = f"model.prefill.{dtype}.n{n}"
    return [model_row(name, "cpu", cpu, tokens=n, threads=10, **kw.get("c", {})),
            model_row(name, "gpu", gpu, tokens=n, gpu_exec_ms=exec_ms, **kw.get("g", {}))]


def decode(dtype, ctx, b, cpu, gpu, exec_ms, steps=32, **kw):
    """A decode row pair; tokens counts every sequence's token (steps * b)."""
    name = f"model.decode.{dtype}.ctx{ctx}.b{b}"
    rows = [model_row(name, "gpu", gpu, tokens=steps * b, batch=b, gpu_exec_ms_per_step=exec_ms, **kw.get("g", {}))]
    if cpu is not None:
        rows.insert(0, model_row(name, "cpu", cpu, tokens=steps * b, batch=b, threads=10, **kw.get("c", {})))
    return rows


OPS = ("rmsnorm", "qkv", "rope_store_kv", "attention", "o_proj", "swiglu", "down_proj", "embedding", "lm_head")


def kernel_pass(regime, m, dtype, impl, us):
    """mm_bench_kernels rows for the ops of one pass, µs per call."""
    rows = []
    for op in OPS:
        if op not in us:
            continue
        if op == "attention":
            name = f"kernel.{regime}.attention.ctx128.n{m}.f32.{impl}"
        elif op in ("rmsnorm", "rope_store_kv"):
            name = f"kernel.{regime}.{op}.m{m}.f32.{impl}"
        else:
            name = f"kernel.{regime}.{op}.m{m}.{dtype}.{impl}"
        rows.append({"name": name, "value": us[op], "unit": "us", "samples": 7, "min": us[op], "max": us[op],
                     "impl": impl, "op": op, "m": m})
    return rows


# A decode step's ops on the GPU, µs per call. Per layer: 2*2 + 15 + 1 + 10 + 9 + 35 + 18 = 92;
# 30 layers = 2,760; tail: embedding 1 + final rmsnorm (the same decode row) 2 + lm_head 237 = 240;
# the pass: 3,000 µs = 3.00 ms.
GPU_DECODE = {"rmsnorm": 2, "qkv": 15, "rope_store_kv": 1, "attention": 10, "o_proj": 9, "swiglu": 35,
              "down_proj": 18, "embedding": 1, "lm_head": 237}
# The CPU's, each twice as long: 6.00 ms.
CPU_DECODE = {k: 2 * v for k, v in GPU_DECODE.items()}


# ---- reading what it wrote -------------------------------------------------

def section(text, heading):
    """The lines of the section whose `## ` heading starts with `heading`."""
    out, inside = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = line.startswith("## " + heading)
        elif inside:
            out.append(line)
    return out


def rows(lines):
    """Every table row in `lines`, as lists of cells."""
    return [[x.strip() for x in line.strip().strip("|").split("|")] for line in lines if line.startswith("|")]


def cells(lines, *first):
    """The cells of the first table row in `lines` whose leading cells are `first`."""
    return next((c for c in rows(lines) if c[:len(first)] == list(first)), None)


class Run:
    def __init__(self, returncode, stdout, stderr, summary):
        self.returncode, self.stdout, self.stderr, self.summary = returncode, stdout, stderr, summary


class ResultsSummaryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="results-summary-test-")
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.ceilings = ceiling_rows()
        self.model = []
        self.kernels = None  # rows of a kernels.jsonl, or None for none
        self.metas = {"ceilings": process("mm_ceilings", "ceilings"), "model": process("mm_bench_model", "model.bf16"),
                      "kernels": process("mm_bench_kernels", "kernels")}
        self.config = dict(SMOLLM2)

    def write(self, name, rows):
        with open(os.path.join(self.dir, name + ".jsonl"), "w") as f:
            for m in self.metas[name]:
                f.write("META " + json.dumps(m) + "\n")
            f.write("a human-readable table line the benchmark prints too\n")
            for r in rows:
                f.write("BENCH " + json.dumps(r) + "\n")

    def run_summary(self, write=True):
        """main() as `results_summary.py --results DIR --config DIR/config.json`;
        exit status, stdout and stderr as the interpreter would give them."""
        if write:
            self.write("ceilings", self.ceilings)
            self.write("model", self.model)
            if self.kernels is not None:
                self.write("kernels", self.kernels)
        config = os.path.join(self.dir, "config.json")
        with open(config, "w") as f:
            json.dump(self.config, f)
        out, err = io.StringIO(), io.StringIO()
        argv = ["results_summary.py", "--results", self.dir, "--config", config]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(sys, "argv", argv), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)  # it opens config.json without closing it
            try:
                module().main()
                code = 0
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 1
                if isinstance(e.code, str):
                    err.write(e.code + "\n")
            except Exception:
                code = 1
                err.write(traceback.format_exc())
        summary = None
        if os.path.exists(os.path.join(self.dir, "summary.md")):
            with open(os.path.join(self.dir, "summary.md")) as f:
                summary = f.read()
        return Run(code, out.getvalue(), err.getvalue(), summary)

    def summary(self):
        p = self.run_summary()
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.summary, p.stderr

    # ---- the arithmetic ------------------------------------------------------

    def test_dtype_bytes_per_format_count_q8_0_block_scales(self):
        mod = module()
        self.assertEqual(mod.dtype_bytes("f32", 576), 2304)
        self.assertEqual(mod.dtype_bytes("bf16", 576), 1152)
        self.assertEqual(mod.dtype_bytes("q8_0", 32), 34)    # 32 int8 quants + one f16 scale
        self.assertEqual(mod.dtype_bytes("q8_0", 576), 612)  # 18 blocks of 34 bytes
        with self.assertRaises(ValueError):
            mod.dtype_bytes("q4_0", 32)

    def test_smollm2_bytes_and_flops_by_hand(self):
        model = module().Model(SMOLLM2)
        for dtype, want in WEIGHT_BYTES.items():
            self.assertEqual(model.weight_bytes(dtype), want, dtype)
        # Decode, ctx 128, 32 steps: step i attends to 128 + i + 1 keys, 144.5 on average.
        # K and V, F32: 2*4*192*144.5*30 = 6,658,560 bytes a sequence; its BF16 embedding row 1,152.
        self.assertEqual(model.decode_bytes("bf16", 1, 144.5), 269_100_288 + 6_658_560 + 1_152)  # 275,760,000
        self.assertEqual(model.decode_bytes("bf16", 4, 144.5), 269_100_288 + 4 * 6_658_560 + 4 * 1_152)
        # Q8_0: the embedding row is 612 bytes (18 blocks of 34).
        self.assertEqual(model.decode_bytes("q8_0", 1, 144.5), 143_025_408 + 6_658_560 + 612)
        # Prefill, n = 128: K/V written 2*4*192*128*30 = 5,898,240; 128 BF16 embedding rows 147,456;
        # one F32 row of logits 4*49,152 = 196,608.
        self.assertEqual(model.prefill_bytes("bf16", 128), 269_100_288 + 5_898_240 + 147_456 + 196_608)
        # FLOPs: projections 2*128*30*3,538,944 = 27,179,089,920; q.k and p.v over 128*129/2 = 8,256
        # pairs, 4*8,256*9*64*30 = 570,654,720; the LM head for one token 2*49,152*576 = 56,623,104.
        self.assertEqual(model.prefill_flops(128), 27_179_089_920 + 570_654_720 + 56_623_104)
        self.assertEqual(model.prefill_flops(1), 2 * 30 * 3_538_944 + 4 * 1 * 9 * 64 * 30 + 56_623_104)

    def test_read_jsonl_keeps_bench_and_meta_lines_in_order(self):
        path = os.path.join(self.dir, "x.jsonl")
        with open(path, "w") as f:
            f.write('META {"program": "p", "a": 1}\n'
                    "name                  tok/s   [min, max]\n"
                    'BENCH {"name": "r1", "value": 1.5}\n'
                    ' BENCH {"name": "indented, not a BENCH line"}\n'
                    'BENCHMARK {"name": "nor this"}\n'
                    'BENCH {"name": "r2", "value": 2}\n'
                    'META {"program": "p", "thermal_state_end": "fair"}\n')
        rows, metas = module().read_jsonl(path)
        self.assertEqual([r["name"] for r in rows], ["r1", "r2"])
        self.assertEqual(rows[0]["value"], 1.5)
        self.assertEqual(metas, [{"program": "p", "a": 1}, {"program": "p", "thermal_state_end": "fair"}])

    def test_a_truncated_bench_line_is_an_error_not_a_missing_row(self):
        path = os.path.join(self.dir, "x.jsonl")
        with open(path, "w") as f:
            f.write('BENCH {"name": "r1", "value": 1.5}\nBENCH {"name": "r2", "va\n')
        with self.assertRaises(json.JSONDecodeError):
            module().read_jsonl(path)

    # ---- the model tables ----------------------------------------------------

    def test_prefill_is_judged_against_dram_left_of_the_ridge_and_mma_right_of_it(self):
        # n = 16: 3,463,409,664 FLOPs (2*16*30*3,538,944 + 4*136*9*64*30 + 56,623,104) over
        # 270,052,608 bytes (269,100,288 + 2*4*192*16*30 + 16*1,152 + 196,608) = 12.8 FLOP/byte;
        # 12.8 * 100 GB/s = 1,282 GFLOP/s < 4,000: the DRAM roof. At 5.40105216 ms (those bytes at
        # 50 GB/s) that is 0.64 TFLOP/s, 50% of it.
        # n = 128: 27,806,367,744 FLOPs over 275,342,592 bytes = 101.0 FLOP/byte; 10,099 GFLOP/s >
        # 4,000: the MMA roof. At 27.806367744 ms that is 1.00 TFLOP/s, 25% of it.
        # Written n = 128 first: the table goes by n, not by name ("n128" < "n16").
        self.model = prefill("bf16", 128, 2000.0, 4000.0, 27.806367744) + prefill("bf16", 16, 1000.0, 1500.0, 5.40105216)
        text, _ = self.summary()
        bf16 = section(text, "BF16")
        n16, n128 = cells(bf16, "16"), cells(bf16, "128")
        self.assertEqual(n16[6:], ["5.40", "12.8", "0.64", "50% of DRAM"])
        self.assertEqual(n128[6:], ["27.81", "101.0", "1.00", "25% of MMA"])
        self.assertEqual([c[0] for c in rows(bf16) if c[0].isdigit()], ["16", "128"])
        self.assertEqual(n128[1:6], ["2,000.0", "-", "4,000.0", "-", "2.00x"])  # one run: no ranges

    def test_gpu_cpu_is_the_median_of_the_runs_own_ratios(self):
        # Runs' ratios 150/100, 154/110, 300/120 = 1.50, 1.40, 2.50: median 1.50, range 1.40-2.50,
        # not the quotient of the medians beside it (154/110 = 1.40).
        self.model = prefill("bf16", 128, 110.0, 154.0, 30.0,
                             c={"run_values": [100.0, 110.0, 120.0]}, g={"run_values": [150.0, 154.0, 300.0]})
        # A run missing from the GPU row (merge_runs leaves None) is left out of the ratios:
        # 200/100, 300/100 = 2.00, 3.00, median 2.50; and out of the GPU's range.
        self.model += decode("bf16", 128, 1, 100.0, 250.0, 3.5,
                             c={"run_values": [100.0, 100.0, 100.0]}, g={"run_values": [200.0, None, 300.0]})
        text, _ = self.summary()
        bf16 = section(text, "BF16")
        self.assertEqual(cells(bf16, "128")[1:6], ["110.0", "100–120", "154.0", "150–300", "1.50x (1.40–2.50)"])
        self.assertEqual(cells(bf16, "128", "1")[2:7], ["100.0", "100–100", "250.0", "200–300", "2.50x (2.00–3.00)"])

    def test_decode_bandwidth_on_wall_clock_and_on_gpu_execution_time(self):
        # ctx 128, B = 1, 32 steps: 275,760,000 bytes a step (above). At 250 tok/s a step takes 4 ms:
        # 68.9 GB/s, 69% of 100 GB/s. At 3.447 ms of GPU time a step (those bytes at 80 GB/s): 80%.
        # ctx 128, B = 4, 32 steps (128 tokens): 269,100,288 + 4*6,658,560 + 4*1,152 = 295,739,136
        # bytes a step. At 1,000 tok/s a step (4 tokens) takes 4 ms: 73.9 GB/s, 74%; at 3.6967392 ms
        # of GPU time: 80%.
        # ctx 16 (its bytes not derived here) is written last and listed first.
        self.model = (decode("bf16", 128, 4, 400.0, 1000.0, 3.6967392) + decode("bf16", 128, 1, 200.0, 250.0, 3.447)
                      + decode("bf16", 16, 1, 210.0, 260.0, 3.4))
        text, _ = self.summary()
        bf16 = section(text, "BF16")
        self.assertEqual(cells(bf16, "128", "1")[7:], ["3.447", "68.9", "69%", "80%"])
        self.assertEqual(cells(bf16, "128", "4")[7:], ["3.697", "73.9", "74%", "80%"])
        self.assertEqual(cells(bf16, "128", "4")[6], "2.50x")
        self.assertEqual([c[:2] for c in rows(bf16) if c[0].isdigit()], [["16", "1"], ["128", "1"], ["128", "4"]])
        # Weight formats with no rows get only their heading; all three give one.
        self.assertIn("## BF16 (weights read per step: 269.1 MB)", text)
        self.assertIn("## Q8_0 (weights read per step: 143.0 MB)", text)
        self.assertIn("## F32 (weights read per step: 538.1 MB)", text)
        self.assertNotIn("Prefill (", text)

    def test_a_decode_row_without_a_cpu_row_shows_dashes(self):
        # `mm_bench_model --no-cpu` prints GPU rows only.
        self.model = decode("bf16", 128, 1, None, 250.0, 3.447)
        text, _ = self.summary()
        self.assertEqual(cells(section(text, "BF16"), "128", "1"),
                         ["128", "1", "-", "-", "250.0", "-", "-", "3.447", "68.9", "69%", "80%"])

    def test_a_prefill_row_without_a_cpu_row_shows_dashes(self):
        # `mm_bench_model --no-cpu` output: this used to raise TypeError (fmt(c['value']) on None)
        # and write no summary at all.
        self.model = [model_row("model.prefill.bf16.n128", "gpu", 4000.0, tokens=128, gpu_exec_ms=27.806367744),
                      model_row("model.prefill.bf16.n256", "gpu", 4000.0, tokens=256, gpu_exec_ms=55.6,
                                run_thermal=["nominal", "fair", "nominal"])]
        p = self.run_summary()
        self.assertEqual(p.returncode, 0, p.stderr)
        bf16 = section(p.summary, "BF16")
        self.assertEqual(cells(bf16, "128")[1:3], ["-", "-"])
        self.assertEqual(cells(bf16, "128")[5], "-")  # no ratio, and nominal: no mark
        self.assertEqual(cells(bf16, "256")[5], "- †")  # warm: the mark stays without a ratio

    def test_a_row_some_run_measured_warm_gets_a_dagger(self):
        self.model = (decode("bf16", 16, 1, 200.0, 250.0, 3.4,  # one of the GPU's runs ended "fair"
                             c={"run_thermal": ["nominal"] * 3}, g={"run_thermal": ["nominal", "fair", "nominal"]})
                      + decode("bf16", 128, 1, 200.0, 250.0, 3.4,  # every run nominal
                               c={"run_thermal": ["nominal"] * 3}, g={"run_thermal": ["nominal"] * 3})
                      + decode("bf16", 128, 2, 200.0, 250.0, 3.4,  # one run, unmerged, "serious"
                               g={"thermal": "serious"})
                      + decode("bf16", 128, 4, 200.0, 250.0, 3.4,  # older output: no thermal state at all
                               c={"thermal": None}, g={"thermal": None})
                      + decode("bf16", 128, 8, 200.0, 250.0, 3.4,  # a run missing (None) counts for nothing
                               c={"run_thermal": [None, "nominal"]}, g={"run_thermal": ["nominal", None]}))
        text, _ = self.summary()
        bf16 = section(text, "BF16")
        self.assertEqual(cells(bf16, "16", "1")[6], "1.25x †")
        self.assertEqual(cells(bf16, "128", "1")[6], "1.25x")
        self.assertEqual(cells(bf16, "128", "2")[6], "1.25x †")
        self.assertEqual(cells(bf16, "128", "4")[6], "1.25x ?")
        self.assertEqual(cells(bf16, "128", "8")[6], "1.25x")

    def test_a_warm_decode_row_without_a_cpu_row_still_gets_its_dagger(self):
        # The docstring promises "a dagger on every row that some run measured at a thermal state
        # other than nominal"; with no CPU row the dagger used to be dropped with the ratio.
        self.model = decode("bf16", 128, 1, None, 250.0, 3.447, g={"run_thermal": ["nominal", "fair", "nominal"]})
        text, _ = self.summary()
        self.assertIn("†", " ".join(cells(section(text, "BF16"), "128", "1")))

    # ---- ceilings and provenance -----------------------------------------------

    def test_ceilings_table_orders_cpu_rows_by_thread_count(self):
        self.ceilings = [ceiling("ceiling.cpu.read_bw", 115.0, "GB/s", threads=10),
                         ceiling("ceiling.gpu.read_bw", BW, "GB/s", run_values=[99.5, 100.0, 100.25]),
                         ceiling("ceiling.cpu.read_bw", 60.0, "GB/s", threads=1),
                         ceiling("ceiling.gpu.fma_f32", 3540.0, "GFLOP/s", threads=4096),  # a grid size, not a name
                         ceiling("ceiling.gpu.mma_f32", MMA, "GFLOP/s"),
                         ceiling("ceiling.cpu.read_bw", 70.0, "GB/s", threads=4)]
        text, _ = self.summary()
        rows = [line.split("|")[1].strip() for line in section(text, "Measured ceilings") if line.startswith("| `")]
        self.assertEqual(rows, ["`ceiling.gpu.read_bw` (GB/s)", "`ceiling.gpu.fma_f32` (GFLOP/s)",
                                "`ceiling.gpu.mma_f32` (GFLOP/s)", "`ceiling.cpu.read_bw.t1` (GB/s)",
                                "`ceiling.cpu.read_bw.t4` (GB/s)", "`ceiling.cpu.read_bw.t10` (GB/s)"])
        self.assertEqual(cells(section(text, "Measured ceilings"), "`ceiling.gpu.read_bw` (GB/s)")[1:],
                         ["100.00", "99.50", "100.25", "99.50–100.25"])
        self.assertEqual(cells(section(text, "Measured ceilings"), "`ceiling.gpu.fma_f32` (GFLOP/s)")[1:],
                         ["3,540.00", "3,540.00", "3,540.00", "-"])

    def test_provenance_of_a_clean_run(self):
        self.metas["model"] = (process("mm_bench_model", "model.bf16", run=1)
                               + process("mm_bench_model", "model.bf16", run=2, end="fair")
                               + [{"program": "merge_runs", "runs": 2}])
        self.metas["ceilings"] = process("mm_ceilings", "ceilings")[:2]  # no watcher line: run by hand
        p = self.run_summary()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("WARNING", p.stderr + p.summary)
        self.assertIn("wrote " + os.path.join(self.dir, "summary.md"), p.stdout)  # --out defaults to there
        prov = section(p.summary, "Provenance")
        self.assertEqual(cells(prov, "mm_bench_model"),
                         ["mm_bench_model", "2", "Mac16,12, Apple M4", "Apple M4, 10 cores", "27.0.1", "`0123456789`",
                          "`fedcba9876`", "nominal → nominal, nominal → fair", "model.bf16: 0, model.bf16: 0"])
        self.assertEqual(cells(prov, "mm_ceilings")[1], "1")  # no merge_runs line: one process, one run
        self.assertEqual(cells(prov, "mm_ceilings")[8], "not recorded")
        self.assertIsNone(cells(prov, "mm_bench_kernels"))  # no kernels.jsonl
        self.assertNotIn("## One forward pass", p.summary)
        self.assertNotIn("## One decode step", p.summary)

    def test_a_run_kept_despite_contention_is_warned_about(self):
        self.metas["model"] = (process("mm_bench_model", "model.bf16", run=1)
                               + process("mm_bench_model", "model.bf16", run=2,
                                         watch={"contended_samples": 7, "contenders": "Xcode 80%",
                                                "kept_contended": True})
                               + process("mm_bench_model", "model.bf16", run=3,  # over the limit, then retried
                                         watch={"contended_samples": 5, "kept_contended": False}))
        # Output from before kept_contended: 3 contended samples or more means it was kept contended.
        old = [watch_meta("ceilings", 1, contended_samples=3), watch_meta("ceilings", 2, contended_samples=2)]
        for m in old:
            del m["kept_contended"]
        self.metas["ceilings"] = (process("mm_ceilings", "ceilings")[:2] + old[:1]
                                  + process("mm_ceilings", "ceilings")[:2] + old[1:])
        p = self.run_summary()
        self.assertEqual(p.returncode, 0, p.stderr)
        want = ["WARNING: mm_bench_model run 2 (model.bf16) was kept although another process was busy in 7 watcher "
                "samples (Xcode 80%).",
                "WARNING: mm_ceilings run 1 (ceilings) was kept although another process was busy in 3 watcher "
                "samples ()."]
        for w in want:
            self.assertIn(w + "  \n", p.summary)  # a Markdown line break after each
            self.assertIn("results_summary.py: " + w + "\n", p.stderr)
        self.assertEqual(p.stderr.count("WARNING"), 2)  # not run 3, not ceilings run 2
        self.assertEqual(cells(section(p.summary, "Provenance"), "mm_bench_model")[8],
                         "model.bf16: 0, model.bf16: 7 (Xcode 80%), model.bf16: 5")

    def test_a_run_without_the_quiet_gate_is_warned_about(self):
        self.metas["model"] = (process("mm_bench_model", "model.bf16", run=1, watch={"quiet_gate": False})
                               + process("mm_bench_model", "model.q8_0", run=1, watch={"gate_thermal": False}))
        p = self.run_summary()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("WARNING: mm_bench_model run 1 (model.bf16) skipped the quiet gate.", p.stderr)
        self.assertIn("WARNING: mm_bench_model run 1 (model.q8_0) ran without the gate's thermal check", p.stderr)
        self.assertEqual(p.stderr.count("WARNING"), 2)

    def test_a_dirty_or_unknown_tree_is_warned_about(self):
        self.metas["ceilings"] = process("mm_ceilings", "ceilings", start={"dirty": True})
        self.metas["model"] = process("mm_bench_model", "model.bf16", start={"minillm_dirty": "unknown"})
        self.metas["kernels"] = process("mm_bench_kernels", "kernels", start={"dirty": "false", "minillm_dirty": "false"})
        self.kernels = []
        p = self.run_summary()
        self.assertEqual(p.returncode, 0, p.stderr)
        prov = section(p.summary, "Provenance")
        self.assertEqual(cells(prov, "mm_ceilings")[5:7], ["`0123456789` (dirty)", "`fedcba9876`"])
        self.assertEqual(cells(prov, "mm_bench_model")[5:7], ["`0123456789`", "`fedcba9876` (dirty)"])
        self.assertEqual(cells(prov, "mm_bench_kernels")[5:7], ["`0123456789`", "`fedcba9876`"])  # "false" is clean
        self.assertIn("WARNING: mm_ceilings was built from a dirty tree; do not quote it.", p.stderr)
        self.assertIn("WARNING: mm_bench_model was built from a dirty tree; do not quote it.", p.stderr)
        self.assertEqual(p.stderr.count("WARNING"), 2)

    # ---- the kernel-by-kernel cross-check ------------------------------------------

    def kernel_results(self, cpu_tok_s):
        """Decode, ctx 128, B = 1, BF16: the GPU at 250 tok/s, 3.75 ms of GPU time a step; its ops
        (GPU_DECODE, CPU_DECODE); naive rows that must not count; CPU read ceilings 1-10 threads."""
        self.ceilings += [ceiling("ceiling.cpu.read_bw", 115.0, "GB/s", threads=10),
                          ceiling("ceiling.cpu.read_bw", 60.0, "GB/s", threads=1),
                          ceiling("ceiling.cpu.read_bw", 70.0, "GB/s", threads=4)]
        self.model = decode("bf16", 128, 1, cpu_tok_s, 250.0, 3.75)
        self.kernels = (kernel_pass("decode", 1, "bf16", "fast", GPU_DECODE)
                        + kernel_pass("decode", 1, "bf16", "cpu", CPU_DECODE)
                        + kernel_pass("decode", 1, "bf16", "naive", {k: 1000 * v for k, v in GPU_DECODE.items()}))

    def test_one_decode_pass_rebuilt_from_its_kernels(self):
        self.kernel_results(1000 / 6.6)  # CPU wall 6.60 ms a step: 1.10x its ops' 6.00 ms
        p = self.run_summary()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("WARNING", p.stderr)
        self.assertEqual(cells(section(p.summary, "One forward pass"), "decode, ctx 128", "bf16"),
                         ["decode, ctx 128", "bf16", "2.0, 15.0, 1.0, 10.0, 9.0, 35.0, 18.0 (layer 92.0)",
                          "1.0 + 2.0 + 237.0", "3.00", "3.75", "0.80", "6.00", "6.60", "1.10"])
        # The decode step: roof 275,760,000 bytes at 100 GB/s = 2.76 ms; GPU wall 1/250 s = 4.00 ms;
        # GPU / CPU 250 / (1000/6.6) = 1.65.
        step = section(p.summary, "One decode step")
        self.assertEqual(cells(step, "bf16"), ["bf16", "2.76", "3.00", "3.75", "4.00", "6.00", "6.60", "1.65x"])
        self.assertIsNone(cells(step, "q8_0"))  # no rows for it
        # The CPU's read ceiling at its most threads (10, not 4): 115 GB/s, 15% over the GPU's.
        self.assertIn("(the CPU's, 10 threads reading, is 115.0 GB/s, +15%)", p.summary)
        self.assertIn("| mm_bench_kernels | 1 |", p.summary)

    def test_a_cpu_engine_its_ops_do_not_explain_is_warned_about(self):
        for tok_s, q in ((125.0, "1.33"), (1000 / 4.8, "0.80")):  # wall 8.00 or 4.80 ms against 6.00 ms of ops
            with self.subTest(q=q):
                self.setUp()
                self.kernel_results(tok_s)
                p = self.run_summary()
                self.assertEqual(p.returncode, 0, p.stderr)
                w = (f"WARNING: the CPU engine's decode, ctx 128 pass (bf16) took {q}x the sum of its ops; outside "
                     "0.85-1.15, so its tok/s is not explained by its ops.")
                self.assertIn("results_summary.py: " + w, p.stderr)
                self.assertIn(w + "  \n", p.summary)
                self.assertEqual(cells(section(p.summary, "One forward pass"), "decode, ctx 128")[9], q)

    def test_one_prefill_pass_rebuilt_from_its_kernels(self):
        # GPU, n = 128 per layer: 2*7 + 100 + 10 + 20 + 60 + 250 + 150 = 604; 30 layers 18,120;
        # tail: embedding 5 + the decode step's final rmsnorm 2 + its lm_head (one token) 237 = 244;
        # 18,364 µs = 18.36 ms, 0.92x the 20 ms measured.
        # CPU: per layer 2*50 + 200 + 50 + 150 + 100 + 450 + 250 = 1,300; 30 layers 39,000; tail 22 + 4 + 474
        # = 500; 39.50 ms. Its wall: 128 tokens at 128/0.0316 tok/s = 31.60 ms, 0.80x: a warning.
        self.kernel_results(1000 / 6.6)
        self.model += prefill("bf16", 128, 128 / 0.0316, 6400.0, 20.0)
        self.kernels += (kernel_pass("prefill", 128, "bf16", "fast",
                                     {"rmsnorm": 7, "qkv": 100, "rope_store_kv": 10, "attention": 20, "o_proj": 60,
                                      "swiglu": 250, "down_proj": 150, "embedding": 5})
                         + kernel_pass("prefill", 128, "bf16", "cpu",
                                       {"rmsnorm": 50, "qkv": 200, "rope_store_kv": 50, "attention": 150, "o_proj": 100,
                                        "swiglu": 450, "down_proj": 250, "embedding": 22}))
        p = self.run_summary()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(cells(section(p.summary, "One forward pass"), "prefill, n = 128", "bf16")[2:],
                         ["7.0, 100.0, 10.0, 20.0, 60.0, 250.0, 150.0 (layer 604.0)", "5.0 + 2.0 + 237.0", "18.36",
                          "20.00", "0.92", "39.50", "31.60", "0.80"])
        self.assertIn("WARNING: the CPU engine's prefill, n = 128 pass (bf16) took 0.80x", p.stderr)
        self.assertIsNone(cells(section(p.summary, "One forward pass"), "prefill, n = 512"))

    def test_a_pass_with_a_kernel_missing_is_left_out(self):
        self.kernel_results(1000 / 6.6)
        self.kernels = [r for r in self.kernels if r["name"] != "kernel.decode.attention.ctx128.n1.f32.fast"]
        text, _ = self.summary()
        self.assertIsNone(cells(section(text, "One forward pass"), "decode, ctx 128"))
        self.assertIsNone(cells(section(text, "One decode step"), "bf16"))
        # Without the CPU's lm_head the GPU's row stays, with no CPU columns.
        self.setUp()
        self.kernel_results(1000 / 6.6)
        self.kernels = [r for r in self.kernels if r["name"] != "kernel.decode.lm_head.m1.bf16.cpu"]
        text, _ = self.summary()
        self.assertEqual(cells(section(text, "One forward pass"), "decode, ctx 128")[4:],
                         ["3.00", "3.75", "0.80", "-", "-", "-"])
        self.assertIsNone(cells(section(text, "One decode step"), "bf16"))

    # ---- refusals and failures -------------------------------------------------------

    def test_untied_embeddings_are_refused(self):
        for cfg in (dict(SMOLLM2, tie_word_embeddings=False),
                    {k: v for k, v in SMOLLM2.items() if k != "tie_word_embeddings"}):  # Llama's default: untied
            self.config = cfg
            p = self.run_summary()
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("only tied embeddings are modelled", p.stderr)
            self.assertIsNone(p.summary)

    def test_a_failed_run_leaves_the_old_summary_alone(self):
        with open(os.path.join(self.dir, "summary.md"), "w") as f:
            f.write("the committed summary\n")
        self.write("ceilings", self.ceilings)  # no model.jsonl
        p = self.run_summary(write=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("model.jsonl", p.stderr)
        self.assertEqual(p.summary, "the committed summary\n")

    def test_no_dram_ceiling_is_an_error(self):
        self.ceilings = [c for c in self.ceilings if c["name"] != "ceiling.gpu.read_bw"]
        self.model = decode("bf16", 128, 1, 200.0, 250.0, 3.447)
        p = self.run_summary()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("ceiling.gpu.read_bw", p.stderr)
        self.assertIsNone(p.summary)

    # ---- the committed results ---------------------------------------------------------

    @unittest.skipUnless(os.path.exists(os.path.join(RESULTS, "summary.md")), "no committed results/")
    def test_the_committed_summary_is_what_the_committed_results_give(self):
        config, out = os.path.join(self.dir, "config.json"), os.path.join(self.dir, "summary.md")
        with open(config, "w") as f:
            json.dump(SMOLLM2, f)
        argv = ["results_summary.py", "--results", RESULTS, "--config", config, "--out", out]
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err), \
                mock.patch.object(sys, "argv", argv), warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            module().main()
        with open(out) as f, open(os.path.join(RESULTS, "summary.md")) as g:
            self.assertEqual(f.read(), g.read(), "results/summary.md is stale or hand-edited: "
                                                 "rerun tools/results_summary.py")
        self.assertEqual(err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
