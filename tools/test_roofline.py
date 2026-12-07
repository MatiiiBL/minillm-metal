#!/usr/bin/env python3
"""Tests of tools/roofline.py on small synthetic results.

    python3 tools/test_roofline.py            # tests tools/roofline.py
    ROOFLINE_PY=old/roofline.py python3 ...   # the same tests on another copy

Each test writes a ceilings file and a kernels file the way mm_ceilings and
mm_bench_kernels print them, runs roofline.py on them, and checks what it
did: how it classified a point, whether it refused, what it warned about.
"""

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.environ.get("ROOFLINE_PY", os.path.join(HERE, "roofline.py"))

READ_BW, FMA, MMA, CPU_BW = 114.6, 3540.0, 3640.0, 100.0


def load_module():
    spec = importlib.util.spec_from_file_location("roofline_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def meta(**kw):
    base = {"program": "mm_bench_kernels", "machine": "Mac16,12", "gpu": "Apple M4", "gpu_cores": 10,
            "macos": "27.0.1", "commit": "0" * 40, "dirty": False, "minillm_commit": "1" * 40,
            "minillm_dirty": False, "thermal_state": "nominal"}
    base.update(kw)
    return base


def row(case, impl, kernels, us, bytes_, flops, m=1, rotation=192.5e6, op="matmul"):
    sec = us * 1e-6
    r = {"name": f"kernel.{case}.{impl}", "value": us, "unit": "us", "samples": 7, "min": us, "max": us,
         "case": case, "op": op, "impl": impl, "dtype": case.split(".")[-1], "m": m, "n": 1536, "k": 576,
         "bytes": bytes_, "flops": flops, "gbps": bytes_ / sec / 1e9, "gflops": flops / sec / 1e9,
         "rotation_bytes": rotation, "slots": 100, "arena_bytes": int(rotation)}
    if impl == "cpu":
        r["cpu_ops"] = "ops::matmul"
    else:
        r["kernels"] = kernels
        r["dispatches"] = len(kernels)
    return r


def good_rows():
    # A memory-bound matvec at 70% of the DRAM roof, an MMA matmul at 50% of
    # its compute roof.
    w = 1536 * 576 * 2.0
    return [
        row("decode.qkv.m1.bf16", "fast", ["matvec_fast_bf16_m1"], w / (0.7 * READ_BW * 1e9) * 1e6, w, w),
        row("prefill.qkv.m512.bf16", "fast", ["matmul_mma_bf16_64x64"], 2 * 512 * 960 * 576 / (0.5 * MMA * 1e9) * 1e6,
            2e6, 2 * 512 * 960 * 576, m=512),
    ]


def embedding_row(share):
    """A gather with no FLOPs, streaming at `share` of the DRAM read roof."""
    return row("prefill.embedding.m512.f32", "fast", ["embedding_fast_f32"], 2.36e6 / (share * READ_BW * 1e9) * 1e6,
               2.36e6, 0, m=512, op="embedding")


def ceiling(name, v, **kw):
    return {"name": name, "value": v, "unit": "x", "samples": 7, "min": v, "max": v, **kw}


class RooflineTest(unittest.TestCase):
    def run_roofline(self, rows, **kw):
        d, c_path, k_path = self.write_inputs(rows, **kw)
        return subprocess.run([sys.executable, SCRIPT, "--ceilings", c_path, "--kernels", k_path, "--out-dir", d,
                               "--table", os.path.join(d, "roofline.md")], capture_output=True, text=True)

    def run_main(self, rows, **kw):
        """roofline.main() in this process with plot() stubbed out (matplotlib
        takes seconds per call): (exit status, stderr, the table or None, the
        stub, the output directory)."""
        d, c_path, k_path = self.write_inputs(rows, **kw)
        table = os.path.join(d, "roofline.md")
        mod = load_module()
        err = io.StringIO()
        argv = ["roofline.py", "--ceilings", c_path, "--kernels", k_path, "--out-dir", d, "--table", table]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(mod, "plot") as plot, \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            try:
                mod.main()
                status = 0
            except SystemExit as e:
                status = e.code if isinstance(e.code, int) else 1
                if isinstance(e.code, str):
                    err.write(e.code)
        text = None
        if os.path.exists(table):
            with open(table) as f:
                text = f.read()
        return status, err.getvalue(), text, plot, d

    def write_inputs(self, rows, kernels_meta=None, ceilings_meta=None, cpu_ceiling=True):
        d = tempfile.mkdtemp(prefix="roofline-test-")
        c_path, k_path = os.path.join(d, "ceilings.jsonl"), os.path.join(d, "kernels.jsonl")
        with open(c_path, "w") as f:
            f.write("META " + json.dumps(ceilings_meta or meta(program="mm_ceilings")) + "\n")
            for name, v in (("ceiling.gpu.read_bw", READ_BW), ("ceiling.gpu.fma_f32", FMA),
                            ("ceiling.gpu.mma_f32", MMA)) + ((("ceiling.cpu.read_bw", CPU_BW),) if cpu_ceiling else ()):
                f.write("BENCH " + json.dumps({"name": name, "value": v, "unit": "x", "samples": 7, "min": v,
                                               "max": v}) + "\n")
        with open(k_path, "w") as f:
            for m in kernels_meta or [meta(), {"program": "mm_bench_kernels", "thermal_state_end": "nominal",
                                                "throttled": False}]:
                f.write("META " + json.dumps(m) + "\n")
            for r in rows:
                f.write("BENCH " + json.dumps(r) + "\n")
        return d, c_path, k_path

    def test_a_clean_run_is_accepted(self):
        p = self.run_roofline(good_rows())
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("WARNING", p.stderr)

    def test_a_point_is_classified_by_its_kernel_not_by_m(self):
        # m = 8 runs the MMA kernel (matvec_max_m = 4): it is an MMA point.
        mod = load_module()
        r = row("batch.swiglu.m8.bf16", "fast", ["matmul_mma_bf16_32x32", "matmul_mma_bf16_32x32", "silu_mul_fast"],
                10.0, 3.6e6, 2 * 2 * 8 * 1536 * 576, m=8)
        self.assertEqual(mod.family(r), "mma")
        r = row("batch.qkv.m4.bf16", "fast", ["matvec_fast_bf16_m4"], 10.0, 1.1e6, 2 * 4 * 960 * 576, m=4)
        self.assertEqual(mod.family(r), "matvec")

    def test_a_point_above_its_roof_is_refused(self):
        # A cache-hot elementwise op "streaming" at twice the DRAM bandwidth.
        r = row("prefill.rmsnorm.m128.f32", "fast", ["rmsnorm_fast_vec4"], 2.36e6 / (2 * READ_BW * 1e9) * 1e6, 2.36e6,
                0.3e6, m=128, op="rmsnorm")
        p = self.run_roofline(good_rows() + [r])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("REFUSING", p.stderr)
        self.assertIn("prefill.rmsnorm.m128.f32", p.stderr)

    def test_a_point_within_noise_of_its_roof_is_accepted(self):
        r = row("prefill.rmsnorm.m512.f32", "fast", ["rmsnorm_fast_vec4"], 4.7e6 / (1.02 * READ_BW * 1e9) * 1e6, 4.7e6,
                1.2e6, m=512, op="rmsnorm")
        p = self.run_roofline(good_rows() + [r])
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_a_naive_row_above_its_roof_is_refused_too(self):
        r = row("decode.qkv.m1.bf16", "naive", ["matmul_naive_bf16"], 1e6 / (1.5 * READ_BW * 1e9) * 1e6, 1e6, 1e6)
        p = self.run_roofline(good_rows() + [r])
        self.assertNotEqual(p.returncode, 0)

    def test_the_mma_roof_applies_only_to_mma_kernels(self):
        # Compute-bound at 3700 GFLOP/s: within 3% of the MMA roof (3640),
        # 4.5% over the FMA roof (3540). So an MMA kernel passes and any other
        # kernel at the same rate is refused; 3800 is over both.
        flops, bytes_ = 1e9, 1e6
        mma = row("prefill.down_proj.m512.f32", "fast", ["matmul_mma_add_f32_64x64"], flops / 3700e9 * 1e6, bytes_,
                  flops, m=512)
        self.assertEqual(self.run_roofline([mma]).returncode, 0)
        fma = row("prefill.attention.ctx512.n512.f32", "fast", ["attention_fast_hd64_g3_vb8_r2"], flops / 3700e9 * 1e6,
                  bytes_, flops, m=512, op="attention")
        self.assertNotEqual(self.run_roofline([fma]).returncode, 0)
        hot = row("prefill.down_proj.m512.f32", "fast", ["matmul_mma_add_f32_64x64"], flops / 3800e9 * 1e6, bytes_,
                  flops, m=512)
        self.assertNotEqual(self.run_roofline([hot]).returncode, 0)
        # An attention kernel on the matrix units is judged against the MMA
        # ceiling, but plotted as attention.
        att = row("prefill.attention.ctx512.n512.f32", "fast", ["attention_mma_hd64_g3"], flops / 3700e9 * 1e6,
                  bytes_, flops, m=512, op="attention")
        self.assertEqual(self.run_roofline([att]).returncode, 0)
        self.assertEqual(load_module().family(att), "attention")

    def test_a_short_rotation_is_refused(self):
        r = good_rows()[0]
        r["rotation_bytes"] = 30.1e6
        p = self.run_roofline([r])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("rotation", p.stderr)

    def test_a_cpu_row_faster_than_cpu_bandwidth_is_refused(self):
        w = 1536 * 576 * 2.0
        r = row("decode.swiglu.m1.bf16", "cpu", [], w / (1.5 * CPU_BW * 1e9) * 1e6, w, w)
        p = self.run_roofline(good_rows() + [r])
        self.assertNotEqual(p.returncode, 0)

    def test_an_embedding_row_is_judged_by_bandwidth(self):
        r = row("prefill.embedding.m512.f32", "fast", ["embedding_fast_f32"], 2.36e6 / (0.5 * READ_BW * 1e9) * 1e6,
                2.36e6, 0, m=512, op="embedding")
        p = self.run_roofline(good_rows() + [r])
        self.assertEqual(p.returncode, 0, p.stderr)
        r = row("prefill.embedding.m512.f32", "fast", ["embedding_fast_f32"], 2.36e6 / (1.5 * READ_BW * 1e9) * 1e6,
                2.36e6, 0, m=512, op="embedding")
        self.assertNotEqual(self.run_roofline(good_rows() + [r]).returncode, 0)

    def test_a_throttled_run_is_warned_about(self):
        p = self.run_roofline(good_rows(), kernels_meta=[meta(), {"program": "mm_bench_kernels",
                                                                  "thermal_state_end": "serious", "throttled": True}])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("thermal state serious", p.stderr)

    def test_a_dirty_or_unknown_minillm_tree_is_warned_about(self):
        p = self.run_roofline(good_rows(), kernels_meta=[meta(minillm_dirty=True)])
        self.assertIn("minillm", p.stderr)
        self.assertIn("WARNING", p.stderr)
        p = self.run_roofline(good_rows(), kernels_meta=[meta(dirty="unknown")])
        self.assertIn("unknown", p.stderr)

    def test_rows_without_kernels_are_refused(self):
        r = good_rows()[0]
        del r["kernels"]
        p = self.run_roofline([r])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("kernels", p.stderr)

    # The tests below call roofline.py's functions in this process.

    def test_any_mma_kernel_makes_an_mma_point_and_the_rest_fall_through_in_order(self):
        mod = load_module()

        def fam(*kernels):
            return mod.family({"name": "kernel.x.fast", "kernels": list(kernels)})

        self.assertEqual(fam("matvec_fast_bf16_m1", "matmul_mma_bf16_32x32"), "mma")
        self.assertEqual(fam("rmsnorm_fast_vec4", "matvec_add_bf16_m1"), "matvec")
        self.assertEqual(fam("attention_fast_hd64_g3_vb8_r2", "attention_combine"), "attention")
        self.assertEqual(fam("rope_store_kv"), "other")
        self.assertEqual(fam("embedding_fast_f32"), "other")
        # An empty dispatch log is as useless as a missing one.
        with self.assertRaises(SystemExit) as e:
            fam()
        self.assertIn("kernel.x.fast names no kernels", str(e.exception.code))

    def test_judge_gives_each_row_its_roof_and_share(self):
        mod = load_module()
        matvec, mma = good_rows()
        fam, ai, roof, share = mod.judge(matvec, READ_BW, FMA, MMA)
        self.assertEqual(fam, "matvec")
        self.assertAlmostEqual(ai, 1.0)
        self.assertAlmostEqual(roof, READ_BW)  # memory-bound: the DRAM slope at 1 FLOP/byte
        self.assertAlmostEqual(share, 0.7)
        fam, _, roof, share = mod.judge(mma, READ_BW, FMA, MMA)
        self.assertEqual((fam, roof), ("mma", MMA))  # compute-bound, on the matrix units
        self.assertAlmostEqual(share, 0.5)
        # The same work without the matrix units meets the lower FMA ceiling.
        fam, _, roof, share = mod.judge(dict(mma, kernels=["attention_fast_hd64_g3_vb8_r2"]), READ_BW, FMA, MMA)
        self.assertEqual((fam, roof), ("attention", FMA))
        self.assertAlmostEqual(share, 0.5 * MMA / FMA)
        # An MMA kernel at 10 FLOP/byte is still under the DRAM slope.
        self.assertAlmostEqual(mod.judge(dict(mma, bytes=mma["flops"] / 10), READ_BW, FMA, MMA)[2], 10 * READ_BW)
        # No FLOPs: judged by bandwidth, at intensity 0.
        fam, ai, roof, share = mod.judge(embedding_row(0.4), READ_BW, FMA, MMA)
        self.assertEqual((fam, ai, roof), ("other", 0.0, READ_BW))
        self.assertAlmostEqual(share, 0.4)

    def test_ceilings_take_the_best_cpu_thread_count_and_need_every_gpu_ceiling(self):
        mod = load_module()
        gpu = [ceiling("ceiling.gpu.read_bw", READ_BW), ceiling("ceiling.gpu.fma_f32", FMA),
               ceiling("ceiling.gpu.mma_f32", MMA)]
        cpu = [ceiling("ceiling.cpu.read_bw", v, threads=t) for t, v in ((1, 69.5), (10, 115.9), (4, 73.4))]
        self.assertEqual(mod.ceilings(gpu + cpu), (READ_BW, FMA, MMA, 115.9))
        self.assertEqual(mod.ceilings(gpu), (READ_BW, FMA, MMA, None))
        with self.assertRaises(SystemExit) as e:
            mod.ceilings(gpu[:2] + cpu)
        self.assertIn("ceiling.gpu.mma_f32", str(e.exception.code))

    def test_provenance_warnings_name_the_program_and_what_is_wrong(self):
        warn = load_module().provenance_warnings
        end = {"program": "mm_bench_kernels", "thermal_state_end": "nominal", "throttled": False}
        self.assertEqual(warn([meta(program="mm_ceilings"), meta(), end]), [])  # an end line has no tree fields
        (w,) = warn([meta(dirty=True)])
        self.assertIn("mm_bench_kernels was built with this repo in a dirty tree", w)
        (w,) = warn([meta(program="mm_ceilings", minillm_dirty=None)])  # git could not tell
        self.assertIn("mm_ceilings was built with minillm (the CPU baseline's source) in an unknown tree state (None)",
                      w)
        self.assertEqual(len(warn([meta(dirty=True, minillm_dirty=True)])), 2)
        # Either the end state or the throttled flag is enough; "fair" is not throttling.
        self.assertEqual(warn([dict(end, thermal_state_end="fair")]), [])
        (w,) = warn([dict(end, thermal_state_end="critical")])
        self.assertIn("thermal state critical", w)
        (w,) = warn([dict(end, throttled=True)])
        self.assertIn("throttling", w)

    def test_read_bench_skips_table_lines_and_refuses_bad_json_by_line(self):
        mod = load_module()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "kernels.jsonl")
            with open(path, "w") as f:
                f.write("META " + json.dumps(meta()) + "\n")
                f.write("case                      us     GB/s\n")  # mm_bench_kernels' human-readable table
                f.write("BENCH " + json.dumps(good_rows()[0]) + "\n")
            rows, metas = mod.read_bench(path)
            self.assertEqual([r["case"] for r in rows], ["decode.qkv.m1.bf16"])
            self.assertEqual([m["program"] for m in metas], ["mm_bench_kernels"])
            with open(path, "a") as f:
                f.write('BENCH {"name": "kernel.decode.qkv.m1.bf16.fast", "value": 3.\n')  # cut off mid-row
            with self.assertRaises(SystemExit) as e:
                mod.read_bench(path)
            self.assertIn(f"{path}:4: not valid JSON", str(e.exception.code))

    def test_the_table_gives_each_runs_share_and_marks_unstable_rows(self):
        matvec, mma = good_rows()
        v = matvec["value"]
        matvec["run_values"] = [v, 1.25 * v, 0.95 * v]  # run medians 1.25 / 0.95 = 1.32x apart
        v = mma["value"]
        mma["run_values"] = [1.02 * v, v, None]  # the third run lacks the row
        status, err, table, _, _ = self.run_main([embedding_row(0.4), mma, matvec])
        self.assertEqual(status, 0, err)
        self.assertIn("DRAM read 114.6 GB/s, FMA 3540 GFLOP/s, SIMD-group MMA 3640 GFLOP/s", table)
        body = [l for l in table.splitlines() if l.startswith("| `")]
        # By family (matvec, mma, other), then case.
        self.assertEqual([l.split("`")[1] for l in body],
                         ["decode.qkv.m1.bf16", "prefill.qkv.m512.bf16", "prefill.embedding.m512.f32"])
        # A run's share scales as 1 / its time: 70% / 1.25 = 56%, 70% / 0.95 = 74%.
        self.assertTrue(body[0].endswith("| 115 GFLOP/s | 70% | 56–74% | 1.32 ‡ |"), body[0])
        self.assertTrue(body[1].endswith("| 3640 GFLOP/s | 50% | 49–50% | 1.02 |"), body[1])
        self.assertTrue(body[2].endswith("| 114.6 GB/s | 40% | - | - |"), body[2])

    def test_labels_go_to_each_familys_best_and_worst_bf16_or_f32_point(self):
        w = 1536 * 576 * 2.0

        def matvec(case, kernel, share):
            return row(case, "fast", [kernel], w / (share * READ_BW * 1e9) * 1e6, w, w)

        rows = [matvec("decode.qkv.m1.bf16", "matvec_fast_bf16_m1", 0.5),
                matvec("decode.o_proj.m1.bf16", "matvec_add_bf16_m1", 0.3),
                matvec("decode.down_proj.m1.f32", "matvec_add_f32_m1", 0.7),
                matvec("decode.qkv.m1.q8_0", "matvec_fast_q8_0_m1", 0.9),  # the best, but Q8_0 is never labelled
                good_rows()[1],  # alone in its family: its best and its worst
                embedding_row(0.4)]
        status, err, _, plot, d = self.run_main(rows)
        self.assertEqual(status, 0, err)
        self.assertEqual([(c.args[4], c.args[5]) for c in plot.call_args_list],
                         [("light", os.path.join(d, "roofline.png")), ("dark", os.path.join(d, "roofline-dark.png"))])
        points, bw, fma, mma, _, _, run_meta = plot.call_args.args
        self.assertEqual((bw, fma, mma, run_meta["commit"]), (READ_BW, FMA, MMA, "0" * 40))
        labels = {p["row"]["case"]: (p.get("label"), p.get("label_dy")) for p in points}
        self.assertEqual(labels, {  # the embedding row, with no FLOPs, has no place on a FLOP/byte axis
            "decode.down_proj.m1.f32": ("decode down_proj m1 f32 (70%)", 4),
            "decode.o_proj.m1.bf16": ("decode o_proj m1 bf16 (30%)", -10),
            "decode.qkv.m1.bf16": (None, None),
            "decode.qkv.m1.q8_0": (None, None),
            "prefill.qkv.m512.bf16": ("prefill qkv m512 bf16 (50%)", -10),
        })

    def test_a_run_of_bandwidth_rows_only_draws_no_plot(self):
        status, err, table, plot, _ = self.run_main([embedding_row(0.4)])
        self.assertEqual(status, 0, err)
        plot.assert_not_called()  # it would have no point to scale its axes by
        self.assertIn("`prefill.embedding.m512.f32`", table)

    def test_a_refused_run_lists_every_violation_and_writes_nothing(self):
        unrotated = good_rows()[0]
        unrotated["rotation_bytes"] = None  # not recorded: no better than too short
        status, err, table, plot, d = self.run_main([unrotated, good_rows()[1], embedding_row(1.5)])
        self.assertEqual(status, 1)
        self.assertIn("REFUSING: 2 row(s)", err)
        self.assertIn("kernel.decode.qkv.m1.bf16.fast: rotation None bytes < 192000000", err)
        self.assertIn("kernel.prefill.embedding.m512.f32.fast (embedding_fast_f32): 171.9 GB/s is 150% of its roof "
                      "114.6 GB/s", err)
        self.assertIsNone(table)
        plot.assert_not_called()
        self.assertEqual(sorted(os.listdir(d)), ["ceilings.jsonl", "kernels.jsonl"])

    def test_cpu_rows_are_checked_only_against_a_measured_cpu_ceiling(self):
        w = 1536 * 576 * 2.0
        slow = row("decode.swiglu.m1.bf16", "cpu", [], w / (0.8 * CPU_BW * 1e9) * 1e6, w, w)
        status, err, table, _, _ = self.run_main(good_rows() + [slow])
        self.assertEqual(status, 0, err)
        self.assertNotIn("WARNING", err)
        self.assertNotIn("decode.swiglu", table)  # the table, like the plot, is the GPU's
        fast = row("decode.swiglu.m1.bf16", "cpu", [], w / (1.5 * CPU_BW * 1e9) * 1e6, w, w)
        status, err, _, _, _ = self.run_main(good_rows() + [fast], cpu_ceiling=False)
        self.assertEqual(status, 0, err)
        self.assertIn("WARNING: no ceiling.cpu.read_bw; CPU rows were not checked", err)


if __name__ == "__main__":
    unittest.main()
