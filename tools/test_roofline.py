#!/usr/bin/env python3
"""Tests of tools/roofline.py on small synthetic results.

    python3 tools/test_roofline.py            # tests tools/roofline.py
    ROOFLINE_PY=old/roofline.py python3 ...   # the same tests on another copy

Each test writes a ceilings file and a kernels file the way mm_ceilings and
mm_bench_kernels print them, runs roofline.py on them, and checks what it
did: how it classified a point, whether it refused, what it warned about.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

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


class RooflineTest(unittest.TestCase):
    def run_roofline(self, rows, kernels_meta=None, ceilings_meta=None, cpu_ceiling=True):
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
        return subprocess.run([sys.executable, SCRIPT, "--ceilings", c_path, "--kernels", k_path, "--out-dir", d,
                               "--table", os.path.join(d, "roofline.md")], capture_output=True, text=True)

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


if __name__ == "__main__":
    unittest.main()
