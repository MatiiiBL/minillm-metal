#!/usr/bin/env python3
"""Tests tools/merge_runs.py on synthetic runs: python3 tools/test_merge_runs.py"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.environ.get("MERGE_RUNS_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "merge_runs.py"))
META = {"program": "mm_bench_kernels", "machine": "Mac16,12", "commit": "abc", "dirty": False,
        "minillm_commit": "def", "minillm_dirty": False, "build_type": "Release"}


def run_file(d, i, rows, meta=None):
    path = os.path.join(d, f"run{i}.out")
    with open(path, "w") as f:
        f.write("META " + json.dumps(meta or META) + "\n")
        f.write("a human-readable table line\n")
        for r in rows:
            f.write("BENCH " + json.dumps(r) + "\n")
        f.write('META {"program":"mm_bench_kernels","thermal_state_end":"nominal","throttled":false}\n')
    return path


def merge(d, paths, *flags):
    out = os.path.join(d, "merged.jsonl")
    p = subprocess.run([sys.executable, SCRIPT, *flags, out, *paths], capture_output=True, text=True)
    rows = []
    if p.returncode == 0:
        with open(out) as f:
            rows = [json.loads(l[6:]) for l in f if l.startswith("BENCH ")]
    return p, rows


def row(name, value, lo, hi, impl="fast", **kw):
    return {"name": name, "impl": impl, "value": value, "min": lo, "max": hi, "gbps": 100.0 / value, **kw}


class MergeRuns(unittest.TestCase):
    def test_median_run_row_whole_extremes_over_all(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, 1, [row("k", 12.0, 11.9, 12.5)]),
                     run_file(d, 2, [row("k", 19.0, 17.0, 21.0)]),
                     run_file(d, 3, [row("k", 12.3, 12.2, 30.0)])]
            p, rows = merge(d, paths)
            self.assertEqual(p.returncode, 0, p.stderr)
            (r,) = rows
            self.assertEqual(r["value"], 12.3)
            self.assertAlmostEqual(r["gbps"], 100.0 / 12.3)  # derived fields come from the same run
            self.assertEqual((r["min"], r["max"]), (11.9, 30.0))
            self.assertEqual(r["runs"], 3)
            self.assertEqual(r["run_values"], [12.0, 19.0, 12.3])

    def test_rows_keyed_by_impl_engine_and_threads(self):
        with tempfile.TemporaryDirectory() as d:
            rows = [row("k", 1.0, 1, 1, impl="fast"), row("k", 50.0, 50, 50, impl="naive"),
                    {"name": "c", "value": 70.0, "min": 70, "max": 70, "threads": 1},
                    {"name": "c", "value": 116.0, "min": 116, "max": 116, "threads": 10}]
            p, merged = merge(d, [run_file(d, i, rows) for i in (1, 2, 3)])
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(len(merged), 4)
            self.assertEqual(sorted(r["value"] for r in merged), [1.0, 50.0, 70.0, 116.0])

    def test_keeps_every_meta_line_and_adds_its_own(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, i, [row("k", 1.0, 1, 1)]) for i in (1, 2, 3)]
            out = os.path.join(d, "m.jsonl")
            subprocess.run([sys.executable, SCRIPT, out, *paths], check=True, capture_output=True)
            metas = [json.loads(l[5:]) for l in open(out) if l.startswith("META ")]
            self.assertEqual(len(metas), 7)
            self.assertEqual(metas[-1]["program"], "merge_runs")
            self.assertEqual(metas[-1]["runs"], 3)

    def test_refuses_runs_of_different_commits(self):
        with tempfile.TemporaryDirectory() as d:
            other = dict(META, commit="xyz")
            paths = [run_file(d, 1, [row("k", 1.0, 1, 1)]), run_file(d, 2, [row("k", 1.0, 1, 1)], other)]
            p, _ = merge(d, paths)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("commit", p.stderr)

    def test_refuses_mixing_a_dirty_run(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, 1, [row("k", 1.0, 1, 1)]), run_file(d, 2, [row("k", 1.0, 1, 1)], dict(META, dirty=True))]
            p, _ = merge(d, paths)
            self.assertNotEqual(p.returncode, 0)

    def test_refuses_a_run_kept_contended_unless_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, i, [row("k", 1.0, 1, 1)]) for i in (1, 2)]
            with open(paths[1], "a") as f:
                f.write('META {"program":"run_benchmarks","run":2,"contended_samples":7,"kept_contended":true}\n')
            p, _ = merge(d, paths)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("contention", p.stderr)
            p, rows = merge(d, paths, "--allow-contended")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(len(rows), 1)

    def test_old_output_with_3_contended_samples_counts_as_contended(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, i, [row("k", 1.0, 1, 1)]) for i in (1, 2)]
            with open(paths[0], "a") as f:
                f.write('META {"program":"run_benchmarks","run":1,"contended_samples":3}\n')
            with open(paths[1], "a") as f:
                f.write('META {"program":"run_benchmarks","run":2,"contended_samples":2,"kept_contended":false}\n')
            p, _ = merge(d, paths)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("run1.out", p.stderr)
            self.assertNotIn("run2.out", p.stderr)

    def test_keeps_each_runs_thermal_state(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, 1, [row("k", 2.0, 2, 2, thermal_state="nominal")]),
                     run_file(d, 2, [row("k", 1.0, 1, 1, thermal_state="fair")]),
                     run_file(d, 3, [row("k", 3.0, 3, 3, thermal_state="nominal")])]
            p, (r,) = merge(d, paths)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(r["run_thermal_states"], ["nominal", "fair", "nominal"])
            self.assertEqual(r["thermal_state"], "nominal")  # the median run's own


if __name__ == "__main__":
    unittest.main()
