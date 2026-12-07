#!/usr/bin/env python3
"""Tests tools/merge_runs.py on synthetic runs: python3 tools/test_merge_runs.py"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.environ.get("MERGE_RUNS_PY", os.path.join(os.path.dirname(os.path.abspath(__file__)), "merge_runs.py"))
META = {"program": "mm_bench_kernels", "machine": "Mac16,12", "commit": "abc", "dirty": False,
        "minillm_commit": "def", "minillm_dirty": False, "build_type": "Release"}


def load_module():
    spec = importlib.util.spec_from_file_location("merge_runs_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def merged_metas(path):
    with open(path) as f:
        return [json.loads(l[5:]) for l in f if l.startswith("META ")]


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
            metas = merged_metas(out)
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

    def test_an_even_number_of_runs_takes_the_lower_middle_run(self):
        with tempfile.TemporaryDirectory() as d:
            values = (4.0, 1.0, 3.0, 2.0)
            paths = [run_file(d, i, [{"name": "k", "impl": "fast", "value": v, "gbps": 100.0 / v}])
                     for i, v in enumerate(values, 1)]
            p, (r,) = merge(d, paths)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual((r["value"], r["gbps"]), (2.0, 50.0))
            self.assertEqual((r["min"], r["max"]), (1.0, 4.0))  # rows without min / max: their values
            self.assertEqual(r["run_values"], list(values))
            self.assertNotIn("run_thermal_states", r)

    def test_a_row_missing_from_some_runs_is_merged_from_the_others(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, 1, [row("a", 1.0, 1, 1), row("b", 5.0, 5, 5)]),
                     run_file(d, 2, [row("a", 2.0, 2, 2)]),
                     run_file(d, 3, [row("c", 9.0, 9, 9), row("b", 3.0, 3, 3), row("a", 3.0, 3, 3)])]
            p, rows = merge(d, paths)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual([r["name"] for r in rows], ["a", "b", "c"])  # the first run's order, then the rest
            a, b, c = rows
            self.assertEqual((a["value"], a["runs"]), (2.0, 3))
            self.assertEqual((b["value"], b["runs"], b["run_values"]), (3.0, 2, [5.0, None, 3.0]))
            self.assertEqual((c["value"], c["runs"], c["run_values"]), (9.0, 1, [None, None, 9.0]))
            self.assertEqual(merged_metas(os.path.join(d, "merged.jsonl"))[-1]["rows_missing_from_some_run"], 2)
            self.assertIn("(2 rows missing from some run)", p.stderr)

    def test_rows_of_one_name_on_different_engines_stay_apart(self):
        # mm_bench_model prints model.* rows once per engine, with the same
        # name; here the engine is all that tells them apart.
        with tempfile.TemporaryDirectory() as d:
            rows = [{"name": "model.decode.bf16", "engine": "cpu", "value": 90.0},
                    {"name": "model.decode.bf16", "engine": "gpu", "value": 140.0}]
            p, merged = merge(d, [run_file(d, i, rows) for i in (1, 2, 3)])
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual([(r["engine"], r["value"], r["runs"]) for r in merged], [("cpu", 90.0, 3), ("gpu", 140.0, 3)])

    def test_a_row_without_a_value_is_kept_once_as_the_first_run_printed_it(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, i, [{"name": "config", "impl": "fast", "tile": t}, row("k", 1.0, 1, 1)])
                     for i, t in ((1, 64), (2, 32), (3, 32))]
            p, rows = merge(d, paths)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(rows[0], {"name": "config", "impl": "fast", "tile": 64})  # nothing to rank: no runs fields
            self.assertEqual(rows[1]["runs"], 3)

    def test_a_run_without_provenance_is_refused(self):
        # A run that died before its META line cannot be shown to repeat the others.
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, 1, [row("k", 1.0, 1, 1)]), os.path.join(d, "run2.out")]
            with open(paths[1], "w") as f:
                f.write("BENCH " + json.dumps(row("k", 1.0, 1, 1)) + "\n")
            p, _ = merge(d, paths)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("refusing to merge", p.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "merged.jsonl")))

    def test_the_merged_meta_lists_the_runs_kept_contended(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [run_file(d, i, [row("k", 1.0, 1, 1)]) for i in (1, 2, 3)]
            with open(paths[2], "a") as f:
                f.write('META {"program":"run_benchmarks","run":3,"contended_samples":4,"kept_contended":true}\n')
            p, _ = merge(d, paths, "--allow-contended")
            self.assertEqual(p.returncode, 0, p.stderr)
            last = merged_metas(os.path.join(d, "merged.jsonl"))[-1]
            self.assertEqual((last["program"], last["kept_contended"], last["sources"]), ("merge_runs", [paths[2]], paths))

    def test_usage_without_a_run_to_merge(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "merged.jsonl")
            for args in ([out], ["--allow-contended", out]):
                p = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("usage: merge_runs.py", p.stderr)
            self.assertFalse(os.path.exists(out))

    def test_only_a_run_benchmarks_meta_says_a_run_was_contended(self):
        contended = load_module().contended
        rb = {"program": "run_benchmarks", "run": 1}
        self.assertFalse(contended([]))
        self.assertTrue(contended([dict(rb, contended_samples=0, kept_contended=True)]))
        # The watcher's verdict, when the run has one, outweighs its sample count.
        self.assertFalse(contended([dict(rb, contended_samples=7, kept_contended=False)]))
        # Older output: 3 samples or more.
        self.assertFalse(contended([dict(rb, contended_samples=2)]))
        self.assertTrue(contended([dict(rb, contended_samples=3)]))
        # Another program's META is not the watcher's, nor is a merged file's list of kept runs.
        self.assertFalse(contended([{"program": "mm_bench_kernels", "contended_samples": 9, "kept_contended": True},
                                    {"program": "merge_runs", "kept_contended": ["run2.out"]}]))


if __name__ == "__main__":
    unittest.main()
