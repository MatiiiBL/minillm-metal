#!/usr/bin/env python3
"""Merges the output of several runs of one benchmark into one JSONL file.

  tools/merge_runs.py OUT.jsonl RUN1.out RUN2.out ...

Each run is a separate process: fresh allocations, fresh GPU state. Small
GPU kernels in particular can differ by tens of percent between runs while
their samples within a run agree to a few percent, so one run's median is
not a reproducible number; the median over runs is.

For every measurement (BENCH rows with the same name, implementation or
engine, and thread count) the merged row is the whole row of the run whose
value is the median (an odd number of runs; with an even number, the lower
of the two middle runs), so every field derived from the value (GB/s,
GFLOP/s, ...) stays consistent with it. Then:
  "min", "max"   the extremes over every sample of every run
  "runs"         the number of runs
  "run_values"   each run's median, in run order
META lines are kept, every run's, in order, followed by one
META {"program":"merge_runs",...} line. Runs whose provenance differs (commit,
dirty flag, machine) are refused: they are not repeats of one measurement.
"""

import json
import sys


def read(path):
    metas, rows = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("META "):
                metas.append(json.loads(line[5:]))
            elif line.startswith("BENCH "):
                rows.append(json.loads(line[6:]))
    return metas, rows


def key(row):
    return (row.get("name"), row.get("impl"), row.get("engine"), row.get("threads"))


PROVENANCE = ("program", "machine", "commit", "dirty", "minillm_commit", "minillm_dirty", "build_type")


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: merge_runs.py OUT.jsonl RUN1.out [RUN2.out ...]")
    out_path, paths = sys.argv[1], sys.argv[2:]
    runs = [read(p) for p in paths]

    starts = [next((m for m in metas if "machine" in m), {}) for metas, _ in runs]
    for field in PROVENANCE:
        values = {json.dumps(s.get(field)) for s in starts}
        if len(values) > 1:
            sys.exit(f"merge_runs.py: the runs differ in {field}: {sorted(values)}; refusing to merge")

    order = []  # keys in the first run's order, then any only later runs have
    by_key = {}
    for i, (_, rows) in enumerate(runs):
        for row in rows:
            k = key(row)
            if k not in by_key:
                by_key[k] = [None] * len(runs)
                order.append(k)
            by_key[k][i] = row

    lines = []
    for metas, _ in runs:
        lines += ["META " + json.dumps(m, separators=(",", ":")) for m in metas]
    missing = 0
    for k in order:
        present = [r for r in by_key[k] if r is not None]
        if len(present) < len(runs):
            missing += 1
        if "value" not in present[0]:
            lines += ["BENCH " + json.dumps(r, separators=(",", ":")) for r in present[:1]]
            continue
        ranked = sorted(present, key=lambda r: r["value"])
        merged = dict(ranked[(len(ranked) - 1) // 2])
        merged["min"] = min(r.get("min", r["value"]) for r in present)
        merged["max"] = max(r.get("max", r["value"]) for r in present)
        merged["runs"] = len(present)
        merged["run_values"] = [r["value"] if r is not None else None for r in by_key[k]]
        lines.append("BENCH " + json.dumps(merged, separators=(",", ":")))
    lines.append("META " + json.dumps({"program": "merge_runs", "runs": len(runs), "sources": paths,
                                        "rows_missing_from_some_run": missing}, separators=(",", ":")))
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"merge_runs.py: {len(order)} rows from {len(runs)} runs -> {out_path}"
          + (f" ({missing} rows missing from some run)" if missing else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
