#!/usr/bin/env python3
"""Roofline of the GPU kernels against the M4's *measured* ceilings.

Reads the BENCH lines that mm_ceilings and mm_bench_kernels print (saved in
results/), and writes:

  docs/roofline.png, docs/roofline-dark.png   the plot, light and dark
  results/roofline.md                         every fast kernel: arithmetic
                                              intensity, achieved GB/s and
                                              GFLOP/s, its roof and the share
                                              of it reached

Each point is classified by the kernels its row says it dispatched (the
"kernels" field, from the Batch's dispatch log), never by its shape. The roof
of a point is min(measured DRAM read bandwidth x intensity, compute ceiling):
the measured SIMD-group MMA ceiling if any of its kernels uses the matrix
units (its name contains "mma"), the measured FMA ceiling otherwise. A row with no FLOPs (the embedding
gather) is judged by bandwidth alone. Intensity is algorithmic (FLOPs /
minimum bytes: every input read once, every output written once), as
mm_bench_kernels computes it.

Refuses (exit status 1, nothing written) when a GPU row lands more than 3%
above its roof, a CPU row streams faster than the CPU's measured read
bandwidth, or a row rotated less than 192 MB: each means the accounting or
the cold-data rotation is wrong, and no plot should be drawn from it. Warns
when a run came from a dirty (or unknown) tree, this repo's or minillm's, or
ended with the machine throttling.

Usage: tools/roofline.py [--ceilings results/ceilings.jsonl]
                         [--kernels results/kernels.jsonl] [--out-dir docs]
                         [--table results/roofline.md]
"""

import argparse
import math
import json
import os
import sys

# Above the roof by more than this is not noise: the run is refused.
ROOF_TOLERANCE = 0.03
# mm_bench_kernels' cold rotation (kColdBytes in bench/kernels.cpp).
MIN_ROTATION_BYTES = 192e6
# Run medians further apart than this (max / min) mark a row as unstable in the table.
UNSTABLE = 1.15

# The validated reference palette (dataviz skill, references/palette.md):
# three categorical slots validate all-pairs in both modes; the fourth group
# folds into neutral ink and keeps its own marker shape.
THEMES = {
    "light": {
        "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7",
        "series": ["#2a78d6", "#eb6834", "#1baf7a"],
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835",
        "series": ["#3987e5", "#d95926", "#199e70"],
    },
}

FAMILIES = [
    # (key, legend label, marker)
    ("matvec", "matvec kernels (matvec_*)", "o"),
    ("mma", "SIMD-group MMA matmul (matmul_mma*)", "s"),
    ("attention", "attention (attention_*)", "^"),
    ("other", "rmsnorm, rope_store_kv", "D"),
]


def read_bench(path):
    rows = []
    meta = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            try:
                if line.startswith("BENCH "):
                    rows.append(json.loads(line[6:]))
                elif line.startswith("META "):
                    meta.append(json.loads(line[5:]))
            except json.JSONDecodeError as e:
                sys.exit(f"roofline.py: {path}:{n}: not valid JSON ({e})")
    return rows, meta


def family(row):
    """The kernel family of a GPU row, from the pipelines it dispatched."""
    kernels = row.get("kernels")
    if not kernels:
        sys.exit(f"roofline.py: {row['name']} names no kernels; it comes from an mm_bench_kernels older than "
                 "the dispatch log. Re-run the benchmark.")
    if any(k.startswith("matmul_mma") for k in kernels):
        return "mma"
    if any(k.startswith("matvec_") for k in kernels):
        return "matvec"
    if any(k.startswith("attention_") for k in kernels):
        return "attention"
    return "other"


def ceilings(rows):
    by = {}
    for r in rows:
        by[r["name"]] = max(by.get(r["name"], 0.0), r["value"])  # ceiling.cpu.read_bw: one row per thread count
    need = ["ceiling.gpu.read_bw", "ceiling.gpu.fma_f32", "ceiling.gpu.mma_f32"]
    missing = [n for n in need if n not in by]
    if missing:
        sys.exit(f"roofline.py: ceilings file lacks {missing}")
    return by["ceiling.gpu.read_bw"], by["ceiling.gpu.fma_f32"], by["ceiling.gpu.mma_f32"], by.get("ceiling.cpu.read_bw")


def judge(row, bw, fma, mma):
    """(family, intensity, roof, share). A row with no FLOPs is judged by
    bandwidth: roof in GB/s, share = GB/s / bandwidth."""
    fam = family(row)
    if row["flops"] <= 0:
        return fam, 0.0, bw, row["gbps"] / bw
    ai = row["flops"] / row["bytes"]
    peak = mma if uses_mma(row) else fma
    roof = min(bw * ai, peak)
    return fam, ai, roof, row["gflops"] / roof


def uses_mma(row):
    """Whether any kernel of the row runs on the SIMD-group matrix units
    (matmul_mma*, and any other kernel named *mma*): its compute roof is the
    measured MMA ceiling, every other kernel's the FMA ceiling."""
    return any("mma" in k for k in row["kernels"])


def provenance_warnings(metas):
    out = []
    for m in metas:
        prog = m.get("program", "?")
        for key, what in (("dirty", "this repo"), ("minillm_dirty", "minillm (the CPU baseline's source)")):
            if key not in m or m[key] is False:
                continue
            state = "a dirty tree" if m[key] is True else f"an unknown tree state ({m[key]!r})"
            out.append(f"{prog} was built with {what} in {state}: do not quote these numbers")
        state = m.get("thermal_state_end")
        if m.get("throttled") or state in ("serious", "critical"):
            out.append(f"{prog} ended with thermal state {state}: the machine was throttling; "
                       "do not quote these numbers")
    return out


def short(row):
    """A compact label: 'decode qkv m1 bf16'."""
    regime, op, *shape = row["case"].split(".")[:-1]
    return " ".join([regime, op] + shape + [row["dtype"]])


def plot(points, bw, fma, mma, theme, path, meta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=150)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = [p["ai"] for p in points]
    ys = [p["gflops"] for p in points]
    x_lo, x_hi = min(xs) / 2, max(max(xs) * 2, 2 * mma / bw)
    y_lo, y_hi = min(ys) / 3, mma * 2.5
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    import matplotlib.patheffects as pe

    halo = [pe.withStroke(linewidth=3, foreground=t["surface"])]  # text stays legible over markers and lines
    # Roofs: the bandwidth slope up to each compute ceiling. The two ceilings
    # are within 3% of each other, so the MMA label sits above its line and
    # the FMA label below its dashed one.
    for peak, name, above in ((mma, "SIMD-group MMA (fp32)", True), (fma, "FMA (fp32)", False)):
        knee = peak / bw
        ax.plot([x_lo, knee], [bw * x_lo, peak], color=t["ink2"], lw=1.5, zorder=1)
        ax.plot([knee, x_hi], [peak, peak], color=t["ink2"], lw=1.5, zorder=1,
                linestyle="-" if peak == mma else "--")
        ax.annotate(f"{name}: {peak / 1000:.2f} TFLOP/s measured", (x_hi, peak), xytext=(-4, 4 if above else -4),
                    textcoords="offset points", ha="right", va="bottom" if above else "top", color=t["ink2"],
                    fontsize=8.5, path_effects=halo, zorder=5)
    # The DRAM label runs along the slope, above it, near its left end.
    fig.canvas.draw()
    slope_x = x_lo * 1.6
    p0 = ax.transData.transform((slope_x, bw * slope_x))
    p1 = ax.transData.transform((slope_x * 10, bw * slope_x * 10))
    angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.annotate(f"DRAM read: {bw:.1f} GB/s measured", (slope_x, bw * slope_x), xytext=(0, 5),
                textcoords="offset points", rotation=angle, rotation_mode="anchor", ha="left", va="bottom",
                color=t["ink2"], fontsize=8.5, path_effects=halo, zorder=5)

    for i, (key, label, marker) in enumerate(FAMILIES):
        pts = [p for p in points if p["family"] == key]
        if not pts:
            continue
        color = t["series"][i] if i < 3 else t["muted"]
        ax.scatter([p["ai"] for p in pts], [p["gflops"] for p in pts], s=42, marker=marker,
                   color=color, edgecolors=t["surface"], linewidths=1.2, label=label, zorder=3)

    # Selective direct labels: the extremes of each family.
    for p in points:
        if p.get("label"):
            ax.annotate(p["label"], (p["ai"], p["gflops"]), xytext=(6, p.get("label_dy", -3)), textcoords="offset points",
                        fontsize=7.5, color=t["ink"], zorder=6, path_effects=halo)

    ax.set_xlabel("arithmetic intensity (FLOP / byte, algorithmic)", color=t["ink2"], fontsize=9.5)
    ax.set_ylabel("achieved GFLOP/s", color=t["ink2"], fontsize=9.5)
    ax.grid(True, which="major", color=t["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
    ax.tick_params(colors=t["muted"], labelsize=8.5, which="both")
    title = "minillm-metal kernels on the Apple M4 GPU, against measured ceilings"
    ax.set_title(title, color=t["ink"], fontsize=11, loc="left", pad=12)
    m = meta
    sub = (f"{m.get('machine', '?')} ({m.get('gpu', '?')}, {m.get('gpu_cores', '?')} GPU cores), "
           f"macOS {m.get('macos', '?')}, commit {str(m.get('commit', '?'))[:10]}, release build")
    fig.text(0.01, 0.01, sub, color=t["muted"], fontsize=7.5)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    for text in leg.get_texts():
        text.set_color(t["ink"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ceilings", default="results/ceilings.jsonl")
    ap.add_argument("--kernels", default="results/kernels.jsonl")
    ap.add_argument("--out-dir", default="docs")
    ap.add_argument("--table", default="results/roofline.md")
    args = ap.parse_args()

    c_rows, c_meta = read_bench(args.ceilings)
    k_rows, k_meta = read_bench(args.kernels)
    bw, fma, mma, cpu_bw = ceilings(c_rows)
    meta = next((m for m in k_meta if "machine" in m), {})
    for w in provenance_warnings(c_meta + k_meta):
        print(f"roofline.py: WARNING: {w}", file=sys.stderr)

    # Every row is checked, not only the plotted ones.
    violations = []
    points = []
    for r in k_rows:
        rot = r.get("rotation_bytes")
        if rot is None or rot < MIN_ROTATION_BYTES:
            violations.append(f"{r['name']}: rotation {rot} bytes < {MIN_ROTATION_BYTES:.0f}: its data may be "
                              "served from cache")
        if r.get("impl") == "cpu":
            if cpu_bw is not None and r["gbps"] > cpu_bw * (1 + ROOF_TOLERANCE):
                violations.append(f"{r['name']}: {r['gbps']:.1f} GB/s is above the CPU's measured read bandwidth "
                                  f"{cpu_bw:.1f} GB/s")
            continue
        fam, ai, roof, share = judge(r, bw, fma, mma)
        if share > 1 + ROOF_TOLERANCE:
            unit = "GB/s" if r["flops"] <= 0 else "GFLOP/s"
            got = r["gbps"] if r["flops"] <= 0 else r["gflops"]
            violations.append(f"{r['name']} ({' + '.join(r['kernels'])}): {got:.1f} {unit} is {100 * share:.0f}% "
                              f"of its roof {roof:.1f} {unit}")
        if r.get("impl") == "fast":
            points.append({"row": r, "ai": ai, "gflops": r["gflops"], "gbps": r["gbps"], "family": fam,
                           "roof": roof, "share": share})
    if cpu_bw is None:
        print("roofline.py: WARNING: no ceiling.cpu.read_bw; CPU rows were not checked", file=sys.stderr)
    if violations:
        print(f"roofline.py: REFUSING: {len(violations)} row(s) beyond what this machine can do; the byte or FLOP "
              "accounting, or the cold-data rotation, is wrong:", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        sys.exit(1)

    plotted = [p for p in points if p["ai"] > 0]
    # Label the most and least efficient BF16 or F32 point of each family
    # (Q8_0 rows, a third of the points, would crowd the labels).
    for key, _, _ in FAMILIES:
        fam = [p for p in plotted if p["family"] == key and p["row"]["dtype"] in ("bf16", "f32")]
        if fam:
            for p, dy in ((max(fam, key=lambda q: q["share"]), 4), (min(fam, key=lambda q: q["share"]), -10)):
                p["label"] = f"{short(p['row'])} ({100 * p['share']:.0f}%)"
                p["label_dy"] = dy  # best above its point, worst below, so labels of two families part

    os.makedirs(args.out_dir, exist_ok=True)
    if plotted:
        plot(plotted, bw, fma, mma, "light", os.path.join(args.out_dir, "roofline.png"), meta)
        plot(plotted, bw, fma, mma, "dark", os.path.join(args.out_dir, "roofline-dark.png"), meta)

    lines = [
        "| case | kernels | dtype | FLOP/byte | µs | GB/s | GFLOP/s | roof | share of roof | runs: share of roof | runs max / min |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in sorted(points, key=lambda q: (q["family"], q["row"]["case"])):
        r = p["row"]
        roof = f"{p['roof']:.1f} GB/s" if r["flops"] <= 0 else f"{p['roof']:.0f} GFLOP/s"
        runs = [v for v in r.get("run_values", []) if v]
        if len(runs) > 1:
            # The share scales as 1 / time: the run with the lowest time has the highest share.
            shares = sorted(100 * p["share"] * r["value"] / v for v in runs)
            spread = max(runs) / min(runs)
            run_share = f"{shares[0]:.0f}–{shares[-1]:.0f}%"
            run_spread = f"{spread:.2f}" + (" ‡" if spread > UNSTABLE else "")
        else:
            run_share, run_spread = "-", "-"
        lines.append(f"| `{r['case']}` | {' + '.join(f'`{k}`' for k in r['kernels'])} | {r['dtype']} | "
                     f"{p['ai']:.2f} | {r['value']:.1f} | {r['gbps']:.1f} | {r['gflops']:.1f} | {roof} | "
                     f"{100 * p['share']:.0f}% | {run_share} | {run_spread} |")
    os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
    with open(args.table, "w") as f:
        f.write(f"Ceilings (measured): DRAM read {bw:.1f} GB/s, FMA {fma:.0f} GFLOP/s, "
                f"SIMD-group MMA {mma:.0f} GFLOP/s. Roof: min(FLOP/byte × DRAM, peak), the peak being the MMA "
                "ceiling for rows that dispatch any kernel named `*mma*` (`matmul_mma*`, `attention_mma*`) and the "
                "FMA ceiling otherwise; rows with no FLOPs against the bandwidth. µs is the median over runs of each "
                "run's median; the last two columns give each run's share and the spread of the run medians. ‡: the "
                f"runs disagree by more than {UNSTABLE:.2f}x, so the row's share is not a property of the kernel "
                "alone (docs/benchmarks.md: placement between processes).\n\n")
        f.write("\n".join(lines) + "\n")
    print(f"roofline.py: {len(points)} kernels ({len(plotted)} plotted); wrote {args.out_dir}/roofline.png, "
          f"roofline-dark.png, {args.table}")


if __name__ == "__main__":
    main()
