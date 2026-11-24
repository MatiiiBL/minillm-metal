#!/usr/bin/env python3
"""Roofline of the GPU kernels against the M4's *measured* ceilings.

Reads the BENCH lines that mm_ceilings and mm_bench_kernels print (saved in
results/), and writes:

  docs/roofline.png, docs/roofline-dark.png   the plot, light and dark
  results/roofline.md                         every fast kernel: arithmetic
                                              intensity, achieved GB/s and
                                              GFLOP/s, its roof and the share
                                              of it reached

The roof of a kernel is min(measured DRAM read bandwidth x intensity, the
compute ceiling for its instruction mix): the SIMD-group MMA ceiling for the
MMA matmul, the FMA ceiling for everything else. Intensity is algorithmic
(FLOPs / minimum bytes: every input read once, every output written once), as
mm_bench_kernels computes it.

Usage: tools/roofline.py [--ceilings results/ceilings.jsonl]
                         [--kernels results/kernels.jsonl] [--out-dir docs]
"""

import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
    ("matvec", "matmul, decode (matvec, m <= 8)", "o"),
    ("mma", "matmul, prefill (SIMD-group MMA)", "s"),
    ("attention", "attention", "^"),
    ("other", "rmsnorm, rope, silu_mul, add", "D"),
]


def read_bench(path):
    rows = []
    meta = []
    with open(path) as f:
        for line in f:
            if line.startswith("BENCH "):
                rows.append(json.loads(line[6:]))
            elif line.startswith("META "):
                meta.append(json.loads(line[5:]))
    return rows, meta


def family(row):
    op = row["op"]
    if op == "matmul":
        return "matvec" if row["m"] <= 8 else "mma"
    if op == "attention":
        return "attention"
    return "other"


def ceilings(rows):
    by = {r["name"]: r["value"] for r in rows}
    need = ["ceiling.gpu.read_bw", "ceiling.gpu.fma_f32", "ceiling.gpu.mma_f32"]
    missing = [n for n in need if n not in by]
    if missing:
        sys.exit(f"roofline.py: ceilings file lacks {missing}")
    return by["ceiling.gpu.read_bw"], by["ceiling.gpu.fma_f32"], by["ceiling.gpu.mma_f32"]


def roof(fam, ai, bw, fma, mma):
    peak = mma if fam == "mma" else fma
    return min(bw * ai, peak)


def short(row):
    """A compact label: 'decode gate_up bf16' etc."""
    parts = row["name"].split(".")  # kernel.<regime>.<op>.<shape...>
    regime = parts[1]
    rest = parts[3:]
    return " ".join([regime] + rest + [row["dtype"]])


def plot(points, bw, fma, mma, theme, path, meta):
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

    # Roofs: the bandwidth slope up to each compute ceiling.
    for peak, name in ((mma, "SIMD-group MMA (fp32)"), (fma, "FMA (fp32)")):
        knee = peak / bw
        ax.plot([x_lo, knee], [bw * x_lo, peak], color=t["ink2"], lw=1.5, zorder=1)
        ax.plot([knee, x_hi], [peak, peak], color=t["ink2"], lw=1.5, zorder=1,
                linestyle="-" if peak == mma else "--")
        ax.annotate(f"{name}: {peak / 1000:.2f} TFLOP/s measured", (x_hi, peak), xytext=(-4, 4),
                    textcoords="offset points", ha="right", va="bottom", color=t["ink2"], fontsize=8.5)
    slope_x = x_lo * 3
    ax.annotate(f"DRAM read: {bw:.0f} GB/s measured", (slope_x, bw * slope_x), xytext=(6, -2),
                textcoords="offset points", rotation=0, ha="left", va="top", color=t["ink2"], fontsize=8.5)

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
            ax.annotate(p["label"], (p["ai"], p["gflops"]), xytext=(6, -3), textcoords="offset points",
                        fontsize=7.5, color=t["ink"], zorder=4)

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
           f"macOS {m.get('macos', '?')}, commit {m.get('commit', '?')[:10]}, release build")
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
    bw, fma, mma = ceilings(c_rows)
    meta = next((m for m in k_meta if "machine" in m), {})
    for m in (c_meta[0] if c_meta else {}), meta:
        if m.get("dirty"):
            print(f"roofline.py: WARNING: {m.get('program')} ran from a dirty tree", file=sys.stderr)

    points = []
    for r in k_rows:
        if r.get("impl") != "fast" or r["flops"] <= 0:
            continue
        ai = r["flops"] / r["bytes"]
        fam = family(r)
        p = {"row": r, "ai": ai, "gflops": r["gflops"], "gbps": r["gbps"], "family": fam,
             "roof": roof(fam, ai, bw, fma, mma)}
        p["share"] = p["gflops"] / p["roof"]
        points.append(p)

    # Label the most and least efficient point of each family, plus the LM head.
    for key, _, _ in FAMILIES:
        fam = [p for p in points if p["family"] == key and p["row"]["dtype"] in ("bf16", "f32")]
        if fam:
            for p in (max(fam, key=lambda q: q["share"]), min(fam, key=lambda q: q["share"])):
                p["label"] = f"{short(p['row'])} ({100 * p['share']:.0f}%)"

    os.makedirs(args.out_dir, exist_ok=True)
    plot(points, bw, fma, mma, "light", os.path.join(args.out_dir, "roofline.png"), meta)
    plot(points, bw, fma, mma, "dark", os.path.join(args.out_dir, "roofline-dark.png"), meta)

    lines = [
        "| kernel | dtype | FLOP/byte | µs | GB/s | GFLOP/s | roof GFLOP/s | share of roof |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in sorted(points, key=lambda q: (q["family"], q["row"]["name"], q["row"]["dtype"])):
        r = p["row"]
        lines.append(f"| `{r['name'][len('kernel.'):]}` | {r['dtype']} | {p['ai']:.2f} | {r['value']:.1f} | "
                     f"{r['gbps']:.1f} | {r['gflops']:.1f} | {p['roof']:.0f} | {100 * p['share']:.0f}% |")
    os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
    with open(args.table, "w") as f:
        f.write(f"Ceilings (measured): DRAM read {bw:.1f} GB/s, FMA {fma:.0f} GFLOP/s, "
                f"SIMD-group MMA {mma:.0f} GFLOP/s.\n\n")
        f.write("\n".join(lines) + "\n")
    print(f"roofline.py: {len(points)} kernels; wrote {args.out_dir}/roofline.png, roofline-dark.png, {args.table}")


if __name__ == "__main__":
    main()
