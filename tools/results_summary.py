#!/usr/bin/env python3
"""The results tables, generated from the benchmark output, never typed in.

Reads results/ceilings.jsonl and results/model.jsonl (the META and BENCH
lines mm_ceilings and mm_bench_model printed; tools/run_benchmarks.sh saves
them) and the checkpoint's config.json, and writes results/summary.md:

  * provenance: machine, both commits and their dirty flags, thermal state;
  * the measured ceilings;
  * CPU (minillm::Model) against GPU (GpuModel) tok/s for every model row,
    with the GPU/CPU ratio;
  * for GPU decode, the bytes a step must read (every weight matrix in its
    storage format, the F32 norms, the K/V cache rows attended to) times the
    measured steps/s, as GB/s and as a share of the measured DRAM read
    ceiling; for GPU prefill, the pass's FLOPs over its GPU execution time,
    as TFLOP/s and as a share of the measured SIMD-group MMA ceiling;
  * if results/kernels.jsonl is there, a cross-check: one forward pass
    rebuilt from mm_bench_kernels' per-call times (each op GpuModel
    dispatches, times how often it dispatches it) against the GPU execution
    time mm_bench_model measured for that pass;
  * and, from the same per-call times, where one batch-1 decode step's time
    goes on each engine: the DRAM-roof minimum, the sum of the kernels (GPU)
    or of minillm::ops calls (CPU), the GPU's execution time, and wall clock.

Those two derived columns are algorithmic, like the kernel roofline: minimum
bytes (each weight read once per step) and 2 FLOPs per multiply-add.

Usage: tools/results_summary.py [--results results] [--config models/SmolLM2-135M/config.json]
"""

import argparse
import json
import os
import statistics
import sys


def read_jsonl(path):
    rows, metas = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("BENCH "):
                rows.append(json.loads(line[6:]))
            elif line.startswith("META "):
                metas.append(json.loads(line[5:]))
    return rows, metas


def dtype_bytes(dtype, elems):
    if dtype == "f32":
        return 4.0 * elems
    if dtype == "bf16":
        return 2.0 * elems
    if dtype == "q8_0":
        return 34.0 / 32.0 * elems  # one f16 scale per 32 int8 quants
    raise ValueError(dtype)


class Model:
    """SmolLM2-shaped Llama: the per-step bytes and the per-pass FLOPs."""

    def __init__(self, cfg):
        self.hidden = cfg["hidden_size"]
        self.layers = cfg["num_hidden_layers"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.head_dim = self.hidden // self.heads
        self.inter = cfg["intermediate_size"]
        self.vocab = cfg["vocab_size"]
        if not cfg.get("tie_word_embeddings", False):
            sys.exit("results_summary.py: only tied embeddings are modelled (SmolLM2)")
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        # q, k, v, o, gate, up, down: weight elements of one layer.
        self.layer_elems = self.hidden * (q + 2 * kv) + q * self.hidden + 3 * self.hidden * self.inter
        self.head_elems = self.vocab * self.hidden  # the tied LM head (= the embedding table)
        self.kv_row = kv  # floats of K (or V) per position and layer

    def weight_bytes(self, dtype):
        """Read once per step: every projection, the LM head, the norms, and
        one embedding row per sequence (counted by decode_bytes)."""
        norms = 4.0 * self.hidden * (2 * self.layers + 1)
        return dtype_bytes(dtype, self.layers * self.layer_elems + self.head_elems) + norms

    def decode_bytes(self, dtype, batch, keys):
        """One decode step of `batch` sequences, each attending to `keys`
        positions: the weights once, each sequence's K and V rows, its
        embedding row."""
        kv = 2.0 * 4.0 * self.kv_row * keys * self.layers * batch
        return self.weight_bytes(dtype) + kv + batch * dtype_bytes(dtype, self.hidden)

    def prefill_flops(self, n):
        """A prefill of n tokens from position 0: every projection for every
        token, q.k and p.v for every (token, earlier key) pair, the LM head
        for the last token only (what GpuModel and minillm::Model compute)."""
        proj = 2.0 * n * self.layers * self.layer_elems
        pairs = n * (n + 1) / 2.0
        attn = 4.0 * pairs * self.heads * self.head_dim * self.layers
        return proj + attn + 2.0 * self.head_elems


def fmt(v, digits=1):
    return f"{v:,.{digits}f}"


def run_range(r, digits=1):
    """'lo-hi' of the run medians of a merged row, or '-' for a single run."""
    v = [x for x in r.get("run_values", []) if x is not None]
    if len(v) < 2:
        return "-"
    return f"{min(v):,.{digits}f}–{max(v):,.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--config", default="models/SmolLM2-135M/config.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_path = args.out or os.path.join(args.results, "summary.md")

    c_rows, c_meta = read_jsonl(os.path.join(args.results, "ceilings.jsonl"))
    m_rows, m_meta = read_jsonl(os.path.join(args.results, "model.jsonl"))
    model = Model(json.load(open(args.config)))

    ceil = {}
    for r in c_rows:
        key = r["name"] + (f".t{r['threads']}" if "threads" in r else "")
        ceil[key] = r
    bw = ceil["ceiling.gpu.read_bw"]["value"]
    mma = ceil["ceiling.gpu.mma_f32"]["value"]

    lines = ["# Results summary", "",
             "Generated by `tools/results_summary.py` from `results/ceilings.jsonl` and "
             "`results/model.jsonl`; do not edit by hand.", ""]

    # ---- provenance --------------------------------------------------------
    lines += ["## Provenance", "", "| benchmark | runs | machine | GPU | macOS | commit | minillm | thermal state, each run (start → end) | "
              "samples with another process > 25% CPU, each run |",
              "| --- | ---: | --- | --- | --- | --- | --- | --- | --- |"]
    metas_by = [("mm_ceilings", c_meta), ("mm_bench_model", m_meta)]
    k_meta_path = os.path.join(args.results, "kernels.jsonl")
    if os.path.exists(k_meta_path):
        metas_by.insert(1, ("mm_bench_kernels", read_jsonl(k_meta_path)[1]))
    for name, metas in metas_by:
        starts = [m for m in metas if "machine" in m]
        ends = [m for m in metas if "thermal_state_end" in m]
        start = starts[0] if starts else {}
        dirty = " (dirty)" if any(m.get("dirty") not in (False, "false") for m in starts) else ""
        mdirty = " (dirty)" if any(m.get("minillm_dirty") not in (False, "false") for m in starts) else ""
        thermal = ", ".join(f"{a.get('thermal_state', '?')} → {b.get('thermal_state_end', '?')}"
                            for a, b in zip(starts, ends))
        watch = [m for m in metas if m.get("program") == "run_benchmarks"]
        seen = ", ".join(str(m.get("contended_samples", "?")) + (f" ({m['contenders']})" if m.get("contenders") else "")
                         for m in watch) or "not recorded"
        lines.append(f"| {name} | {len(starts)} | {start.get('machine', '?')}, {start.get('cpu', '?')} | "
                     f"{start.get('gpu', '?')}, {start.get('gpu_cores', '?')} cores | {start.get('macos', '?')} | "
                     f"`{str(start.get('commit', '?'))[:10]}`{dirty} | `{str(start.get('minillm_commit', '?'))[:10]}`{mdirty} | "
                     f"{thermal} | {seen} |")
    lines += ["", "Every value below is the median over the runs of each run's median (`tools/merge_runs.py`); "
              "\"runs\" columns give the lowest and highest run median.", ""]

    # ---- ceilings ----------------------------------------------------------
    lines += ["## Measured ceilings (`mm_ceilings`)", "", "| ceiling | median | min | max | runs |",
              "| --- | ---: | ---: | ---: | --- |"]
    order = ["ceiling.gpu.read_bw", "ceiling.gpu.copy_bw", "ceiling.gpu.write_bw", "ceiling.gpu.fma_f32",
             "ceiling.gpu.mma_f32", "gpu.dispatch_overhead", "gpu.commit_wait_latency"]
    order += sorted(k for k in ceil if k.startswith("ceiling.cpu."))
    for k in order:
        if k in ceil:
            r = ceil[k]
            lines.append(f"| `{k}` ({r['unit']}) | {fmt(r['value'], 2)} | {fmt(r['min'], 2)} | {fmt(r['max'], 2)} | "
                         f"{run_range(r, 2)} |")
    lines.append("")

    # ---- model -------------------------------------------------------------
    by = {}
    for r in m_rows:
        by[(r["name"], r["engine"])] = r

    def pair(name):
        return by.get((name, "cpu")), by.get((name, "gpu"))

    for dtype in ("bf16", "q8_0", "f32"):
        wb = model.weight_bytes(dtype) / 1e6
        lines += [f"## {dtype.upper()} (weights read per step: {wb:.1f} MB)", ""]
        # prefill
        pre = sorted({r["name"] for r in m_rows if r["name"].startswith(f"model.prefill.{dtype}.")},
                     key=lambda s: int(s.rsplit(".n", 1)[1]))
        if pre:
            lines += ["Prefill (one `forward()` over an n-token prompt; tok/s = n / wall time, median of samples):", "",
                      "| n | CPU tok/s | GPU tok/s | GPU runs | GPU / CPU | GPU exec ms | GPU TFLOP/s | share of MMA roof |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for name in pre:
                c, g = pair(name)
                n = int(name.rsplit(".n", 1)[1])
                tf = model.prefill_flops(n) / (g["gpu_exec_ms"] * 1e-3) / 1e12
                lines.append(f"| {n} | {fmt(c['value'])} | {fmt(g['value'])} | {run_range(g, 0)} | {g['value'] / c['value']:.2f}x | "
                             f"{g['gpu_exec_ms']:.2f} | {tf:.2f} | {100 * tf * 1e3 / mma:.0f}% |")
            lines.append("")
        dec = [r["name"] for r in m_rows if r["engine"] == "gpu" and r["name"].startswith(f"model.decode.{dtype}.")]
        dec = sorted(set(dec), key=lambda s: (int(s.split(".ctx")[1].split(".")[0]), int(s.rsplit(".b", 1)[1])))
        if dec:
            lines += ["Decode (greedy steps after a prefill of `ctx` tokens; B sequences per step; tok/s counts every "
                      "sequence's token; the CPU at B > 1 is B `minillm::Model`s stepped round-robin):", "",
                      "| ctx | B | CPU tok/s | GPU tok/s | GPU runs | GPU / CPU | GPU exec ms / step | GPU GB/s (algorithmic) | share of DRAM roof |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for name in dec:
                c, g = pair(name)
                ctx = int(name.split(".ctx")[1].split(".")[0])
                b = int(name.rsplit(".b", 1)[1])
                steps = g["tokens"] / b
                keys = ctx + (steps + 1) / 2.0  # step i attends to ctx + i + 1 positions
                step_s = b / g["value"]  # wall seconds per step
                gbps = model.decode_bytes(dtype, b, keys) / step_s / 1e9
                cpu = fmt(c["value"]) if c else "-"
                ratio = f"{g['value'] / c['value']:.2f}x" if c else "-"
                lines.append(f"| {ctx} | {b} | {cpu} | {fmt(g['value'])} | {run_range(g, 0)} | {ratio} | {g['gpu_exec_ms_per_step']:.3f} | "
                             f"{gbps:.1f} | {100 * gbps / bw:.0f}% |")
            lines.append("")
    # ---- one pass, kernel by kernel ----------------------------------------
    k_path = os.path.join(args.results, "kernels.jsonl")
    if os.path.exists(k_path):
        k_rows, _ = read_jsonl(k_path)
        kt = {r["name"]: r["value"] for r in k_rows if r.get("impl") == "fast"}
        kc = {r["name"]: r["value"] for r in k_rows if r.get("impl") == "cpu"}
        L = model.layers

        def pass_parts(times, impl, regime, m, attn, dtype):
            """The per-layer ops and the tail of one pass, µs per call, from
            mm_bench_kernels rows of one implementation; None if any is missing."""
            def t(op, dt=dtype):
                return times.get(f"kernel.{regime}.{op}.m{m}.{dt}.{impl}")
            parts = {"rmsnorm": t("rmsnorm", dt="f32"), "qkv": t("qkv"), "rope_store_kv": t("rope_store_kv", dt="f32"),
                     "attention": times.get(f"kernel.{attn}.f32.{impl}"), "o_proj": t("o_proj"), "swiglu": t("swiglu"),
                     "down_proj": t("down_proj")}
            tail = {"embedding": t("embedding"), "final rmsnorm": times.get(f"kernel.decode.rmsnorm.m1.f32.{impl}"),
                    "lm_head": times.get(f"kernel.decode.lm_head.m1.{dtype}.{impl}")}
            if None in parts.values() or None in tail.values():
                return None
            layer = 2 * parts["rmsnorm"] + sum(v for k2, v in parts.items() if k2 != "rmsnorm")
            return parts, tail, layer, (L * layer + sum(tail.values())) / 1e3
        lines += ["## One forward pass, kernel by kernel", "",
                  "Each op `GpuModel::forward_batch` dispatches, at `mm_bench_kernels`' median time per call "
                  "(cold: weights and activations from DRAM), times the number of dispatches, against the GPU "
                  "execution time `mm_bench_model` measured for the same pass (weights from DRAM, activations "
                  "partly cache-resident). Not counted: one `gather_rows` (a 576-float copy). Decode attention is "
                  "timed at context 128; the model's decode steps attend to 129-160 keys.", "",
                  "| pass | dtype | per layer: rmsnorm ×2, qkv, rope_store_kv, attention, o_proj, swiglu, down_proj (µs) | "
                  "embedding + final rmsnorm + lm_head (µs) | sum × 30 layers (ms) | measured GPU ms | sum / measured |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: |"]
        for dtype in ("bf16", "q8_0", "f32"):
            for label, regime, m, attn, model_row, field in (
                    ("decode, ctx 128", "decode", 1, "decode.attention.ctx128.n1", f"model.decode.{dtype}.ctx128.b1",
                     "gpu_exec_ms_per_step"),
                    ("prefill, n = 128", "prefill", 128, "prefill.attention.ctx128.n128", f"model.prefill.{dtype}.n128",
                     "gpu_exec_ms"),
                    ("prefill, n = 512", "prefill", 512, "prefill.attention.ctx512.n512", f"model.prefill.{dtype}.n512",
                     "gpu_exec_ms")):
                got = pass_parts(kt, "fast", regime, m, attn, dtype)
                g = by.get((model_row, "gpu"))
                if got is None or g is None:
                    continue
                parts, tail, layer, total_ms = got
                per = ", ".join(f"{parts[k2]:.1f}" for k2 in ("rmsnorm", "qkv", "rope_store_kv", "attention", "o_proj",
                                                              "swiglu", "down_proj"))
                tl = " + ".join(f"{v:.1f}" for v in tail.values())
                lines.append(f"| {label} | {dtype} | {per} (layer {layer:.1f}) | {tl} | {total_ms:.2f} | "
                             f"{g[field]:.2f} | {total_ms / g[field]:.2f} |")
        lines.append("")

        # ---- one decode step, where the time goes ---------------------------
        lines += ["## One decode step (context 128, batch 1), where the time goes", "",
                  "Milliseconds per step. Roof: the step's algorithmic bytes (weights once, the K/V rows attended "
                  "to, one embedding row) at the measured DRAM read ceiling, the fastest any engine on this memory "
                  "could go. Op sum: the pass rebuilt from `mm_bench_kernels` as above, from its `fast` rows (GPU) "
                  "or its `cpu` rows (`minillm::ops`, which run each op as that row's `cpu_ops` field says, not "
                  "exactly as `minillm::Model` sequences them). GPU exec: the command buffer's GPU time. Wall: "
                  "1 / tok/s, as `mm_bench_model` measured it; for the GPU it adds recording, commit, the wait and "
                  "reading the token back.", "",
                  "| dtype | roof | GPU op sum | GPU exec | GPU wall | CPU op sum | CPU wall | GPU / CPU (wall) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for dtype in ("bf16", "q8_0", "f32"):
            gs = pass_parts(kt, "fast", "decode", 1, "decode.attention.ctx128.n1", dtype)
            cs = pass_parts(kc, "cpu", "decode", 1, "decode.attention.ctx128.n1", dtype)
            c, g = pair(f"model.decode.{dtype}.ctx128.b1")
            if gs is None or cs is None or c is None or g is None:
                continue
            steps = g["tokens"]
            roof_ms = model.decode_bytes(dtype, 1, 128 + (steps + 1) / 2.0) / bw / 1e6
            lines.append(f"| {dtype} | {roof_ms:.2f} | {gs[3]:.2f} | {g['gpu_exec_ms_per_step']:.2f} | "
                         f"{1e3 / g['value']:.2f} | {cs[3]:.2f} | {1e3 / c['value']:.2f} | {g['value'] / c['value']:.2f}x |")
        lines.append("")

    lines += ["GPU GB/s and TFLOP/s use wall-clock tok/s for decode (what a user sees: recording, commit and wait "
              "included) and GPU execution time for prefill. Bytes and FLOPs are algorithmic minimums computed "
              "from `config.json` (tools/results_summary.py, class Model).", ""]

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"results_summary.py: wrote {out_path}")


if __name__ == "__main__":
    main()
