#!/usr/bin/env python3
"""The results tables, generated from the benchmark output, never typed in.

Reads results/ceilings.jsonl and results/model.jsonl (the META and BENCH
lines mm_ceilings and mm_bench_model printed; tools/run_benchmarks.sh saves
them) and the checkpoint's config.json, and writes results/summary.md:

  * provenance: machine, both commits and their dirty flags, thermal state;
  * the measured ceilings;
  * CPU (minillm::Model) against GPU (GpuModel) tok/s for every model row,
    each engine's median over runs with its lowest and highest run, and the
    GPU/CPU ratio: the median of the runs' own ratios (both engines of a run
    come from one process, their samples interleaved), with its range;
  * for GPU decode, the bytes a step must read (every weight matrix in its
    storage format, the F32 norms, the K/V cache rows attended to) per step,
    as GB/s and as a share of the measured DRAM read ceiling, both on wall
    clock and on GPU execution time; for GPU prefill, the pass's FLOPs over
    its GPU execution time, as TFLOP/s and as a share of its roof:
    min(MMA ceiling, FLOP/byte x DRAM ceiling), so a short prompt that is
    left of the ridge is judged against bandwidth;
  * a dagger on every row that some run measured at a thermal state other
    than nominal, and a WARNING for a run kept despite contention or built
    from a dirty tree;
  * if results/kernels.jsonl is there, a cross-check: one forward pass
    rebuilt from mm_bench_kernels' per-call times (each op GpuModel
    dispatches, times how often it dispatches it) against the GPU execution
    time mm_bench_model measured for that pass, and the same for the CPU
    (minillm::ops calls against minillm::Model's wall time), with a WARNING
    when the CPU's leaves 0.85-1.15;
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

    def prefill_bytes(self, dtype, n):
        """A prefill of n tokens: the weights once, the K and V rows it
        writes, n embedding rows, one row of logits."""
        kv = 2.0 * 4.0 * self.kv_row * n * self.layers
        return self.weight_bytes(dtype) + kv + n * dtype_bytes(dtype, self.hidden) + 4.0 * self.vocab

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
        # CPU ceilings are one row per thread count; GPU rows' "threads" is
        # the grid size (ceiling.gpu.fma_f32), not part of the name.
        cpu = r["name"].startswith("ceiling.cpu.") and "threads" in r
        ceil[r["name"] + (f".t{r['threads']}" if cpu else "")] = r
    bw = ceil["ceiling.gpu.read_bw"]["value"]
    mma = ceil["ceiling.gpu.mma_f32"]["value"]

    lines = ["# Results summary", "",
             "Generated by `tools/results_summary.py` from `results/ceilings.jsonl`, `results/kernels.jsonl` and "
             "`results/model.jsonl`; do not edit by hand.", ""]

    # ---- provenance --------------------------------------------------------
    lines += ["## Provenance", "", "| benchmark | runs | machine | GPU | macOS | commit | minillm | thermal state, each process (start → end) | "
              "samples with another process > 25% CPU, each process |",
              "| --- | ---: | --- | --- | --- | --- | --- | --- | --- |"]
    warnings = []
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
        seen = ", ".join((f"{m['unit']}: " if "unit" in m else "") + str(m.get("contended_samples", "?"))
                         + (f" ({m['contenders']})" if m.get("contenders") else "") for m in watch) or "not recorded"
        merges = [m for m in metas if m.get("program") == "merge_runs"]
        n_runs = merges[-1]["runs"] if merges else len(starts)
        for m in watch:
            if m.get("kept_contended") is True or ("kept_contended" not in m and m.get("contended_samples", 0) >= 3):
                warnings.append(f"WARNING: {name} run {m.get('run', '?')} ({m.get('unit', name)}) was kept although "
                                f"another process was busy in {m.get('contended_samples')} watcher samples "
                                f"({m.get('contenders', '')}).")
            elif "quiet_gate" in m and m["quiet_gate"] is not True:
                warnings.append(f"WARNING: {name} run {m.get('run', '?')} ({m.get('unit', name)}) skipped the quiet gate.")
            elif m.get("gate_thermal") is False:
                warnings.append(f"WARNING: {name} run {m.get('run', '?')} ({m.get('unit', name)}) ran without the "
                                "gate's thermal check; it may have started warm.")
        if dirty or mdirty:
            warnings.append(f"WARNING: {name} was built from a dirty tree; do not quote it.")
        lines.append(f"| {name} | {n_runs} | {start.get('machine', '?')}, {start.get('cpu', '?')} | "
                     f"{start.get('gpu', '?')}, {start.get('gpu_cores', '?')} cores | {start.get('macos', '?')} | "
                     f"`{str(start.get('commit', '?'))[:10]}`{dirty} | `{str(start.get('minillm_commit', '?'))[:10]}`{mdirty} | "
                     f"{thermal} | {seen} |")
    lines += [""] + [w + "  " for w in warnings] + (["" ] if warnings else [])
    for w in warnings:
        print("results_summary.py: " + w, file=sys.stderr)
    lines += ["Every tok/s below is the median over the runs of each run's median (`tools/merge_runs.py`); "
              "\"runs\" columns give the lowest and highest run median. GPU / CPU is the median of the runs' own "
              "ratios (each run measures both engines in one process, samples interleaved), with its range, so it "
              "need not equal the quotient of the two medians beside it. † marks a row that some run measured at a "
              "thermal state other than nominal; ? a row with no thermal state recorded (output older than the "
              "per-row `thermal_state`: see each process's end state above).", ""]

    # ---- ceilings ----------------------------------------------------------
    lines += ["## Measured ceilings (`mm_ceilings`)", "", "| ceiling | median | min | max | runs |",
              "| --- | ---: | ---: | ---: | --- |"]
    order = ["ceiling.gpu.read_bw", "ceiling.gpu.copy_bw", "ceiling.gpu.write_bw", "ceiling.gpu.fma_f32",
             "ceiling.gpu.mma_f32", "gpu.dispatch_overhead", "gpu.commit_wait_latency"]
    order += sorted((k for k in ceil if k.startswith("ceiling.cpu.")), key=lambda k: (k.rsplit(".t", 1)[0],
                                                                                      int(k.rsplit(".t", 1)[1])))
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

    def run_ratios(c, g):
        """GPU/CPU of each run that has both rows (one process measured both)."""
        return [gv / cv for gv, cv in zip(g.get("run_values", [g["value"]]), c.get("run_values", [c["value"]]))
                if gv is not None and cv]

    def ratio_text(c, g):
        rs = run_ratios(c, g)
        med = statistics.median(rs) if rs else g["value"] / c["value"]
        rng = f" ({min(rs):.2f}–{max(rs):.2f})" if len(rs) > 1 else ""
        return f"{med:.2f}x{rng}"

    def warm(*rows):
        """' †' if any run of any of these rows ended above nominal, ' ?' if
        none of them recorded a thermal state, '' if all were nominal."""
        states = []
        for r in rows:
            if r is not None:
                states += [st for st in (r.get("run_thermal_states") or [r.get("thermal_state")]) if st is not None]
        if not states:
            return " ?"
        return " †" if any(st != "nominal" for st in states) else ""

    for dtype in ("bf16", "q8_0", "f32"):
        wb = model.weight_bytes(dtype) / 1e6
        lines += [f"## {dtype.upper()} (weights read per step: {wb:.1f} MB)", ""]
        # prefill
        pre = sorted({r["name"] for r in m_rows if r["name"].startswith(f"model.prefill.{dtype}.")},
                     key=lambda s: int(s.rsplit(".n", 1)[1]))
        if pre:
            lines += ["Prefill (one `forward()` over an n-token prompt; tok/s = n / wall time, median of samples). "
                      "Roof: min(MMA ceiling, the pass's FLOP/byte × the DRAM ceiling), bytes = weights once, "
                      "the K/V rows written, the embedding rows and the logits; GPU execution time:", "",
                      "| n | CPU tok/s | CPU runs | GPU tok/s | GPU runs | GPU / CPU (runs) | GPU exec ms | FLOP/byte | "
                      "GPU TFLOP/s | share of roof |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for name in pre:
                c, g = pair(name)
                n = int(name.rsplit(".n", 1)[1])
                flops = model.prefill_flops(n)
                ai = flops / model.prefill_bytes(dtype, n)
                tf = flops / (g["gpu_exec_ms"] * 1e-3) / 1e12
                roof, kind = (mma, "MMA") if mma <= ai * bw else (ai * bw, "DRAM")
                cpu, cpu_runs = (fmt(c["value"]), run_range(c, 0)) if c else ("-", "-")  # --no-cpu output
                ratio = ratio_text(c, g) if c else "-"
                lines.append(f"| {n} | {cpu} | {cpu_runs} | {fmt(g['value'])} | {run_range(g, 0)} | "
                             f"{ratio}{warm(c, g)} | {g['gpu_exec_ms']:.2f} | {ai:.1f} | {tf:.2f} | "
                             f"{100 * tf * 1e3 / roof:.0f}% of {kind} |")
            lines.append("")
        dec = [r["name"] for r in m_rows if r["engine"] == "gpu" and r["name"].startswith(f"model.decode.{dtype}.")]
        dec = sorted(set(dec), key=lambda s: (int(s.split(".ctx")[1].split(".")[0]), int(s.rsplit(".b", 1)[1])))
        if dec:
            lines += ["Decode (greedy steps after a prefill of `ctx` tokens; B sequences per step; tok/s counts every "
                      "sequence's token; the CPU at B > 1 is B `minillm::Model`s stepped round-robin):", "",
                      "| ctx | B | CPU tok/s | CPU runs | GPU tok/s | GPU runs | GPU / CPU (runs) | GPU exec ms / step | "
                      "GPU GB/s, wall (algorithmic) | share of DRAM roof, wall | share of DRAM roof, GPU exec |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for name in dec:
                c, g = pair(name)
                ctx = int(name.split(".ctx")[1].split(".")[0])
                b = int(name.rsplit(".b", 1)[1])
                steps = g["tokens"] / b
                keys = ctx + (steps + 1) / 2.0  # step i attends to ctx + i + 1 positions
                step_s = b / g["value"]  # wall seconds per step
                step_bytes = model.decode_bytes(dtype, b, keys)
                gbps = step_bytes / step_s / 1e9
                exec_share = step_bytes / (g["gpu_exec_ms_per_step"] * 1e-3) / 1e9 / bw
                cpu = fmt(c["value"]) if c else "-"
                ratio = (ratio_text(c, g) if c else "-") + warm(c, g)
                lines.append(f"| {ctx} | {b} | {cpu} | {run_range(c, 0) if c else '-'} | {fmt(g['value'])} | {run_range(g, 0)} | "
                             f"{ratio} | {g['gpu_exec_ms_per_step']:.3f} | {gbps:.1f} | {100 * gbps / bw:.0f}% | "
                             f"{100 * exec_share:.0f}% |")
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
                  "embedding + final rmsnorm + lm_head (µs) | sum × 30 layers (ms) | measured GPU ms | sum / measured | "
                  "CPU op sum (ms) | CPU wall (ms) | CPU wall / op sum |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        cpu_checks = []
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
                cgot = pass_parts(kc, "cpu", regime, m, attn, dtype)
                c = by.get((model_row, "cpu"))
                cpu_cols = "- | - | -"
                if cgot is not None and c is not None:
                    wall_ms = (m if regime == "prefill" else 1) / c["value"] * 1e3
                    q = wall_ms / cgot[3]
                    cpu_cols = f"{cgot[3]:.2f} | {wall_ms:.2f}{warm(c)} | {q:.2f}"
                    if not 0.85 <= q <= 1.15:
                        cpu_checks.append(f"WARNING: the CPU engine's {label} pass ({dtype}) took {q:.2f}x the sum of "
                                          f"its ops; outside 0.85-1.15, so its tok/s is not explained by its ops.")
                lines.append(f"| {label} | {dtype} | {per} (layer {layer:.1f}) | {tl} | {total_ms:.2f} | "
                             f"{g[field]:.2f}{warm(g)} | {total_ms / g[field]:.2f} | {cpu_cols} |")
        lines.append("")
        for w in cpu_checks:
            lines += [w + "  "]
            print("results_summary.py: " + w, file=sys.stderr)
        if cpu_checks:
            lines.append("")

        # ---- one decode step, where the time goes ---------------------------
        cpu_bw = sorted((k for k in ceil if k.startswith("ceiling.cpu.read_bw.t")), key=lambda k: int(k.rsplit(".t", 1)[1]))
        cpu_note = ""
        if cpu_bw:
            top = ceil[cpu_bw[-1]]
            cpu_note = (f" (the CPU's, {top['threads']} threads reading, is {top['value']:.1f} GB/s, "
                        f"{100 * (top['value'] / bw - 1):+.0f}%)")
        lines += ["## One decode step (context 128, batch 1), where the time goes", "",
                  "Milliseconds per step. Roof: the step's algorithmic bytes (weights once, the K/V rows attended "
                  "to, one embedding row) at the GPU's measured DRAM read ceiling" + cpu_note + ". Op sum: the pass rebuilt from `mm_bench_kernels` as above, from its `fast` rows (GPU) "
                  "or its `cpu` rows (`minillm::ops`, which run each op as that row's `cpu_ops` field says, not "
                  "exactly as `minillm::Model` sequences them). GPU exec: the command buffer's GPU time. Wall: "
                  "1 / tok/s, as `mm_bench_model` measured it, each step's host argmax over the logits included for "
                  "both engines; for the GPU it adds recording, commit and the wait.", "",
                  "| dtype | roof | GPU op sum | GPU exec | GPU wall | CPU op sum | CPU wall | GPU / CPU (wall, runs) |",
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
                         f"{1e3 / g['value']:.2f} | {cs[3]:.2f} | {1e3 / c['value']:.2f} | {ratio_text(c, g)}{warm(c, g)} |")
        lines.append("")

    lines += ["Decode GB/s use wall-clock tok/s (what a user sees: recording, commit and wait included), and its "
              "share of the roof is given on GPU execution time too; prefill TFLOP/s use GPU execution time. Bytes and FLOPs are algorithmic minimums computed "
              "from `config.json` (tools/results_summary.py, class Model).", ""]

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"results_summary.py: wrote {out_path}")


if __name__ == "__main__":
    main()
