#!/usr/bin/env python3
"""
bench/roofline.py -- where the chip's programs sit against its compute and memory-bandwidth ceilings.

For each program, rtv_sim reports useful MACs, DRAM bytes moved, and cycles. That gives:
  arithmetic intensity  = MACs / DRAM bytes            (x axis)
  achieved throughput   = MACs / cycle                 (y axis)
  roof                  = min(P*P, intensity * B/cycle) (the best any schedule could do at that intensity)
"% of roof" is achieved / roof. The breakdown columns say what the rest of the time went to (from the same report).

Programs:
  expert GEMM, batch M   one Gemma-4-26B-A4B expert projection (K=2816 -> N=704, INT4W g32), M live rows (1..16)
  tiny Gemma-4 decode    the random tiny Gemma-4 fixture, prompt + 4 decoded tokens, all programs summed
  Gemma-4-26B A / B      the real model's decode programs (attention side / experts), from
                         bench/data/gemma_moe_metrics.json if bench/gemma_moe_metrics.py has been run

All numbers are the simulator's cycle model (src/simulator.cpp), not silicon. Run from the repo root:
    .venv-tvm/bin/python bench/roofline.py [--out bench/data/roofline.json] [--png bench/data/roofline.png]
"""
import argparse
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "toolchain"))
sys.path.insert(0, os.path.join(ROOT, "bench"))
HAL = os.path.join(ROOT, "toolchain", "hal_config.json")
SIM = os.path.join(ROOT, "build", "rtv_sim")
METRICS = os.path.join(ROOT, "bench", "data", "gemma_moe_metrics.json")
SUM_KEYS = ("db", "serial", "macs", "ld_bytes", "st_bytes", "pe_busy", "vec_busy", "dma_busy",
            "stall_load", "stall_store", "stall_drain")


def expert_gemm_points():
    import matmul_sweep
    return [(f"expert GEMM, batch {m}", "expert GEMM", matmul_sweep.stats(m, 3, m, {}, np.random.default_rng(0)))
            for m in (1, 2, 4, 8, 16)]


def tiny_gemma4_point():
    import generate
    import gemma4_model
    runs, orig = [], generate._SimSession._cmd

    def cmd(self, line):
        r = orig(self, line)
        if line.startswith("RUN"):
            runs.append({k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", r)})
        return r

    generate._SimSession._cmd = cmd
    try:
        fx = os.path.join(ROOT, "toolchain", "rtv_tvm", "fixtures")
        ref = json.load(open(os.path.join(fx, "gemma4_tiny_hf_reference.json")))
        gemma4_model.generate_gemma4(os.path.join(fx, "gemma4_tiny_model"), ref["prompt"], 4, SIM, HAL)
    finally:
        generate._SimSession._cmd = orig
    return ("tiny Gemma-4 decode", "tiny Gemma-4", {k: sum(r[k] for r in runs) for k in SUM_KEYS})


def real_gemma_points():
    if not os.path.exists(METRICS):
        return []
    progs = json.load(open(METRICS))["reuse"]["steps"][-1]["programs"]
    if "macs" not in progs[0]:
        print(f"note: {os.path.relpath(METRICS, ROOT)} predates the timing breakdown; re-run bench/gemma_moe_metrics.py",
              file=sys.stderr)
        return []
    out = []
    for kind, what in (("A", "Gemma-4-26B A: attention + dense MLP + router"), ("B", "Gemma-4-26B B: 8 experts")):
        ps = [p for p in progs if p["kind"] == kind]
        out.append((what, "Gemma-4-26B (real)", {k: sum(p[k] for p in ps) for k in SUM_KEYS}))
    return out


def analyse(points, P, bpc):
    rows = []
    for name, group, s in points:
        nbytes = s["ld_bytes"] + s["st_bytes"]
        ai = s["macs"] / nbytes
        ach = s["macs"] / s["db"]
        roof = min(P * P, ai * bpc)
        frac = {f"{k}_frac": s[k] / s["db"] for k in ("pe_busy", "dma_busy", "stall_load", "stall_drain", "vec_busy")}
        rows.append(dict(name=name, group=group, intensity=ai, achieved=ach, roof=roof, pct_of_roof=100 * ach / roof,
                         bound="compute" if ai * bpc >= P * P else "bandwidth", **frac, **s))
    return rows


def plot(rows, P, bpc, clock, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    style = {"expert GEMM": ("#257de0", "o"), "tiny Gemma-4": ("#f47230", "s"), "Gemma-4-26B (real)": ("#00b894", "D")}
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    xs = np.logspace(-2, 3, 400)
    ax.plot(xs, np.minimum(P * P, xs * bpc), color=ink2, lw=2, zorder=1)
    ridge = P * P / bpc
    ax.annotate(f"compute roof: {P * P} MAC/cycle ({P}x{P} array)", (ridge * 1.3, P * P), xytext=(0, 6),
                textcoords="offset points", color=ink2, fontsize=8.5)
    ax.annotate(f"DRAM roof: {bpc} B/cycle ({bpc * clock:g} GB/s at {clock:g} GHz)", (ridge / 10, ridge / 10 * bpc),
                xytext=(-6, 8), textcoords="offset points", ha="right", color=ink2, fontsize=8.5)

    for group, (color, marker) in style.items():
        g = [r for r in rows if r["group"] == group]
        if not g:
            continue
        x, y = [r["intensity"] for r in g], [r["achieved"] for r in g]
        if len(g) > 1:
            ax.plot(x, y, color=color, lw=2, zorder=2)
        ax.scatter(x, y, s=64, color=color, marker=marker, edgecolors="white", linewidths=2, zorder=3, label=group)
    # Selective direct labels: the ends of the batch sweep and each whole-model point.
    for r in rows:
        if r["group"] == "expert GEMM" and not r["name"].endswith(("batch 1", "batch 16")):
            continue
        label = r["name"].replace("expert GEMM, ", "").replace("Gemma-4-26B ", "26B ").split(":")[0]
        ax.annotate(f"{label}  ({r['pct_of_roof']:.0f}% of roof)", (r["intensity"], r["achieved"]), xytext=(8, -4),
                    textcoords="offset points", color=ink, fontsize=8.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e3)
    ax.set_ylim(0.1, P * P * 2.5)
    ax.set_xlabel("arithmetic intensity (MACs per DRAM byte)", color=ink)
    ax.set_ylabel("achieved MACs per cycle", color=ink)
    ax.set_title("rtv_accel roofline (simulated cycles)", color=ink, loc="left", fontsize=12)
    ax.grid(True, which="major", color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(ink2)
    ax.tick_params(colors=ink2)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "data", "roofline.json"))
    ap.add_argument("--png", default=os.path.join(ROOT, "bench", "data", "roofline.png"))
    a = ap.parse_args()
    hal = json.load(open(HAL))
    P = hal["pe_array_dim"]
    bpc = hal.get("dram_bytes_per_cycle", hal["bus_width_bits"] // 8)
    clock = hal.get("clock_ghz", 1.0)

    rows = analyse(expert_gemm_points() + [tiny_gemma4_point()] + real_gemma_points(), P, bpc)
    print(f"Chip: {P}x{P} PE array ({P * P} MAC/cycle), {bpc} B/cycle DRAM, {hal['dram_latency_cycles']}-cycle latency, "
          f"{clock:g} GHz. Ridge point {P * P / bpc:g} MAC/byte.\n")
    print("| program | MAC/byte | MAC/cycle | % of roof | PE busy | DMA busy | load-wait stall | vector busy |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['name']} | {r['intensity']:.2f} | {r['achieved']:.2f} | {r['pct_of_roof']:.1f}% | "
              f"{r['pe_busy_frac']:.0%} | {r['dma_busy_frac']:.0%} | {r['stall_load_frac']:.0%} | {r['vec_busy_frac']:.0%} |")
    json.dump(dict(hal=dict(pe_array_dim=P, dram_bytes_per_cycle=bpc, clock_ghz=clock), rows=rows),
              open(a.out, "w"), indent=1)
    plot(rows, P, bpc, clock, a.png)
    print(f"\nwrote {os.path.relpath(a.out, ROOT)}, {os.path.relpath(a.png, ROOT)}")


if __name__ == "__main__":
    main()
