#!/usr/bin/env python3
"""
bench/prefetch_study.py -- why decode waits on DRAM latency, and how deep prefetch has to go to stop it.

The workload is one Gemma-4-26B-A4B expert projection (K=2816 -> N=704, INT4W g32), the GEMM that dominates decode:
7,744 steps, each loading a 64 B activation row, a 128 B packed weight tile and (every other step) a 64 B scale row.

Two prefetch schemes (toolchain/tvm_backend.py, see STEP_TAG_BASE):
  per-operand tags (before)   A, B and scales each take a dependency tag -> at most 4 steps in flight (depth <= 4)
  step tags (default, 10)     loads complete in issue order on the one DMA engine, so one tag covers a step ->
                              up to 12 steps in flight, with packed SRAM slots. No ISA change.

Little's law gives the depth needed: a step's loads take (DRAM latency + transfer) to land, and a step computes in
about max(16, DMA cycles per step) cycles, so about (latency + transfer) / step_time + 1 steps must be in flight.

  A. depth x DRAM latency, batch 1        -> cycles, and the two floors (array busy, DMA busy)
  B. batch 1..16 at the best depth that fits in SRAM

All numbers are rtv_sim's cycle model. Run from the repo root:
    .venv-tvm/bin/python bench/prefetch_study.py [--out bench/data/prefetch_study.json]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import matmul_sweep  # noqa: E402

STEPS = (matmul_sweep.K // 16) * (matmul_sweep.N // 16)


def run(M, scheme, depth, lat):
    """rtv_sim stats for the expert GEMM. scheme 'operand' = default loop, 'step' = step-tagged."""
    os.environ["RTV_INT4W_PREFETCH_DEPTH"] = str(depth if scheme == "step" else 0)
    try:
        return matmul_sweep.stats(M, depth, M, {"dram_latency_cycles": lat}, np.random.default_rng(0))
    finally:
        os.environ.pop("RTV_INT4W_PREFETCH_DEPTH", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "bench", "data", "prefetch_study.json"))
    a = ap.parse_args()
    rows = []

    print(f"## A. Prefetch depth x DRAM latency (one expert GEMM, batch 1, {STEPS:,} steps, 16 B/cycle)\n")
    print("| DRAM latency | scheme | depth | cycles | cycles/step | load-wait | vs before (operand, depth 3) |")
    print("|---|---|---|---|---|---|---|")
    for lat in (60, 120, 240):
        configs = [("operand", d) for d in (2, 3, 4)] + [("step", d) for d in (2, 4, 6, 8, 10, 12)]
        for scheme, d in configs:
            s = run(1, scheme, d, lat)
            rows.append(dict(part="A", M=1, latency=lat, scheme=scheme, depth=d, **s))
        today = next(r["db"] for r in rows if r["part"] == "A" and r["latency"] == lat
                     and r["scheme"] == "operand" and r["depth"] == 3)
        for r in (r for r in rows if r["part"] == "A" and r["latency"] == lat):
            print(f"| {lat} | {r['scheme']} | {r['depth']} | {r['db']:,} | {r['db'] / STEPS:.1f} | "
                  f"{r['stall_load'] / r['db']:.0%} | {today / r['db']:.2f}x |")
        floor = next(r for r in rows if r["part"] == "A" and r["latency"] == lat)
        print(f"| {lat} | floors | | array {floor['pe_busy']:,} / DMA {floor['dma_busy']:,} | "
              f"{floor['pe_busy'] / STEPS:.1f} / {floor['dma_busy'] / STEPS:.1f} | | |")

    print("\n## B. Batch size at 120-cycle latency (step tags, deepest depth whose A slots fit in SRAM)\n")
    print("| rows | before (operand, depth 3) | step-tagged | depth used | speedup | cycles per token |")
    print("|---|---|---|---|---|---|")
    for m in (1, 2, 4, 8, 16):
        old = run(m, "operand", 3, 120)
        d = min(12, 4096 // (m * 64))
        new = run(m, "step", d, 120)
        rows += [dict(part="B", M=m, latency=120, scheme="operand", depth=3, **old),
                 dict(part="B", M=m, latency=120, scheme="step", depth=d, **new)]
        print(f"| {m} | {old['db']:,} | {new['db']:,} | {d} | {old['db'] / new['db']:.2f}x | {new['db'] / m:,.0f} |")

    json.dump(rows, open(a.out, "w"), indent=1)
    print(f"\nwrote {os.path.relpath(a.out, ROOT)}")


if __name__ == "__main__":
    main()
