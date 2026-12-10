#!/usr/bin/env python3
"""
bench/scalesim_check.py -- rtv_sim's systolic-array timing cross-checked against SCALE-Sim.

SCALE-Sim (github.com/scalesim-project/SCALE-Sim, ISPASS 2020) is an independent cycle-level simulator of
systolic arrays. Its weight-stationary model runs one P x P weight tile ("fold") at a time:

    SCALE-Sim fold = P (shift the weights in) + M + K_t + N_t - 2 (stream M rows through, skew in, drain out)

with folds back to back and nothing overlapped. rtv_sim's COMPUTE_GEMM charges occupancy max(M, K) plus a drain of
min(M, K) + N - 2 -- the same M + K + N - 2 per tile -- and differs in two deliberate ways:
  1. weights are double-buffered (as in TPU v1), so the P-cycle weight shift is hidden behind the previous tile;
  2. consecutive tiles pipeline: the next one issues once the current one's rows are in, and only the last drain shows.

So the check is exact algebra, not a tolerance:
  (a) per-tile latency:  rtv serial (sum of occupancy + drain)  ==  SCALE-Sim  -  P x folds
  (b) the overlap:       rtv db  vs  SCALE-Sim, reported (and how much each design choice is worth).

Only the array is compared: SCALE-Sim has no vector unit or instruction stream, and its memory model differs from
rtv's single DMA engine, so these programs are GEMMs only (operands already in SRAM).

SCALE-Sim is an optional dependency, kept out of the repo's venvs:
    python3 -m venv ~/.venvs/scalesim && ~/.venvs/scalesim/bin/pip install scalesim
    ~/.venvs/scalesim/bin/python bench/scalesim_check.py
SCALE-Sim's memory model does not run under NumPy 2, so only its compute model (systolic_compute_ws) is used.
"""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "toolchain"))
from rtv_isa import DType, Opcode, encode, to_bytes  # noqa: E402

SIM = os.path.join(ROOT, "build", "rtv_sim")
HALS = {16: os.path.join(ROOT, "toolchain", "hal_config.json"), 8: os.path.join(ROOT, "toolchain", "hal_config_8x8.json")}


def scalesim_cycles(M, N, K, P):
    """Cycle of SCALE-Sim's last output write for an (M x K) @ (K x N) GEMM, WS dataflow, P x P array."""
    from scalesim.compute.systolic_compute_ws import systolic_compute_ws
    from scalesim.scale_config import scale_config

    cfg = scale_config()
    cfg.set_arr_dims(P, P)
    cfg.set_dataflow("ws")
    cfg.force_valid()
    ws = systolic_compute_ws()
    ws.set_params(config_obj=cfg, ifmap_op_mat=np.arange(M * K).reshape(M, K),
                  filter_op_mat=10**7 + np.arange(K * N).reshape(K, N),
                  ofmap_op_mat=2 * 10**7 + np.arange(M * N).reshape(M, N))
    with contextlib.redirect_stderr(io.StringIO()):  # tqdm progress bars
        _, _, ofmap = ws.get_demand_matrices()
    return int(np.nonzero((ofmap >= 0).any(axis=1))[0][-1]) + 1, ws.row_fold * ws.col_fold


def rtv_stats(M, N, K, P):
    """Run the same GEMM on rtv_sim as P x P tiles (k innermost, accumulating) and return its counters."""
    prog = [dict(opcode=Opcode.COMPUTE_GEMM, sram_addr=0x0000, stride=0x0400, dim_m=M, dim_n=P, dim_k=P,
                 accumulate=k > 0, c_slot=n % 4, dtype=int(DType.FP32))
            for n in range(N // P) for k in range(K // P)]
    with tempfile.TemporaryDirectory(prefix="rtv_scalesim_") as wd:
        path = os.path.join(wd, "p.bin")
        open(path, "wb").write(b"".join(to_bytes(encode(**i)) for i in prog))
        r = subprocess.run([SIM, "--serve", HALS[P], "4"], input=f"RUN {path}\nQUIT\n", capture_output=True, text=True)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith(("OK instrs", "ERR"))), r.stdout + r.stderr)
    if not line.startswith("OK"):
        raise RuntimeError(line)
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}


def main():
    shapes = [(P, m, n, k) for P in (16, 8) for m in (1, 2, 4, 8, 16)
              for n, k in ((P, P), (P, 4 * P), (4 * P, P), (4 * P, 4 * P))]
    shapes += [(16, m, 704, 2816) for m in (1, 4, 16)]  # one Gemma-4-26B-A4B expert projection
    rows, bad = [], 0
    for P, M, N, K in shapes:
        ss, folds = scalesim_cycles(M, N, K, P)
        rt = rtv_stats(M, N, K, P)
        exact = rt["serial"] == ss - P * folds
        bad += not exact
        rows.append(dict(P=P, M=M, N=N, K=K, folds=folds, scalesim=ss, rtv_serial=rt["serial"], rtv_db=rt["db"],
                         per_tile_match=exact, scalesim_over_rtv=ss / rt["db"]))

    print("| array | M x N x K | folds | SCALE-Sim | rtv serial + P x folds | rtv (overlapped) | SCALE-Sim / rtv |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        mark = "" if r["per_tile_match"] else "  **MISMATCH**"
        print(f"| {r['P']}x{r['P']} | {r['M']} x {r['N']} x {r['K']} | {r['folds']} | {r['scalesim']:,} | "
              f"{r['rtv_serial'] + r['P'] * r['folds']:,}{mark} | {r['rtv_db']:,} | {r['scalesim_over_rtv']:.2f}x |")
    print(f"\nPer-tile latency (M + K + N - 2) matches SCALE-Sim exactly on {len(rows) - bad}/{len(rows)} shapes "
          "once its exposed weight shift (P per fold) is added back.")
    out = os.path.join(ROOT, "bench", "data", "scalesim_check.json")
    json.dump(rows, open(out, "w"), indent=1)
    print(f"wrote {os.path.relpath(out, ROOT)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
