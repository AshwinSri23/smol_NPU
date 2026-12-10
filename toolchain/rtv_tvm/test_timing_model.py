#!/usr/bin/env python3
"""
test_timing_model.py -- rtv_sim's cycle model, checked against counts worked out by hand.

The default HAL (toolchain/hal_config.json): 16x16 PE array, 16-lane vector path, one DMA engine at 16 B/cycle,
120-cycle DRAM latency. The rules being pinned down (see the timing model comment in src/simulator.cpp):

  COMPUTE_GEMM   occupancy max(M, K) (K = weight preload, double-buffered); results land min(M, K) + N - 2 later
  LOAD_TILE      non-blocking; done at max(now, dma_free) + bytes/16 + 120
  STORE_TILE     posted: the core waits for its DMA slot and bytes/16 of transfer, not the 120-cycle write latency
  EXEC_ALU       M x ceil(N / 16);  REDUCE adds log2(16) = 4;  SCALAR_ALU adds 4
  SRAM readers   (STORE / vector ops) first wait for the systolic array to drain

Each case is a tiny hand-written program on an all-zero DRAM, so only the timing matters.

Run with the TVM venv:  .venv-tvm/bin/python toolchain/rtv_tvm/test_timing_model.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))

from rtv_isa import ActivationMode, DType, Opcode, encode, to_bytes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(_HERE))
SIM = os.path.join(ROOT, "build", "rtv_sim")
HAL = os.path.join(ROOT, "toolchain", "hal_config.json")
FP32 = int(DType.FP32)
C_SLOT0 = 0x0800          # SRAM address of COMPUTE_GEMM output slot 0


def gemm(m, n=16, k=16, acc=False):
    return dict(opcode=Opcode.COMPUTE_GEMM, sram_addr=0x0000, stride=0x0400, dim_m=m, dim_n=n, dim_k=k,
                accumulate=acc, c_slot=0, dtype=FP32)


def load(dep, rows=16, row_bytes=64, sram=0x2000):
    return dict(opcode=Opcode.LOAD_TILE, dep_id=dep, dram_addr=0x10000, sram_addr=sram, dim_m=rows,
                dim_n=row_bytes, stride=row_bytes, dtype=FP32)


def store(rows=16, row_bytes=64):
    return dict(opcode=Opcode.STORE_TILE, dram_addr=0x20000, sram_addr=C_SLOT0, dim_m=rows, dim_n=row_bytes,
                stride=row_bytes, dtype=FP32)


def run(instrs, hal_over=None):
    """Run a program; return the serve-style key=value numbers (instrs, serial, db, macs, stalls...)."""
    with tempfile.TemporaryDirectory(prefix="rtv_timing_") as wd:
        prog, img, hal = (os.path.join(wd, f) for f in ("p.bin", "d.img", "hal.json"))
        open(prog, "wb").write(b"".join(to_bytes(encode(**i)) for i in instrs))
        open(img, "wb").write(bytes(1 << 20))
        cfg = json.load(open(HAL))
        cfg.update(hal_over or {})
        json.dump(cfg, open(hal, "w"))
        r = subprocess.run([SIM, "--serve", hal, "4"], input=f"WRITE 0 {img}\nRUN {prog}\nQUIT\n",
                           capture_output=True, text=True)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith(("OK instrs", "ERR"))), r.stdout + r.stderr)
    if not line.startswith("OK"):
        raise RuntimeError(line)
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}


def expect(got, **want):
    bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
    return (not bad), ("" if not bad else ", ".join(f"{k}: got {g}, want {w}" for k, (g, w) in bad.items()))


def case_full_tile_gemm():
    # occupancy 16, drain 16 + 16 - 2 = 30 -> results land at 46. 4096 MACs.
    return expect(run([gemm(16)]), db=46, serial=46, pe_busy=16, macs=4096)


def case_one_row_gemm_is_preload_bound():
    # M=1: occupancy max(1, 16) = 16 (the weight tile still takes 16 cycles to shift in), drain 1 + 16 - 2 = 15.
    # A one-row GEMM occupies the array as long as a full one but does 1/16 of the work.
    return expect(run([gemm(1)]), db=31, pe_busy=16, macs=256)


def case_back_to_back_gemms_hide_drain():
    # Four accumulating GEMMs: issue 4 x 16 = 64, only the last drain (30) shows -> 94. Serial pays every drain.
    prog = [gemm(16, acc=i > 0) for i in range(4)]
    return expect(run(prog), db=94, serial=4 * 46, pe_busy=64, stall_drain=0)


def case_store_waits_for_drain_not_write_latency():
    # GEMM done at 46; the store waits 30 for the drain, transfers 1024 B in 64 cycles (core free at 110) and lands
    # in DRAM 120 later, at 230. Serial: 46 + 120 + 64.
    return expect(run([gemm(16), store()]), db=230, serial=230, stall_drain=30, stall_store=64, st_bytes=1024)


def case_posted_store_overlaps_compute():
    # Store first (core free at 64, lands at 184), then a GEMM (64 + 16 = 80, results at 110). The program ends when
    # the store lands: 184. A blocking store would have ended at 184 + 16 + 30 = 230.
    return expect(run([store(), gemm(16)]), db=184)


def case_load_overlaps_compute():
    # Load 1 KB (done at 64 + 120 = 184), four GEMMs meanwhile (64 cycles), then wait for the load: 120 cycles of stall.
    prog = [load(8)] + [gemm(16, acc=i > 0) for i in range(4)] + [dict(opcode=Opcode.WAIT_SYNC, dep_id=8)]
    return expect(run(prog), db=184, stall_load=120, ld_bytes=1024, dma_busy=64)


def case_dma_engine_is_shared():
    # Two 1 KB loads queue on one engine: the second starts at 64 and lands at 64 + 64 + 120 = 248.
    prog = [load(8), load(9, sram=0x2400), dict(opcode=Opcode.WAIT_SYNC, dep_id=9)]
    return expect(run(prog), db=248, dma_busy=128)


def case_vector_ops():
    alu = dict(opcode=Opcode.EXEC_ALU, sram_addr=0x2000, dim_m=16, dim_n=16, activation=int(ActivationMode.RELU),
               dtype=FP32)
    red = dict(opcode=Opcode.REDUCE, sram_addr=0x3000, stride=0x2000, dim_m=16, dim_n=16, dtype=FP32)
    sca = dict(opcode=Opcode.SCALAR_ALU, sram_addr=0x3000, stride=0x2000, dim_m=16, dim_n=16,
               activation=int(ActivationMode.SCALAR_ADD), dtype=FP32)
    ok1, m1 = expect(run([alu]), db=16, vec_busy=16)          # 16 rows x 1 cycle
    ok2, m2 = expect(run([red]), db=20)                       # + log2(16) adder tree
    ok3, m3 = expect(run([sca]), db=20)                       # + 4 scalar latency
    ok4, m4 = expect(run([alu], {"vector_lanes": 4}), db=64)  # 16 rows x ceil(16 / 4)
    ok5, m5 = expect(run([gemm(16), alu]), db=46 + 16, stall_drain=30)
    return ok1 and ok2 and ok3 and ok4 and ok5, "; ".join(m for m in (m1, m2, m3, m4, m5) if m)


def case_standalone_report():
    # The non-serve report prints the same numbers plus a MAC utilisation line.
    with tempfile.TemporaryDirectory(prefix="rtv_timing_") as wd:
        prog = os.path.join(wd, "p.bin")
        open(prog, "wb").write(b"".join(to_bytes(encode(**gemm(16, acc=i > 0))) for i in range(4)))
        r = subprocess.run([SIM, prog, HAL, "2"], capture_output=True, text=True)
    m = re.search(r"MAC utilisation ([\d.]+)%", r.stdout)
    if not m:
        return False, "no MAC utilisation line:\n" + r.stdout[-600:]
    want = 100.0 * 4 * 4096 / (94 * 256)
    return abs(float(m.group(1)) - want) < 0.01, f"utilisation {m.group(1)}% (want {want:.2f}%)"


def main():
    cases = [(n[5:], f) for n, f in globals().items() if n.startswith("case_")]
    n = 0
    for name, fn in cases:
        try:
            ok, msg = fn()
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"{type(e).__name__}: {e}"
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  -- {msg}" if msg else ""))
        n += ok
    print(f"\n{n}/{len(cases)} passed")
    return 0 if n == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
