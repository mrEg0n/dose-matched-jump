"""Phase 1 of the protocol (v4.1): calibration of the summit on every landscape, then the map.

Usage:
  python3 nk_map.py --pilot     # 2 landscapes per cell, pilot seeds, prints only structure and timing
  python3 nk_map.py             # the map: 200 landscapes per cell, 20 pairs, one launch

Two passes over the landscapes of each cell:
  1. calibration (sec. 6): 100 runs of S with s = 3 and reserved streams; h* = median of the best height evaluated
     within B; "single summit" if h* = 1; climb lengths L pooled per cell (median, sec. 4).
  2. map: every condition of the cell (sec. 4) with 20 pairs, same starts and streams across conditions.
Outputs: results/nk_map/cell_N{N}_K{K}.npz and results/nk_map/manifest.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nk  # noqa: E402

SEED0 = 20261119
BUDGET = {14: 1000, 18: 2000, 22: 4000, 26: 8000}
B4_CELLS = [(22, 4), (22, 6), (22, 8), (22, 10), (22, 12)]
B5_CELLS = [(14, 8), (18, 8), (22, 8), (26, 8), (14, 6), (22, 10), (26, 12)]      # series a, then b
CELLS = sorted(set(B4_CELLS + B5_CELLS), key=lambda c: (-c[0], c[1]))
T_TURNS = [1, 10, 25, 50, 100, 200, 400]
C_CLIMBS = [0.02, 0.2, 0.5, 1, 2, 4, 8]
M_GRID = [1, 2, 3, 4, 6, 8, 12, 16]
B_GRID = [1, 2, 3, 4, 6, 8, 12, 16]
S_GRID = [1, 2, 3, 4, 6, 8]
D0_GRID = [0, 1, 2, 3, 4, 6, 8, 11]
T_REF, S_REF = 50, 3
NPAIRS, NCAL = 20, 100


def seedseq(*k):
    return np.random.SeedSequence([SEED0, *k])


def base_of(*k):
    return int(seedseq(*k).generate_state(1, np.uint64)[0])


def t_ok(T, N):
    return T <= BUDGET[N] // 8          # at least 4 exchanges within B (sec. 4)


def triad(m, N):
    """C, V, M names for m axes (m = N: TP, V(N), M(N))."""
    if m == N:
        return ["TP", "V(N)", "M(N)"]
    return [f"C({m})", f"V({m})", f"M({m})"]


def plan(N, K, L):
    """List of (block, name, T, s). Doses' sources always precede the V/VR that replay them."""
    out, excluded = [], []
    ms = [m for m in M_GRID if m < N] + [N]
    out += [("base", "S", T_REF, S_REF), ("base", "S+", T_REF, S_REF)]
    out += [("base", f"G({d})", T_REF, S_REF) for d in D0_GRID if d <= N]
    if N == 22:
        for T in T_TURNS:
            if not t_ok(T, N):
                excluded.append(("B1", T)); continue
            for m in ms:
                out += [("B1", nm, T, S_REF) for nm in triad(m, N)]
        for b in B_GRID:
            out += [("B2", f"R({b})", T_REF, S_REF), ("B2", f"VR({b})", T_REF, S_REF)]
        for s in S_GRID:
            if s != S_REF:
                out += [("B3", "S", T_REF, s), ("B3", "C(3)", T_REF, s), ("B3", "V(3)", T_REF, s)]
        out += [("B6", nm, T_REF, S_REF) for nm in ("F-A0", "F-A", "F-C(3)", "F-V(3)", "F-TP")]
    if (N, K) in B5_CELLS:
        Ts = sorted({max(1, int(np.floor(c * L + 0.5))) for c in C_CLIMBS})     # rounding half up
        for T in Ts:
            if not t_ok(T, N):
                excluded.append(("B5", T)); continue
            for m in ms:
                out += [("B5", nm, T, S_REF) for nm in triad(m, N)]
    return out, excluded


def source_key(block, name, T, s, N):
    src = nk.spec(name, N)["source"]
    return None if src is None else (block, src, T, s)


def landscape(phase, N, K, li):
    return nk.make_landscape(N, K, np.random.default_rng(seedseq(phase, 1, N, K, li)))


def calibrate(args):
    phase, N, K, li = args
    B = BUDGET[N]
    F = landscape(phase, N, K, li)
    r = nk.run(F, N, "S", T_REF, S_REF, B, base_of(phase, 2, N, K, li), NCAL, cps=[B], hist=True)
    best = r["cp_best"][:, 0]
    h = float(np.median(best))
    return dict(N=N, K=K, li=li, h=h, single=bool(h >= 1.0), npoints=int((F >= h - 1e-12).sum()),
                p_cal=float((best >= h - 1e-12).mean()), hist=r["hist"])


def map_one(args):
    phase, N, K, li, h, conds, npairs = args
    t0 = time.time()
    B = BUDGET[N]
    F = landscape(phase, N, K, li)
    base = base_of(phase, 3, N, K, li)
    th, cps = [h, 1.0], [B // 2, B, 2 * B]
    nc = len(conds)
    thev = np.empty((nc, npairs, 2), np.int32); thturn = np.empty((nc, npairs, 2), np.int32)
    cpb = np.empty((nc, npairs, 3), np.float64); outp = np.empty((nc, npairs, nk.NOUT), np.float32)
    pm = np.zeros((nc, N + 1, len(nk.TGRID), 2), np.float32)
    doses = {}
    keys = [(b, nm, T, s) for b, nm, T, s in conds]
    needed = {source_key(*k, N) for k in keys} - {None}
    for i, (blk, nm, T, s) in enumerate(conds):
        sk = source_key(blk, nm, T, s, N)
        d6 = not nm.startswith("F-")
        r = nk.run(F, N, nm, T, s, B, base, npairs, th=th, cps=cps, d6=d6,
                   dose_in=doses[sk] if sk else None, want_dose=(blk, nm, T, s) in needed)
        if (blk, nm, T, s) in needed:
            doses[(blk, nm, T, s)] = r["dose"]
        thev[i], thturn[i], cpb[i] = r["th_ev"], r["th_turn"], r["cp_best"]
        outp[i] = r["out"]                         # per pair (integers below 2^24 are exact in float32)
        if d6:
            pm[i, :, :, 0], pm[i, :, :, 1] = r["pm_sum"], r["pm_cnt"]
    return dict(li=li, thev=thev, thturn=thturn, cpb=cpb, outp=outp, pm=pm, sec=time.time() - t0)


def check_structure(N, K, conds, rr, npairs):
    """Pilot only: structural checks, no success rates are printed."""
    B = BUDGET[N]
    ev = np.stack([r["outp"][:, :, nk.OUT_FIELDS.index("evals")] for r in rr])
    notreached = np.stack([r["outp"][:, :, nk.OUT_FIELDS.index("budget_not_reached")] for r in rr])
    main = np.array([not c[1].startswith("F-") for c in conds])
    assert np.all(ev[:, main] == 2 * B), (N, K, "main conditions must make exactly 2B evaluations")
    assert np.all(ev[:, ~main] >= 2 * B) and np.all(notreached == 0), (N, K, "variant must reach the budget")
    for r in rr:
        assert r["thev"].shape == (len(conds), npairs, 2) and np.all(np.isfinite(r["cpb"]))
        assert np.all(r["cpb"] >= 0) and np.all(np.diff(r["cpb"], axis=2) >= 0)
    blocks = {}
    for c in conds:
        blocks[c[0]] = blocks.get(c[0], 0) + 1
    print(f"  cell N={N} K={K}: structure ok, conditions per block {blocks}")


def save_cell(outdir, key, inf, rr, npairs, man):
    N, K = key
    cc, L, conds, excl = inf
    rr = sorted(rr, key=lambda r: r["li"])
    check_structure(N, K, conds, rr, npairs)
    np.savez_compressed(
        os.path.join(outdir, f"cell_N{N}_K{K}.npz"),
        cond_block=np.array([c[0] for c in conds]), cond_name=np.array([c[1] for c in conds]),
        cond_T=np.array([c[2] for c in conds]), cond_s=np.array([c[3] for c in conds]),
        h=np.array([c["h"] for c in cc]), single=np.array([c["single"] for c in cc]),
        npoints=np.array([c["npoints"] for c in cc]), p_cal=np.array([c["p_cal"] for c in cc]),
        climb_hist=sum(c["hist"] for c in cc), L=L, B=BUDGET[N], tgrid=np.array(nk.TGRID),
        out_fields=np.array(nk.OUT_FIELDS),
        thev=np.stack([r["thev"] for r in rr]), thturn=np.stack([r["thturn"] for r in rr]),
        cpb=np.stack([r["cpb"] for r in rr]), outp=np.stack([r["outp"] for r in rr]),
        pm=np.stack([r["pm"] for r in rr]))
    man["cells"][f"{N},{K}"] = dict(B=BUDGET[N], L=L, n_conditions=len(conds), excluded_T=excl,
                                     single_share=float(np.mean([c["single"] for c in cc])),
                                     cpu_seconds_per_landscape=round(float(np.mean([r["sec"] for r in rr])), 2),
                                     saved=time.strftime("%H:%M:%S"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    phase, nl, npairs = (9, 2, 4) if a.pilot else (1, 200, NPAIRS)
    outdir = os.path.join(HERE, "results", "nk_map_pilot" if a.pilot else "nk_map")
    mpath = os.path.join(outdir, "manifest.json")
    if not a.pilot and os.path.exists(mpath):
        sys.exit("a manifest of the map already exists (possibly from an interrupted launch): one launch only (sec. 12.5)")
    os.makedirs(outdir, exist_ok=True)
    man = dict(phase=phase, landscapes_per_cell=nl, pairs=npairs, started=time.strftime("%Y-%m-%d %H:%M:%S"),
               sha256={f: sha(os.path.join(HERE, f)) for f in ("core.c", "nk.py", "nk_map.py")}, cells={},
               status="running")
    json.dump(man, open(mpath, "w"), indent=1)
    t0 = time.time()
    with Pool(a.procs) as pool:
        cal = pool.map(calibrate, [(phase, N, K, li) for N, K in CELLS for li in range(nl)], chunksize=1)
        tcal = time.time() - t0
        info = {}
        for N, K in CELLS:
            cc = sorted([c for c in cal if (c["N"], c["K"]) == (N, K)], key=lambda c: c["li"])
            H = sum(c["hist"] for c in cc)
            L = int(np.searchsorted(np.cumsum(H), H.sum() / 2.0))      # median climb length (lower median)
            conds, excl = plan(N, K, L)
            info[(N, K)] = (cc, L, conds, excl)
        tasks = [(phase, N, K, c["li"], c["h"], info[(N, K)][2], npairs) for N, K in CELLS for c in info[(N, K)][0]]
        res = {}
        for r, task in zip(pool.imap(map_one, tasks, chunksize=1), tasks):
            key = (task[1], task[2])
            res.setdefault(key, []).append(r)
            if len(res[key]) == nl:                    # cell complete: check, save, free memory
                save_cell(outdir, key, info[key], res.pop(key), npairs, man)
                json.dump(man, open(mpath, "w"), indent=1)
    man.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds_calibration=round(tcal),
               seconds_total=round(time.time() - t0), status="complete")
    json.dump(man, open(mpath, "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "cells"}, indent=1))
    for k, v in man["cells"].items():
        print(k, v)


if __name__ == "__main__":
    main()
