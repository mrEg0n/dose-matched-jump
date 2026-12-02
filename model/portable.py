"""Exploration (19 Nov 2026): landscapes where part of what one agent learns is valid elsewhere.

F = w * A + (1 - w) * E, then rescaled to [0, 1]. E = NK landscape with K = 10: the value of an axis depends
on 10 other axes, so what is good here is a coin flip somewhere else. A is the portable part; two families
(environment variable FAMILY, read at import so that the worker processes see it too):
  additive (default): A = NK with K = 0, N = 22: every axis has a preferred value, the same from any position;
      w = 1 is a single smooth hill.
  block: A = independent blocks of BLOCK axes (default 5), N = 20; inside a block every axis depends on all
      the others of its block and on nothing outside: a good block is good from anywhere, but it cannot be
      found one axis at a time (valleys inside the block).
A and E are standardized (mean 0, sd 1) before mixing, so w is the weight of the portable part.
w = 0 is a plain NK landscape with K = 10.

Usage:
  [FAMILY=block] python3 portable.py --structure      # structure and S alone, per w (chooses the grid)
  [FAMILY=block] python3 portable.py [--w 0,0.4,...]  # communication conditions vs silence, per w
The protocol, the message and the search are the ones of the protocol v4.1 (core.c, unchanged).
"""
import argparse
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
REPLICA = int(os.environ.get("REPLICA", "0"))
TAG = 77 + REPLICA            # keeps these seeds apart from the map (phases 1 and 9); REPLICA=1: new landscapes
FAM = os.environ.get("FAMILY", "additive")
BLOCK = int(os.environ.get("BLOCK", "5"))
N = 22 if FAM == "additive" else 20
K, S_REF = 10, 3
KICK = int(os.environ.get("KICK", "3"))   # kick of the runs; calibration of h* always uses S_REF = 3
B = {22: 4000, 20: 2800}[N]           # 20: between the budgets of N = 18 and 22 (doubling every 4 axes)
NPAIRS, NCAL, NCLIMB = 20, 100, 400
OUT = os.path.join(HERE, "results", "portable", (FAM if FAM == "additive" else f"block_b{BLOCK}")
                   + (f"_replica{REPLICA}" if REPLICA else "")
                   + (f"_kick{KICK}" if KICK != S_REF or "KICK" in os.environ else ""))   # explicit KICK=3: own folder


def seedseq(*k):
    return np.random.SeedSequence([SEED0, TAG, *k])


def base_of(*k):
    return int(seedseq(*k).generate_state(1, np.uint64)[0])


def landscape(w, li):
    rng = np.random.default_rng(seedseq(1, li))          # same A and E for every w: only the mix changes
    E = nk.make_landscape(N, K, rng)
    A = nk.make_landscape(N, 0, rng) if FAM == "additive" else modular(rng)
    z = lambda v: (v - v.mean()) / v.std()               # noqa: E731
    F = w * z(A) + (1 - w) * z(E)
    return (F - F.min()) / (F.max() - F.min())


def modular(rng):
    """Blocks of BLOCK consecutive axes; inside a block, NK with K = BLOCK - 1 restricted to the block."""
    assert N % BLOCK == 0
    x = np.arange(1 << N, dtype=np.int64); A = np.zeros(1 << N)
    for j in range(N // BLOCK):
        tab = rng.random((BLOCK, 1 << BLOCK)).sum(0)          # each axis of the block reads the whole block
        A += tab[(x >> (j * BLOCK)) & ((1 << BLOCK) - 1)]
    return A / N


def structure(F, seed):
    """Peaks reached by NCLIMB climbs from random points: how far good peaks are from the summit."""
    g = int(np.argmax(F)); rng = np.random.default_rng(seed)
    P = np.array([nk.t_climb(F, N, int(rng.integers(1 << N)), i) for i in range(NCLIMB)])
    h = F[P]; d = np.array([bin(int(p) ^ g).count("1") for p in P])
    top = h >= np.quantile(h, 0.9)
    return dict(fdc=float(np.corrcoef(h, d)[0, 1]) if d.std() > 0 else float("nan"),
                d_top=float(d[top].mean()), d_all=float(d.mean()),
                agree_top=float(1 - d[top].mean() / N),          # share of axes of a good peak that the summit shares
                distinct=int(len(np.unique(P))), hit_max=float((P == g).mean()))


def calibrate(F, li):
    r = nk.run(F, N, "S", 50, S_REF, B, base_of(2, li), NCAL, cps=[B])
    best = r["cp_best"][:, 0]
    return float(np.median(best)), float((best >= 1 - 1e-12).mean())


def conditions():
    out = [("S", 50)]
    for T in (10, 50, 200):
        for m in (1, 3, 6, 11):
            out += [(f"C({m})", T), (f"V({m})", T)]
        out += [("TP", T), ("V(N)", T)]
    return out


def rmst(r, j):
    """restricted mean time in turns to reach threshold j (0 = h*, 1 = global max), horizon = the turn at which the
    pair reached 2B evaluations; same definition as map_analysis.py"""
    hor = r["turns"]; e, t = r["th_ev"][:, j], r["th_turn"][:, j]
    hit = (e > 0) & (e <= 2 * B)
    return float(np.where(hit, np.minimum(t, hor), hor).mean())


def one(args):
    mode, w, li = args
    F = landscape(w, li)
    st = structure(F, int(seedseq(4, li).generate_state(1)[0]))
    h, s_glob = calibrate(F, li)
    if mode == "structure":
        return dict(w=w, li=li, h=h, s_glob=s_glob, **st)
    base = base_of(3, li)
    res, doses = {}, {}
    for name, T in conditions():
        sp = nk.spec(name, N)
        src = sp["source"]
        r = nk.run(F, N, name, T, KICK, B, base, NPAIRS, th=[h, 1.0], cps=[B],
                   dose_in=doses[(src, T)] if src else None, want_dose=name in ("C(1)", "C(3)", "C(6)", "C(11)", "TP"))
        if "dose" in r:
            doses[(name, T)] = r["dose"]
        best = r["cp_best"][:, 0]
        t_glob = r["th_ev"][:, 1].astype(float); t_glob[t_glob < 0] = np.nan
        res[f"{name}|{T}"] = dict(succ=float((best >= h - 1e-12).mean()), best=float(best.mean()),
                                  glob=float((best >= 1 - 1e-12).mean()),
                                  t_glob=float(np.nanmedian(t_glob)) if np.isfinite(t_glob).any() else float("nan"),
                                  eff=float(r["eff_msgs"].mean() / max(1, r["exchanges"].mean())),
                                  dose=float(r["dose_sum"].mean() / max(1, r["eff_msgs"].mean())),
                                  no_effect=float(r["no_effect"].mean() / max(1, r["exchanges"].mean())),
                                  rereads=float(r["rereads"].mean()),
                                  rmst_h=rmst(r, 0), rmst_max=rmst(r, 1))
    return dict(w=w, li=li, h=h, s_glob=s_glob, struct=st, res=res)


def boot(x, nb=4000, seed=0):
    x = np.asarray(x); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structure", action="store_true")
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--nl", type=int, default=None)
    ap.add_argument("--w", type=str, default=None)
    a = ap.parse_args()
    global W_GRID
    if a.w:
        W_GRID = [float(v) for v in a.w.split(",")]
    os.makedirs(OUT, exist_ok=True)
    if a.structure:
        ws, nl, mode = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], a.nl or 10, "structure"
        print(f"family {FAM}, N = {N}, B = {B}" + (f", blocks of {BLOCK}" if FAM != "additive" else ""))
    else:
        ws, nl, mode = W_GRID, a.nl or 60, "map"
    t0 = time.time()
    with Pool(a.procs) as pool:
        rr = pool.map(one, [(mode, w, li) for w in ws for li in range(nl)], chunksize=1)
    if mode == "structure":
        lines = ["w     corr(height,dist)   dist high peaks (chance=N/2) variables shared w/ max distinct peaks/400"
                 "  climb->max  S: h* median   S: share at max within B"]
        for w in ws:
            q = [r for r in rr if r["w"] == w]
            m = lambda k: np.nanmean([r[k] for r in q])  # noqa: E731
            lines.append(f"{w:<6}{m('fdc'):+.2f}{'':15}{m('d_top'):5.1f}{'':20}{m('agree_top'):.2f}{'':18}"
                         f"{m('distinct'):6.0f}{'':12}{m('hit_max'):.3f}{'':7}{m('h'):.3f}{'':9}{m('s_glob'):.2f}")
        txt = "\n".join(lines) + f"\n({nl} landscapes per w, {time.time() - t0:.0f} s)\n"
        open(os.path.join(OUT, "structure.txt"), "w").write(txt); print(txt)
        return
    json.dump(rr, open(os.path.join(OUT, "per_landscape.json"), "w"))
    lines = [f"Family {FAM}, N = {N}, B = {B}" + (f", blocks of {BLOCK}" if FAM != "additive" else "")
             + f", seeds TAG = {TAG}, grid w = {W_GRID}, kick s = {KICK} (h* calibrated with s = {S_REF})",
             f"Differences from silence S, in points (x100), mean over {nl} landscapes x {NPAIRS} pairs, "
             "95% bootstrap interval over landscapes.",
             "success = share of pairs that reach h* within B (median of S alone); max = share at the global maximum.",
             ""]
    for w in W_GRID:
        q = sorted([r for r in rr if r["w"] == w], key=lambda r: r["li"])
        S = q[0]["res"]["S|50"]
        sS = [r["res"]["S|50"]["succ"] for r in q]; gS = [r["res"]["S|50"]["glob"] for r in q]
        lines.append(f"w = {w}   S: success {100*np.mean(sS):.1f}, at max {100*np.mean(gS):.1f}")
        lines.append(f"  {'cond':8}{'T':>5}{'success - S':>22}{'at max - S':>22}{'exchanges w/ effect':>20}{'vars changed':>15}")
        for name, T in conditions()[1:]:
            k = f"{name}|{T}"
            ds = boot([100 * (r["res"][k]["succ"] - r["res"]["S|50"]["succ"]) for r in q])
            dg = boot([100 * (r["res"][k]["glob"] - r["res"]["S|50"]["glob"]) for r in q])
            eff = np.mean([r["res"][k]["eff"] for r in q]); dose = np.mean([r["res"][k]["dose"] for r in q])
            lines.append(f"  {name:8}{T:>5}{ds[0]:+8.1f} [{ds[1]:+5.1f};{ds[2]:+5.1f}]"
                         f"{dg[0]:+8.1f} [{dg[1]:+5.1f};{dg[2]:+5.1f}]{100*eff:17.0f}%{dose:15.1f}")
        lines.append("  direct comparisons of success (same landscapes): C(m) - V(m) and C(m) - TP, same T")
        for T in (10, 50, 200):
            row = []
            for m in (1, 3, 6, 11):
                cv = boot([100 * (r["res"][f"C({m})|{T}"]["succ"] - r["res"][f"V({m})|{T}"]["succ"]) for r in q])
                ct_ = boot([100 * (r["res"][f"C({m})|{T}"]["succ"] - r["res"][f"TP|{T}"]["succ"]) for r in q])
                row.append(f"m={m}: C-V {cv[0]:+.1f} [{cv[1]:+.1f};{cv[2]:+.1f}], C-TP {ct_[0]:+.1f} [{ct_[1]:+.1f};{ct_[2]:+.1f}]")
            lines.append(f"  T={T:<4}" + "  |  ".join(row))
        lines.append("")
        del S
    txt = "\n".join(lines) + f"({time.time() - t0:.0f} s)\n"
    open(os.path.join(OUT, "summary.txt"), "w").write(txt); print(txt)


W_GRID = [0, 0.2, 0.3, 0.4, 0.5, 0.6]   # additive: fixed after --structure, on structure and S alone (S at the summit <= 72%)

if __name__ == "__main__":
    main()
