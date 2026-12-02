"""Stranger control (readings written before the launch: note/READINGS_stranger.md).

Block family, replica landscapes (the 200 of the note), same seeds and same h* as portable.py.
T = 50, s = 3, m in {1, 3, 6, 11}. Conditions: S, C(m), V(m) (recomputed, checked against per_landscape.json),
X(m), VX(m), X+(m), VX+(m). At w = 1, per exchange within B: whether the source is ahead of the receiver, and the
blocks the message meets.

Run:  python3 stranger.py [--w 0,0.5,0.7,0.9,1] [--nl 200]
Out:  results/portable/block_b5_replica1/stranger.json, stranger.txt
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("FAMILY", "block"); os.environ.setdefault("REPLICA", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nk  # noqa: E402
import portable as t  # noqa: E402

T, MS = 50, (1, 3, 6, 11)
N, BL, B = t.N, t.BLOCK, t.B
NB = N // BL
KMAX = (B // 2) // T            # exchanges within B: turns T, 2T, ..., B/2 (B pair evaluations = B/2 turns)
SRC = ("C", "X", "X+")


def conds():
    out = ["S"]
    for m in MS:
        out += [f"C({m})", f"V({m})", f"X({m})", f"VX({m})", f"X+({m})", f"VX+({m})"]
    return out


def block_optima(F):
    return [int(np.argmax(F[np.arange(1 << BL, dtype=np.int64) << (j * BL)])) for j in range(NB)]


def solved(x, opt):
    return np.array([((int(x) >> (j * BL)) & ((1 << BL) - 1)) == opt[j] for j in range(NB)])


def one(args):
    w, li = args
    F = t.landscape(w, li)
    h, _ = t.calibrate(F, li)
    base = t.base_of(3, li)
    opt = block_optima(F) if w == 1.0 else None
    res, doses = {}, {}
    for name in conds():
        sp = nk.spec(name, N)
        src = sp["source"]
        kind = name.split("(")[0]
        r = nk.run(F, N, name, T, t.KICK, B, base, t.NPAIRS, th=[h, 1.0], cps=[B],
                   dose_in=doses[src] if src else None, want_dose=kind in SRC, want_xrec=kind in SRC)
        if kind in SRC:
            doses[name] = r["dose"]
        best = r["cp_best"][:, 0]
        q = dict(succ=float((best >= h - 1e-12).mean()),
                 eff=float(r["eff_msgs"].mean() / max(1, r["exchanges"].mean())),
                 dose=float(r["dose_sum"].mean() / max(1, r["eff_msgs"].mean())))
        if kind in SRC:
            xr = r["xrec"][:, :KMAX]                       # (pairs, exchanges within B, 5)
            act = xr[:, :, 4] >= 0                          # exchanges with a receiver
            q["ahead"] = float(xr[:, :, 3][act].mean()) if act.any() else float("nan")
            if kind != "C":   # post hoc: is the pair's best point at B one of the stranger's best points sent?
                hb = r["cp_best"][:, 0]
                imp = [bool(np.any(np.abs(F[xr[p, :, 0][xr[p, :, 0] >= 0]] - hb[p]) < 1e-12)) for p in range(len(hb))]
                hit = hb >= h - 1e-12
                q["imported"] = float(np.mean(imp))
                q["succ_imported"] = float(np.mean(np.array(imp) & hit))
            if opt is not None:
                rows = []
                for p in range(xr.shape[0]):
                    for k in range(xr.shape[1]):
                        s_, b_, a_ = xr[p, k, 0], xr[p, k, 1], xr[p, k, 2]
                        if xr[p, k, 4] < 0 or a_ == b_:
                            continue                        # only messages that changed something
                        S0, Sb, Sa = solved(s_, opt), solved(b_, opt), solved(a_, opt)
                        rows.append([(S0 & ~Sb).sum(), (S0 & ~Sb & Sa).sum(), (Sb & ~Sa).sum()])
                q["blocks"] = np.mean(rows, 0).tolist() if rows else None
        res[name] = q
        if name == "S":   # post hoc baseline S3: silence plus a free stranger whose finds count for the pair
            sb = np.array([nk.t_stranger(F, N, t.KICK, base, p, B // 2)[-1] for p in range(t.NPAIRS)])
            res["S3"] = dict(succ=float((np.maximum(best, F[sb]) >= h - 1e-12).mean()),
                             stranger_alone=float((F[sb] >= h - 1e-12).mean()))
    return dict(w=w, li=li, h=h, res=res)


def boot(x, nb=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def fmt(v, sc=100.0, d=1):
    return f"{sc*v[0]:+.{d}f} [{sc*v[1]:+.{d}f}; {sc*v[2]:+.{d}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=str, default="0,0.5,0.7,0.9,1")
    ap.add_argument("--nl", type=int, default=200)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    ws = [float(v) for v in a.w.split(",")]
    t0 = time.time()
    with Pool(a.procs) as pool:
        rr = pool.map(one, [(w, li) for w in ws for li in range(a.nl)], chunksize=1)
    json.dump(rr, open(os.path.join(t.OUT, "stranger.json"), "w"))

    # check: S, C, V identical to the runs of the note
    ref = {(r["w"], r["li"]): r for r in json.load(open(os.path.join(t.OUT, "per_landscape.json")))}
    nchk = nbad = 0
    for r in rr:
        g = ref.get((r["w"], r["li"]))
        if g is None:
            continue
        for c in ["S"] + [f"{k}({m})" for m in MS for k in ("C", "V")]:
            key = "S|50" if c == "S" else f"{c}|50"
            nchk += 1; nbad += r["res"][c]["succ"] != g["res"][key]["succ"]
    L = [f"Stranger control. Block family, replica, {a.nl} landscapes x {t.NPAIRS} pairs per w, T = {T}, "
         f"s = {t.KICK}, N = {N}, B = {B}. Readings written before the launch: note/READINGS_stranger.md.",
         f"Check against per_landscape.json: success of S, C(m), V(m) identical in {nchk - nbad} of {nchk} cases.",
         "Differences in points of success, paired within landscape, 95% bootstrap over landscapes (4000, seed 0).",
         ""]
    for w in ws:
        q = sorted([r for r in rr if r["w"] == w], key=lambda r: r["li"])
        d = lambda x, y: boot([r["res"][x]["succ"] - r["res"][y]["succ"] for r in q])  # noqa: E731
        L.append(f"w = {w}   S success {100*np.mean([r['res']['S']['succ'] for r in q]):.1f}%")
        L.append(f"  {'m':>3}  {'C - X':>22}{'X - VX':>22}{'X - S':>22}{'C - X+':>22}{'X+ - VX+':>22}{'X+ - S':>22}"
                 f"{'C - S':>22}")
        for m in MS:
            C, X, XP = f"C({m})", f"X({m})", f"X+({m})"
            L.append(f"  {m:>3}  " + "".join(f"{fmt(v):>22}" for v in (
                d(C, X), d(X, f"VX({m})"), d(X, "S"), d(C, XP), d(XP, f"VX+({m})"), d(XP, "S"), d(C, "S"))))
        L.append(f"  {'m':>3}  mean realized dose per effective message:   C    X    X+   V    VX   VX+"
                 "   | share of exchanges with effect: C, X, X+ | source ahead of receiver (within B): C, X, X+")
        for m in MS:
            ds = [np.mean([r["res"][f"{k}({m})"]["dose"] for r in q]) for k in ("C", "X", "X+", "V", "VX", "VX+")]
            ef = [100 * np.mean([r["res"][f"{k}({m})"]["eff"] for r in q]) for k in SRC]
            ah = [100 * np.nanmean([r["res"][f"{k}({m})"]["ahead"] for r in q]) for k in SRC]
            L.append(f"  {m:>3}  {'':42}" + " ".join(f"{v:4.2f}" for v in ds)
                     + "   | " + "  ".join(f"{v:5.1f}%" for v in ef) + " | " + "  ".join(f"{v:5.1f}%" for v in ah))
        L.append(f"  Post hoc baseline S3 = silence plus a free stranger whose best point counts for the pair: "
                 f"success {100*np.mean([r['res']['S3']['succ'] for r in q]):.1f}%, S3 - S {fmt(d('S3', 'S'))}; "
                 f"stranger alone {100*np.mean([r['res']['S3']['stranger_alone'] for r in q]):.1f}%")
        L.append("  " + "   ".join(f"m = {m}: X - S3 {fmt(d(f'X({m})', 'S3'))}, X+ - S3 {fmt(d(f'X+({m})', 'S3'))}"
                                   for m in MS))
        L.append("  Post hoc: share of pairs whose best point at B is a point the stranger had sent (as its best point); "
                 "success through such a point, in points:")
        for m in MS:
            L.append(f"  {m:>3}  " + "   ".join(
                f"{k}: {100*np.mean([r['res'][f'{k}({m})']['imported'] for r in q]):5.1f}% of pairs, "
                f"{100*np.mean([r['res'][f'{k}({m})']['succ_imported'] for r in q]):5.1f} points" for k in ("X", "X+")))
        if w == 1.0:
            L.append("  Blocks per message that changed something (within B), mean over landscapes [95% bootstrap]:")
            L.append("    solved in the source and not in the receiver | of these, complete right after | "
                     "receiver's solved blocks broken")
            for m in MS:
                for k in SRC:
                    bl = [r["res"][f"{k}({m})"]["blocks"] for r in q if r["res"][f"{k}({m})"].get("blocks")]
                    v = [boot([b[i] for b in bl]) for i in range(3)]
                    L.append(f"    {k}({m}):".ljust(14) + "   ".join(f"{x[0]:.2f} [{x[1]:.2f}; {x[2]:.2f}]" for x in v)
                             + f"   ({len(bl)} landscapes)")
        L.append("")
    L.append(f"({time.time() - t0:.0f} s)")
    txt = "\n".join(L) + "\n"
    open(os.path.join(t.OUT, "stranger.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
