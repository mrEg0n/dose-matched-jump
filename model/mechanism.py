"""Mechanism check for the block family (w = 1, replica landscapes, T = 50).
Re-runs the same pairs of S, C(6), TP with the position trace and counts solved blocks.
A block is solved when its BLOCK axes are in the best configuration of that block (at w = 1, F is the sum of
independent blocks, so this is well defined and the summit has every block solved)."""
import json
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("FAMILY", "block"); os.environ.setdefault("REPLICA", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nk  # noqa: E402
import portable as t  # noqa: E402

N, BL, B, T, W = t.N, t.BLOCK, t.B, 50, 1.0
NB = N // BL
NL = 100
HALF = B // 2                      # turns: two evaluations per turn, so B//2 turns = B pair evaluations = the success read-out (cps=[B]); the run goes on to 2B


def block_optima(F):
    opt = []
    for j in range(NB):
        xs = np.arange(1 << BL, dtype=np.int64) << (j * BL)      # other axes at 0: blocks are independent
        opt.append(int(np.argmax(F[xs])))
    return opt


def solved(x, opt):
    x = int(x)
    return np.array([((x >> (j * BL)) & ((1 << BL) - 1)) == opt[j] for j in range(NB)])


def one(li):
    F = t.landscape(W, li)
    opt = block_optima(F)
    g = int(np.argmax(F))
    assert all(solved(g, opt)), "summit must have every block solved"
    h, _ = t.calibrate(F, li)
    base = t.base_of(3, li)
    out = {}
    for name in ("S", "C(6)", "TP"):
        rows, pair = [], []
        for p in range(t.NPAIRS):
            r = nk.run(F, N, name, T, t.S_REF, B, base, 1, cps=[B], trace_len=B + 2, pair0=p)
            tr, xi = r["trace"], r["xinfo"]
            succ = float(r["cp_best"][0, 0] >= h - 1e-12)
            neff = 0
            if name != "S":
                for turn in range(T, HALF + 1, T):
                    lead, d = xi[turn]
                    if lead < 0 or d <= 0:
                        continue
                    neff += 1
                    rcv = 1 - lead
                    before = solved(tr[turn - 1, 1, rcv, 0], opt)
                    after = solved(tr[turn, 0, rcv, 0], opt)
                    sender = solved(tr[turn - 1, 1, lead, 1], opt)           # sender's best point
                    rows.append([before.sum(), (before & ~after).sum(), (~before & after).sum(),
                                 (sender & ~before).sum(), (sender & ~before & after).sum()])
            b0, b1 = solved(tr[HALF, 1, 0, 1], opt), solved(tr[HALF, 1, 1, 1], opt)   # best points of both
            pair.append([succ, neff, (b0 | b1).sum(), max(b0.sum(), b1.sum())])
        rows = np.array(rows) if rows else np.zeros((0, 5))
        out[name] = dict(msg=rows.mean(0).tolist() if len(rows) else None, nmsg=len(rows),
                         pair=np.array(pair).mean(0).tolist())
    return out


def boot(x, nb=4000):
    x = np.asarray(x); rng = np.random.default_rng(0)
    bs = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return f"{x.mean():.2f} [{np.quantile(bs, .025):.2f}; {np.quantile(bs, .975):.2f}]"


if __name__ == "__main__":
    with Pool(12) as pool:
        rr = pool.map(one, range(NL), chunksize=1)
    L = [f"Blocks of {BL} variables ({NB} blocks), w = 1, T = {T}, replica landscapes 0-{NL-1}, {t.NPAIRS} pairs; "
         "mean per landscape, 95% bootstrap interval over landscapes.", ""]
    L.append("Per message with an effect (within B), the receiver:")
    lab = ["solved blocks before", "lost", "gained", "solved by the sender and new to the receiver",
           "of these, arrived whole"]
    for name in ("C(6)", "TP"):
        L.append(f"  {name}:")
        for i, lb in enumerate(lab):
            L.append(f"    {lb:48}{boot([r[name]['msg'][i] for r in rr if r[name]['msg']])}")
    L.append("")
    L.append("Per pair: success within B | messages with an effect within B | blocks solved by at least one of the two "
             "(best points) at B | blocks of the better of the two at B")
    for name in ("S", "C(6)", "TP"):
        L.append(f"  {name:6}" + "  |  ".join(boot([r[name]["pair"][i] for r in rr]) for i in range(4)))
    for a, b in (("C(6)", "TP"), ("C(6)", "S"), ("TP", "S")):
        L.append(f"  {a} - {b}: success {boot([r[a]['pair'][0] - r[b]['pair'][0] for r in rr])}, "
                 f"blocks of the pair {boot([r[a]['pair'][2] - r[b]['pair'][2] for r in rr])}, "
                 f"blocks of the better {boot([r[a]['pair'][3] - r[b]['pair'][3] for r in rr])}")
    json.dump(rr, open(os.path.join(t.OUT, "mechanism.json"), "w"))
    txt = "\n".join(L) + "\n"
    open(os.path.join(t.OUT, "mechanism.txt"), "w").write(txt); print(txt)
