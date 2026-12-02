"""Fragments of solved blocks: what a message does to each block of the receiver, and whether the receiver then
completes it on its own. Pure observation: it re-runs the pairs of mechanism.py (block family, replica, w = 1,
T = 50, s = 3, first 100 landscapes x 20 pairs, same seeds) for C(6) and V(6) with the position trace of the core
(snapshots of position and best point after each exchange and after each turn's evaluations; nothing in the
dynamics reads them).

Definitions
- Solved configuration of a block: its best configuration in the block landscape A (at w = 1, F = A).
- Distance of a block: variables of the block that differ from its solved configuration (0 = solved).
- Event: an exchange within the read-out B (turns T, 2T, ..., B/2) that changes at least one variable of the
  receiver (a message in C(6), a jump in V(6)). Doses of V(6) are those of C(6), pair by pair.
- For every event and every block NOT solved in the receiver's position just before the exchange:
  distance before (end of the previous turn), distance just after the exchange, whether the event touched the
  block (changed at least one of its variables), in C whether the block is solved in the sender's best point, and
  whether the block is "completed before the next exchange": solved in the receiver's position at the end of some
  turn from the exchange turn to the turn before the next exchange (T turns). Every best point the receiver adopts
  in that window is a position it occupies in that window, so this covers the best point too; a block already
  solved in an older best point does not count.
- Origin of the blocks solved at B in C(6), for each agent's best point at the end of turn B/2: the onset is the
  last turn at which that best point went from block unsolved to block solved. It falls in the window of one
  exchange (turns k*T ... k*T + T - 1). If at that exchange the agent received a message that touched the block:
    "fragment, completed within one exchange": block solved in the sender, distance decreased, not whole after;
    "arrived whole": block solved in the sender, distance 0 right after the message;
    "whole from an unsolved sender": distance 0 right after the message, block not solved in the sender;
  otherwise "without fragment" (no message to this agent at that exchange, or one that did not bring this block
  closer from a solved sender; blocks solved in the starting point also go here).

Checks: success of C(6) and V(6) per landscape equals per_landscape.json (the note's runs), and the block counts
per pair of C(6) equal mechanism.json, exactly.

Run:  python3 fragments.py
Out:  results/portable/block_b5_replica1/fragments.json, fragments.txt
"""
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

N, BL, B, T, W = t.N, t.BLOCK, t.B, 50, 1.0
NB, NL, HALF = N // BL, 100, B // 2      # B pair evaluations = B/2 turns
MASK = (1 << BL) - 1
POP = np.array([bin(i).count("1") for i in range(1 << BL)])


def block_optima(F):
    return [int(np.argmax(F[np.arange(1 << BL, dtype=np.int64) << (j * BL)])) for j in range(NB)]


def dist(x, opt):
    """distance of every block: x int or int array -> (..., NB)"""
    x = np.asarray(x, dtype=np.int64)
    return np.stack([POP[((x >> (j * BL)) & MASK) ^ opt[j]] for j in range(NB)], -1)


def blocks_changed(a, b):
    return np.array([((int(a) ^ int(b)) >> (j * BL)) & MASK != 0 for j in range(NB)])


def events(tr, xi, opt, cond):
    """rows: (turn, receiver, block, d_before, d_after, touched, sender_solved, completed); per event (closer,
    farther) among blocks unsolved before"""
    pos = np.nan_to_num(tr[:, 1, :, 0]).astype(np.int64)          # (turns, agent): position at the end of turn
    rows, per_ev = [], []                                          # (row 0 of the trace is empty and never read)
    for turn in range(T, HALF + 1, T):
        lead, d = xi[turn]
        if lead < 0 or d <= 0:
            continue
        rcv = 1 - lead
        xb, xa = int(tr[turn - 1, 1, rcv, 0]), int(tr[turn, 0, rcv, 0])
        sb = int(tr[turn - 1, 1, lead, 1])                         # sender's best point (the copied source in C)
        assert bin(xb ^ xa).count("1") == d, "variables changed must equal the dose recorded by the core"
        assert cond != "C" or ((xa ^ sb) & (xb ^ xa)) == 0, "in C every changed variable takes the sender's value"
        db, da, ds = dist(xb, opt), dist(xa, opt), dist(sb, opt)
        tch = blocks_changed(xb, xa)
        win = dist(pos[turn:turn + T, rcv], opt) == 0              # (T, NB): solved at the end of each turn
        comp = win.any(0) | (da == 0)
        un = db > 0
        per_ev.append([int((un & (da < db)).sum()), int((un & (da > db)).sum())])
        for j in np.flatnonzero(un):
            rows.append([turn, rcv, j, db[j], da[j], int(tch[j]), int(ds[j] == 0) if cond == "C" else -1, int(comp[j])])
    return rows, per_ev


def origin(tr, xi, opt):
    """C(6): for each agent and each block solved in its best point at B/2, the category of its onset"""
    out = []
    for a in (0, 1):
        bx = np.concatenate([[tr[1, 0, a, 1]], tr[1:HALF + 1, 1, a, 1]]).astype(np.int64)   # index = turn (0 = start)
        sol = dist(bx, opt) == 0
        for j in np.flatnonzero(sol[HALF]):
            off = np.flatnonzero(~sol[:, j])
            if len(off) == 0:
                out.append("without fragment"); continue
            onset = off[-1] + 1                                     # first turn of the last solved stretch
            te = (onset // T) * T
            cat = "without fragment"
            if te >= T:
                lead, d = xi[te]
                if lead >= 0 and d > 0 and 1 - lead == a:
                    xb, xa = int(tr[te - 1, 1, a, 0]), int(tr[te, 0, a, 0])
                    db, da = dist(xb, opt)[j], dist(xa, opt)[j]
                    snd = dist(int(tr[te - 1, 1, lead, 1]), opt)[j] == 0
                    if db > 0 and da == 0:
                        cat = "arrived whole" if snd else "whole from an unsolved sender"
                    elif snd and 0 < da < db:
                        cat = "fragment, completed within one exchange"
            out.append(cat)
    return out


CATS = ["fragment, completed within one exchange", "arrived whole", "whole from an unsolved sender", "without fragment"]


def one(li):
    F = t.landscape(W, li)
    opt = block_optima(F)
    h, _ = t.calibrate(F, li)
    base = t.base_of(3, li)
    res = dict(li=li, succ={}, rows={}, per_ev={}, origin=[], pair=[])
    cdoses = []                                    # doses of C(6), pair by pair, replayed by V(6)
    for name in ("C(6)", "V(6)"):
        rows, per_ev, succ = [], [], []
        for p in range(t.NPAIRS):
            if name == "C(6)":
                r = nk.run(F, N, name, T, t.S_REF, B, base, 1, cps=[B], trace_len=B + 2, pair0=p, want_dose=True)
                cdoses.append(r["dose"])
            else:
                r = nk.run(F, N, name, T, t.S_REF, B, base, 1, cps=[B], trace_len=B + 2, pair0=p, dose_in=cdoses[p])
            tr, xi = r["trace"], r["xinfo"]
            succ.append(r["cp_best"][0, 0] >= h - 1e-12)
            rw, pe = events(tr, xi, opt, name[0])
            rows += [[p] + x for x in rw]; per_ev += pe
            if name == "C(6)":
                res["origin"] += origin(tr, xi, opt)
                b0, b1 = (dist(int(tr[HALF, 1, a, 1]), opt) == 0 for a in (0, 1))   # as in mechanism.py
                neff = sum(1 for turn in range(T, HALF + 1, T) if xi[turn][0] >= 0 and xi[turn][1] > 0)
                res["pair"].append([float(succ[-1]), neff, int((b0 | b1).sum()), int(max(b0.sum(), b1.sum()))])
        res["succ"][name] = float(np.array(succ).mean())
        res["rows"][name] = np.array(rows, dtype=np.int64).tolist()
        res["per_ev"][name] = per_ev
    return res


def boot(x, nb=4000, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan, np.nan, 0)
    bs = x[np.random.default_rng(seed).integers(0, len(x), (nb, len(x)))].mean(1)
    return (x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975), len(x))


def fmt(v, sc=1.0, d=2, sign=False):
    s = "+" if sign else ""
    return f"{sc*v[0]:{s}.{d}f} [{sc*v[1]:{s}.{d}f}; {sc*v[2]:{s}.{d}f}]"


def main():
    t0 = time.time()
    with Pool(12) as pool:
        rr = pool.map(one, range(NL), chunksize=1)

    # checks against the note's runs
    ref = {r["li"]: r for r in json.load(open(os.path.join(t.OUT, "per_landscape.json"))) if r["w"] == W}
    mec = json.load(open(os.path.join(t.OUT, "mechanism.json")))
    bad_s = sum(r["succ"][c] != ref[r["li"]]["res"][f"{c}|50"]["succ"] for r in rr for c in ("C(6)", "V(6)"))
    bad_m = sum(np.mean(r["pair"], 0).tolist() != mec[r["li"]]["C(6)"]["pair"] for r in rr)

    A = {c: [np.array(r["rows"][c]).reshape(-1, 9) for r in rr] for c in ("C(6)", "V(6)")}
    # columns: pair, turn, receiver, block, d_before, d_after, touched, sender_solved, completed
    P, TU, RC, BK, DB, DA, TC, SS, CP = range(9)

    def per_l(c, sel, val):
        return [val(a[sel(a)]) if sel(a).any() else np.nan for a in A[c]]

    dd = lambda a: (a[:, DA] - a[:, DB]).mean()             # noqa: E731
    pc = lambda a: a[:, CP].mean()                          # noqa: E731
    L = [f"Fragments of solved blocks. Block family, replica, w = 1, T = {T}, s = {t.S_REF}, landscapes 0-{NL-1} x "
         f"{t.NPAIRS} pairs, C(6) and V(6), events within B = {B} pair evaluations. Means over landscapes of the "
         "per-landscape mean (blocks or events pooled over pairs); 95% bootstrap over landscapes (4000, seed 0); "
         "C - V paired within landscape. n = landscapes with data.",
         f"Check: success of C(6), V(6) per landscape equal to per_landscape.json in {2*NL - bad_s} of {2*NL}; "
         f"block counts per pair of C(6) equal to mechanism.json in {NL - bad_m} of {NL} landscapes.", ""]

    nev = {c: sum(len(r["per_ev"][c]) for r in rr) for c in A}
    nbl = {c: sum(len(a) for a in A[c]) for c in A}
    L.append(f"Events: C(6) {nev['C(6)']}, V(6) {nev['V(6)']}; blocks unsolved before an event: C(6) {nbl['C(6)']}, "
             f"V(6) {nbl['V(6)']}.")
    L.append("")
    L.append("1. Change of distance caused by the event (after - before), blocks unsolved before:")
    sets = [("C(6), touched, solved in the sender (by construction <= 0: copied values are solved values)",
             "C(6)", lambda a: (a[:, TC] == 1) & (a[:, SS] == 1)),
            ("C(6), touched, not solved in the sender", "C(6)", lambda a: (a[:, TC] == 1) & (a[:, SS] == 0)),
            ("C(6), touched, all", "C(6)", lambda a: a[:, TC] == 1),
            ("V(6), touched by the jump", "V(6)", lambda a: a[:, TC] == 1)]
    for lab, c, sel in sets:
        v = boot(per_l(c, sel, dd))
        n = sum(int(sel(a).sum()) for a in A[c])
        L.append(f"   {lab}: {fmt(v, sign=True)}   ({n} blocks, n = {v[3]})")
    v = boot([x - y for x, y in zip(per_l("C(6)", sets[0][2], dd), per_l("V(6)", sets[3][2], dd))])
    L.append(f"   paired: (C(6) touched, solved in the sender) - (V(6) touched): {fmt(v, sign=True)}   (n = {v[3]})")
    L.append("   Blocks per event (among blocks unsolved before) that get closer | farther:")
    pe = {c: [np.array(r["per_ev"][c]).reshape(-1, 2) for r in rr] for c in A}
    for c in A:
        cl = boot([e[:, 0].mean() if len(e) else np.nan for e in pe[c]])
        fa = boot([e[:, 1].mean() if len(e) else np.nan for e in pe[c]])
        L.append(f"     {c}: closer {fmt(cl)}   farther {fmt(fa)}")
    for i, lab in ((0, "closer"), (1, "farther")):
        v = boot([(x[:, i].mean() - y[:, i].mean()) if len(x) and len(y) else np.nan
                  for x, y in zip(pe["C(6)"], pe["V(6)"])])
        L.append(f"     C(6) - V(6), {lab}: {fmt(v, sign=True)}")
    L.append("")

    L.append("2. Probability (%) of completing the block before the next exchange, by distance after the event "
             "(touched blocks):")
    L.append(f"   {'d after':>7}  {'C(6) solved in sender':>34}  {'C(6) all touched':>30}  {'V(6) touched':>30}  "
             f"{'C(6) all touched - V(6)':>30}")
    for d in range(0, BL + 1):
        cs = per_l("C(6)", lambda a: (a[:, TC] == 1) & (a[:, SS] == 1) & (a[:, DA] == d), pc)
        ca = per_l("C(6)", lambda a: (a[:, TC] == 1) & (a[:, DA] == d), pc)
        vv = per_l("V(6)", lambda a: (a[:, TC] == 1) & (a[:, DA] == d), pc)
        nb = [sum(int(s_(a).sum()) for a in A[c]) for c, s_ in (
            ("C(6)", lambda a: (a[:, TC] == 1) & (a[:, SS] == 1) & (a[:, DA] == d)),
            ("C(6)", lambda a: (a[:, TC] == 1) & (a[:, DA] == d)), ("V(6)", lambda a: (a[:, TC] == 1) & (a[:, DA] == d)))]
        bs = [boot(x) for x in (cs, ca, vv)]
        df = boot([x - y for x, y in zip(ca, vv)])
        L.append(f"   {d:>7}  " + "  ".join(f"{fmt(b, 100, 1):>22} ({n:5d}, {b[3]:3d})" for b, n in zip(bs, nb))
                 + f"  {fmt(df, 100, 1, True):>24} ({df[3]:3d})")
    L.append("   (blocks, landscapes) in brackets; d after = 0: the block is solved right after the event")
    L.append("")

    L.append("3. Baseline: probability (%) of completing before the next exchange for blocks NOT touched by the event, "
             "by distance (unchanged by the event):")
    L.append(f"   {'d':>7}  {'C(6)':>30}  {'V(6)':>30}  {'C(6) - V(6)':>30}")
    for d in list(range(1, BL + 1)) + ["all"]:
        sel = (lambda a: (a[:, TC] == 0)) if d == "all" else (lambda a, d=d: (a[:, TC] == 0) & (a[:, DB] == d))
        c_, v_ = per_l("C(6)", sel, pc), per_l("V(6)", sel, pc)
        nb = [sum(int(sel(a).sum()) for a in A[c]) for c in ("C(6)", "V(6)")]
        bc, bv, df = boot(c_), boot(v_), boot([x - y for x, y in zip(c_, v_)])
        L.append(f"   {str(d):>7}  {fmt(bc, 100, 1):>22} ({nb[0]:5d}, {bc[3]:3d})  {fmt(bv, 100, 1):>22} "
                 f"({nb[1]:5d}, {bv[3]:3d})  {fmt(df, 100, 1, True):>24} ({df[3]:3d})")
    L.append("")

    L.append("4. Blocks solved in the best point of each agent at B, C(6): origin of the last onset (%):")
    tot = sum(len(r["origin"]) for r in rr)
    L.append(f"   {tot} blocks (both agents of each pair, all pairs)")
    for cat in CATS:
        v = boot([np.mean([o == cat for o in r["origin"]]) if r["origin"] else np.nan for r in rr])
        L.append(f"   {cat:42s} {fmt(v, 100, 1)}   ({sum(o == cat for r in rr for o in r['origin'])} blocks)")
    json.dump(rr, open(os.path.join(t.OUT, "fragments.json"), "w"))
    txt = "\n".join(L) + "\n"
    open(os.path.join(t.OUT, "fragments.txt"), "w").write(txt)     # no wall-clock time: the file is reproducible
    print(txt + f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
