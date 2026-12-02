"""Robustness check of the kick size s (not a tuning: s = 3 stays the declared choice of the note).

Runs the block family (N = 20, B = 2800, blocks 4 x 5, T = 50; h* always calibrated with s = 3) at
s = 1, 2, 3, 4, 5 on the same 60 landscapes and seeds as the s = 0 run of the note (TAG 77, landscapes 0-59),
w = 0 (plain NK), 0.7 and 1 (block landscape). Conditions: S, C(m), V(m), TP (and V(N)), m = 1, 3, 6, 11.
V(m) replays the realized doses of C(m) at the same s. The s = 3 run repeats the first launch
(results/portable/block_b5/summary.txt) and must match it.

Readings written before the runs (1 Dec 2026):
  1. Plain NK, C(m) - V(m). If every interval covers zero at s = 2 and 4 (and the point estimates stay small),
     "content adds nothing to the jump" holds across the band. If some m gives C - V clearly above zero at
     s = 2 or 4, the NK null is tied to s = 3 and the note must say so.
  2. Block landscape, C(m) - V(m) and C(m) - TP. If both stay positive with intervals above zero, with a size
     of the same order as at s = 3 (within about a factor of two at m = 6), the block result holds. A sign
     change, or intervals reaching zero at s = 2 or 4, means it depends on the kick.
  3. C(m) - S on both landscapes. Expected to shrink as s grows, since the agent escapes peaks by itself;
     reported either way. At s = 1 the agent is close to the no-kick regime of Fig. 3, so a larger advantage
     there (also on NK, also for V) is expected and would not contradict the note.
  s = 1 and 5 are the edges of the band, not candidates. Absolute success per s is context, not a ranking.

Writes results/kick_size/kick_size.txt (small tables, tracked). Raw per-landscape files stay out of git.
If the raw map is present (./reproduce.sh --map), it also adds the map's own s sweep on plain NK
(N = 22, K = 10, C(3), V(3), S, 200 landscapes).
Usage: python3 kick_size.py [--no-run]
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SS = [1, 2, 3, 4, 5]
WS = [0.0, 0.7, 1.0]
MS = [1, 3, 6, 11]
ROOT = os.path.join(HERE, "results", "portable")


def boot(x, nb=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def f(v, nd=1):
    return f"{v[0]:+.{nd}f} [{v[1]:+.{nd}f}; {v[2]:+.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true", help="only summarize existing runs")
    a = ap.parse_args()
    if not a.no_run:
        for s in SS:
            env = dict(os.environ, FAMILY="block", KICK=str(s))
            subprocess.run([sys.executable, "portable.py", "--w", ",".join(str(w) for w in WS)],
                           cwd=HERE, env=env, check=True, stdout=subprocess.DEVNULL)
    data = {s: json.load(open(os.path.join(ROOT, f"block_b5_kick{s}", "per_landscape.json"))) for s in SS}
    L = ["Kick size s: robustness check (block family, N = 20, B = 2800, T = 50, 60 landscapes x 20 pairs per w,",
         "TAG 77 landscapes 0-59 as for s = 0; h* calibrated with s = 3 for every s). Points of success;",
         "95% bootstrap over landscapes (4000 resamples, seed 0), paired within landscape and within s.", ""]
    for w in WS:
        L.append(f"=== w = {w:g}" + ("  (plain NK)" if w == 0 else "  (block landscape)" if w == 1 else ""))
        for s in SS:
            q = sorted([r for r in data[s] if r["w"] == w], key=lambda r: r["li"])
            sc = lambda k: [100 * r["res"][f"{k}|50"]["succ"] for r in q]  # noqa: E731
            d = lambda a_, b_: boot(np.subtract(sc(a_), sc(b_)))  # noqa: E731
            L.append(f"s = {s}  success: S {f(boot(sc('S')))}  TP {f(boot(sc('TP')))}")
            L.append("       " + "  ".join(f"C({m}) {np.mean(sc(f'C({m})')):.1f} V({m}) {np.mean(sc(f'V({m})')):.1f}"
                                         for m in MS))
            for lab, fn in (("C(m) - V(m) ", lambda m: d(f"C({m})", f"V({m})")),
                            ("C(m) - TP   ", lambda m: d(f"C({m})", "TP")),
                            ("C(m) - S    ", lambda m: d(f"C({m})", "S")),
                            ("V(m) - S    ", lambda m: d(f"V({m})", "S"))):
                L.append(f"       {lab}" + "  ".join(f"m={m}: {f(fn(m))}" for m in MS))
            L.append(f"       TP - S      {f(d('TP', 'S'))}")
        L.append("")
    mp = sorted(glob.glob(os.path.join(HERE, "results", "nk_map", "cell_N22_K10.npz")))
    if mp:
        sys.path.insert(0, HERE)
        import map_analysis as am
        c = am.Cell(mp[0])
        L.append("=== Map, plain NK N = 22, K = 10, B = 4000, T = 50, 200 landscapes x 20 pairs (own seeds, h* with s = 3)")
        sB = lambda i: c.success(i, c.B)  # noqa: E731
        for s in (1, 2, 3, 4, 6, 8):
            blk = "B1" if s == 3 else "B3"          # at s = 3, C(3) and V(3) at T = 50 live in block B1
            iS, iC, iV = c.key(blk, "S", 50, s), c.key(blk, "C(3)", 50, s), c.key(blk, "V(3)", 50, s)
            L.append(f"s = {s}  S {100*np.mean(sB(iS)):.1f}   C(3) - V(3) {f([100*u for u in c.boot(sB(iC) - sB(iV))])}"
                     f"   C(3) - S {f([100*u for u in c.boot(sB(iC) - sB(iS))])}")
        L.append("(map rows at s = 3: S from block 'base', C(3) and V(3) from block B1 at T = 50; "
                 "bootstrap of map_analysis.py)")
    os.makedirs(os.path.join(HERE, "results", "kick_size"), exist_ok=True)
    txt = "\n".join(L) + "\n"
    open(os.path.join(HERE, "results", "kick_size", "kick_size.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
