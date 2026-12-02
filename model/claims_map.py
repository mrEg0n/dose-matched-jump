"""The two map claims of the note at s = 3, recomputed from the raw map (results/nk_map/cell_*.npz), with the
bootstrap of map_analysis.py (Cell.boot: 10 000 landscape resamples, paired within cell).

  1. no communicating condition (C(m), TP, R(b)) beats silence S by more than three points (point estimates);
  2. content stays within five points of its matched jump (C - V(m), TP - V(N), R - VR; point estimates).

Writes results/map_analysis/claims_map.txt. Needs the raw map (./reproduce.sh --map)."""
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import map_analysis as am  # noqa: E402

COMM = re.compile(r"^(C\(\d+\)|TP|R\(\d+\))$")                              # conditions that carry the partner's content
CTRL = re.compile(r"^(V\(\d+\)|V\(N\)|VR\(\d+\)|M\(\d+\)|M\(N\))$")       # controls that also move the receiver
vsS, vsJ, ctrl = [], [], []
grid = dict(N=set(), K=set(), m=set(), T=set())
for p in sorted(glob.glob(os.path.join(HERE, "results", "nk_map", "cell_N*_K*.npz"))):
    c = am.Cell(p)
    sB = lambda i: c.success(i, c.B)  # noqa: E731
    iS = c.key("base", "S")
    grid["N"].add(c.N); grid["K"].add(c.K)
    for i, (b, n, T, s) in enumerate(c.keys):
        if s != 3:
            continue
        m_ = "N" if n in ("TP", "V(N)", "M(N)") else (n[n.index("(") + 1:-1] if "(" in n else "")
        if n.startswith("C("):
            grid["m"].add(int(m_)); grid["T"].add(int(T))
        if COMM.match(n):
            vsS.append((*c.boot(sB(i) - sB(iS)), c.N, c.K, b, T, n))
            j = None
            if n == "TP":
                j = c.key(b, "V(N)", T)
            elif n.startswith("C("):
                j = c.key(b, f"V({m_})", T)
            elif n.startswith("R("):
                j = c.key(b, f"VR({m_})", T)
            if j is not None:
                lab = {"TP": "TP-V(N)"}.get(n, f"{n}-V{'R' if n[0] == 'R' else ''}({m_})")
                vsJ.append((*c.boot(sB(i) - sB(j)), c.N, c.K, b, T, lab))
        elif CTRL.match(n):
            ctrl.append((*c.boot(sB(i) - sB(iS)), c.N, c.K, b, T, n))


def show(r, nd=2):
    d, lo, hi, N, K, b, T, n = r
    return f"{100*d:+.{nd}f} [{100*lo:+.{nd}f}; {100*hi:+.{nd}f}]  N={N} K={K} block={b} T={T} {n}"


L = []
L.append(f"grid at s = 3: N {sorted(grid['N'])}, K {sorted(grid['K'])}, m of C(m) {sorted(grid['m'])} (plus TP, m = N), "
         f"T {sorted(grid['T'])}")
L.append(f"\ncontent vs silence, s = 3: {len(vsS)} contrasts (C(m), TP, R(b) minus S; success at B)")
L.append("  max: " + show(max(vsS)))
L.append("  top 5 (4 decimals):")
L += ["    " + show(r, 4) for r in sorted(vsS, reverse=True)[:5]]
L.append(f"  point estimate > +3: {sum(r[0] > 0.03 for r in vsS)};  upper bound > +3: {sum(r[2] > 0.03 for r in vsS)};"
         f"  lower bound > +3: {sum(r[1] > 0.03 for r in vsS)};  lower bound > 0: {sum(r[1] > 0 for r in vsS)}")
for k in ("C(", "TP", "R("):
    sub = [r for r in vsS if r[7].startswith(k)]
    L.append(f"  {k:3s} n={len(sub):4d}  max {show(max(sub))}")
L.append(f"\ncontrols vs silence, s = 3 (V, VR, M; not content): {len(ctrl)}; max: {show(max(ctrl))}"
         f"; upper bound > +3: {sum(r[2] > 0.03 for r in ctrl)}")
L.append(f"\ncontent vs matched jump, s = 3: {len(vsJ)} contrasts (C-V, TP-V(N), R-VR; success at B)")
L.append("  max |diff| (4 decimals): " + show(max(vsJ, key=lambda r: abs(r[0])), 4))
L.append("  max +: " + show(max(vsJ)))
L.append("  min:   " + show(min(vsJ)))
L.append(f"  |point| > 5: {sum(abs(r[0]) > 0.05 for r in vsJ)};  interval reaching beyond +-5 (hi > 5 or lo < -5): "
         f"{sum(r[2] > 0.05 or r[1] < -0.05 for r in vsJ)};  whole interval beyond +-5: "
         f"{sum(r[1] > 0.05 or r[2] < -0.05 for r in vsJ)}")
L += ["    " + show(r) for r in sorted(vsJ, key=lambda r: min(r[1], -r[2])) if r[2] > 0.05 or r[1] < -0.05]
txt = "\n".join(L) + "\n"
open(os.path.join(HERE, "results", "map_analysis", "claims_map.txt"), "w").write(txt)
print(txt)
