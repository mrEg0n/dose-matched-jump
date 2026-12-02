"""Protocol v4.1, sec. 12.2: the silent condition S must agree with the two independent simulators in reviewers/.

1. Prototype written for the consistency check (C): run on the SAME landscapes, different random streams.
   Paired by landscape: mean over pairs of the best height evaluated within B, P(best >= h) at a common h,
   and the effort (pair evaluations, restricted to 2B) to first reach three heights.
2. S-only simulator written for the statistics check (C, own landscape generator): compared in distribution,
   median of the best height within B over 40 landscapes x 20 pairs, several landscape sets per simulator.

Readings written before running:
- agreement: paired differences with 95% CI containing 0 and |mean difference| < 0.002 in height and < 3 points in P;
  effort (added after the code audit, before running it): CI containing 0 or |difference| < 3% of the mean;
  medians of the independent simulator inside the spread of ours.
- disagreement: a difference beyond that, which would mean one of the implementations departs from the rules of S.
"""
import importlib.util
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nk  # noqa: E402

REV = os.path.join(HERE, "reviewers")          # independent simulators (see reviewers/README.md)
if not os.path.exists(os.path.join(REV, "calibration", "core.so")):
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", os.path.join(REV, "calibration", "core.so"),
                    os.path.join(REV, "calibration", "core.c")], check=True)
if not os.path.exists(os.path.join(REV, "statistics", "s_only")):
    subprocess.run(["cc", "-O2", "-o", os.path.join(REV, "statistics", "s_only"),
                    os.path.join(REV, "statistics", "s_only.c"), "-lm"], check=True)
spec = importlib.util.spec_from_file_location("proto", os.path.join(REV, "calibration", "lib.py"))
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)


HEFF = {(18, 8): [0.90, 0.94, 0.96], (22, 10): [0.90, 0.93, 0.95]}


def boot_ci(d, rng, nb=10000):
    b = d[rng.integers(0, len(d), (nb, len(d)))].mean(1)
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def part1(N, K, B, nl=30, npairs=40):
    rng = np.random.default_rng(0)
    ours, theirs, eo, et = [], [], [], []
    for li in range(nl):
        F = nk.make_landscape(N, K, np.random.default_rng([94, N, K, li]))
        a = nk.run(F, N, "S", 50, 3, B, 940_000 + li, npairs, cps=[B], th=HEFF[(N, K)])
        he, _, ba, _ = proto.run(F, N, proto.S, 0, 3, 50, 0, 2 * B, 0, 950_000 + li, npairs, HEFF[(N, K)], [B])
        ours.append(a["cp_best"][:, 0]); theirs.append(ba[:, 0])
        eo.append(np.where(a["th_ev"] > 0, np.minimum(a["th_ev"], 2 * B), 2 * B).mean(0))
        et.append(np.where(he > 0, np.minimum(he, 2 * B), 2 * B).mean(0))
    ours, theirs = np.array(ours), np.array(theirs)
    eo, et = np.array(eo), np.array(et)
    h = np.median(np.concatenate([ours.ravel(), theirs.ravel()]))
    dm = ours.mean(1) - theirs.mean(1)
    dp = (ours >= h).mean(1) - (theirs >= h).mean(1)
    m1, l1, u1 = boot_ci(dm, rng)
    m2, l2, u2 = boot_ci(dp, rng)
    return (f"N={N} K={K} B={B}, {nl} landscapes x {npairs} pairs, same landscapes:\n"
            f"  best height within B, mean: ours {ours.mean():.4f}, prototype {theirs.mean():.4f}; "
            f"difference {m1:+.4f} [{l1:+.4f}; {u1:+.4f}]\n"
            f"  P(best >= {h:.4f}): ours {(ours >= h).mean():.3f}, prototype {(theirs >= h).mean():.3f}; "
            f"difference {m2:+.3f} [{l2:+.3f}; {u2:+.3f}]\n"
            + "".join(f"  mean effort restricted to 2B to reach {h_:.2f}: ours {eo[:, j].mean():.0f}, prototype "
                      f"{et[:, j].mean():.0f}; difference " + "{:+.0f} [{:+.0f}; {:+.0f}]\n".format(*boot_ci(eo[:, j] - et[:, j], rng))
                      for j, h_ in enumerate(HEFF[(N, K)])))


def part2(N, K, B, reps=4):
    exe = os.path.join(REV, "statistics", "s_only")
    theirs = []
    for r in range(reps):
        o = subprocess.run([exe, str(N), str(K), str(B), "40", "20", str(r + 1)], capture_output=True, text=True).stdout
        theirs.append(float(o.split("h*=")[1].split()[0]))
    ours = []
    for r in range(reps):
        v = []
        for li in range(40):
            F = nk.make_landscape(N, K, np.random.default_rng([95, N, K, r, li]))
            v.append(nk.run(F, N, "S", 50, 3, B, 960_000 + 100 * r + li, 20, cps=[B])["cp_best"][:, 0])
        ours.append(float(np.median(np.concatenate(v))))
    return (f"N={N} K={K} B={B}, median of the best height within B (40 landscapes x 20 pairs, {reps} sets):\n"
            f"  ours       {' '.join(f'{x:.4f}' for x in ours)}\n"
            f"  reviewer   {' '.join(f'{x:.4f}' for x in theirs)}\n")


if __name__ == "__main__":
    txt = part1(18, 8, 2000) + part1(22, 10, 4000) + part2(18, 8, 2000) + part2(22, 10, 4000, reps=10)
    print(txt)
    open(os.path.join(HERE, "results", "compare_S.txt"), "w").write(txt)
