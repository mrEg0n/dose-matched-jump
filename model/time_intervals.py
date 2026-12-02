"""Confidence intervals for the time measures of the modular replica (no new simulations).

Reads results/portable/block_b5_replica1/per_landscape.json (written by
FAMILY=block REPLICA=1 python3 portable.py) and reports, per w and T, the restricted mean time in turns
to reach h* (rmst_h) and the global maximum (rmst_max) for every condition, and the paired difference from S|50
as a percentage of S (positive = faster than silence). Pairs that never arrive count as the whole run, so the
measure mixes speed and success. Bootstrap over landscapes (4000 resamples, seed 0), 95% percentile interval.
Output: results/portable/block_b5_replica1/time.txt
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "results", "portable", "block_b5_replica1")


def boot_ratio(a, s, nb=4000, seed=0):
    """100 * (mean(s) - mean(a)) / mean(s), resampling landscapes jointly."""
    a, s = np.asarray(a), np.asarray(s)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (nb, len(a)))
    bs = 100 * (s[idx].mean(1) - a[idx].mean(1)) / s[idx].mean(1)
    return 100 * (s.mean() - a.mean()) / s.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main():
    rr = json.load(open(os.path.join(D, "per_landscape.json")))
    ws = sorted({r["w"] for r in rr})
    keys = [k for k in rr[0]["res"] if k != "S|50"]
    L = ["Restricted mean time in turns (pairs that never arrive count as the whole run) and difference from S|50 in % of S",
         "(positive = earlier than silence); 95% bootstrap interval paired over landscapes.", ""]
    for w in ws:
        q = sorted([r for r in rr if r["w"] == w], key=lambda r: r["li"])
        L.append(f"w = {w}  ({len(q)} landscapes)")
        for meas, lab in (("rmst_h", "to h*"), ("rmst_max", "to the global max")):
            s = [r["res"]["S|50"][meas] for r in q]
            L.append(f"  time {lab}: S {np.mean(s):.0f} turns")
            for k in keys:
                a = [r["res"][k][meas] for r in q]
                d, lo, hi = boot_ratio(a, s)
                L.append(f"    {k:10}{np.mean(a):7.0f}   {d:+6.1f}% [{lo:+6.1f}; {hi:+6.1f}]")
        L.append("")
    txt = "\n".join(L)
    open(os.path.join(D, "time.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
