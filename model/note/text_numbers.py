"""Numbers cited in the text of the note that are not plotted (no new simulations; reads saved results).

Writes text_numbers.txt. Intervals: 95% percentile bootstrap over landscapes (4000 resamples, seed 0),
paired within landscape.

Inputs:
  ../results/portable/block_b5_replica1/per_landscape.json   (block family, replica, 200 landscapes)
  ../results/portable/block_b5_replica1/mechanism.json      (block counts, first 100 landscapes)
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results", "portable", "block_b5_replica1")
L = []


def boot(x, nb=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def put(tag, v, scale=1.0, fmt="{:+.1f}"):
    m, lo, hi = (scale * u for u in v)
    L.append(f"{tag:52}" + fmt.format(m) + " [" + fmt.format(lo) + "; " + fmt.format(hi) + "]")


rr = json.load(open(os.path.join(R, "per_landscape.json")))
w1 = sorted([r for r in rr if r["w"] == 1.0], key=lambda r: r["li"])


def d(a, b):
    return boot([r["res"][a]["succ"] - r["res"][b]["succ"] for r in w1])


L.append(f"Block family, w = 1, replica ({len(w1)} landscapes x 20 pairs); success differences in points")
put("C(6)|50 - TP|50", d("C(6)|50", "TP|50"), 100)
L.append("")
L.append("Exchange shares at w = 1, T = 50 (mean over landscapes, % of scheduled exchanges)")
for c in ("C(6)|50", "V(6)|50", "TP|50", "V(N)|50"):
    ne = 100 * np.mean([r["res"][c]["no_effect"] for r in w1]); ef = 100 * np.mean([r["res"][c]["eff"] for r in w1])
    L.append(f"  {c:10} no effect (best points coincide) {ne:5.1f}%   with effect {ef:5.1f}%")
# V(6) replays the dose of C(6) at the same calendar exchange, but drops it when the best points of its own pair
# coincide (core.c, exchange()). The exchange calendar is the same in both runs, so the dropped share is
# 1 - (exchanges with effect in V) / (exchanges with effect in C), pooled over landscapes, whole run.
dropped = 1 - np.mean([r["res"]["V(6)|50"]["eff"] for r in w1]) / np.mean([r["res"]["C(6)|50"]["eff"] for r in w1])
L.append(f"  doses of C(6)|50 dropped by V(6)|50 (its best points coincide): {100*dropped:.1f}%")
L.append("")
L.append("Grid of m and T at w = 1: success - S (points)")
for T in (10, 50, 200):
    L.append(f"  T = {T:3}: " + "  ".join(f"C({m}) {100*np.mean([r['res'][f'C({m})|{T}']['succ'] - r['res']['S|50']['succ'] for r in w1]):+5.1f}"
                                         for m in (1, 3, 6, 11)) +
             f"  TP {100*np.mean([r['res'][f'TP|{T}']['succ'] - r['res']['S|50']['succ'] for r in w1]):+5.1f}")
L.append("Paired comparisons along m and T, w = 1 (points)")
for a, b in (("C(3)|10", "C(6)|10"), ("C(6)|50", "C(11)|50"), ("C(11)|200", "C(6)|200"),
             ("C(6)|50", "C(6)|10"), ("C(6)|50", "C(6)|200"), ("C(11)|50", "C(11)|10"), ("C(11)|50", "C(11)|200")):
    put(f"  {a} - {b}", d(a, b), 100)
L.append("")
mec = json.load(open(os.path.join(R, "mechanism.json")))
L.append(f"Blocks at B, w = 1, T = 50, {len(mec)} landscapes: held only by the agent with fewer solved blocks "
         "(union minus better)")
for n in ("S", "C(6)", "TP"):
    put(f"  {n}", boot([r[n]["pair"][2] - r[n]["pair"][3] for r in mec]), 1.0, "{:.2f}")
put("  C(6) - S", boot([(r["C(6)"]["pair"][2] - r["C(6)"]["pair"][3]) - (r["S"]["pair"][2] - r["S"]["pair"][3])
                        for r in mec]), 1.0, "{:+.2f}")

open(os.path.join(HERE, "text_numbers.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
