"""Fig. 2 of the note: the stranger control (reads ../results/portable/block_b5_replica1/stranger.json; no runs).

Rows: w = 0 (plain NK) and w = 1 (block landscape). Columns: partner content minus stranger content, C(m) - X(m);
stranger content minus its matched jump, X(m) - V_X(m); stranger content minus silence, X(m) - S.
Solid: X (always copies); dashed: X+ (copies only when the stranger is ahead of the receiver). Third column:
the dotted line is the post hoc baseline S3 - S (silence plus a free stranger whose best point counts).
Bands: 95% bootstrap over landscapes (4000 resamples, seed 0), paired within landscape. T = 50, 200 landscapes.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import plotstyle as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

R = os.path.join(HERE, "..", "results", "portable", "block_b5_replica1", "stranger.json")
MS = [1, 3, 6, 11]
COL = {"X": "#7a4fc4", "X+": "#7a4fc4"}
GREY = "#8a8a85"


def boot(x, nb=4000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main():
    rr = json.load(open(R))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.3, hspace=0.3))
    cols = [("C({m})", "{k}({m})", "partner $-$ stranger\nC$(m)$ $-$ X$(m)$"),
            ("{k}({m})", "V{k}({m})", "stranger $-$ its matched jump\nX$(m)$ $-$ V$_{\mathrm{X}}(m)$"),
            ("{k}({m})", "S", "stranger $-$ silence\nX$(m)$ $-$ S")]
    for i, w in enumerate((0.0, 1.0)):
        q = sorted([r for r in rr if r["w"] == w], key=lambda r: r["li"])
        for j, (a, b, title) in enumerate(cols):
            ax = axs[i, j]
            for k, ls in (("X", "-"), ("X+", "--")):
                v = [boot([100 * (r["res"][a.format(k=k, m=m)]["succ"] - r["res"][b.format(k=k, m=m)]["succ"])
                           for r in q]) for m in MS]
                ax.fill_between(MS, [u[1] for u in v], [u[2] for u in v], color=COL[k], alpha=0.12, lw=0)
                ax.plot(MS, [u[0] for u in v], ls=ls, color=COL[k], marker="o" if k == "X" else "s", ms=4,
                        mew=0, lw=1.0)
            ax.axhline(0, zorder=0, **ps.SILENCE)
            if j == 2:   # post hoc baseline: silence plus a free stranger whose best point counts for the pair
                s3 = boot([100 * (r["res"]["S3"]["succ"] - r["res"]["S"]["succ"]) for r in q])
                ax.axhspan(s3[1], s3[2], color="#c9a227", alpha=0.25, lw=0)
                ax.axhline(s3[0], color="#a8861a", lw=1.0, ls=":")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_xticks(MS)
            if i == 0:
                ax.set_title(title)
            if i == 1:
                ax.set_xlabel("variables sent $m$")
            if j == 0:
                ax.set_ylabel(("plain NK ($w=0$)" if w == 0 else "block landscape ($w=1$)") + "\npoints of success")
    from matplotlib.lines import Line2D
    hnd = [Line2D([], [], ls="none", marker="o", ms=4.5, mew=0, color=COL["X"], label="X($m$): always copies"),
           Line2D([], [], ls="none", marker="s", ms=4.5, mew=0, color=COL["X+"],
                  label="X$^{+}$($m$): copies only if the stranger is ahead"),
           Line2D([], [], ls=":", lw=1.0, color="#a8861a", label="S3 $-$ S: free stranger counted")]
    fig.legend(handles=hnd, loc="lower center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False,
               handlelength=2.2, columnspacing=1.6)
    for ax, letter in zip(axs.flat, "abcdef"):
        ps.panel(ax, letter)
    for ax in axs.flat:
        ps.hgrid(ax)
    ps.save_fig(fig, os.path.join(HERE, "fig2.png"))


if __name__ == "__main__":
    ps.apply_style()
    plt.rcParams["savefig.bbox"] = "tight"; plt.rcParams["savefig.pad_inches"] = 0.03
    main()
