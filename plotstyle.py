"""Shared figure style for the paper figures (single source of truth).

Usage in any plotting script:
    import plotstyle as ps
    ps.apply_style()
    ...
    ps.panel(ax, "a")          # bold panel label just outside the top-left corner
    ps.save_fig(fig, "results/figX.png")   # writes PNG (600 dpi) + vector PDF

Conventions: Helvetica for text and symbols (Arial where Helvetica is not available),
10 pt base, print-resolution PNG plus a vector PDF (the paper uses the PDF).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"alive": "#2a9d8f", "dead": "#e76f51", "neutral": "#577590"}
TEXT = "#222222"   # all text
AXIS = "#555555"   # axes and ticks
# the zero line = silence S: thin, fine dashes. Period 3.73 pt (dash 60%, gap 40%), a third of the 11.2 pt legend
# sample of Fig. 1 (handlelength 1.6 x 7 pt), which then shows three equal dashes. matplotlib scales the pattern
# by the line width, hence the division by lw.
_PERIOD, _LW = 1.6 * 7 / 3, 0.6
SILENCE = dict(color="#8a8a85", lw=_LW, ls=(0, (0.6 * _PERIOD / _LW, 0.4 * _PERIOD / _LW)))


def _helvetica():
    """Use Helvetica when the system has it. On macOS it ships as a .ttc collection, of which matplotlib reads only
    the first (regular) face; the regular, bold and oblique faces are extracted once into matplotlib's cache folder
    (outside the repository: Helvetica is not redistributable) and registered. Returns False if not possible, and
    the figures then use Arial or DejaVu Sans; the plotted data are the same either way."""
    import os
    src = "/System/Library/Fonts/Helvetica.ttc"
    if not os.path.exists(src):
        return False
    try:
        from fontTools.ttLib import TTCollection
        from matplotlib import font_manager
    except ImportError:
        return False
    import logging
    logging.getLogger("fontTools").setLevel(logging.ERROR)   # Apple-only tables dropped when subsetting: harmless
    out = os.path.join(matplotlib.get_cachedir(), "helvetica_faces")
    os.makedirs(out, exist_ok=True)
    faces = {0: "Helvetica.ttf", 1: "Helvetica-Bold.ttf", 2: "Helvetica-Oblique.ttf", 3: "Helvetica-BoldOblique.ttf"}
    paths = [os.path.join(out, f) for f in faces.values()]
    if not all(os.path.exists(q) for q in paths):
        coll = TTCollection(src)
        for i, f in faces.items():
            coll.fonts[i].save(os.path.join(out, f))
    for q in paths:
        font_manager.fontManager.addfont(q)
    return True


def apply_style():
    fam = "Helvetica" if _helvetica() else "Arial"
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "sans-serif",
        "font.sans-serif": [fam, "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",            # symbols in the same typeface as the text
        "mathtext.rm": fam,
        "mathtext.it": f"{fam}:italic",
        "mathtext.bf": f"{fam}:bold",
        "mathtext.sf": fam,
        "pdf.fonttype": 42,                      # embed TrueType outlines, text stays selectable
        "axes.unicode_minus": True,
        "axes.formatter.use_mathtext": True,
        # one standard for every figure: 8 pt axis labels and titles, 7 pt everything else (ticks, legends,
        # notes inside panels), 9 pt bold panel letters; one text colour, one lighter colour for axes and ticks
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "axes.edgecolor": AXIS,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.major.width": 0.4,
        "ytick.major.width": 0.4,
        "axes.linewidth": 0.4,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
    })


def panel(ax, letter):
    """Bold panel label just outside the top-left corner of the axes (no parentheses)."""
    ax.text(-0.11, 1.06, letter, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="right")


def hgrid(ax, lw=0.3, color="#d9d9d9"):
    """Thin light horizontal lines at the y ticks, except at 0 (where the dashed silence line already is).
    Call once the limits are final, just before saving."""
    lo, hi = ax.get_ylim()
    for y in ax.get_yticks():
        if lo <= y <= hi and abs(y) > 1e-12:
            ax.axhline(y, color=color, lw=lw, zorder=0)
    ax.set_ylim(lo, hi)


def save_fig(fig, out):
    """Save a PNG (at savefig.dpi) and a vector PDF copy next to it."""
    fig.savefig(out)
    fig.savefig(out.rsplit(".", 1)[0] + ".pdf")
    print(f"saved {out} (+pdf)")
