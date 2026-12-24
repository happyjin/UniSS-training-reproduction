"""Matplotlib defaults that follow the Zhuang Liu Lab figure guide.

    import sys; sys.path.insert(0, "<SKILL_DIR>/assets")
    import paper_plot_style as ps
    ps.apply()                                  # fonts, sizes, grid, colors
    fig, ax = ps.figure()                       # landscape, single column
    ax.plot(x, y, label="ours"); ps.round_ticks(ax, y_step=5)
    ps.save(fig, "figures/acc_vs_steps")        # -> .pdf, tight bbox, embedded TrueType fonts

Guide rules encoded here: Arial/Helvetica text close to caption size, landscape plots,
round tick values, faint dashed grid, sharp bars, chosen colors, vector PDF with
whitespace cropped. Colorblind-safe blue-orange colormap for heatmaps.
"""
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# Recommended colors from the guide first, then extra distinguishable ones.
COLORS = ["#483e8c", "#1b76d2", "#dc8969", "#5a9e6f", "#8c8c8c", "#c7a43a"]
BLUE_ORANGE = LinearSegmentedColormap.from_list("blue_orange", ["#1b76d2", "#f7f7f7", "#dc8969"])

# Single-column width of most two-column ML templates is ~3.25 in; full width ~6.75 in.
COLUMN_W, FULL_W = 3.25, 6.75


def _sans_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Arial", "Helvetica", "Helvetica Neue", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros"):
        if name in have:
            return name
    warnings.warn("Arial/Helvetica not installed; falling back to DejaVu Sans. "
                  "Install Arial (or Liberation Sans, metrically identical) for final figures.")
    return "DejaVu Sans"


def apply(font_size=9):
    """font_size ~ caption size of the venue (9 pt suits most 10 pt templates)."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [_sans_font()],
        "mathtext.fontset": "custom",
        "mathtext.rm": _sans_font(),
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 1,
        "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.4,
        "axes.axisbelow": True,
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
        "patch.linewidth": 0,          # sharp bars without outlines
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,            # embed TrueType, no Type 3 fonts
        "ps.fonttype": 42,
        "image.cmap": "viridis",
    })


def figure(width=COLUMN_W, aspect=0.68, ncols=1, nrows=1, **kw):
    """Landscape figure (height = width * aspect, aspect < 1)."""
    if aspect >= 1:
        warnings.warn("guide: line/scatter plots should be wider than tall")
    return plt.subplots(nrows, ncols, figsize=(width, width * aspect), **kw)


def round_ticks(ax, y_step=None, x_step=None):
    """Put ticks on round multiples of the step instead of data-driven values."""
    for step, get, set_ in ((y_step, ax.get_ylim, ax.set_yticks), (x_step, ax.get_xlim, ax.set_xticks)):
        if step:
            lo, hi = get()
            set_(np.arange(np.ceil(lo / step) * step, hi + 1e-9, step))


def save(fig, path):
    """Save as vector PDF (adds .pdf if missing)."""
    if not path.lower().endswith(".pdf"):
        path += ".pdf"
    fig.savefig(path)
    return path
