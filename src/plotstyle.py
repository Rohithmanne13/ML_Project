"""One consistent, accessible chart style for every figure in the project.

Palette: validated categorical order (blue, orange, aqua, yellow, magenta, green,
violet, red) used in FIXED order, never cycled; one hue (blue) for magnitude;
recessive grid and axes; thin marks; no dual axes.  Comparisons across more than
eight models use a single hue with the best / highlighted bar in orange.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = CAT
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SPLIT_COLORS = {"train": "#f2f2f2", "val": "#fdf0e6", "test": "#e6f0fc"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "legend.frameon": False, "axes.prop_cycle": matplotlib.cycler(color=CAT),
})


def savefig(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def shade_splits(ax, protocol, label=True):
    """Shade the validation and test windows on a time axis."""
    import pandas as pd
    for name, a, b in (("val", protocol.val_start, protocol.val_end), ("test", protocol.test_start, protocol.test_end)):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color=SPLIT_COLORS[name], zorder=0)
        if label:
            ax.text(pd.Timestamp(a), 1.0, f" {name}", transform=ax.get_xaxis_transform(), va="top",
                    fontsize=8.5, color=TEXT2)


def bar_highlight(ax, labels, values, highlight=None, fmt="{:.3f}", horizontal=True, color=BLUE):
    """Single-hue bar chart with optional highlighted bars and direct value labels."""
    highlight = set(highlight or [])
    cols = [ORANGE if l in highlight else color for l in labels]
    if horizontal:
        bars = ax.barh(labels, values, color=cols, height=0.7)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for b, v in zip(bars, values):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center",
                    fontsize=8.5, color=TEXT)
    else:
        bars = ax.bar(labels, values, color=cols, width=0.7)
        ax.grid(axis="x", visible=False)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom",
                    fontsize=8.5, color=TEXT)
    return bars
