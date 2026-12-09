"""Shared matplotlib style so every figure in the project reads as one system.

Categorical colours follow a fixed order (never cycled):
  A tabular = blue, B text = orange, C combined = aqua.
Sequential scales use one hue (light -> dark blue); diverging scales use
blue/orange poles around a neutral grey midpoint.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLOCK_COLORS = {"A": SERIES[0], "B": SERIES[1], "C": SERIES[2]}
NEUTRAL = "#8c8c8c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eaf2fc", "#9cc3f0", "#257de0", "#0b3d78"])
DIV = LinearSegmentedColormap.from_list("div_bo", ["#1f63b3", "#9cc3f0", "#eeeeee", "#f7b48f", "#c4501b"])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.prop_cycle": plt.cycler(color=SERIES), "legend.frameon": False,
        "lines.linewidth": 2,
    })


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
