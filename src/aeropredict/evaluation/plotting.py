"""Shared Matplotlib styling and export for the benchmark figures."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

PALETTE = ("#087E8B", "#325C9C", "#C95834", "#6A5086")
THEME = {
    "figure.facecolor": "white",
    "axes.facecolor": "#F5F8FB",
    "axes.edgecolor": "#C6D2DF",
    "axes.labelcolor": "#26374A",
    "text.color": "#14283C",
    "grid.color": "#DFE7EF",
    "axes.axisbelow": True,
    "axes.titleweight": "semibold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
}


def save_figure(figure: Figure, directory: Path, name: str) -> Path:
    """Save a PNG with a consistent resolution and release figure memory."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    figure.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path
