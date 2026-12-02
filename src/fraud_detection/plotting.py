"""Shared matplotlib style and helpers, so every figure in the project looks the same."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from fraud_detection.config import FIGURES_DIR

# Fixed colour per entity: legit is always blue, fraud is always orange.
COLOR_LEGIT: str = "#257de0"
COLOR_FRAUD: str = "#f47230"
COLOR_NEUTRAL: str = "#8a8a8a"
TEXT_PRIMARY: str = "#191919"
TEXT_SECONDARY: str = "#666666"
GRID: str = "#e6e6e6"


def set_style() -> None:
    """Apply a quiet, consistent style: recessive axes/grid, thin marks."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "legend.labelcolor": TEXT_SECONDARY,
            "lines.linewidth": 2,
            "font.size": 10,
        }
    )


def save_fig(fig: Figure, name: str, directory: Path = FIGURES_DIR) -> Path:
    """Save a figure as PNG in ``reports/figures`` and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path)
    return path
