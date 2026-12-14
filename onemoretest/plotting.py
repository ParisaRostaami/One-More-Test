"""One figure style for the whole project.

Colours follow a colour-blind-checked categorical order (validated for
adjacent-pair separation); every method also gets its own marker shape so
identity never relies on colour alone. Text stays in neutral ink.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")                      # render to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

# method -> (colour, marker). Fixed, so a method looks the same in every figure.
STYLE = {
    "PPO":                    ("#2a78d6", "o"),
    "B3 confidence stopping": ("#eb6834", "s"),
    "B3 (tau chosen on validation)": ("#eb6834", "s"),
    "B2 static panel":        ("#1baf7a", "^"),
    "B4 decision tree":       ("#eda100", "D"),
    "B4 (depth chosen on validation)": ("#eda100", "D"),
    "B5 random order":        ("#e87ba4", "v"),
    "B1 full panel (LR)":     (INK_2, "*"),
    "B1 full panel (GBT)":    (INK_2, "P"),
}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # generic order
RHO_RAMP = {1.0: "#86b6ef", 5.0: "#2a78d6", 20.0: "#104281"}       # ordinal blues (light -> dark)


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    })


def style_of(method: str):
    for key, val in STYLE.items():
        if method.startswith(key):
            return val
    return INK_2, "o"


def save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(config.ROOT)}")
