"""Shared figure style for the notebook and report (static matplotlib)."""

import matplotlib as mpl
import matplotlib.pyplot as plt

# Categorical slots in fixed order (validated reference palette, light mode).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
GRAY, LIGHT_GRAY, INK, INK_2 = "#8a8985", "#c9c8c3", "#0b0b0b", "#52514e"

# Color follows the model, everywhere in the project.
MODEL_COLORS = {"random": LIGHT_GRAY, "linear": GRAY, "mlp_single": GRAY, "mlp_chunk": ORANGE,
                "dp": AQUA, "dp_final": BLUE}
MODEL_LABELS = {"random": "Random", "linear": "Linear (MSE)", "mlp_single": "MLP (MSE)",
                "mlp_chunk": "MLP + chunking (MSE)", "dp": "Diffusion, paper defaults",
                "dp_final": "Diffusion, tuned (ours)"}


def setup():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": LIGHT_GRAY, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]),
    })
    return plt
