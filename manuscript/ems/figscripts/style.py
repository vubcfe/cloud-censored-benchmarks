"""Figure style (Elsevier). Categorical order blue, orange, aqua, yellow was checked for color-blind separation; hidden or neutral marks are gray."""
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.5, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": "#191919", "xtick.color": "#555555", "ytick.color": "#555555", "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "grid.color": "#e7e7e7", "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "font.family": "DejaVu Sans", "axes.titlelocation": "left"})
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"; INK, INK2, BASE, SOFT = "#191919", "#555555", "#b5b5b5", "#f4f4f4"
W = 6.5; HERE = Path(__file__).resolve().parent; OUT = HERE.parent; RES = OUT.parents[1] / "results"; ERA = Path(__import__("os").environ.get("ERA", "era5"))


(OUT / "figures").mkdir(exist_ok=True); (OUT / "extras").mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / "figures" / f"{name}.png", dpi=200); print("saved", name)
