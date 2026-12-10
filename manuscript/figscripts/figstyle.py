"""Shared figure style (print, light surface). Categorical order validated with the dataviz palette checker
(blue, orange, aqua, yellow: adjacent CVD dE >= 11.8; contrast < 3:1 for 3 slots, so lines carry direct labels)."""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "grid.color": "#e7e7e7", "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
    "font.family": "DejaVu Sans"})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
W1, W2 = 3.31, 6.85          # Springer single / double column width, inches (84 mm / 174 mm)
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
LC_NAME = {10: "tree cover", 20: "shrubland", 30: "grassland", 40: "cropland"}
MODEL_NAME = {"contextformer_contextformer6M": "Contextformer", "convlstm_convlstm1M": "ConvLSTM",
              "predrnn_predrnn1M": "PredRNN", "simvp_simvp6M": "SimVP", "persistence": "Persistence",
              "trend": "Linear trend"}
MODEL_ORDER = ["contextformer_contextformer6M", "simvp_simvp6M", "predrnn_predrnn1M", "convlstm_convlstm1M",
               "persistence", "trend"]


def save(fig, name):
    __import__("os").makedirs(f"{ROOT}/manuscript/figures", exist_ok=True)
    fig.savefig(f"{ROOT}/manuscript/figures/{name}.pdf")
    fig.savefig(f"{ROOT}/manuscript/figures/{name}.png", dpi=200)
    print("saved", name)
