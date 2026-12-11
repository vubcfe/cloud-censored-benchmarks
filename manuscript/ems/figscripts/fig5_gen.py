"""Figure 5: Case 2, the ladder on both tracks and its test on implanted clouds (value-dependent implant)."""
import json
import numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *  # noqa: F403

M = ["contextformer_contextformer6M", "simvp_simvp6M", "predrnn_predrnn1M", "convlstm_convlstm1M", "persistence"]; N = dict(zip(M, ["Contextformer", "SimVP", "PredRNN", "ConvLSTM", "persistence"]))
P = [(a, b) for i, a in enumerate(M) for b in M[i + 1:]]; col = lambda p: BLUE if p[1] == "persistence" else ORANGE; G = [("cell", "cell"), ("scene", "scene"), ("minicube", "block"), ("global", "all\nhidden")]
fig = plt.figure(figsize=(W, 2.95)); gs = fig.add_gridspec(1, 2, left=0.085, right=0.655, top=0.91, bottom=0.25, wspace=0.07); gc = fig.add_gridspec(1, 1, left=0.765, right=0.99, top=0.91, bottom=0.25); a0 = fig.add_subplot(gs[0]); A = [a0, fig.add_subplot(gs[1], sharey=a0)]
for ax, (k, t) in zip(A, (("ood-t", "(a) Test track, 2021–2022"), ("val", "(b) Validation track, 2020"))):
    L = json.loads((RES / f"ladder_{k}.json").read_text()); c = L["calibration"]; ax.axhspan(1, 1e6, color="#e3f6f1", lw=0); ax.axvspan(2.5, 3.3, color="#ececec", lw=0); ax.text(2.9, 0.013, "size not\nsupported", fontsize=6, color=INK2, ha="center", va="bottom"); ax.axhline(1, color=INK2, lw=0.8)
    for p in P:
        r = L["pairs"]["|".join(p)]; y = [r["delta_star"][g] / (c[f"{g}_c"]["0.95"] if g != "global" else c["global_upper"]) for g, _ in G]; ax.plot(range(4), y, "-", color=col(p), lw=1, alpha=0.75)
        for x, v in enumerate(y):
            ax.plot(x, v, "o", ms=3.8, color=col(p), mfc=col(p) if v >= 1 and x < 3 else "white", mew=0.9, zorder=3)
    ax.set_yscale("log"); ax.set_ylim(0.01, 5000); ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in G]); ax.set_xlim(-0.3, 3.3); ax.set_title(t); ax.minorticks_off(); ax.grid(axis="y"); ax.set_axisbelow(True)
A[1].tick_params(labelleft=False); A[0].set_ylabel("margin ρ"); A[0].text(-0.22, 1.2, "robust", fontsize=6.5, color=INK2, va="bottom")
ax = fig.add_subplot(gc[0]); I = json.loads((RES / "rearrange_ood-t.json").read_text())["implant"]["pairs"]; rng = np.random.default_rng(1); ax.axhspan(1, 1e6, color=SOFT, lw=0); ax.axhline(1, color=INK2, lw=0.8)
for x, (g, _) in enumerate(G):
    for p in P:
        ax.plot(x + rng.uniform(-0.2, 0.2), max(I["|".join(p)]["ratio"]["global" if g == "global" else f"box_{g}"], 1e-3), "o", ms=3.2, color=col(p), mew=0, alpha=0.85)
ax.set_yscale("log"); ax.set_ylim(0.001, 300); ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in G]); ax.set_xlim(-0.5, 3.5); ax.minorticks_off(); ax.set_ylabel("true hidden term / bound", labelpad=1); ax.set_title("(c) Implanted clouds"); ax.text(-0.42, 1.2, "bound fails", fontsize=6.5, color=INK2, va="bottom"); ax.grid(axis="y"); ax.set_axisbelow(True)
h = [Line2D([], [], color=ORANGE, marker="o", ms=4, lw=1), Line2D([], [], color=BLUE, marker="o", ms=4, lw=1), Line2D([], [], color=INK2, marker="o", ms=4, lw=0), Line2D([], [], color=INK2, marker="o", mfc="white", ms=4, lw=0)]
fig.legend(h, ["two published networks", "network and persistence", "robust", "not robust"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.6); save(fig, "Figure_5")
