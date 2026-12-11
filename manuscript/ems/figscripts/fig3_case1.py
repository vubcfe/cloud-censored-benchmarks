"""Figure 3: Case 1 results. (a) true hidden term over the bound of each rung, (b) margin at the scene rung against what happened."""
import json
import numpy as np, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *  # noqa: F403

R = {b: json.loads((RES / f"lst_{b}.json").read_text()) for b in ("time", "weather")}; rng = np.random.default_rng(3); G = [("cell", "cell"), ("scene", "scene"), ("block", "block"), ("all", "all\nhidden")]
fig = plt.figure(figsize=(W, 3.25)); ga = fig.add_gridspec(1, 1, left=0.075, right=0.455, top=0.92, bottom=0.235); gb = fig.add_gridspec(1, 1, left=0.735, right=0.985, top=0.92, bottom=0.235)
ax = fig.add_subplot(ga[0]); ax.axhspan(1, 1e4, color=SOFT, lw=0); ax.axhline(1, color=INK2, lw=0.8)
for k, (g, _) in enumerate(G):
    for j, (b, col) in enumerate((("time", ORANGE), ("weather", BLUE))):
        v = np.array([abs(p["T"]) / p["groups"][g]["bound"] for w in R[b]["windows"] for p in w["pairs"].values()]); x = k + (j - 0.5) * 0.42
        ax.plot(x + rng.uniform(-0.14, 0.14, len(v)), np.maximum(v, 0.012), "o", ms=2.2, color=col, alpha=0.55, mew=0); ax.plot([x - 0.17, x + 0.17], [np.median(v)] * 2, color=INK, lw=1.4)
        ax.text(x, 480, f"{100 * np.mean(v <= 1):.0f}%", ha="center", va="center", fontsize=6.2, color=INK)
ax.set_yscale("log"); ax.set_ylim(0.01, 900); ax.set_yticks([0.01, 0.1, 1, 10, 100]); ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"]); ax.minorticks_off(); ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in G]); ax.set_xlim(-0.55, 3.55)
ax.set_ylabel("true hidden term / bound"); ax.set_title("(a) Does the bound hold?"); ax.text(-0.5, 1.15, "bound fails", fontsize=6.5, color=INK2, va="bottom")
ax = fig.add_subplot(gb[0]); P = list(R["weather"]["windows"][0]["pairs"]); rho = {p: np.array([w["pairs"][p]["groups"]["scene"]["rho"] for w in R["weather"]["windows"]]) for p in P}
bad = {p: np.array([np.sign(w["pairs"][p]["D0"]) != np.sign(w["pairs"][p]["D_true_used"]) for w in R["weather"]["windows"]]) for p in P}; O = sorted(P, key=lambda p: np.median(rho[p])); ax.axvspan(1, 100, color="#e3f6f1", lw=0); ax.axvline(1, color=INK2, lw=0.8)
for i, p in enumerate(O):
    y = i + np.linspace(-0.26, 0.26, 12)[rng.permutation(12)]; r = np.maximum(rho[p], 0.011); ax.plot(r[~bad[p]], y[~bad[p]], "o", ms=3, mfc="#a9a9a9", mew=0); ax.plot(r[bad[p]], y[bad[p]], "X", ms=5, color=ORANGE, mew=0.4, mec="white")
ax.set_xscale("log"); ax.set_xlim(0.009, 30); ax.set_xticks([0.01, 0.1, 1, 10]); ax.set_xticklabels(["0.01", "0.1", "1", "10"]); ax.minorticks_off(); ax.set_yticks(range(len(O))); ax.set_yticklabels([p.replace("|", " – ") for p in O], fontsize=6.5); ax.set_ylim(-0.6, len(O) - 0.4); ax.tick_params(axis="y", length=0)
ax.set_xlabel("margin ρ at the scene rung"); ax.set_title("(b) Does the order hold?"); ax.grid(axis="y", lw=0.3); ax.set_axisbelow(True)
h = [Line2D([], [], marker="o", ls="", color=ORANGE, ms=4), Line2D([], [], marker="o", ls="", color=BLUE, ms=4), Line2D([], [], color=INK, lw=1.4), Line2D([], [], marker="o", ls="", color="#a9a9a9", ms=4), Line2D([], [], marker="X", ls="", color=ORANGE, ms=5.5)]
fig.legend(h[:3], ["interpolation in time", "weather-adjusted", "median"], loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=3, handletextpad=0.2, columnspacing=1.0); fig.legend(h[3:], ["order correct", "order wrong over all cells"], loc="lower right", bbox_to_anchor=(0.995, 0.0), ncol=2, handletextpad=0.2, columnspacing=1.0)
print("wrong, smallest and largest margin", min(rho[p][bad[p]].min() for p in P if bad[p].any()), max(rho[p][bad[p]].max() for p in P if bad[p].any()), sum(b.sum() for b in bad.values())); save(fig, "Figure_3")
