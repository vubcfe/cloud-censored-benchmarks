"""Graphical abstract: problem, ladder, outcome of Case 1 (numbers read from the result files)."""
import json
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from style import *  # noqa: F403
P = json.loads((RES / "lst_posthoc.json").read_text())["summary"]; S = json.loads((RES / "lst_weather.json").read_text())["summary"]["C2"]["scene"]; A = json.loads((RES / "lst_weather.json").read_text()); n = 120
naive_wrong = sum(np.sign(p["D_clear"]) != np.sign(p["D_true"]) for w in A["windows"] for p in w["pairs"].values())
assert naive_wrong == 15 and S["robust"] == 80 and S["robust_reversed"] == 0 and S["not_robust_reversed"] == 13
plt.rcParams.update({"font.size": 7.5}); fig = plt.figure(figsize=(5.2, 2.08)); rng = np.random.default_rng(2)
def head(x, t, s):
    fig.text(x, 0.93, t, fontsize=7.6, fontweight="bold", color=INK, va="center"); fig.text(x, 0.845, s, fontsize=7.6, fontweight="bold", color=INK, va="center")
head(0.02, "Models are scored", "where observations exist"); head(0.33, "Could the rest reverse", "the order of two models?"); head(0.69, "Tested on 120 orders", "with known hidden values")
ax = fig.add_axes([0.02, 0.19, 0.25, 0.56]); hid = np.zeros((6, 9), bool)
for c, r0, r1 in ((1, 0, 6), (2, 0, 4), (4, 2, 6), (5, 0, 6), (6, 0, 6), (8, 0, 3)): hid[r0:r1, c] = True
for i in range(6):
    for j in range(9): ax.add_patch(Rectangle((j, i), 0.9, 0.9, fc="#c9c9c9" if hid[i, j] else BLUE, lw=0))
ax.set_xlim(0, 9); ax.set_ylim(0, 6); ax.set_aspect("equal"); ax.axis("off")
fig.text(0.145, 0.10, "observed", ha="right", va="center", fontsize=7, color=INK); fig.patches.append(Rectangle((0.022, 0.075), 0.018, 0.05, transform=fig.transFigure, fc=BLUE, lw=0))
fig.text(0.275, 0.10, "hidden", ha="right", va="center", fontsize=7, color=INK); fig.patches.append(Rectangle((0.178, 0.075), 0.018, 0.05, transform=fig.transFigure, fc="#c9c9c9", lw=0))
ax = fig.add_axes([0.46, 0.20, 0.17, 0.54]); ax.axvline(0, color=INK, lw=0.9)
for k, (lab, r) in enumerate((("single cells", 1.0), ("scenes", 0.48), ("blocks", 0.25), ("all hidden", 0.07))):
    ok = r < 0.55; ax.plot([-0.55 - r, -0.55 + r], [3 - k] * 2, color=AQUA if ok else BASE, lw=6, solid_capstyle="butt"); ax.plot(-0.55, 3 - k, "o", color=INK, ms=3)
ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels(["single cells", "scenes", "blocks", "all hidden"], fontsize=7, color=INK); ax.set_xticks([]); ax.tick_params(left=False); ax.set_ylim(-0.6, 3.6)
for s_ in ax.spines.values(): s_.set_visible(False)
fig.text(0.33, 0.10, "Range of the score difference if hidden", fontsize=6.4, color=INK2, va="center"); fig.text(0.33, 0.035, "deviations are shared by …", fontsize=6.4, color=INK2, va="center")
ax = fig.add_axes([0.69, 0.06, 0.30, 0.70]); ax.set_xlim(0, 121); ax.set_ylim(0, 4); ax.axis("off")
ax.text(0, 3.72, "Observed cells alone", fontsize=7, color=INK, va="center"); ax.add_patch(Rectangle((0, 2.82), 105, 0.6, fc="#c9c9c9", lw=0)); ax.add_patch(Rectangle((105.8, 2.82), 15, 0.6, fc=ORANGE, lw=0))
ax.text(120, 2.5, "15 wrong, all “significant”", fontsize=7, color=INK, ha="right", va="center")
ax.text(0, 1.72, "Ladder, weather-based fill", fontsize=7, color=INK, va="center"); ax.add_patch(Rectangle((0, 0.82), 80, 0.6, fc=AQUA, lw=0)); ax.add_patch(Rectangle((80.8, 0.82), 40, 0.6, fc="white", ec=BASE, lw=0.8))
ax.text(0, 0.5, "80 robust, 0 wrong", fontsize=7, color=INK, va="center"); ax.text(120, 0.5, "40 withheld", fontsize=7, color=INK2, ha="right", va="center")
fig.savefig(OUT / "extras" / "graphical_abstract.pdf"); fig.savefig(OUT / "extras" / "graphical_abstract.tif", dpi=520, pil_kwargs={"compression": "tiff_lzw"}); fig.savefig(OUT / "figures" / "graphical_abstract.png", dpi=250)
