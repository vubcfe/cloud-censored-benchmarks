"""Figure 1: the four rungs on a toy grid of places by dates, and the range of the score difference each allows."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from style import *  # noqa: F403

rng = np.random.default_rng(4); NB, NP, T = 2, 4, 7; n = NB * NP; hid = np.zeros((n, T), bool)
for b, days in enumerate(((1, 2, 5), (0, 3, 4))):                       # whole scenes mostly hidden, some partly
    hid[b * NP:(b + 1) * NP, list(days)] = rng.random((NP, len(days))) < 0.85
blk = np.repeat(np.arange(NB), NP); m = np.array([[0, -0.75, 1.15, 0, 0, 0.75, 0], [-1.25, 0, 0, 0.8, -0.75, 0, 0]])[blk]; d = m + rng.normal(0, 0.85, (n, T))          # disagreement b
grp = {"cell": np.arange(n * T).reshape(n, T), "scene": blk[:, None] * T + np.arange(T), "block": np.repeat(blk[:, None], T, 1), "all": np.zeros((n, T), int)}
fig = plt.figure(figsize=(W, 2.35)); gs = fig.add_gridspec(1, 4, left=0.04, right=0.70, top=0.93, bottom=0.25, wspace=0.12); ge = fig.add_gridspec(1, 1, left=0.775, right=0.985, top=0.80, bottom=0.34); S = {}
LAB = {"cell": "(a) Cell", "scene": "(b) Scene", "block": "(c) Block", "all": "(d) All hidden"}; SUB = {"cell": "each hidden cell\nits own sign", "scene": "one sign per\nsmall area and date", "block": "one sign per\nsmall area", "all": "one sign\nfor all"}
for j, (g, gid) in enumerate(grp.items()):
    ax = fig.add_subplot(gs[j]); i = np.unique(gid[hid], return_inverse=True)[1]; B = np.bincount(i, d[hid]); sg = np.sign(B)[i]; S[g] = np.abs(B).sum() / (n * T); s = np.zeros((n, T)); s[hid] = sg
    for p in range(n):
        for t in range(T):
            y = n - 1 - p - (0.35 if blk[p] else 0); col = "white" if not hid[p, t] else BLUE if s[p, t] > 0 else ORANGE
            ax.add_patch(Rectangle((t, y), 0.92, 0.92, fc=col, ec=BASE if not hid[p, t] else "none", lw=0.5))
            if hid[p, t]:
                ax.text(t + 0.46, y + 0.42, "+" if s[p, t] > 0 else "−", ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
    ax.set_xlim(-0.1, T); ax.set_ylim(-0.5, n + 0.1); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(LAB[g], pad=5); ax.text(T / 2, -0.85, SUB[g], ha="center", va="top", fontsize=7, color=INK2)
    if j == 0:
        ax.text(-0.45, n - NP / 2, "area 1", rotation=90, ha="center", va="center", fontsize=7, color=INK2); ax.text(-0.45, NP / 2 - 0.35, "area 2", rotation=90, ha="center", va="center", fontsize=7, color=INK2)
ax = fig.add_subplot(ge[0]); c, D0 = 0.55, -0.085; ax.axvline(0, color=INK, lw=0.8)
for k, g in enumerate(S):
    r = c * S[g]; y = 3 - k; rob = r < abs(D0); ax.plot([D0 - r, D0 + r], [y, y], color=AQUA if rob else BASE, lw=5, solid_capstyle="butt"); ax.plot(D0, y, "o", color=INK, ms=3.5)
ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels(["cell", "scene", "block", "all"]); ax.set_xticks([0]); ax.set_xticklabels(["0"]); ax.set_ylim(-0.6, 3.6); ax.tick_params(left=False)
ax.set_title("(e) Score difference", pad=5); ax.set_xlabel("a better ← → b better", fontsize=7); ax.spines["left"].set_visible(False)
h = [Rectangle((0, 0), 1, 1, fc="white", ec=BASE, lw=0.5), Rectangle((0, 0), 1, 1, fc=BLUE), Rectangle((0, 0), 1, 1, fc=ORANGE), Rectangle((0, 0), 1, 1, fc=BASE), Rectangle((0, 0), 1, 1, fc=AQUA)]
fig.legend(h, ["observed", "hidden, shifted up", "hidden, shifted down", "order can be reversed", "order is robust"], loc="lower center", ncol=5, handlelength=1, handleheight=1, columnspacing=1.4, handletextpad=0.5, bbox_to_anchor=(0.5, -0.02))
print({k: round(v, 3) for k, v in S.items()}); save(fig, "Figure_1")
