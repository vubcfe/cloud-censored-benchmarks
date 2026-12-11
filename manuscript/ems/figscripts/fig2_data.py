"""Figure 2: study areas of both cases and one grid point of Case 1 with both baselines."""
from datetime import date, timedelta
import numpy as np, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from style import *  # noqa: F403

Z = np.load("case1.npz"); land = np.load(OUT.parent / "figscripts" / "land110m.npz"); S = np.load(OUT.parent / "figscripts" / "sel.npz"); d0 = date(2021, 4, 1) + timedelta(int(Z["first"])); day = 17
SEQ = ["#fdeadf", "#fbcbb0", "#f7a47a", "#f47230", "#cf5314", "#9c3b0b", "#6b2806"]; SB = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0e3d7e"]
fig = plt.figure(figsize=(W, 6.0)); g1 = fig.add_gridspec(1, 2, left=0.07, right=0.985, top=0.96, bottom=0.47, wspace=0.2); g2 = fig.add_gridspec(1, 1, left=0.085, right=0.985, top=0.372, bottom=0.112)


def base(ax):
    for k in land.files:
        r = land[k]; ax.fill(r[:, 0], r[:, 1], color="#f3f3f3", lw=0.4, ec=BASE, zorder=0)
    ax.set_xlim(-11, 26); ax.set_ylim(35, 62); ax.set_aspect(1.45); ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)", labelpad=1)


ax = fig.add_subplot(g1[0]); base(ax); C, Y = Z["C"][:, day], Z["Y"][:, day] - 273.15; la, lo = Z["lat"], Z["lon"]; b = np.arange(20, 49, 4); cm, nm = ListedColormap(SEQ), BoundaryNorm(b, 7)
ax.scatter(lo[~C], la[~C], c="#c9c9c9", s=4.2, marker="s", lw=0, zorder=2); m = ax.scatter(lo[C], la[C], c=np.clip(Y[C], 20.01, 47.99), cmap=cm, norm=nm, s=4.2, marker="s", lw=0, zorder=3)
p = int(np.flatnonzero((la == 45) & (lo == 20))[0]); ax.plot(20, 45, "o", ms=7, mfc="none", mec=INK, mew=1.1, zorder=5)
cb = fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.035, pad=0.13, ticks=b, extend="both"); cb.set_label("skin temperature where clear (°C)", fontsize=7); cb.ax.tick_params(labelsize=6.5); cb.outline.set_linewidth(0.4)
ax.set_title(f"(a) Case 1: {d0 + timedelta(day):%-d %B %Y}, 12:00 UTC"); print("a: date", d0 + timedelta(day), "clear share", C.mean().round(3), "range", Y[C].min().round(1), Y[C].max().round(1))
ax = fig.add_subplot(g1[1]); base(ax); lat, lon, pc = S["ood-t_lat"], S["ood-t_lon"], S["ood-t_pc"]; u, inv = np.unique(np.load("loc_id.npy"), return_inverse=True); f = lambda v: np.bincount(inv, v) / np.bincount(inv)
b = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]; m = ax.scatter(f(lon), f(lat), c=f(pc), cmap=ListedColormap(SB), norm=BoundaryNorm(b, 6), s=13, ec="white", lw=0.4, zorder=3)
cb = fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.035, pad=0.13, ticks=b); cb.set_label("clear share of target steps, 2021–2022", fontsize=7); cb.ax.tick_params(labelsize=6.5); cb.outline.set_linewidth(0.4); ax.set_title(f"(b) Case 2: {len(u)} benchmark locations")
ax = fig.add_subplot(g2[0]); x = np.arange(30); C, Y, bt, bw = Z["C"][p], Z["Y"][p] - 273.15, Z["bt"][p] - 273.15, Z["bw"][p] - 273.15; ax.axvspan(-0.5, 9.5, color=SOFT, lw=0); ax.text(-0.35, 0.05, "context days", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=7, color=INK2)
ax.plot(x, Y, "-", color=BASE, lw=1, zorder=1); ax.plot(x[~C], Y[~C], "o", ms=4.5, mfc="white", mec=INK2, mew=0.9, zorder=3); ax.plot(x[C], Y[C], "o", ms=4.8, color=INK, zorder=4)
ax.plot(x[~C] - 0.16, bt[~C], "_", ms=7, mew=2, color=ORANGE, zorder=5); ax.plot(x[~C] + 0.16, bw[~C], "_", ms=7, mew=2, color=BLUE, zorder=6)
ax.set_xlim(-0.6, 29.6); tk = [0, 5, 10, 15, 20, 25]; ax.set_xticks(tk); ax.set_xticklabels([f"{d0 + timedelta(i):%-d %b}" for i in tk]); ax.set_ylabel("skin temperature (°C)"); ax.grid(axis="y"); ax.set_axisbelow(True); ax.set_title("(c) One grid point of Case 1 (circle in a)")
ax.set_ylim(min(Y.min(), bw.min()) - 1.5, max(Y.max(), bt.max()) + 2.5)
ax.legend([Line2D([], [], marker="o", ls="", color=INK, ms=4.8), Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4.5), Line2D([], [], marker="_", ls="", color=ORANGE, ms=9, mew=2), Line2D([], [], marker="_", ls="", color=BLUE, ms=9, mew=2)],
          ["observed (clear)", "hidden (cloudy), known here", "filled: interpolation in time", "filled: weather-adjusted"], ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17), columnspacing=1.4, handletextpad=0.2)
h = ~C; h[:10] = False; print("c: mean absolute error on hidden target days", np.abs(bt - Y)[h].mean().round(2), np.abs(bw - Y)[h].mean().round(2), "clear days", C.sum()); save(fig, "Figure_2")
