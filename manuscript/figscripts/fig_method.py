"""Method schematic: (a) the two identification routes of the audit; (b) one cloudy run under the speed bound, with the
cellwise intervals, the two envelope paths and an admissible path. Panel (b) is an illustration with made-up values."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as MPath
from figstyle import *  # noqa: F403

fig = plt.figure(figsize=(W2, 2.75))
axa = fig.add_axes([0.0, 0.0, 0.55, 1.0]); axa.set_axis_off(); axa.set_xlim(0, 10); axa.set_ylim(0, 6.55)
axb = fig.add_axes([0.62, 0.17, 0.365, 0.68])


def box(ax, x, y, w, text, fc="#f4f4f4", ec=BASE, fs=6.2, dy=0.37):
    lines = text.split("\n")
    h = 0.22 + dy * len(lines)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=0.6))
    for i, ln in enumerate(lines):
        ax.text(x + 0.14, y + h - 0.13 - i * dy, ln, fontsize=fs, va="top", ha="left", color=INK,
                fontweight="bold" if i == 0 else "normal")
    return h


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2,
                                                                  shrinkA=0, shrinkB=0, mutation_scale=7))


def elbow(ax, *pts):
    """arrow along right-angled segments, drawn as one path so that the corner is clean"""
    ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle="-|>", lw=0.7, color=INK2, shrinkA=0, shrinkB=0,
                                 mutation_scale=7, joinstyle="miter", capstyle="butt"))


axa.text(0.1, 6.5, "(a) Two routes from a cloud-censored benchmark to the all-sky skill", fontsize=7, va="top", color=INK)
box(axa, 2.6, 4.6, 4.8, "Benchmark data\nforecasts $\\hat Y^m_{ij}$ on every target cell\nNDVI $Y_{ij}$ only where clear ($R_{ij}=1$)",
    fc="#ffffff")
box(axa, 0.1, 1.95, 4.6, "A1  MAR given weather\n$\\pi$: clear-sky probability given weather,\n      season, lead and land cover\n"
    "Hájek IPW estimate of $\\theta_m$\npaired cube bootstrap, Holm\ntestable part: neighbours, forecasts", fc="#e8f1fc", ec=BLUE)
box(axa, 5.3, 1.95, 4.6, "A2  Bounds without MAR\nspeed bound $v(q)$: intervals $I_{ij}(v)$\n"
    "bounds on $\\theta_m$, $\\Delta_{mk}$; ambiguity $A_{mk}$\nbreakdown quantile $q^*_{mk}$\n"
    "ladder: one shift per cell, scene,\n      minicube, class or all cells", fc="#fdeee6", ec=ORANGE)
box(axa, 0.1, 0.25, 4.6, "Check: implanted clouds\ncoverage of $I_{ij}(v)$ and of each rung;\nerrors of the clear-sky and IPW scores",
    fc="#ffffff")
box(axa, 5.3, 0.25, 4.6, "Report: censoring card\nclear share, AUC, weighted skill,\nbounds, $q^*$, robust ladder rungs",
    fc="#ffffff")
# from the west and east sides of the data block, then straight down into A1 and A2
elbow(axa, (2.58, 5.265), (1.3, 5.265), (1.3, 4.41)); elbow(axa, (7.42, 5.265), (8.7, 5.265), (8.7, 4.41))
arrow(axa, 1.3, 1.93, 1.3, 1.60); arrow(axa, 8.7, 1.93, 8.7, 1.60); arrow(axa, 4.7, 0.92, 5.3, 0.92)

# (b) one cloudy run
ta, tb, ya, yb, v = 0.0, 30.0, 0.62, 0.50, 0.012
t = np.linspace(ta, tb, 301)
up = np.minimum(ya + v * (t - ta), yb + v * (tb - t))
lo = np.maximum(ya - v * (t - ta), yb - v * (tb - t))
axb.add_patch(Polygon(np.column_stack([np.r_[t, t[::-1]], np.r_[up, lo[::-1]]]), closed=True, fc="#fdeee6", ec="none"))
axb.plot(t, up, color=ORANGE, lw=1.2); axb.plot(t, lo, color=ORANGE, lw=1.2)
th = np.array([5, 10, 15, 20, 25.0])
uh = np.minimum(ya + v * (th - ta), yb + v * (tb - th)); lh = np.maximum(ya - v * (th - ta), yb - v * (tb - th))
for x, a, b in zip(th, lh, uh):
    axb.plot([x, x], [a, b], color=INK2, lw=2.4, solid_capstyle="butt", alpha=0.55)
pth = np.array([ya, 0.66, 0.62, 0.56, 0.50, 0.49, yb])
axb.plot(np.r_[ta, th, tb], pth, color=INK, lw=0.8, ls=(0, (2, 1.5)))
fm = np.linspace(0.55, 0.455, 7); fk = np.linspace(0.70, 0.64, 7)
axb.plot(np.r_[ta, th, tb], fm, color=BLUE, lw=1.1); axb.plot(np.r_[ta, th, tb], fk, color=AQUA, lw=1.1)
axb.plot([ta, tb], [ya, yb], "o", color=INK, ms=4.5, zorder=5)
axb.text(11.5, 0.748, "upper envelope $u$", fontsize=6, color=ORANGE, ha="left", va="bottom")
axb.text(21, 0.385, "lower envelope $l$", fontsize=6, color=ORANGE, ha="left", va="top")
axb.text(-0.8, ya, "$y^-$", fontsize=6.5, ha="right", va="center"); axb.text(30.8, yb, "$y^+$", fontsize=6.5, ha="left", va="center")
axb.text(30.8, 0.64, "$\\hat Y^k$", fontsize=6.5, color=AQUA, va="center")
axb.text(30.8, 0.445, "$\\hat Y^m$", fontsize=6.5, color=BLUE, va="center")
axb.annotate("$I_{ij}(v)$", xy=(5, 0.575), xytext=(-1.5, 0.45), fontsize=6.5, color=INK2,
             arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
axb.annotate("admissible path", xy=(17.5, 0.53), xytext=(21.5, 0.715), fontsize=6, color=INK,
             arrowprops=dict(arrowstyle="-", lw=0.5, color=INK))
axb.set_xlim(-3, 34); axb.set_ylim(0.33, 0.78)
axb.set_xticks([0, 5, 10, 15, 20, 25, 30]); axb.set_xticklabels(["clear", "", "", "hidden", "", "", "clear"])
axb.set_yticks([]); axb.spines["left"].set_visible(False)
axb.set_xlabel("steps of one cloudy run (5 days apart)")
axb.set_title("(b) One cloudy run under the speed bound", loc="left", pad=14)
save(fig, "fig_method")
