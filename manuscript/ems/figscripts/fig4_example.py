"""Figure 4: one GreenEarthNet minicube and one pixel (adapted from ../../figscripts/fig_example.py)."""
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[3]); EX = ROOT + "/manuscript/figscripts/example/example.npz"
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from style import *  # noqa: F403

E = np.load(EX)
CUBE = str(E["cube"])
b = {"s2_B02": E["B02"], "s2_B03": E["B03"], "s2_B04": E["B04"], "s2_B8A": E["B8A"]}
scl, dl, lc, t = E["scl"], E["dl"], E["lc"], E["t"]
ndvi = np.clip((b["s2_B8A"] - b["s2_B04"]) / (b["s2_B8A"] + b["s2_B04"] + 1e-8), -1, 1)
clear = (dl < 1) & np.isin(scl, [1, 2, 4, 5, 6, 7]) & np.isfinite(ndvi)
veg = np.isin(lc, [10, 20, 30, 40])
cf = np.array([1 - clear[s][veg].mean() for s in range(30)])
cand = [s for s in range(10, 30) if 0.35 <= cf[s] <= 0.7]
s_star = cand[len(cand) // 2] if cand else 10 + int(np.argmin(np.abs(cf[10:] - 0.5)))
cfp = E["cfp"]
# pixel: vegetation, >= 3 hidden target steps with clear steps on both sides, large NDVI range
Y = np.where(clear, ndvi, np.nan).reshape(30, -1).T
best, pix = -1, None
for i in np.flatnonzero(veg.ravel()):
    y = Y[i]; tg = np.isfinite(y[10:])
    if (~tg).sum() < 4 or tg.sum() < 8 or not np.isfinite(y[:10]).any():
        continue
    sc = np.nanmax(y) - np.nanmin(y) + 0.05 * (~tg[s_star - 10] if True else 0)
    if not np.isfinite(y[s_star]) and sc > best:
        best, pix = sc, i
r0, c0 = divmod(pix, 128)
res = json.load(open(f"{ROOT}/results/stageB_ood-t.json"))
v95 = res["Q3"]["v95"][str(int(lc[r0, c0]))]

fig = plt.figure(figsize=(W, 4.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.0], hspace=0.50, wspace=0.08, left=0.07, right=0.93, top=0.95, bottom=0.09)
rgb = np.stack([b["s2_B04"][s_star], b["s2_B03"][s_star], b["s2_B02"][s_star]], -1)
rgb = np.clip(rgb / np.nanpercentile(rgb, 99), 0, 1); rgb = np.nan_to_num(rgb)
date = lambda s: np.datetime64("1950-01-01") + np.timedelta64(int(t[s]), "D")
ax = fig.add_subplot(gs[0, 0]); ax.imshow(rgb, interpolation="nearest")
ax.set_title(f"(a) True color, {date(s_star)}", loc="left")
ax2 = fig.add_subplot(gs[0, 1])
nd = np.where(clear[s_star], ndvi[s_star], np.nan)
im = ax2.imshow(nd, cmap="YlGn", vmin=0, vmax=0.9, interpolation="nearest")
ax2.imshow(np.where(~clear[s_star], 1, np.nan), cmap=ListedColormap(["#c2c2c2"]), interpolation="nearest")
ax2.set_title("(b) Target NDVI, gray = hidden", loc="left")
ax3 = fig.add_subplot(gs[0, 2])
ax3.imshow(cfp[s_star - 10], cmap="YlGn", vmin=0, vmax=0.9, interpolation="nearest")
ax3.set_title(f"(c) Contextformer, lead {5 * (s_star - 9)} d", loc="left")
for a in (ax, ax2, ax3):
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    a.plot(c0, r0, marker="s", ms=5, mfc="none", mec="#ec4647", mew=1.0)
cb = fig.colorbar(im, ax=[ax2, ax3], fraction=0.025, pad=0.01); cb.ax.tick_params(labelsize=6.5); cb.set_label("NDVI", fontsize=7)

ax4 = fig.add_subplot(gs[1, :])
d = t - t[0]
y = Y[pix]
ax4.axvspan(d[0] - 2.5, d[9] + 2.5, color="#f9f9f9", zorder=0)
ax4.text(d[0] + 1, 0.04, "context (model input)", transform=ax4.get_xaxis_transform(), color=INK2, fontsize=7, va="bottom")
ax4.text(d[10] + 1, 0.04, "target window: scored only where clear", transform=ax4.get_xaxis_transform(), color=INK2, fontsize=7, va="bottom")
okc = np.isfinite(y)
ax4.plot(d[okc], y[okc], "o", ms=3.2, color=INK, zorder=4, label="clear observation")
# Lipschitz intervals at hidden target steps
for s in range(10, 30):
    if np.isfinite(y[s]):
        continue
    prev = [j for j in range(s) if np.isfinite(y[j])]; nxt = [j for j in range(s + 1, 30) if np.isfinite(y[j])]
    lo, hi = -1, 1
    if prev:
        j = prev[-1]; lo = max(lo, y[j] - v95 * (d[s] - d[j])); hi = min(hi, y[j] + v95 * (d[s] - d[j]))
    if nxt:
        j = nxt[0]; lo = max(lo, y[j] - v95 * (d[j] - d[s])); hi = min(hi, y[j] + v95 * (d[j] - d[s]))
    ax4.plot([d[s], d[s]], [lo, hi], color=AQUA, lw=3.0, solid_capstyle="butt", alpha=0.9, zorder=2)
    ax4.axvline(d[s], color='#e7e7e7', lw=0.6, zorder=1)
ax4.plot([], [], color=AQUA, lw=3, label="hidden: rate-of-change bound")
pred = cfp[:, r0, c0]
ax4.plot(d[10:], pred, color=BLUE, lw=1.2, zorder=3, label="Contextformer forecast")
last = y[:10][np.isfinite(y[:10])][-1]
ax4.plot(d[10:], np.full(20, last), color=ORANGE, lw=1.2, ls="--", zorder=3, label="persistence")
ax4.axvline(d[s_star], color="#ec4647", lw=0.6, ls=":")
ax4.set_xlabel("days since first context image"); ax4.set_ylabel("NDVI")
ax4.set_xlim(d[0] - 3, d[-1] + 3); ax4.set_ylim(-0.1, 1.08)
ax4.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=7, handlelength=1.6)
ax4.text(0.0, 1.13, f"(d) The pixel marked in (a)–(c), { {10:'tree cover',20:'shrubland',30:'grassland',40:'cropland'}[int(lc[r0, c0])]}", transform=ax4.transAxes, ha="left", va="bottom", fontsize=8)
save(fig, "Figure_4")
print("cube", CUBE, "date", date(s_star), "cloud share", round(cf[s_star], 2), "pixel", r0, c0, "v95", v95)
