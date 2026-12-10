"""Figure 2 (site map coloured by clear share) and Figure 3 (selection diagnostics)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from figstyle import *  # noqa: F403

S = np.load("sel.npz")
land = np.load("land110m.npz")

# ---------------- Figure 2: map
lat, lon, pc = S["ood-t_lat"], S["ood-t_lon"], S["ood-t_pc"]
key = np.round(lat, 2) * 1000 + np.round(lon, 2)
uk, inv = np.unique(key, return_inverse=True)
mlat = np.bincount(inv, lat) / np.bincount(inv); mlon = np.bincount(inv, lon) / np.bincount(inv)
mpc = np.bincount(inv, pc) / np.bincount(inv)
fig, ax = plt.subplots(figsize=(W1, 2.75))
for k in land.files:
    r = land[k]; ax.fill(r[:, 0], r[:, 1], color="#efefef", lw=0.3, ec="#c2c2c2")
bounds = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
cmap = ListedColormap(SEQ[:6]); norm = BoundaryNorm(bounds, cmap.N)
sc = ax.scatter(mlon, mlat, c=mpc, cmap=cmap, norm=norm, s=11, edgecolors="white", linewidths=0.4, zorder=3)
ax.set_xlim(-11, 27); ax.set_ylim(35, 62); ax.set_aspect(1.4)
ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)")
cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, ticks=bounds)
cb.set_label("clear share of target steps\n(mean of 8 periods, 2021–2022)", fontsize=6); cb.ax.tick_params(labelsize=5)
fig.tight_layout(); save(fig, "fig2_map")
print("locations", len(uk), "lon range", mlon.min(), mlon.max(), "lat range", mlat.min(), mlat.max())

# ---------------- Figure 3: selection
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw={"wspace": 0.38})
fig.subplots_adjust(bottom=0.2, top=0.88, left=0.07, right=0.99)
ax = axs[0]
bins = np.linspace(0, 1, 21)
for split, col, lab in (("ood-t", BLUE, "test (ood-t, 2021–22)"), ("val", ORANGE, "validation (2020)")):
    h, _ = np.histogram(S[f"{split}_pc"], bins=bins)
    ax.step(bins[:-1], h / h.sum(), where="post", color=col, lw=1.4, label=lab)
ax.set_xlabel("clear share of a minicube's target steps"); ax.set_ylabel("share of minicubes")
ax.set_ylim(0, 0.16); ax.legend(loc="upper right"); ax.set_title("(a) Most targets are cloudy", loc="left")
ax = axs[1]
for split, col in (("ood-t", BLUE), ("val", ORANGE)):
    ax.plot(S[f"{split}_x_qq"], S[f"{split}_p_qq"], "-o", color=col, lw=1.4, ms=3)
ax.text(S["ood-t_x_qq"][-1], S["ood-t_p_qq"][-1] + 0.04, "test", color=INK2, fontsize=6, ha="right")
ax.text(S["val_x_qq"][-1], S["val_p_qq"][-1] - 0.09, "validation", color=INK2, fontsize=6, ha="right")
ax.set_xlabel("radiation on the image date (W m$^{-2}$)"); ax.set_ylabel("P(target pixel is clear)")
ax.set_ylim(0, 0.85); ax.grid(axis="y"); ax.set_title("(b) Clear sky follows weather", loc="left")
ax = axs[2]
labs = ["0", "0–2", "2–10", ">10"]; x = np.arange(4); w = 0.38
for j, (split, col, lab) in enumerate((("ood-t", BLUE, "test"), ("val", ORANGE, "validation"))):
    ax.bar(x + (j - 0.5) * (w + 0.02), S[f"{split}_p_rr"], width=w, color=col, label=lab)
ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_xlabel("precipitation on the image date (mm)")
ax.set_ylabel("P(target pixel is clear)"); ax.set_ylim(0, 0.65); ax.legend(loc="upper right")
ax.grid(axis="y"); ax.set_axisbelow(True); ax.set_title("(c) Rain days are rarely seen", loc="left")
save(fig, "fig3_selection")
