"""Figures 4-7 from the result files: speed bound and implant coverage (4), audit forest plot (5), breakdown
quantiles (6), inflation by lead (7)."""
import json

import matplotlib.pyplot as plt
import numpy as np
from figstyle import *  # noqa: F403

RES = f"{ROOT}/results"
ot = json.load(open(f"{RES}/stageB_ood-t.json"))
va = json.load(open(f"{RES}/stageB_val.json"))
ex = json.load(open(f"{RES}/explore_ood-t.json"))
from matplotlib.lines import Line2D  # noqa: E402
DEC = MODEL_ORDER[:5]
LC_COL = {10: AQUA, 20: YELLOW, 30: ORANGE, 40: BLUE}


def qv(q):
    if isinstance(q, str):
        return 0.5 if q.startswith("<=") else 1.0
    return float(q)


def pair(js, a, b):
    k = f"{a}|{b}" if f"{a}|{b}" in js["Q4_pairs"] else f"{b}|{a}"
    return js["Q4_pairs"][k]


# ---------------------------------------------------------------- Figure 4: speed CDF and implant coverage
def fig4():
    S = np.load("speed.npz")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(bottom=0.18, top=0.88, left=0.07, right=0.98)
    ax = axs[0]
    mid = S["edges"][1:]
    for L in (10, 20, 30, 40):
        h = S[f"h{L}"]; tot = h.sum() + S[f"over{L}"]
        ax.plot(mid, np.cumsum(h) / tot, color=LC_COL[L], lw=1.4, label=LC_NAME[L])
        for q, ls in ((0.95, "-"), (0.99, ":")):
            v = ot["Q3"][f"v{int(q * 100)}"][str(L)]
            ax.plot([v, v], [q - 0.035, q + 0.0], color=LC_COL[L], lw=1.0, ls=ls)
    ax.axhline(0.95, color=BASE, lw=0.5, zorder=0); ax.axhline(0.99, color=BASE, lw=0.5, ls=":", zorder=0)
    ax.text(0.0595, 0.945, "95th pct.", ha="right", va="top", fontsize=6, color=INK2)
    ax.text(0.0595, 0.985, "99th pct.", ha="right", va="top", fontsize=6, color=INK2)
    ax.set_xlim(0, 0.06); ax.set_ylim(0.5, 1.005)
    ax.set_xlabel("NDVI speed between consecutive clear images (day$^{-1}$)")
    ax.set_ylabel("cumulative share of clear pairs")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12))
    ax.set_title("(a) Observed NDVI speeds, test track", loc="left")
    ax = axs[1]
    cv = ex["E3"]["curve"]
    q = np.array(cv["q"])
    ax.plot([0.5, 1], [0.5, 1], color=INK2, lw=0.8, ls="--", zorder=0, label="coverage $=q$")
    ax.plot(q, cv["post"], "-o", color=BLUE, lw=1.4, ms=3.5, label="$v(q)$ from all minicubes (planned)")
    ax.plot(q, cv["strict"], "-s", color=ORANGE, lw=1.4, ms=3.5, label="$v(q)$ from implanted minicubes")
    ax.plot([0.99], [ot["Q5"]["coverage_post_v0.99"]], "o", ms=7, mfc="none", mec=INK, mew=0.8)
    ax.axhline(0.95, color=INK2, lw=0.6, ls=":")
    ax.text(0.505, 0.955, "planned threshold 0.95", fontsize=6, color=INK2, va="bottom")
    ax.set_xlim(0.48, 1.0); ax.set_ylim(0.5, 1.01)
    ax.set_xlabel("speed quantile $q$ defining the bound $v(q)$")
    ax.set_ylabel("covered share of implanted cells")
    ax.legend(loc="lower right", fontsize=6, borderaxespad=0.1); ax.grid(axis="y")
    ax.set_title("(b) Coverage of the hidden truth (implanted clouds)", loc="left")
    save(fig, "fig4_speed")



# ---------------------------------------------------------------- Figure 5: forest plot
def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True, gridspec_kw={"wspace": 0.06})
    fig.subplots_adjust(bottom=0.17, top=0.82, left=0.11, right=0.99)
    for ax, js, ttl in ((axs[0], ot, "(a) Test track, 2021–2022"), (axs[1], va, "(b) Validation track, 2020")):
        for i, m in enumerate(DEC):
            y = len(DEC) - 1 - i
            r = js["Q4"][m]
            b9, b5 = r["allsky_rmse_bounds_v0.99"], r["allsky_rmse_bounds_v0.95"]
            ax.plot(b9, [y, y], color=SEQ[1], lw=1.5, solid_capstyle="butt", zorder=1)
            ax.plot(b5, [y, y], color=SEQ[3], lw=5, solid_capstyle="butt", zorder=2)
            ax.plot(r["rmse_naive"], y + 0.0, "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=4)
            ci = r["rmse_ipw_ci_pi_fixed"]
            ax.plot(ci, [y - 0.28, y - 0.28], color=ORANGE, lw=1.0, zorder=3)
            ax.plot(r["rmse_ipw"], y - 0.28, "D", ms=4, color=ORANGE, zorder=4)
        ax.set_xlim(0.08, 0.46); ax.grid(axis="x"); ax.set_axisbelow(True)
        ax.set_xlabel("RMSE of NDVI over target cells")
        ax.set_title(ttl, loc="left")
    axs[0].set_yticks(range(len(DEC))); axs[0].set_yticklabels([MODEL_NAME[m] for m in DEC][::-1])
    axs[0].set_ylim(-0.7, len(DEC) - 0.4)
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5, label="clear-sky (as scored)"),
         Line2D([], [], marker="D", ls="-", color=ORANGE, ms=4, lw=1.0, label="all-sky, weighted (95% CI)"),
         Line2D([], [], color=SEQ[3], lw=5, label="all-sky bound, $v(0.95)$"),
         Line2D([], [], color=SEQ[1], lw=1.5, label="all-sky bound, $v(0.99)$")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.0))
    save(fig, "fig5_audit")



# ---------------------------------------------------------------- Figure 6: breakdown quantiles (dot plot)
def fig6():
    import os
    rb = {k: json.load(open(f"{RES}/robust_{k}.json")) for k in ("ood-t", "val") if os.path.exists(f"{RES}/robust_{k}.json")}
    prs = [(a, b) for i, a in enumerate(DEC) for b in DEC[i + 1:]]
    prs.sort(key=lambda p: qv(pair(ot, *p)["breakdown_q"]))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.22})
    fig.subplots_adjust(left=0.205, right=0.985, bottom=0.15, top=0.84)
    ax = axs[0]
    mk = lambda q, m: "<" if q <= 0.5 else m
    for y, (a, b) in enumerate(prs):
        k = f"{a}|{b}"
        qt = qv(pair(ot, a, b)["breakdown_q"]); qa = qv(pair(va, a, b)["breakdown_q"])
        ax.plot([0.5, 1.0], [y, y], color=GRID, lw=0.5, zorder=0)
        if "ood-t" in rb:
            qe = qv(rb["ood-t"]["R4"]["pairs"][k]["q_env"])
            ax.plot([qt, qe], [y + 0.16, y + 0.16], color=BLUE, lw=2.2, solid_capstyle="round", alpha=0.45, zorder=2)
        if "val" in rb:
            qe = qv(rb["val"]["R4"]["pairs"][k]["q_env"])
            ax.plot([qa, qe], [y - 0.16, y - 0.16], color=ORANGE, lw=2.2, solid_capstyle="round", alpha=0.45, zorder=2)
        ax.plot(qt, y + 0.16, ls="", marker=mk(qt, "o"), ms=5, color=BLUE, zorder=3)
        ax.plot(qa, y - 0.16, ls="", marker=mk(qa, "s"), ms=4.5, color=ORANGE, zorder=3)
    ax.axvline(0.95, color=INK2, lw=0.7, ls=":")
    ax.text(0.947, len(prs) - 0.5, "0.95", fontsize=6, color=INK2, va="bottom", ha="right")
    ax.set_yticks(range(len(prs)))
    ax.set_yticklabels([f"{MODEL_NAME[a]} – {MODEL_NAME[b].lower() if b == 'persistence' else MODEL_NAME[b]}" for a, b in prs])
    ax.set_xlim(0.48, 1.0); ax.set_ylim(-0.6, len(prs) - 0.3)
    ax.set_xlabel("breakdown quantile $q^*$")
    ax.set_title("(a) Breakdown quantile of each order", loc="left")
    h = [Line2D([], [], marker="o", ls="-", lw=2.2, alpha=1, color=BLUE, ms=5, label="test: cellwise to envelope"),
         Line2D([], [], marker="s", ls="-", lw=2.2, color=ORANGE, ms=4.5, label="validation")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, 1.19), ncol=2, handletextpad=0.4, columnspacing=1.0)
    # (b) q* against relative clear-sky gap, with positive controls
    ax = axs[1]
    mse = {m: ot["Q4"][m]["rmse_naive"] ** 2 for m in MODEL_ORDER}
    xs, ys = [], []
    for a, b in prs:
        g = abs(pair(ot, a, b)["dMSE_naive"]) / min(mse[a], mse[b])
        q = qv(pair(ot, a, b)["breakdown_q"])
        xs.append(100 * g); ys.append(q)
        ax.plot(100 * g, q, ls="", marker="v" if q <= 0.5 else "o", ms=5, color=BLUE, zorder=3)
    for m in DEC:
        g = abs(pair(ot, m, "trend")["dMSE_naive"]) / min(mse[m], mse["trend"])
        ax.plot(100 * g, qv(pair(ot, m, "trend")["breakdown_q"]), ls="", marker="D", ms=3.5, color=INK2, zorder=3)
    if "ood-t" in rb:
        r5 = rb["ood-t"]["R5"]
        bs = sorted((b for b in r5 if b != "shift_sign"), key=float)
        cx = [100 * r5[b]["d_naive_rel_to_cf_mse"] for b in bs]; cy = [qv(r5[b]["q_cell"]) for b in bs]
        ax.plot(cx, cy, "-", color=INK, lw=0.9, zorder=2)
        ax.plot(cx, cy, ls="", marker="o", ms=4.5, mfc="white", mec=INK, mew=0.8, zorder=4)
        for x_, y_, b in zip(cx, cy, bs):
            ax.annotate(f"b={b}", (x_, y_), xytext=((5, 5) if float(b) < 0.015 else (-5, 4)), textcoords="offset points", fontsize=5.5, color=INK,
                        ha="left" if float(b) < 0.015 else "right")
    ax.axhline(0.95, color=INK2, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(0.48, 1.01)
    ax.set_xlabel("relative clear-sky MSE gap of the pair (%)")
    ax.set_ylabel("breakdown quantile $q^*$")
    ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.set_title("(b) $q^*$ against the size of the difference (test)", loc="left")
    h = [Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="pairs of (a)"),
         Line2D([], [], marker="D", ls="", color=INK2, ms=3.5, label="vs. linear trend"),
         Line2D([], [], marker="o", ls="-", lw=0.9, mfc="white", mec=INK, color=INK, ms=4.5,
                label="Contextformer vs.\ncopies shifted by $b$")]
    ax.legend(handles=h, loc="lower right", handletextpad=0.3, borderaxespad=0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    save(fig, "fig6_qstar")



# ---------------------------------------------------------------- Figure 8: coordination ladder
def fig8():
    """coordination ladder: (a) test, (b) validation; box rungs (circles, planned) and distribution-matched rungs
    (diamonds, post hoc); (c) direct implant check, true hidden term / bound of each rung."""
    import os
    LEVELS = [("cell", "cell"), ("scene", "scene"), ("minicube", "mini-\ncube"), ("global", "all\ncells"), ("class", "land-\ncover")]
    tracks = [(k, lab) for k, lab in (("ood-t", "(a) Test track (2021–2022)"), ("val", "(b) Validation track (2020)"))
              if os.path.exists(f"{RES}/ladder_{k}.json")]
    has_imp = os.path.exists(f"{RES}/rearrange_ood-t.json") and "implant" in json.load(open(f"{RES}/rearrange_ood-t.json"))
    fig = plt.figure(figsize=(W2, 2.95))
    gs = fig.add_gridspec(1, 2, wspace=0.08, left=0.07, right=0.60, bottom=0.33, top=0.91)
    gc = fig.add_gridspec(1, 1, left=0.685, right=0.995, bottom=0.33, top=0.91)
    a0 = fig.add_subplot(gs[0]); axs = [a0, fig.add_subplot(gs[1], sharey=a0), fig.add_subplot(gc[0])]
    yall = []
    hi = {("simvp_simvp6M", "predrnn_predrnn1M"): ORANGE, ("contextformer_contextformer6M", "persistence"): BLUE,
          ("contextformer_contextformer6M", "simvp_simvp6M"): AQUA}
    PAIRS_ = [(a, b) for i, a in enumerate(DEC) for b in DEC[i + 1:]]
    x = np.arange(len(LEVELS))
    for ax, (k, lab) in zip(axs[:2], tracks):
        ld = json.load(open(f"{RES}/ladder_{k}.json")); c = ld["calibration"]
        ra = json.load(open(f"{RES}/rearrange_{k}.json")) if os.path.exists(f"{RES}/rearrange_{k}.json") else None
        ax.axhspan(1, 1e6, color="#f4f4f4", zorder=0)
        ax.axhline(1, color=INK2, lw=0.7, ls=":")
        for (a, b) in PAIRS_:
            r = ld["pairs"][f"{a}|{b}"]
            y = [r["delta_star"][g] / (c[f"{g}_c"]["0.95"] if g in ("cell", "scene", "minicube") else c[f"{g}_upper"])
                 for g, _ in LEVELS]
            col = hi.get((a, b), BASE); lw = 1.4 if (a, b) in hi else 0.8; z = 3 if (a, b) in hi else 2
            ax.plot(x[:4], y[:4], "-", color=col, lw=lw, zorder=z); yall += y      # classes are not nested with scenes and minicubes
            for xi, yi in zip(x, y):
                ax.plot(xi, yi, "o", ms=3.5, color=col, mfc=col if yi >= 1 else "white", mew=0.8, zorder=z + 1)
            if ra is not None:
                for xi, g in ((1, "scene"), (2, "minicube")):
                    kv = ra["pairs"][f"{a}|{b}"][f"kappa_dm_{g}"]
                    ax.plot(xi + 0.22, kv, "D", ms=2.8, color=col, mfc=col if kv >= 1 else "white", mew=0.7, zorder=z + 1)
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([l for _, l in LEVELS])
        ax.set_xlim(-0.3, len(LEVELS) - 0.6)
        ax.axvline(3.5, color=INK2, lw=0.5, alpha=0.5)
        ax.set_title(lab, loc="left"); ax.grid(axis="y", which="major"); ax.set_axisbelow(True)
        if ax is not axs[0]:
            ax.tick_params(labelleft=False)
    axs[0].set_ylim(min(yall) / 1.8, max(yall) * 1.8)
    axs[0].set_ylabel("tipping shift / calibrated size")
    axs[0].text(-0.2, 1.12, "robust", fontsize=6, color=INK2, va="bottom")
    ax = axs[2]
    if has_imp:
        im = json.load(open(f"{RES}/rearrange_ood-t.json"))["implant"]
        RUNG = [("box_cell", "cell"), ("box_scene", "scene"), ("dm_scene", "scene\n(m)"), ("box_minicube", "mini-\ncube"),
                ("dm_minicube", "mini-\ncube\n(m)"), ("global", "all\ncells"), ("class", "land-\ncover")]
        xr = np.arange(len(RUNG))
        ax.axhspan(1, 1e6, color="#f4f4f4", zorder=0); ax.axhline(1, color=INK2, lw=0.7, ls=":")
        rng = np.random.default_rng(1)
        for (a, b) in PAIRS_:
            p_ = im["pairs"][f"{a}|{b}"]; col = hi.get((a, b), BASE); z = 3 if (a, b) in hi else 2
            for xi, (key, _) in zip(xr, RUNG):
                v = max(p_["ratio"][key], 1e-3)
                ax.plot(xi + rng.uniform(-0.18, 0.18), v, "D" if key.startswith("dm") else "o", ms=3.0, color=col, mew=0.7,
                        mfc=col, zorder=z)
        ax.set_yscale("log"); ax.set_xticks(xr); ax.set_xticklabels([l for _, l in RUNG], fontsize=5.5)
        ax.set_xlim(-0.5, len(RUNG) - 0.5)
        ax.set_ylabel("true hidden term / bound", labelpad=1)
        ax.set_ylim(5e-4, 3e2)
        ax.text(-0.4, 1.15, "bound violated", fontsize=6, color=INK2, va="bottom", ha="left")
        ax.grid(axis="y", which="major"); ax.set_axisbelow(True)
    ax.set_title("(c) Implanted clouds, test", loc="left")
    handles = [Line2D([], [], color=col, lw=1.4, marker="o", ms=3.5,
                      label=f"{MODEL_NAME[a]} – {MODEL_NAME[b].lower() if b == 'persistence' else MODEL_NAME[b]}") for (a, b), col in hi.items()]
    handles += [Line2D([], [], color=BASE, lw=0.8, marker="o", ms=3.5, label="other pairs"),
                Line2D([], [], color=INK2, lw=0, marker="o", ms=3.5, mfc="white", label="box rung, not robust"),
                Line2D([], [], color=INK2, lw=0, marker="D", ms=3.0, label="matched rung (post hoc)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.4, columnspacing=1.0)
    save(fig, "fig8_ladder")



# ---------------------------------------------------------------- Figure 7: inflation by lead
def fig7():
    bl = ex["E2"]["by_lead"]
    labs = ex["E2"]["lead_bins_days"]
    x = np.arange(len(labs))
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    fig.subplots_adjust(left=0.15, right=0.76, bottom=0.18, top=0.86)
    cols = {MODEL_ORDER[0]: BLUE, MODEL_ORDER[1]: ORANGE, MODEL_ORDER[2]: AQUA, MODEL_ORDER[3]: YELLOW}
    ends = []
    for m in MODEL_ORDER[:4]:
        r = [100 * b["rel"] for b in bl[m]]
        ax.plot(x, r, "-o", color=cols[m], lw=1.4, ms=3)
        ends.append((r[-1], m))
    r = [100 * b["rel"] for b in bl["persistence"]]
    ax.plot(x, r, "--", color=INK2, lw=1.0)
    ends.append((r[-1], "persistence"))
    ends.sort()
    ylast = -1e9
    for val, m in ends:
        yy = max(val, ylast + 0.9); ylast = yy
        ax.text(x[-1] + 0.12, yy, MODEL_NAME[m], fontsize=6, va="center", color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_xlabel("forecast lead (days)")
    ax.set_ylabel("weighted / clear-sky RMSE $-$ 1 (%)"); ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.set_xlim(-0.2, x[-1] + 0.2)
    lo, hi = ax.get_ylim()
    for i, b in enumerate(bl[MODEL_ORDER[0]]):
        ax.text(i, hi + 0.02 * (hi - lo), f"{100 * b['p_clear']:.0f}% clear", ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_ylim(lo, hi)
    save(fig, "fig7_lead")



if __name__ == "__main__":
    import sys
    for n in (sys.argv[1:] or ["4", "5", "6", "8"]):
        globals()[f"fig{n}"]()
