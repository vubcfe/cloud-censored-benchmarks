"""Identification ambiguity and the coordination ladder (exploratory; plan: preregistration/PREREG_ADDENDUM4_LADDER.md,
written 2026-12-10 18:42:04 +0700 before this script was run on the data).

Shift model at level g: hidden Y = interpolation + delta_g, one shift per group, |delta_g| <= c. The pooled MSE
difference is affine in the shifts, Delta_mk = D0 + N^-1 sum_g delta_g B_g with B_g = sum_{hidden in g} b_ij,
b_ij = -2 (Yhat_m - Yhat_k), so Delta_mk lies in [D0 - c S_g, D0 + c S_g], S_g = N^-1 sum_g |B_g| (sharp), and the
interpolated order reverses at the tipping shift delta*_g = |D0| / S_g. The size of the shift at each level is
calibrated on the clear cells (leave-one-out deviations from interpolation, gap-matched to the hidden cells):
q*_g = F_g(delta*_g). The implant check validates the calibration where the truth is known.

Usage: python3 -I ladder.py <extract_dir> <pred_dir> <out_json> [--implant] [--max-cubes K]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import B_QQ, C_DY, IMP_FRAC, LCS, NCTX, NT, neighbours

DEC = ["contextformer_contextformer6M", "simvp_simvp6M", "predrnn_predrnn1M", "convlstm_convlstm1M", "persistence"]
EDGES = [12.5, 17.5, 22.5, 27.5, 32.5, 42.5, 52.5, 72.5]          # 10,15,20,25,30,35-40,45-50,55-70,>70 days
NB = len(EDGES) + 1
QS = (0.5, 0.9, 0.95, 0.99)


def interp(ya, da, yb, db):
    fa, fb = np.isfinite(ya), np.isfinite(yb)
    both = fa & fb
    w = np.where(both, da / np.where(both, da + db, 1.0), 0.0)
    yi = np.where(both, ya + (yb - ya) * w, np.where(fa, ya, np.where(fb, yb, np.nan)))
    side = both.astype(int) * 2 + (fa ^ fb).astype(int)            # 2 two-sided, 1 one-sided, 0 none
    G = np.where(both, da + db, np.where(fa, da, np.where(fb, db, np.nan)))
    return yi, side, G


def gap_bin(side, G):
    b = np.digitize(np.nan_to_num(G, nan=0.0), EDGES)
    return np.where(side == 2, NB + b, b)                          # 0..NB-1 one-sided, NB..2NB-1 two-sided


def gap_weights(bin_clear, bin_hidden):
    """weight per clear cell = share of hidden cells in its bin / share of clear cells in its bin; hidden mass in
    bins without clear cells is moved to the nearest bin with clear cells (same sidedness first)."""
    hc = np.bincount(bin_hidden, minlength=2 * NB).astype(float)
    cc = np.bincount(bin_clear, minlength=2 * NB).astype(float)
    moved = 0.0
    for b in np.flatnonzero((hc > 0) & (cc == 0)):
        same = [x for x in range(2 * NB) if cc[x] > 0 and (x >= NB) == (b >= NB)]
        cand = same or [x for x in range(2 * NB) if cc[x] > 0]
        tgt = min(cand, key=lambda x: abs(x - b))
        hc[tgt] += hc[b]; moved += hc[b]; hc[b] = 0
    w_bin = np.where(cc > 0, (hc / hc.sum()) / np.where(cc > 0, cc / cc.sum(), 1.0), 0.0)
    return w_bin[bin_clear], float(moved / max(hc.sum(), 1))


def group_abs_means(gid, e, w, min_n):
    sw = np.bincount(gid, weights=w); se = np.bincount(gid, weights=w * e); n = np.bincount(gid)
    ok = (n >= min_n) & (sw > 0)
    return np.abs(se[ok] / sw[ok])


def wquantile(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])


def wcdf(x, w, v):
    return float(w[x <= v].sum() / w.sum())


def calibrate(e, w, cube, step, lc, C, rng):
    """distributions of |deviation| at each level (clear cells, LOO interpolation, gap weights)."""
    cal = {"cell": (np.abs(e), w)}
    a = group_abs_means(cube.astype(np.int64) * NT + step, e, w, 10); cal["scene"] = (a, np.ones_like(a))
    a = group_abs_means(cube, e, w, 10); cal["minicube"] = (a, np.ones_like(a))
    # class and global: weighted means with minicube-bootstrap 97.5% upper limit of |mean|
    Wc = np.zeros((C, len(LCS))); Ec = np.zeros((C, len(LCS)))
    for k, L in enumerate(LCS):
        s = lc == L
        Wc[:, k] = np.bincount(cube[s], weights=w[s], minlength=C); Ec[:, k] = np.bincount(cube[s], weights=w[s] * e[s], minlength=C)
    bc = [np.bincount(rng.integers(0, C, C), minlength=C).astype(float) for _ in range(1000)]
    cls_mean = Ec.sum(0) / np.maximum(Wc.sum(0), 1e-12)
    cls_boot = np.array([(r @ Ec) / np.maximum(r @ Wc, 1e-12) for r in bc])
    cls_up = np.maximum(np.abs(np.quantile(cls_boot, 0.025, axis=0)), np.abs(np.quantile(cls_boot, 0.975, axis=0)))
    glob_mean = Ec.sum() / Wc.sum()
    glob_boot = np.array([(r @ Ec.sum(1)) / (r @ Wc.sum(1)) for r in bc])
    glob_up = max(abs(np.quantile(glob_boot, 0.025)), abs(np.quantile(glob_boot, 0.975)))
    out = {"class_means": dict(zip(map(str, LCS), cls_mean.tolist())), "class_upper": float(cls_up.max()),
           "global_mean": float(glob_mean), "global_upper": float(glob_up)}
    for g in ("cell", "scene", "minicube"):
        x, ww = cal[g]
        out[f"{g}_n"] = int(len(x))
        out[f"{g}_c"] = {str(q): wquantile(x, ww, q) for q in QS}
    return cal, out


def load(extract_dir, pred_dir, maxc):
    files = sorted(extract_dir.glob("*.npz"))[:maxc]
    cols = {k: [] for k in ("Y", "ya", "da", "yb", "db", "cube", "lc", "step", "qq")}
    P = {m: [] for m in DEC}
    cubes = []
    for ci, f in enumerate(files):
        c = np.load(f); p = np.load(pred_dir / f.name)
        Y = c["Y"].astype(np.float64); t = c["time"].astype(np.float64); n = Y.shape[0]
        ya, da, yb, db = neighbours(Y, t)
        for k, a in zip(("Y", "ya", "da", "yb", "db"), (Y[:, NCTX:], ya, da, yb, db)):
            cols[k].append(a.ravel())
        cols["cube"].append(np.full(n * NT, ci, np.int32)); cols["lc"].append(np.repeat(c["lc"], NT))
        cols["step"].append(np.tile(np.arange(NT), n))
        cols["qq"].append(np.tile(c["W"][NCTX:, 0].astype(np.float64), n))
        for m in DEC:
            q = np.clip((c["pers"] if m == "persistence" else p[m]).astype(np.float64), -1, 1)   # baselines live in the extract
            P[m].append(np.where(np.isfinite(q), q, 0.5).ravel())
        cubes.append((Y, t, n))
    V = {k: np.concatenate(v) for k, v in cols.items()}
    return V, {m: np.concatenate(v) for m, v in P.items()}, cubes


def main():
    args = sys.argv[1:]
    implant = "--implant" in args
    maxc = int(args[args.index("--max-cubes") + 1]) if "--max-cubes" in args else None
    extract_dir, pred_dir, out_json = Path(args[0]), Path(args[1]), Path(args[2])
    V, P, cubes = load(extract_dir, pred_dir, maxc)
    C = len(cubes); Yv, cube, lc, step = V["Y"], V["cube"], V["lc"], V["step"]
    R = np.isfinite(Yv); N_all = R.size
    yi, side, G = interp(V["ya"], V["da"], V["yb"], V["db"])
    hid = ~R & np.isfinite(yi); ok = R | hid; N = int(ok.sum())
    res = {"n_cubes": C, "n_cells": int(N_all), "n_used": N, "share_hidden_dropped": float((~R & ~hid).sum() / (~R).sum())}

    # ------------------------------------------------ calibration on clear cells
    loo = R & np.isfinite(yi)
    e = Yv[loo] - yi[loo]
    w, moved = gap_weights(gap_bin(side[loo], G[loo]), gap_bin(side[hid], G[hid]))
    rng = np.random.default_rng(31)
    cal, cout = calibrate(e, w, cube[loo], step[loo], lc[loo], C, rng)
    cout["hidden_mass_moved"] = moved
    cout["unweighted_cell_c95"] = float(np.quantile(np.abs(e), 0.95))
    cout["median_gap_clear_loo"] = float(np.median(G[loo])); cout["median_gap_hidden"] = float(np.median(G[hid]))
    res["calibration"] = cout
    print("calibration", json.dumps(cout)[:600], flush=True)

    # ------------------------------------------------ pairs
    Yimp = np.where(R, Yv, np.nan_to_num(yi))
    sid = cube.astype(np.int64) * NT + step
    res["pairs"] = {}
    for i, a in enumerate(DEC):
        for k in DEC[i + 1:]:
            pa, pk = P[a], P[k]
            D0 = np.where(ok, (pa - Yimp) ** 2 - (pk - Yimp) ** 2, 0.0).sum() / N
            b = np.where(hid, -2 * (pa - pk), 0.0)
            S = {"cell": np.abs(b).sum() / N,
                 "scene": np.abs(np.bincount(sid, weights=b)).sum() / N,
                 "minicube": np.abs(np.bincount(cube, weights=b, minlength=C)).sum() / N,
                 "class": sum(abs(b[lc == L].sum()) for L in LCS) / N,
                 "global": abs(b.sum()) / N}
            r = {"D0": float(D0), "S": {g: float(s) for g, s in S.items()}}
            r["delta_star"] = {g: (float(abs(D0) / s) if s > 0 else float("inf")) for g, s in S.items()}
            for g in ("cell", "scene", "minicube"):
                x, ww = cal[g]
                r[f"q_star_{g}"] = wcdf(x, ww, r["delta_star"][g])
                r[f"halfwidth_{g}_q95"] = float(cout[f"{g}_c"]["0.95"] * S[g])
            r["robust_class"] = bool(r["delta_star"]["class"] > cout["class_upper"])
            r["robust_global"] = bool(r["delta_star"]["global"] > cout["global_upper"])
            r["halfwidth_class"] = float(cout["class_upper"] * S["class"])
            r["halfwidth_global"] = float(cout["global_upper"] * S["global"])
            sh = yi[hid] + r["delta_star"]["global"] * np.sign(-D0 * b.sum()) if np.isfinite(r["delta_star"]["global"]) else yi[hid]
            r["global_share_outside_pm1"] = float(((sh > 1) | (sh < -1)).mean())
            res["pairs"][f"{a}|{k}"] = r
            print(a[:6], k[:6], f"D0={D0:.5f}", {g: round(v, 4) for g, v in r["delta_star"].items()},
                  {g: round(r[f"q_star_{g}"], 3) for g in ("cell", "scene", "minicube")}, flush=True)

    # ------------------------------------------------ implant validation of the calibration
    if implant:
        pc = np.bincount(cube, weights=R.astype(float), minlength=C) / np.bincount(cube, minlength=C)
        hi_c = np.flatnonzero(pc >= 0.8); hi_set = set(hi_c.tolist())
        sel = np.isin(cube, hi_c) & R
        if not sel.any():
            implant = False
    if implant:
        dY = np.where(np.isfinite(V["ya"]), Yv - V["ya"], 0.0)
        qq = V["qq"]
        zq = (qq - np.nanmean(qq[sel])) / (np.nanstd(qq[sel]) + 1e-12); zq = np.where(np.isfinite(zq), zq, 0.0)
        zd = (dY - dY[sel].mean()) / (dY[sel].std() + 1e-12)
        eta = B_QQ * zq + C_DY * zd
        lo_a, hi_a = -30.0, 30.0
        for _ in range(80):
            a_ = (lo_a + hi_a) / 2
            if (1 / (1 + np.exp(-(a_ + eta[sel])))).mean() > IMP_FRAC:
                hi_a = a_
            else:
                lo_a = a_
        cloud = sel & (np.random.default_rng(0).random(N_all) < 1 / (1 + np.exp(-(a_ + eta))))
        R2 = R & ~cloud
        ya2, da2, yb2, db2 = (V[k].copy() for k in ("ya", "da", "yb", "db"))
        off = 0
        for ci, (Y, t, n) in enumerate(cubes):
            if ci in hi_set:
                Yc = Y.copy(); tg = Yc[:, NCTX:]; tg[cloud[off:off + n * NT].reshape(-1, NT)] = np.nan; Yc[:, NCTX:] = tg
                a1, b1, c1, d1 = neighbours(Yc, t)
                ya2[off:off + n * NT], da2[off:off + n * NT], yb2[off:off + n * NT], db2[off:off + n * NT] = \
                    a1.ravel(), b1.ravel(), c1.ravel(), d1.ravel()
            off += n * NT
        yi2, side2, G2 = interp(ya2, da2, yb2, db2)
        imp = cloud & np.isfinite(yi2)
        loo2 = R2 & np.isfinite(yi2)
        e2 = Yv[loo2] - yi2[loo2]
        w2, moved2 = gap_weights(gap_bin(side2[loo2], G2[loo2]), gap_bin(side2[imp], G2[imp]))
        cal2, cout2 = calibrate(e2, w2, cube[loo2], step[loo2], lc[loo2], C, np.random.default_rng(32))
        dev = Yv[imp] - yi2[imp]
        out = {"n_cubes": int(hi_c.size), "frac": float(cloud[sel].mean()), "n_implanted_used": int(imp.sum()),
               "hidden_mass_moved": moved2, "calibration": cout2}
        groups = {"cell": (np.arange(imp.sum()), 1), "scene": (sid[imp], 5), "minicube": (cube[imp].astype(np.int64), 5)}
        for g, (gid, mn) in groups.items():
            _, inv = np.unique(gid, return_inverse=True)
            cnt = np.bincount(inv); m_ = np.abs(np.bincount(inv, weights=dev) / cnt)[cnt >= mn]
            out[f"{g}_n_groups"] = int(len(m_))
            for q in QS[1:]:
                out[f"{g}_cov_{q}"] = float((m_ <= cout2[f"{g}_c"][str(q)] + 1e-12).mean())
        out["global_dev"] = float(dev.mean()); out["global_upper"] = cout2["global_upper"]
        out["class_dev"] = {str(L): float(dev[lc[imp] == L].mean()) for L in LCS if (lc[imp] == L).any()}
        out["class_upper"] = cout2["class_upper"]
        res["implant"] = out
        print("implant", {k: v for k, v in out.items() if "cov" in k or "n_" in k}, flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print("written", out_json, flush=True)


if __name__ == "__main__":
    main()
