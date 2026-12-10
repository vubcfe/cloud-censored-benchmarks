"""W1 pilot analysis (PREREG_PILOT.md, frozen 2026-12-10 15:04:49 +0700, Addendum 1 for implementation details).

Usage: python3 -I analyze.py <extract_dir> <out_json> [pred_dir]
  pred_dir (stage B): <cube>.npz with one array per model, shape (n_pix, 20), same pixel order as the extract.

Layout: every cube contributes n_pix x 20 target cells, pixel-major, so cell // 20 is a global pixel id.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

NCTX, NT, NS = 10, 20, 30
LCS = (10, 20, 30, 40)
B_QQ, C_DY, IMP_FRAC, TRIM = -1.0, 1.0, 0.5, 0.02
GAP_MAX = 30
NBOOT = 1000


# ---------------------------------------------------------------- helpers
def neighbours(Y, t):
    """Nearest clear value/distance before and after each target step (NaN if none). Y (n, 30)."""
    n = Y.shape[0]
    ya = np.full((n, NT), np.nan); da = np.full((n, NT), np.nan)
    yb = np.full((n, NT), np.nan); db = np.full((n, NT), np.nan)
    lv = np.full(n, np.nan); lt = np.full(n, np.nan)
    for s in range(NS):
        if s >= NCTX:
            ya[:, s - NCTX] = lv; da[:, s - NCTX] = t[s] - lt
        ok = np.isfinite(Y[:, s]); lv[ok] = Y[ok, s]; lt[ok] = t[s]
    nv = np.full(n, np.nan); nt = np.full(n, np.nan)
    for s in range(NS - 1, NCTX - 1, -1):
        yb[:, s - NCTX] = nv; db[:, s - NCTX] = nt - t[s]
        ok = np.isfinite(Y[:, s]); nv[ok] = Y[ok, s]; nt[ok] = t[s]
    return ya, da, yb, db


def clear_pairs(Y, t, lc):
    """Consecutive clear pairs of the same pixel with gap <= GAP_MAX: rows (lc, gap, |dY|)."""
    out = []
    lv = np.full(Y.shape[0], np.nan); lt = np.full(Y.shape[0], np.nan)
    for s in range(NS):
        ok = np.isfinite(Y[:, s])
        pair = ok & np.isfinite(lv) & ((t[s] - lt) <= GAP_MAX)
        if pair.any():
            out.append(np.column_stack([lc[pair], t[s] - lt[pair], np.abs(Y[pair, s] - lv[pair])]))
        lv[ok] = Y[ok, s]; lt[ok] = t[s]
    return np.vstack(out) if out else np.zeros((0, 3))


def vtable(sp, q):
    speed = sp[:, 2] / sp[:, 1]
    tab = {"all": float(np.quantile(speed, q))}
    for L in LCS:
        s = speed[sp[:, 0] == L]
        if s.size:
            tab[L] = float(np.quantile(s, q))
    return tab


def vcell(tab, lc):
    v = np.full(lc.shape, tab["all"])
    for L in LCS:
        if L in tab:
            v[lc == L] = tab[L]
    return v


def interval(ya, da, yb, db, v):
    lo = np.full(ya.shape, -1.0); hi = np.full(ya.shape, 1.0)
    a = np.isfinite(ya); b = np.isfinite(yb)
    lo[a] = np.maximum(lo[a], ya[a] - v[a] * da[a]); hi[a] = np.minimum(hi[a], ya[a] + v[a] * da[a])
    lo[b] = np.maximum(lo[b], yb[b] - v[b] * db[b]); hi[b] = np.minimum(hi[b], yb[b] + v[b] * db[b])
    bad = lo > hi
    if bad.any():
        w = da[bad] / (da[bad] + db[bad])
        mid = ya[bad] + (yb[bad] - ya[bad]) * w
        lo[bad] = mid; hi[bad] = mid
    return lo, hi, bad


def sq_bounds(p, lo, hi):
    inside = (p >= lo) & (p <= hi)
    mn = np.where(inside, 0.0, np.minimum((p - lo) ** 2, (p - hi) ** 2))
    mx = np.maximum((p - lo) ** 2, (p - hi) ** 2)
    return mn, mx


def bisect_q(contains0, lo=0.5, hi=0.999, it=20):
    if contains0(lo):
        return "<=0.5"
    if not contains0(hi):
        return ">0.999"
    for _ in range(it):
        mid = (lo + hi) / 2
        if contains0(mid):
            hi = mid
        else:
            lo = mid
    return round(hi, 4)


def fit_pi(key, R, feat, cv_groups):
    """Logistic of R on group features, fit on binomial counts per key. Returns cell-level pi, CV AUC, coefs."""
    uk, inv = np.unique(key, return_inverse=True)
    ncl = np.bincount(inv, weights=R.astype(float)); ntot = np.bincount(inv).astype(float)
    X = feat(uk)
    yy = np.r_[np.ones(len(uk)), np.zeros(len(uk))]; ww = np.r_[ncl, ntot - ncl]
    auc = {}
    for gname, gfun in cv_groups.items():
        g = gfun(uk)
        rng = np.random.default_rng(1)
        ug = np.unique(g); perm = rng.permutation(len(ug)) % 5
        f = perm[np.searchsorted(ug, g)]
        oof = np.zeros(len(uk))
        for k in range(5):
            tr = f != k
            m = LogisticRegression(max_iter=3000).fit(np.vstack([X[tr], X[tr]]),
                                                      np.r_[np.ones(tr.sum()), np.zeros(tr.sum())],
                                                      sample_weight=np.r_[ncl[tr], ntot[tr] - ncl[tr]])
            oof[~tr] = m.predict_proba(X[~tr])[:, 1]
        auc[gname] = float(roc_auc_score(yy, np.r_[oof, oof], sample_weight=ww))
    m = LogisticRegression(max_iter=3000).fit(np.vstack([X, X]), yy, sample_weight=ww)
    pk = m.predict_proba(X)[:, 1]
    return pk[inv], auc, m.coef_[0]


def bench_rmse(l, keep, pixmask, cube_pix, lc_pix):
    """eval.py aggregation: per-pixel RMSE over kept steps, mean per (cube, lc), mean per lc, mean."""
    npx = pixmask.size
    pid = np.arange(l.size) // NT
    k = keep & pixmask[pid]
    se = np.bincount(pid[k], weights=l[k], minlength=npx); ne = np.bincount(pid[k], minlength=npx)
    ok = ne > 0
    if not ok.any():
        return float("nan")
    r = np.sqrt(se[ok] / ne[ok])
    key = cube_pix[ok].astype(np.int64) * 100 + lc_pix[ok]
    uk, inv = np.unique(key, return_inverse=True)
    m_cl = np.bincount(inv, weights=r) / np.bincount(inv)
    ul = uk % 100
    return float(np.mean([m_cl[ul == x].mean() for x in np.unique(ul)]))


def qflag(qs, thr, below):
    if isinstance(qs, str):
        return qs.startswith("<=") if below else qs.startswith(">")
    return qs < thr if below else qs > thr


# ---------------------------------------------------------------- main
def main():
    extract_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2])
    pred_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    files = sorted(extract_dir.glob("*.npz"))
    cubes = []
    for f in files:
        d = dict(np.load(f)); d["name"] = f.stem
        if pred_dir is not None:
            pf = pred_dir / f.name
            if not pf.exists():
                continue
            p = np.load(pf)
            for k in p.files:
                d["pred_" + k] = p[k]
        d["pred_persistence"] = d.pop("pers"); d["pred_trend"] = d.pop("trend")
        cubes.append(d)
    models = sorted(k[5:] for k in cubes[0] if k.startswith("pred_"))
    C = len(cubes)
    _, loc_of_cube = np.unique([c["name"].split("__")[-1] for c in cubes], return_inverse=True)
    NL = int(loc_of_cube.max()) + 1
    res = {"n_cubes": C, "n_locations": NL, "models": models, "n_files": len(files)}

    # ---- flatten
    cols = {k: [] for k in ("Y", "ya", "da", "yb", "db", "cube", "lc", "step")}
    P = {m: [] for m in models}
    Xcs, sp, offs = [], [], [0]
    for ci, c in enumerate(cubes):
        Y = c["Y"].astype(np.float64); t = c["time"].astype(np.float64); n = Y.shape[0]
        ya, da, yb, db = neighbours(Y, t)
        for k, a in zip(("Y", "ya", "da", "yb", "db"), (Y[:, NCTX:], ya, da, yb, db)):
            cols[k].append(a.ravel())
        cols["cube"].append(np.full(n * NT, ci, np.int32)); cols["lc"].append(np.repeat(c["lc"], NT))
        cols["step"].append(np.tile(np.arange(NT), n))
        for m in models:
            p = np.clip(c["pred_" + m].astype(np.float64), -1, 1)
            P[m].append(np.where(np.isfinite(p), p, 0.5).ravel())         # eval.py: fillna(0.5)
        doy = (t[NCTX:] % 365.25) / 365.25 * 2 * np.pi                  # days since 1950-01-01
        Xcs.append(np.column_stack([c["W"][NCTX:].astype(np.float64), np.sin(doy), np.cos(doy), np.arange(NT)]))
        sp.append(clear_pairs(Y, t, c["lc"]))
        offs.append(offs[-1] + n * NT)
    V = {k: np.concatenate(v) for k, v in cols.items()}
    P = {m: np.concatenate(v) for m, v in P.items()}
    Xcs = np.vstack(Xcs); sp = np.vstack(sp)
    Yv, cube, lc = V["Y"], V["cube"], V["lc"]
    R = np.isfinite(Yv); N = R.size; miss = ~R
    csid = cube.astype(np.int64) * NT + V["step"]
    hq_pix = np.concatenate([c["hq"] for c in cubes]).astype(bool); veg_pix = np.ones_like(hq_pix)
    cube_pix = cube[::NT]; lc_pix = lc[::NT]

    # ---- Q1
    pc = np.bincount(cube, weights=R) / np.bincount(cube)
    hq_cube = np.array([c["hq"].any() for c in cubes])
    res["Q1"] = {"p_clear_target": float(R.mean()),
                 "p_cube_q10_25_50_75_90": np.quantile(pc, [.1, .25, .5, .75, .9]).tolist(),
                 "share_pixels_HQ": float(hq_pix.mean()), "share_cubes_with_HQ_pixel": float(hq_cube.mean()),
                 "p_clear_target_on_HQ_pixels": float(R[hq_pix[np.arange(N) // NT]].mean()),
                 "n_cells": int(N), "n_pixels": int(hq_pix.size)}

    # ---- Q2 (Addendum 1: aggregated binomial; median imputation + missing flag)
    Xs = Xcs.copy()
    missW = (~np.isfinite(Xcs[:, :6])).any(1).astype(float)
    for j in range(Xs.shape[1]):
        col = Xs[:, j]
        col[~np.isfinite(col)] = np.nanmedian(col) if np.isfinite(col).any() else 0.0
        Xs[:, j] = (col - col.mean()) / (col.std() + 1e-12)
    Xs = np.column_stack([Xs, missW])
    feat = lambda uk: np.column_stack([Xs[uk // 100], *((uk % 100) == L for L in LCS)]).astype(float)
    g_cube = lambda uk: (uk // 100) // NT
    g_loc = lambda uk: loc_of_cube[(uk // 100) // NT]
    key = csid * 100 + lc
    pi_raw, auc, coef = fit_pi(key, R, feat, {"cube": g_cube, "location_secondary": g_loc})
    pi = np.clip(pi_raw, TRIM, 1.0)
    names = ["qq", "rr", "hu", "tg", "tx", "fg", "sin_doy", "cos_doy", "lead", "W_missing"] + [f"lc{L}" for L in LCS]
    res["Q2"] = {"auc_groupcv5": auc, "coef_std": dict(zip(names, np.round(coef, 3).tolist())),
                 "pi_q01_05_50_95": np.quantile(pi_raw, [.01, .05, .5, .95]).tolist(),
                 "share_cells_trimmed": float((pi_raw < TRIM).mean()),
                 "share_cubesteps_W_missing": float(missW.mean())}

    # ---- Q3
    v95, v99 = vtable(sp, 0.95), vtable(sp, 0.99)
    speed = sp[:, 2] / sp[:, 1]
    res["Q3"] = {"n_pairs": int(len(sp)), "v95": {str(k): v for k, v in v95.items()},
                 "v99": {str(k): v for k, v in v99.items()},
                 "by_gap_q95": {int(g): float(np.quantile(speed[sp[:, 1] == g], .95))
                                for g in range(5, 31, 5) if (sp[:, 1] == g).any()}}
    ym, dam, ybm, dbm, lcm = V["ya"][miss], V["da"][miss], V["yb"][miss], V["db"][miss], lc[miss]
    bw = {}
    for q, tab in (("0.95", v95), ("0.99", v99)):
        lo, hi, bad = interval(ym, dam, ybm, dbm, vcell(tab, lcm))
        bw[q] = {"median_width": float(np.median(hi - lo)), "mean_width": float(np.mean(hi - lo)),
                 "share_infeasible": float(bad.mean()),
                 "share_no_neighbour": float((~np.isfinite(ym) & ~np.isfinite(ybm)).mean())}
    res["Q3"]["bound_width_on_missing"] = bw

    # ---- Q4
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, C, C) for _ in range(NBOOT)]
    boots_loc = [rng.integers(0, NL, NL) for _ in range(NBOOT)]
    w_ipw = np.where(R, 1.0 / pi, 0.0)
    Y0 = np.nan_to_num(Yv)

    def hajek(l, w, loc=False):
        sw = np.bincount(cube, weights=w, minlength=C); swl = np.bincount(cube, weights=w * l, minlength=C)
        if loc:
            sw = np.bincount(loc_of_cube, weights=sw, minlength=NL); swl = np.bincount(loc_of_cube, weights=swl, minlength=NL)
        bs = np.array([swl[b].sum() / sw[b].sum() for b in (boots_loc if loc else boots)])
        return swl.sum() / sw.sum(), np.quantile(bs, [.025, .975])

    q4 = {}
    for m in models:
        p = P[m]; l = np.where(R, (p - Y0) ** 2, 0.0)
        nv, nci = hajek(l, R.astype(float)); iv, ici = hajek(l, w_ipw)
        _, ici_loc = hajek(l, w_ipw, loc=True)
        loc_pix = loc_of_cube[cube_pix]          # eval.py groups by file stem = location (Addendum 3)
        e = {"rmse_bench_HQ": bench_rmse(l, R, hq_pix, loc_pix, lc_pix),
             "rmse_bench_allveg": bench_rmse(l, R, veg_pix, loc_pix, lc_pix),
             "rmse_naive": float(np.sqrt(nv)), "rmse_naive_ci": np.sqrt(nci).tolist(),
             "rmse_ipw": float(np.sqrt(iv)), "rmse_ipw_ci_pi_fixed": np.sqrt(ici).tolist(),
             "rmse_ipw_ci_loc_secondary": np.sqrt(ici_loc).tolist(),
             "rel_change_ipw_vs_naive": float(np.sqrt(iv) / np.sqrt(nv) - 1)}
        for q, tab in (("0.95", v95), ("0.99", v99)):
            lo, hi, _ = interval(ym, dam, ybm, dbm, vcell(tab, lcm))
            mn, mx = sq_bounds(p[miss], lo, hi); obs = l[R].sum()
            e[f"allsky_rmse_bounds_v{q}"] = [float(np.sqrt((obs + mn.sum()) / N)),
                                             float(np.sqrt((obs + mx.sum()) / N))]
        q4[m] = e
    res["Q4"] = q4

    pairs = {}
    for i, m in enumerate(models):
        for k in models[i + 1:]:
            pm, pk = P[m], P[k]
            d = np.where(R, (pm - Y0) ** 2 - (pk - Y0) ** 2, 0.0)
            dn, dn_ci = hajek(d, R.astype(float)); di, di_ci = hajek(d, w_ipw)
            _, di_ci_loc = hajek(d, w_ipw, loc=True)
            a_ = pm[miss] ** 2 - pk[miss] ** 2; b_ = -2 * (pm[miss] - pk[miss]); dsum = d[R].sum()

            def contains0(q, a_=a_, b_=b_, dsum=dsum):
                lo, hi, _ = interval(ym, dam, ybm, dbm, vcell(vtable(sp, q), lcm))
                e1, e2 = a_ + b_ * lo, a_ + b_ * hi
                return (dsum + np.minimum(e1, e2).sum()) <= 0 <= (dsum + np.maximum(e1, e2).sum())

            qs = bisect_q(contains0)
            pairs[f"{m}|{k}"] = {"dMSE_naive": float(dn), "dMSE_naive_ci": dn_ci.tolist(), "dMSE_ipw": float(di),
                                 "dMSE_ipw_ci": di_ci.tolist(), "dMSE_ipw_ci_loc_secondary": di_ci_loc.tolist(),
                                 "order_flip_ipw": bool(np.sign(dn) != np.sign(di)), "breakdown_q": qs,
                                 "v_star_lt_v95": bool(qflag(qs, 0.95, True)),
                                 "v_star_gt_v99": bool(qflag(qs, 0.99, False))}
    res["Q4_pairs"] = pairs

    # ---- Q5 implant (Addendum 1)
    hi_c = np.flatnonzero(pc >= 0.8); hi_set = set(hi_c.tolist())
    sel = np.isin(cube, hi_c) & R
    q5 = {"n_cubes": int(hi_c.size), "n_cells_truth": int(sel.sum())}
    if sel.sum() > 0:
        rng5 = np.random.default_rng(0)
        dY = np.where(np.isfinite(V["ya"]), Yv - V["ya"], 0.0)
        qq = Xcs[csid, 0]
        zq = (qq - np.nanmean(qq[sel])) / (np.nanstd(qq[sel]) + 1e-12)
        zq = np.where(np.isfinite(zq), zq, 0.0)
        zd = (dY - dY[sel].mean()) / (dY[sel].std() + 1e-12)
        eta = B_QQ * zq + C_DY * zd
        lo_a, hi_a = -30.0, 30.0
        for _ in range(80):
            a = (lo_a + hi_a) / 2
            if (1 / (1 + np.exp(-(a + eta[sel])))).mean() > IMP_FRAC:
                hi_a = a
            else:
                lo_a = a
        pimp = 1 / (1 + np.exp(-(a + eta)))
        cloud = sel & (rng5.random(N) < pimp)
        R2 = R & ~cloud
        q5["implanted_frac"] = float(cloud[sel].mean())
        ya2, da2, yb2, db2 = (V[k].copy() for k in ("ya", "da", "yb", "db"))
        sp2 = []
        for ci, c in enumerate(cubes):
            Y = c["Y"].astype(np.float64).copy(); t = c["time"].astype(np.float64)
            if ci in hi_set:
                s0, s1 = offs[ci], offs[ci + 1]
                tg = Y[:, NCTX:]; tg[cloud[s0:s1].reshape(-1, NT)] = np.nan; Y[:, NCTX:] = tg
                a1, b1, c1, d1 = neighbours(Y, t)
                ya2[s0:s1], da2[s0:s1], yb2[s0:s1], db2[s0:s1] = a1.ravel(), b1.ravel(), c1.ravel(), d1.ravel()
            sp2.append(clear_pairs(Y, t, c["lc"]))
        sp2 = np.vstack(sp2)
        pi2, _, _ = fit_pi(key[sel], R2[sel], feat, {})
        pi2 = np.clip(pi2, TRIM, 1.0)
        keep = R2[sel]
        for m in models:
            l = (P[m][sel] - Yv[sel]) ** 2
            full, nai = l.mean(), l[keep].mean()
            ipw = (l[keep] / pi2[keep]).sum() / (1 / pi2[keep]).sum()
            q5[m] = {"rmse_full": float(np.sqrt(full)), "rmse_naive": float(np.sqrt(nai)),
                     "rmse_ipw": float(np.sqrt(ipw)),
                     "relerr_naive": float(np.sqrt(nai / full) - 1), "relerr_ipw": float(np.sqrt(ipw / full) - 1)}
        for label, spx in (("post", sp2), ("pre", sp)):
            for q in (0.95, 0.99):
                tab = vtable(spx, q)
                lo, hi, bad = interval(ya2[cloud], da2[cloud], yb2[cloud], db2[cloud], vcell(tab, lc[cloud]))
                tr = Yv[cloud]
                q5[f"coverage_{label}_v{q}"] = float(((tr >= lo - 1e-9) & (tr <= hi + 1e-9)).mean())
                q5[f"median_width_{label}_v{q}"] = float(np.median(hi - lo))
                q5[f"share_infeasible_{label}_v{q}"] = float(bad.mean())
                if label == "post":
                    q5[f"v_{q}_post"] = {str(k): v for k, v in tab.items()}
                    for m in models:
                        p = P[m]; mn, mx = sq_bounds(p[cloud], lo, hi)
                        se = (p - Y0) ** 2
                        obs = se[sel & R2].sum(); nn = sel.sum(); tru = se[sel].sum()
                        q5[m][f"mse_bounds_v{q}"] = [float((obs + mn.sum()) / nn), float((obs + mx.sum()) / nn)]
                        q5[m][f"mse_full_in_bounds_v{q}"] = bool(obs + mn.sum() <= tru <= obs + mx.sum())
    res["Q5"] = q5

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
