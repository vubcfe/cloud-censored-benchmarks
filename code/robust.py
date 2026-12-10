"""Exploratory robustness analyses after the internal review (10/12/2026), not part of PREREG_PILOT.md.

R1  paired cube bootstrap with the propensity refitted in every replicate: CIs for theta_IPW - theta_obs (MSE),
    relative RMSE inflation, Delta_IPW - Delta_naive; Holm-adjusted bootstrap p-values over the 10 decision pairs.
R2  propensity variants: per-variable missing flags; MAR given weather + clear neighbours + forecasts (cell level);
    test of R independent of (forecast, neighbours) given weather (grouped-CV AUC gain).
R3  interpolation imputation (hidden cell = time-linear interpolation of its clear neighbours): point estimate + CI.
R4  envelope inner bounds (Corollary 1): attainable values from upper/lower envelope paths chosen run by run; with
    the cellwise outer bound they bracket the sharp set; q* bracket [q*_cell, q*_env].
R5  positive controls for the q* scale: Contextformer against a copy shifted by +b NDVI.
R6  gap-aware modulus |dY| <= eps_L(q) + v_L(q) |dt| ("noise + drift"), bounds and q*.
R7  implant variants: pre-registered MNAR, MCAR control, |dY| mechanism; coverage by hidden-run length; interpolation
    and IPW errors against the known truth.
R8  mask-error sensitivity: IPW using only clear cells in scenes (cube-steps) that are at least half clear.

Usage: python3 -I robust.py <extract_dir> <pred_dir> <out_json> [nboot=1000]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import (B_QQ, C_DY, IMP_FRAC, LCS, NCTX, NS, NT, TRIM, bisect_q, clear_pairs, interval, neighbours,
                     sq_bounds, vcell, vtable)

QGRID = np.round(np.arange(0.5, 0.9995, 0.0025), 4)
DEC = ["contextformer_contextformer6M", "simvp_simvp6M", "predrnn_predrnn1M", "convlstm_convlstm1M", "persistence"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def logit_fit(X, n1, n0, w0=None, C=1.0):
    m = LogisticRegression(max_iter=3000, C=C, warm_start=w0 is not None)
    if w0 is not None:
        m.coef_, m.intercept_ = w0[0].copy(), w0[1].copy()
        m.classes_ = np.array([0.0, 1.0])
    m.fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[n1, n0])
    return m


def std_impute(Xraw, flags_per_var=False):
    X = Xraw.copy()
    miss = ~np.isfinite(Xraw[:, :6])
    for j in range(X.shape[1]):
        col = X[:, j]
        col[~np.isfinite(col)] = np.nanmedian(col) if np.isfinite(col).any() else 0.0
        X[:, j] = (col - col.mean()) / (col.std() + 1e-12)
    if flags_per_var:
        fl = miss[:, miss.std(0) > 0].astype(float)          # drop constant flags (e.g. wind missing everywhere)
        return np.column_stack([X, fl])
    return np.column_stack([X, miss.any(1).astype(float)])


def main():
    extract_dir, pred_dir, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    NB = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    cubes = []
    for f in sorted(extract_dir.glob("*.npz")):
        d = dict(np.load(f)); d["name"] = f.stem
        p = np.load(pred_dir / f.name)
        for k in p.files:
            d["pred_" + k] = p[k]
        d["pred_persistence"] = d.pop("pers"); d["pred_trend"] = d.pop("trend")
        cubes.append(d)
    models = sorted(k[5:] for k in cubes[0] if k.startswith("pred_"))
    C = len(cubes)
    res = {"n_cubes": C, "nboot": NB}

    cols = {k: [] for k in ("Y", "ya", "da", "yb", "db", "cube", "lc", "step", "prevc")}
    P = {m: [] for m in models}
    Xcs, sp, offs, Ys, ts, lcs, pmax, plc = [], [], [0], [], [], [], [], []
    for ci, c in enumerate(cubes):
        Y = c["Y"].astype(np.float64); t = c["time"].astype(np.float64); n = Y.shape[0]
        Ys.append(Y); ts.append(t); lcs.append(c["lc"])
        ya, da, yb, db = neighbours(Y, t)
        # index of the previous clear step (any of 30), for run ids
        prev = np.full((n, NT), -1, np.int16); last = np.full(n, -1, np.int16)
        for s in range(NS):
            if s >= NCTX:
                prev[:, s - NCTX] = last
            last[np.isfinite(Y[:, s])] = s
        for k, a in zip(("Y", "ya", "da", "yb", "db", "prevc"), (Y[:, NCTX:], ya, da, yb, db, prev)):
            cols[k].append(a.ravel())
        cols["cube"].append(np.full(n * NT, ci, np.int32)); cols["lc"].append(np.repeat(c["lc"], NT))
        cols["step"].append(np.tile(np.arange(NT), n))
        for m in models:
            p = np.clip(c["pred_" + m].astype(np.float64), -1, 1)
            P[m].append(np.where(np.isfinite(p), p, 0.5).ravel())
        doy = (t[NCTX:] % 365.25) / 365.25 * 2 * np.pi
        Xcs.append(np.column_stack([c["W"][NCTX:].astype(np.float64), np.sin(doy), np.cos(doy), np.arange(NT)]))
        sp.append(clear_pairs(Y, t, c["lc"]))
        offs.append(offs[-1] + n * NT)
        mx_ = np.zeros(n); lv = np.full(n, np.nan); lt = np.full(n, np.nan)   # max speed of consecutive clear pairs
        for s in range(NS):
            ok_ = np.isfinite(Y[:, s]); pr = ok_ & np.isfinite(lv) & ((t[s] - lt) <= 30)
            mx_[pr] = np.maximum(mx_[pr], np.abs(Y[pr, s] - lv[pr]) / (t[s] - lt[pr]))
            lv[ok_] = Y[ok_, s]; lt[ok_] = t[s]
        pmax.append(mx_); plc.append(c["lc"])
    V = {k: np.concatenate(v) for k, v in cols.items()}
    P = {m: np.concatenate(v) for m, v in P.items()}
    Xcs = np.vstack(Xcs); sp = np.vstack(sp)
    Yv, cube, lc, step = V["Y"], V["cube"], V["lc"], V["step"]
    R = np.isfinite(Yv); N = R.size; miss = ~R; Y0 = np.nan_to_num(Yv)
    csid = cube.astype(np.int64) * NT + step
    pid = np.arange(N) // NT
    log("loaded", C, "cubes", N, "cells")
    pmax = np.concatenate(pmax); plc = np.concatenate(plc)
    res["R0"] = {f"share_pixels_with_clear_pair_faster_than_v{q}": float((pmax > vcell(vtable(sp, q), plc)).mean())
                 for q in (0.95, 0.99)}
    log("R0", res["R0"])

    # ------------------------------------------------------------------ group aggregation (cube, step, lc)
    key = csid * 100 + lc
    uk, ginv = np.unique(key, return_inverse=True)
    G = len(uk); gcube = (uk // 100) // NT
    nR = np.bincount(ginv, weights=R.astype(float), minlength=G); nT = np.bincount(ginv, minlength=G).astype(float)
    Xs_pre = std_impute(Xcs, False); Xs_flag = std_impute(Xcs, True)
    feat = lambda Xs: np.column_stack([Xs[uk // 100], *((uk % 100) == L for L in LCS)]).astype(float)
    Xg, Xg_flag = feat(Xs_pre), feat(Xs_flag)
    S = {m: np.bincount(ginv, weights=np.where(R, (P[m] - Y0) ** 2, 0.0), minlength=G) for m in models}

    def theta(Sm, nr, wgt, pig):
        return (wgt * Sm).sum() / (wgt * nr).sum(), (wgt * Sm / pig).sum() / (wgt * nr / pig).sum()

    # ------------------------------------------------------------------ R1 paired bootstrap with refit
    m0 = logit_fit(Xg, nR, nT - nR)
    pig0 = np.clip(m0.predict_proba(Xg)[:, 1], TRIM, 1)
    est = {m: theta(S[m], nR, np.ones(G), pig0) for m in models}
    rng = np.random.default_rng(11)
    Bres = {m: [] for m in models}
    for b in range(NB):
        cnt = np.bincount(rng.integers(0, C, C), minlength=C).astype(float)
        wg = cnt[gcube]
        mb = logit_fit(Xg, nR * wg, (nT - nR) * wg, w0=(m0.coef_, m0.intercept_))
        pg = np.clip(mb.predict_proba(Xg)[:, 1], TRIM, 1)
        for m in models:
            Bres[m].append(theta(S[m], nR, wg, pg))
        if b % 100 == 0:
            log("R1 boot", b)
    Bres = {m: np.array(v) for m, v in Bres.items()}
    ci = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
    r1 = {"models": {}, "pairs": {}}
    for m in models:
        o, w = est[m]; bo, bw = Bres[m][:, 0], Bres[m][:, 1]
        r1["models"][m] = {"mse_obs": o, "mse_ipw": w, "dmse": w - o, "dmse_ci": ci(bw - bo),
                           "rel_rmse": float(np.sqrt(w / o) - 1), "rel_rmse_ci": ci(np.sqrt(bw / bo) - 1),
                           "mse_ipw_ci_refit": ci(bw)}
    pv = {"naive": {}, "ipw": {}}
    for i, a in enumerate(DEC):
        for k in DEC[i + 1:]:
            dn = est[a][0] - est[k][0]; di = est[a][1] - est[k][1]
            bn = Bres[a][:, 0] - Bres[k][:, 0]; bi = Bres[a][:, 1] - Bres[k][:, 1]
            p_n = float(min(1, 2 * min((bn <= 0).mean(), (bn >= 0).mean())))
            p_i = float(min(1, 2 * min((bi <= 0).mean(), (bi >= 0).mean())))
            r1["pairs"][f"{a}|{k}"] = {"d_naive": dn, "d_naive_ci": ci(bn), "d_ipw": di, "d_ipw_ci_refit": ci(bi),
                                       "change": di - dn, "change_ci": ci(bi - bn), "p_naive": p_n, "p_ipw": p_i}
            pv["naive"][f"{a}|{k}"] = p_n; pv["ipw"][f"{a}|{k}"] = p_i
    for est_name, d in pv.items():                         # Holm over the 10 pairs
        ks = sorted(d, key=d.get); mx = 0.0
        for r_, k_ in enumerate(ks):
            mx = max(mx, min(1.0, (len(ks) - r_) * d[k_]))
            r1["pairs"][k_][f"p_{est_name}_holm"] = mx
    res["R1"] = r1
    out_json.parent.mkdir(parents=True, exist_ok=True); out_json.write_text(json.dumps(res, indent=1))
    log("R1 done")

    # ------------------------------------------------------------------ R2 propensity variants
    r2 = {}
    mf = logit_fit(Xg_flag, nR, nT - nR)
    pgf = np.clip(mf.predict_proba(Xg_flag)[:, 1], TRIM, 1)
    r2["flags_per_variable"] = {"share_cells_qq_missing": float((~np.isfinite(Xcs[csid, 0])).mean()),
                                "n_flags": int(Xg_flag.shape[1] - Xg.shape[1] + 1),
                                "rel_rmse": {m: float(np.sqrt(theta(S[m], nR, np.ones(G), pgf)[1] /
                                                              theta(S[m], nR, np.ones(G), pgf)[0]) - 1) for m in models}}
    # cell level: weather + neighbours + forecasts
    rngc = np.random.default_rng(5)
    def cellX(idx):
        g = Xs_pre[csid[idx]]
        ya, yb, da, db = V["ya"][idx], V["yb"][idx], V["da"][idx], V["db"][idx]
        na, nb = ~np.isfinite(ya), ~np.isfinite(yb)
        nb_f = np.column_stack([np.where(na, 0, ya), np.where(nb, 0, yb), np.where(na, 0, np.minimum(da, 150)) / 50,
                                np.where(nb, 0, np.minimum(db, 150)) / 50, na, nb,
                                P["contextformer_contextformer6M"][idx], P["persistence"][idx]])
        lcd = np.column_stack([lc[idx] == L for L in LCS])
        return np.column_stack([g, lcd]).astype(float), np.column_stack([g, lcd, nb_f]).astype(float)
    sub = rngc.choice(N, min(N, 3_000_000), replace=False)
    sub_cube = cube[sub]; fold = rngc.permutation(C)[sub_cube] % 5
    Xa, Xb = cellX(sub)
    aucs = {}
    for nm, X in (("weather", Xa), ("weather_neighbours_forecast", Xb)):
        oof = np.zeros(len(sub))
        for k in range(5):
            tr = fold != k
            mm = LogisticRegression(max_iter=2000).fit(X[tr], R[sub][tr])
            oof[~tr] = mm.predict_proba(X[~tr])[:, 1]
        aucs[nm] = float(roc_auc_score(R[sub], oof))
    r2["cell_auc_groupcv5"] = aucs
    mN = LogisticRegression(max_iter=2000).fit(Xb, R[sub])
    pN = np.empty(N)
    for s0 in range(0, N, 2_000_000):
        idx = np.arange(s0, min(N, s0 + 2_000_000))
        pN[idx] = mN.predict_proba(cellX(idx)[1])[:, 1]
    pN = np.clip(pN, TRIM, 1)
    wN = np.where(R, 1 / pN, 0.0)
    cntN = np.bincount(cube, weights=wN, minlength=C)
    rng2 = np.random.default_rng(12); bsN = [rng2.integers(0, C, C) for _ in range(NB)]
    r2["ipw_weather_neighbours"] = {}
    lsum = {}
    for m in models:
        l = np.where(R, (P[m] - Y0) ** 2, 0.0)
        sw = np.bincount(cube, weights=wN * l, minlength=C); lsum[m] = sw
        th = sw.sum() / cntN.sum(); ob = est[m][0]
        r2["ipw_weather_neighbours"][m] = {"mse": float(th), "rel_rmse": float(np.sqrt(th / ob) - 1)}
    r2["ipw_weather_neighbours_pairs"] = {}
    for i, a in enumerate(DEC):
        for k in DEC[i + 1:]:
            d = lsum[a] - lsum[k]
            bs = np.array([d[b].sum() / cntN[b].sum() for b in bsN])
            r2["ipw_weather_neighbours_pairs"][f"{a}|{k}"] = {"d": float(d.sum() / cntN.sum()), "ci_pi_fixed": ci(bs)}
    res["R2"] = r2; out_json.write_text(json.dumps(res, indent=1)); log("R2 done", aucs)

    # ------------------------------------------------------------------ R3 interpolation imputation
    ya, da, yb, db = V["ya"], V["da"], V["yb"], V["db"]
    fa, fb = np.isfinite(ya), np.isfinite(yb)
    yi = np.where(fa & fb, ya + (yb - ya) * da / np.where(fa & fb, da + db, 1), np.where(fa, ya, yb))
    ok = R | np.isfinite(yi)
    Yimp = np.where(R, Y0, np.nan_to_num(yi))
    r3 = {"share_hidden_imputable": float(np.isfinite(yi[miss]).mean()), "models": {}, "pairs": {}}
    Limp = {}
    rng3 = np.random.default_rng(13); bsI = [rng3.integers(0, C, C) for _ in range(NB)]
    nok = np.bincount(cube, weights=ok.astype(float), minlength=C)
    nRc = np.bincount(cube, weights=R.astype(float), minlength=C)
    for m in models:
        l = np.where(ok, (P[m] - Yimp) ** 2, 0.0)
        Limp[m] = np.bincount(cube, weights=l, minlength=C)
        Lob = np.bincount(cube, weights=np.where(R, (P[m] - Y0) ** 2, 0.0), minlength=C)
        th = Limp[m].sum() / nok.sum()
        bs = np.array([np.sqrt((Limp[m][b].sum() / nok[b].sum()) / (Lob[b].sum() / nRc[b].sum())) - 1 for b in bsI])
        r3["models"][m] = {"mse": float(th), "rel_rmse": float(np.sqrt(th / est[m][0]) - 1), "rel_rmse_ci": ci(bs)}
    for i, a in enumerate(DEC):
        for k in DEC[i + 1:]:
            d = Limp[a] - Limp[k]
            bs = np.array([d[b].sum() / nok[b].sum() for b in bsI])
            r3["pairs"][f"{a}|{k}"] = {"d": float(d.sum() / nok.sum()), "ci": ci(bs)}
    res["R3"] = r3; out_json.write_text(json.dumps(res, indent=1)); log("R3 done")

    # ------------------------------------------------------------------ R4 envelope inner bounds and q* bracket
    ym, dam, ybm, dbm, lcm = ya[miss], da[miss], yb[miss], db[miss], lc[miss]
    run = (pid[miss].astype(np.int64) * 32 + (V["prevc"][miss].astype(np.int64) + 1))
    ur, rinv = np.unique(run, return_inverse=True)

    def iv(q, modulus=None):
        if modulus is None:
            return interval(ym, dam, ybm, dbm, vcell(vtable(sp, q), lcm))[:2]
        return mod_interval(q)

    def bounds_lin(lo, hi, a_, b_):
        e1, e2 = a_ + b_ * lo, a_ + b_ * hi
        outer = (np.minimum(e1, e2).sum(), np.maximum(e1, e2).sum())
        s_lo = np.bincount(rinv, weights=e1); s_hi = np.bincount(rinv, weights=e2)
        inner = (np.minimum(s_lo, s_hi).sum(), np.maximum(s_lo, s_hi).sum())
        return outer, inner

    r4 = {"pairs": {}, "rmse_upper": {}}
    for i, a in enumerate(DEC):
        for k in DEC[i + 1:]:
            pa, pk = P[a], P[k]
            dsum = np.where(R, (pa - Y0) ** 2 - (pk - Y0) ** 2, 0).sum()
            a_ = pa[miss] ** 2 - pk[miss] ** 2; b_ = -2 * (pa[miss] - pk[miss])
            c_out = lambda q: (lambda o: dsum + o[0][0] <= 0 <= dsum + o[0][1])(bounds_lin(*iv(q), a_, b_))
            c_in = lambda q: (lambda o: dsum + o[1][0] <= 0 <= dsum + o[1][1])(bounds_lin(*iv(q), a_, b_))
            o95, i95 = bounds_lin(*iv(0.95), a_, b_)
            r4["pairs"][f"{a}|{k}"] = {"q_cell": bisect_q(c_out), "q_env": bisect_q(c_in),
                                       "v95_outer": [(dsum + x) / N for x in o95], "v95_inner": [(dsum + x) / N for x in i95]}
            log("R4", a[:6], k[:6], r4["pairs"][f"{a}|{k}"]["q_cell"], r4["pairs"][f"{a}|{k}"]["q_env"])
    for m in models:
        for q in (0.95, 0.99):
            lo, hi = iv(q)
            p = P[m][miss]
            _, mx = sq_bounds(p, lo, hi)
            s_lo = np.bincount(rinv, weights=(p - lo) ** 2); s_hi = np.bincount(rinv, weights=(p - hi) ** 2)
            obs = np.where(R, (P[m] - Y0) ** 2, 0).sum()
            r4["rmse_upper"][f"{m}|{q}"] = {"outer": float(np.sqrt((obs + mx.sum()) / N)),
                                            "inner": float(np.sqrt((obs + np.maximum(s_lo, s_hi).sum()) / N))}
    res["R4"] = r4; out_json.write_text(json.dumps(res, indent=1)); log("R4 done")

    # ------------------------------------------------------------------ R5 positive controls
    cf = P["contextformer_contextformer6M"]
    sgn = 1.0 if (cf[R] - Y0[R]).mean() >= 0 else -1.0       # shift away from the mean clear-sky bias: the copy is worse
    r5 = {"shift_sign": sgn}
    for b in (0.01, 0.02, 0.05, 0.1, 0.2):
        pk = np.clip(cf + sgn * b, -1, 1)
        dsum = np.where(R, (cf - Y0) ** 2 - (pk - Y0) ** 2, 0).sum()
        a_ = cf[miss] ** 2 - pk[miss] ** 2; b_ = -2 * (cf[miss] - pk[miss])
        c_out = lambda q: (lambda o: dsum + o[0][0] <= 0 <= dsum + o[0][1])(bounds_lin(*iv(q), a_, b_))
        r5[str(b)] = {"d_naive_rel_to_cf_mse": float(-dsum / R.sum() / est["contextformer_contextformer6M"][0]),
                      "q_cell": bisect_q(c_out)}
    res["R5"] = r5; out_json.write_text(json.dumps(res, indent=1)); log("R5 done", r5)

    # ------------------------------------------------------------------ R6 gap-aware modulus eps + v d
    gaps = np.arange(5, 31, 5)

    _mcache = {}

    def modtab(spx, q):
        ck = (len(spx), float(spx[:, 2].sum()), float(q))
        if ck in _mcache:
            return _mcache[ck]
        tab = {}
        for L in LCS:
            s = spx[:, 0] == L
            gg = np.array([g for g in gaps if (s & (spx[:, 1] == g)).any()], float)
            qd = np.array([np.quantile(spx[s & (spx[:, 1] == g), 2], q) for g in gg])
            v, e = np.polyfit(gg, qd, 1) if len(gg) >= 2 else (0.0, float(qd.max()) if len(qd) else 1.0)
            v = max(v, 0.0); e = max(0.0, (qd - v * gg).max())         # shift up: c(d) >= Q_q(d) at every gap
            tab[L] = (e, v)
        _mcache[ck] = tab
        return tab

    def mod_interval(q, spx=None, sel=None):
        tab = modtab(sp if spx is None else spx, q)
        if sel is None:
            a1, d1, b1, d2, l_ = ym, dam, ybm, dbm, lcm
        else:
            a1, d1, b1, d2, l_ = sel
        ea = np.zeros(64); va = np.zeros(64)
        for L, (e0, v0) in tab.items():
            ea[L], va[L] = e0, v0
        e = ea[l_.astype(int)]; v = va[l_.astype(int)]
        lo = np.full(a1.shape, -1.0); hi = np.full(a1.shape, 1.0)
        fa_, fb_ = np.isfinite(a1), np.isfinite(b1)
        ca = e + v * np.nan_to_num(d1); cb = e + v * np.nan_to_num(d2)
        lo[fa_] = np.maximum(lo[fa_], a1[fa_] - ca[fa_]); hi[fa_] = np.minimum(hi[fa_], a1[fa_] + ca[fa_])
        lo[fb_] = np.maximum(lo[fb_], b1[fb_] - cb[fb_]); hi[fb_] = np.minimum(hi[fb_], b1[fb_] + cb[fb_])
        both_ = fa_ & fb_
        bad = (lo > hi) | (both_ & (np.abs(np.nan_to_num(b1) - np.nan_to_num(a1)) > e + v * (np.nan_to_num(d1) + np.nan_to_num(d2))))
        if bad.any():
            w = d1[bad] / (d1[bad] + d2[bad]); mid = a1[bad] + (b1[bad] - a1[bad]) * w
            lo[bad] = mid; hi[bad] = mid
        return lo, hi

    r6 = {"tab_0.95": {str(L): list(v) for L, v in modtab(sp, 0.95).items()},
          "tab_0.99": {str(L): list(v) for L, v in modtab(sp, 0.99).items()}, "pairs": {}, "models": {}}
    lo95, hi95 = mod_interval(0.95)
    r6["median_width_0.95"] = float(np.median(hi95 - lo95))
    for m in models:
        p = P[m][miss]; obs = np.where(R, (P[m] - Y0) ** 2, 0).sum()
        for q in (0.95, 0.99):
            lo, hi = mod_interval(q); mn, mx = sq_bounds(p, lo, hi)
            r6["models"][f"{m}|{q}"] = [float(np.sqrt((obs + mn.sum()) / N)), float(np.sqrt((obs + mx.sum()) / N))]
    # c_q(d) need not grow with q, so scan a grid of q (outer loop: one interval computation per q) instead of bisecting
    pdat = {}
    for i, a in enumerate(DEC):
        for k in DEC[i + 1:]:
            pa, pk = P[a], P[k]
            pdat[f"{a}|{k}"] = (np.where(R, (pa - Y0) ** 2 - (pk - Y0) ** 2, 0).sum(), pa[miss] ** 2 - pk[miss] ** 2,
                                -2 * (pa[miss] - pk[miss]))
    first = {}
    for q in QGRID:
        lo, hi = mod_interval(q)
        for key_, (dsum, a_, b_) in pdat.items():
            if key_ not in first:
                o = bounds_lin(lo, hi, a_, b_)[0]
                if dsum + o[0] <= 0 <= dsum + o[1]:
                    first[key_] = float(q)
        if len(first) == len(pdat):
            break
    for key_ in pdat:
        q = first.get(key_)
        r6["pairs"][key_] = "<=0.5" if q is not None and q <= 0.5 else (q if q is not None else ">0.999")
    _mcache.clear()
    res["R6"] = r6; out_json.write_text(json.dumps(res, indent=1)); log("R6 done")

    # ------------------------------------------------------------------ R7 implant variants
    pc = np.bincount(cube, weights=R) / np.bincount(cube)
    hi_c = np.flatnonzero(pc >= 0.8); hi_set = set(hi_c.tolist())
    selc = np.isin(cube, hi_c) & R
    dY = np.where(np.isfinite(ya), Yv - ya, 0.0)
    qq = Xcs[csid, 0]
    zq = (qq - np.nanmean(qq[selc])) / (np.nanstd(qq[selc]) + 1e-12); zq = np.where(np.isfinite(zq), zq, 0.0)
    zs = lambda x: (x - x[selc].mean()) / (x[selc].std() + 1e-12)
    mechs = {"mnar_prereg": B_QQ * zq + C_DY * zs(dY), "mcar": np.zeros(N), "abs_dy": zs(np.abs(dY))}
    r7 = {}
    for nm, eta in mechs.items():
        lo_a, hi_a = -30.0, 30.0
        for _ in range(80):
            a = (lo_a + hi_a) / 2
            if (1 / (1 + np.exp(-(a + eta[selc])))).mean() > IMP_FRAC:
                hi_a = a
            else:
                lo_a = a
        rng7 = np.random.default_rng(0)
        cloud = selc & (rng7.random(N) < 1 / (1 + np.exp(-(a + eta))))
        R2 = R & ~cloud
        ya2, da2, yb2, db2, sp2, prev2 = ya.copy(), da.copy(), yb.copy(), db.copy(), [], V["prevc"].copy()
        for ci_, (y, t, l_) in enumerate(zip(Ys, ts, lcs)):
            Y = y.copy()
            if ci_ in hi_set:
                s0, s1 = offs[ci_], offs[ci_ + 1]
                tg = Y[:, NCTX:]; tg[cloud[s0:s1].reshape(-1, NT)] = np.nan; Y[:, NCTX:] = tg
                a1, b1, c1, d1 = neighbours(Y, t)
                ya2[s0:s1], da2[s0:s1], yb2[s0:s1], db2[s0:s1] = a1.ravel(), b1.ravel(), c1.ravel(), d1.ravel()
                pv_ = np.full((Y.shape[0], NT), -1, np.int64); last = np.full(Y.shape[0], -1)
                for s in range(NS):
                    if s >= NCTX:
                        pv_[:, s - NCTX] = last
                    last[np.isfinite(Y[:, s])] = s
                prev2[s0:s1] = pv_.ravel()
            sp2.append(clear_pairs(Y, t, l_))
        sp2 = np.vstack(sp2)
        hid = cloud
        # run length of each implanted hidden cell (cells sharing pixel and previous clear step, hidden in R2)
        hidden2 = selc & ~R2 | (np.isin(cube, hi_c) & ~R)
        rid = pid.astype(np.int64) * 32 + prev2.astype(np.int64) + 1
        rl_all = np.bincount(np.unique(rid[hidden2], return_inverse=True)[1])
        rl = rl_all[np.unique(rid[hidden2], return_inverse=True)[1]][hid[hidden2]]
        e = {"frac": float(cloud[selc].mean()), "mean_run_len": float(rl.mean())}
        tr = Yv[cloud]
        for q in (0.9, 0.95, 0.99):
            lo, hi, _ = interval(ya2[cloud], da2[cloud], yb2[cloud], db2[cloud], vcell(vtable(sp2, q), lc[cloud]))
            cov = (tr >= lo - 1e-9) & (tr <= hi + 1e-9)
            e[f"cov_v{q}"] = float(cov.mean())
            e[f"cov_v{q}_by_run"] = {"1": float(cov[rl == 1].mean()), "2": float(cov[rl == 2].mean()),
                                     "3+": float(cov[rl >= 3].mean())}
            lo, hi = mod_interval(q, sp2, (ya2[cloud], da2[cloud], yb2[cloud], db2[cloud], lc[cloud]))
            e[f"cov_mod{q}"] = float(((tr >= lo - 1e-9) & (tr <= hi + 1e-9)).mean())
        e["share_run_3plus"] = float((rl >= 3).mean())
        # estimator errors against the known truth (models in DEC)
        fa2, fb2 = np.isfinite(ya2), np.isfinite(yb2)
        yi2 = np.where(fa2 & fb2, ya2 + (yb2 - ya2) * da2 / np.where(fa2 & fb2, da2 + db2, 1), np.where(fa2, ya2, yb2))
        key_s = key[selc]
        uk2, inv2 = np.unique(key_s, return_inverse=True)
        n1 = np.bincount(inv2, weights=R2[selc].astype(float)); nt_ = np.bincount(inv2).astype(float)
        Xk = np.column_stack([Xs_pre[uk2 // 100], *((uk2 % 100) == L for L in LCS)]).astype(float)
        pk_ = np.clip(logit_fit(Xk, n1, nt_ - n1).predict_proba(Xk)[:, 1], TRIM, 1)[inv2]
        keep = R2[selc]
        for m in DEC:
            l = (P[m][selc] - Yv[selc]) ** 2
            full = l.mean(); nai = l[keep].mean(); ipw = (l[keep] / pk_[keep]).sum() / (1 / pk_[keep]).sum()
            okc = keep | np.isfinite(yi2[selc])
            li = np.where(keep, l, (P[m][selc] - np.nan_to_num(yi2[selc])) ** 2)
            e[m] = {"relerr_naive": float(np.sqrt(nai / full) - 1), "relerr_ipw": float(np.sqrt(ipw / full) - 1),
                    "relerr_interp": float(np.sqrt(li[okc].mean() / l[okc].mean()) - 1)}
        e["n_implanted_without_neighbour"] = int((~keep & ~np.isfinite(yi2[selc])).sum())
        r7[nm] = e
        log("R7", nm, {k: v for k, v in e.items() if k.startswith("cov_v")})
    hidden_real = miss
    rid0 = pid[miss].astype(np.int64) * 32 + V["prevc"][miss].astype(np.int64) + 1
    rl0 = np.bincount(np.unique(rid0, return_inverse=True)[1])
    r7["real_runs"] = {"mean_run_len_cells": float(rl0[np.unique(rid0, return_inverse=True)[1]].mean()),
                       "share_cells_in_run_3plus": float((rl0[np.unique(rid0, return_inverse=True)[1]] >= 3).mean())}
    res["R7"] = r7; out_json.write_text(json.dumps(res, indent=1)); log("R7 done")

    # ------------------------------------------------------------------ R8 scenes at least half clear
    scene_pc = np.bincount(csid, weights=R.astype(float)) / np.bincount(csid)
    Rh = R & (scene_pc[csid] >= 0.5)
    nRh = np.bincount(ginv, weights=Rh.astype(float), minlength=G)
    mh = logit_fit(Xg, nRh, nT - nRh)
    pgh = np.clip(mh.predict_proba(Xg)[:, 1], TRIM, 1)
    Sh = {m: np.bincount(ginv, weights=np.where(Rh, (P[m] - Y0) ** 2, 0.0), minlength=G) for m in models}
    r8 = {"share_clear_cells_kept": float(Rh.sum() / R.sum())}
    for m in models:
        o, w = theta(Sh[m], nRh, np.ones(G), pgh)
        r8[m] = {"rel_rmse_vs_full_naive": float(np.sqrt(w / est[m][0]) - 1), "rel_rmse_within": float(np.sqrt(w / o) - 1)}
    res["R8"] = r8
    out_json.write_text(json.dumps(res, indent=1)); log("R8 done; written", out_json)


if __name__ == "__main__":
    main()
