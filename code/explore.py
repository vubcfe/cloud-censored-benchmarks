"""Exploratory analyses after the pilot decision (labelled exploratory in the paper; not part of PREREG_PILOT.md).

E1  sharp chain bounds: exact (up to a conservative grid) Lipschitz-path bounds by dynamic programming over each
    pixel's 30-step series, against the pre-registered per-cell outer bound, on a pixel subsample. Segments whose
    clear ends are farther apart than v allows get the speed of their straight line (v2, 10/12/2026; v1 raised the
    whole pixel to its largest clear speed, which widened bounds beyond the pre-registered convention).
E2  naive vs IPW by lead time and by land cover.
E3  stricter implant check: speed calibrated only on the post-implant clear pairs of the implanted minicubes.

Usage: python3 -I explore.py <extract_dir> <pred_dir> <out_json> [n_sub=128] [G=401]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir
from analyze import (B_QQ, C_DY, IMP_FRAC, LCS, NCTX, NS, NT, TRIM, clear_pairs, fit_pi, interval, neighbours,
                     sq_bounds, vcell, vtable)

STEP_DAYS = 5.0
DECISION = ["contextformer_contextformer6M", "convlstm_convlstm1M", "predrnn_predrnn1M", "simvp_simvp6M", "persistence"]


# ----------------------------------------------------------------------------------------------- loading
def load(extract_dir, pred_dir):
    cubes = []
    for f in sorted(Path(extract_dir).glob("*.npz")):
        d = dict(np.load(f)); d["name"] = f.stem
        p = np.load(Path(pred_dir) / f.name)
        for k in p.files:
            d["pred_" + k] = p[k]
        d["pred_persistence"] = d.pop("pers"); d["pred_trend"] = d.pop("trend")
        cubes.append(d)
    return cubes


def pred_clean(p):
    p = np.clip(p.astype(np.float64), -1, 1)
    return np.where(np.isfinite(p), p, 0.5)


# ----------------------------------------------------------------------------------------------- E1 DP
def slide_max(V, k):
    """Running max over [g-k, g+k] along axis 1 (van Herk / Gil-Werman), -inf outside."""
    if k <= 0:
        return V
    n, G = V.shape
    w = 2 * k + 1
    L = G + 2 * k
    pad = (-L) % w
    P = np.full((n, L + pad), -np.inf, dtype=V.dtype)
    P[:, k:k + G] = V
    B = P.reshape(n, -1, w)
    pre = np.maximum.accumulate(B, axis=2).reshape(n, -1)
    suf = np.maximum.accumulate(B[:, :, ::-1], axis=2)[:, :, ::-1].reshape(n, -1)
    return np.maximum(suf[:, :G], pre[:, 2 * k:2 * k + G])


def chain_max(Y, kstep, fstep, grid, lvl_lo=None, lvl_hi=None, chunk=16384):
    """max over grid paths of sum_s fstep(s), pinned at observed steps, moving at most kstep[i, s] levels into step s.
    Y (n, 30) with NaN for missing; fstep(s, idx) -> (len(idx), G) or None (zero). lvl_lo/lvl_hi (n, 20):
    outward-rounded grid levels of the per-cell interval at target steps; the true feasible set lies inside them, so
    intersecting is valid. Conservative: a true path rounded to the grid moves at most ceil(5v/h)+1 levels per step."""
    n, G = Y.shape[0], grid.size
    h = grid[1] - grid[0]
    obs_lvl = np.where(np.isfinite(Y), np.clip(np.rint((Y + 1) / h), 0, G - 1), -1).astype(np.int64)
    out = np.empty(n)
    gl = np.arange(G)[None, :]
    for c0 in range(0, n, chunk):
        idx = np.arange(c0, min(n, c0 + chunk))
        V = np.zeros((idx.size, G), np.float32)
        for s in range(NS):
            if s > 0:
                ks = kstep[idx, s]
                for k in np.unique(ks):
                    r = np.flatnonzero(ks == k)
                    V[r] = slide_max(V[r], int(k))
            f = fstep(s, idx)
            if f is not None:
                V = V + f.astype(np.float32)
            if lvl_lo is not None and s >= NCTX:
                lo_l = lvl_lo[idx, s - NCTX][:, None]; hi_l = lvl_hi[idx, s - NCTX][:, None]
                V = np.where((gl >= lo_l) & (gl <= hi_l), V, -np.inf).astype(np.float32)
            ol = obs_lvl[idx, s]
            pin = ol >= 0
            if pin.any():
                keep = V[pin, ol[pin]].copy()
                V[pin] = -np.inf
                V[pin, ol[pin]] = keep
        out[idx] = V.max(1)
    return out


def segment_speeds(Y, t):
    """Speed needed by the straight line between the clear observations that enclose each transition (s-1 -> s) and
    each target cell; 0 where one side has no clear observation. Raising v to this value on infeasible segments only
    is the chain version of the pre-registered convention (hidden cells there take the point on the line)."""
    n = Y.shape[0]
    pv = np.full((n, NS), np.nan); pt = np.full((n, NS), np.nan)   # last clear at or before s
    nv = np.full((n, NS), np.nan); nt = np.full((n, NS), np.nan)   # next clear at or after s
    lv = np.full(n, np.nan); lt = np.full(n, np.nan)
    for s in range(NS):
        ok = np.isfinite(Y[:, s]); lv[ok] = Y[ok, s]; lt[ok] = t[s]
        pv[:, s] = lv; pt[:, s] = lt
    lv = np.full(n, np.nan); lt = np.full(n, np.nan)
    for s in range(NS - 1, -1, -1):
        ok = np.isfinite(Y[:, s]); lv[ok] = Y[ok, s]; lt[ok] = t[s]
        nv[:, s] = lv; nt[:, s] = lt
    trans = np.zeros((n, NS))
    a_v, a_t, b_v, b_t = pv[:, :-1], pt[:, :-1], nv[:, 1:], nt[:, 1:]
    ok = np.isfinite(a_v) & np.isfinite(b_v)
    trans[:, 1:] = np.where(ok, np.abs(b_v - a_v) / np.where(ok, b_t - a_t, 1.0), 0.0)
    cell = trans[:, NCTX:].copy()        # a hidden target cell shares the segment of the transition into it
    return trans, cell


# ----------------------------------------------------------------------------------------------- main
def main():
    extract_dir, pred_dir, out_json = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    n_sub = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    G = int(sys.argv[5]) if len(sys.argv) > 5 else 401
    cubes = load(extract_dir, pred_dir)
    models = sorted(k[5:] for k in cubes[0] if k.startswith("pred_"))
    C = len(cubes)
    res = {"n_cubes": C, "models": models, "n_sub": n_sub, "G": G}

    # ---- full flatten (E2, E3)
    Ys, ts, lcs, P, Xcs, sp, offs = [], [], [], {m: [] for m in models}, [], [], [0]
    for c in cubes:
        Y = c["Y"].astype(np.float64); t = c["time"].astype(np.float64)
        Ys.append(Y); ts.append(t); lcs.append(c["lc"])
        for m in models:
            P[m].append(pred_clean(c["pred_" + m]))
        doy = (t[NCTX:] % 365.25) / 365.25 * 2 * np.pi
        Xcs.append(np.column_stack([c["W"][NCTX:].astype(np.float64), np.sin(doy), np.cos(doy), np.arange(NT)]))
        sp.append(clear_pairs(Y, t, c["lc"]))
        offs.append(offs[-1] + Y.shape[0] * NT)
    sp = np.vstack(sp); Xcs = np.vstack(Xcs)
    Yt = np.concatenate([y[:, NCTX:].ravel() for y in Ys])
    cube = np.concatenate([np.full(y.shape[0] * NT, i) for i, y in enumerate(Ys)])
    lc = np.concatenate([np.repeat(l, NT) for l in lcs])
    step = np.concatenate([np.tile(np.arange(NT), y.shape[0]) for y in Ys])
    Pf = {m: np.concatenate([p.ravel() for p in P[m]]) for m in models}
    R = np.isfinite(Yt); N = R.size; Y0 = np.nan_to_num(Yt)
    csid = cube.astype(np.int64) * NT + step

    # propensity exactly as in analyze.py (Q2)
    Xs = Xcs.copy()
    missW = (~np.isfinite(Xcs[:, :6])).any(1).astype(float)
    for j in range(Xs.shape[1]):
        col = Xs[:, j]
        col[~np.isfinite(col)] = np.nanmedian(col) if np.isfinite(col).any() else 0.0
        Xs[:, j] = (col - col.mean()) / (col.std() + 1e-12)
    Xs = np.column_stack([Xs, missW])
    feat = lambda uk: np.column_stack([Xs[uk // 100], *((uk % 100) == L for L in LCS)]).astype(float)
    key = csid * 100 + lc
    pi_raw, _, _ = fit_pi(key, R, feat, {})
    w_ipw = np.where(R, 1.0 / np.clip(pi_raw, TRIM, 1.0), 0.0)

    # ---- E2: by lead (4 bins of 5 steps = 25 days) and by land cover
    e2 = {"lead_bins_days": ["5-25", "30-50", "55-75", "80-100"], "by_lead": {}, "by_lc": {}}
    for m in models:
        l = np.where(R, (Pf[m] - Y0) ** 2, 0.0)
        rows = []
        for b in range(4):
            s = (step >= 5 * b) & (step < 5 * b + 5)
            nv = l[s & R].mean(); iv = (l[s] * w_ipw[s]).sum() / w_ipw[s].sum()
            rows.append({"p_clear": float(R[s].mean()), "rmse_naive": float(np.sqrt(nv)), "rmse_ipw": float(np.sqrt(iv)),
                         "rel": float(np.sqrt(iv / nv) - 1)})
        e2["by_lead"][m] = rows
        rl = {}
        for L in LCS:
            s = lc == L
            if (s & R).sum() == 0:
                continue
            nv = l[s & R].mean(); iv = (l[s] * w_ipw[s]).sum() / w_ipw[s].sum()
            rl[str(L)] = {"share_cells": float(s.mean()), "p_clear": float(R[s].mean()), "rmse_naive": float(np.sqrt(nv)),
                          "rmse_ipw": float(np.sqrt(iv)), "rel": float(np.sqrt(iv / nv) - 1)}
        e2["by_lc"][m] = rl
    res["E2"] = e2
    out_json.parent.mkdir(parents=True, exist_ok=True); out_json.write_text(json.dumps(res, indent=1))
    print("E2 done", flush=True)

    # ---- E3: stricter implant
    pc = np.bincount(cube, weights=R) / np.bincount(cube)
    hi_c = np.flatnonzero(pc >= 0.8); hi_set = set(hi_c.tolist())
    sel = np.isin(cube, hi_c) & R
    ya_full = np.concatenate([neighbours(y, t)[0].ravel() for y, t in zip(Ys, ts)])
    rng5 = np.random.default_rng(0)
    dY = np.where(np.isfinite(ya_full), Yt - ya_full, 0.0)
    qq = Xcs[csid, 0]
    zq = (qq - np.nanmean(qq[sel])) / (np.nanstd(qq[sel]) + 1e-12); zq = np.where(np.isfinite(zq), zq, 0.0)
    zd = (dY - dY[sel].mean()) / (dY[sel].std() + 1e-12)
    eta = B_QQ * zq + C_DY * zd
    lo_a, hi_a = -30.0, 30.0
    for _ in range(80):
        a = (lo_a + hi_a) / 2
        if (1 / (1 + np.exp(-(a + eta[sel])))).mean() > IMP_FRAC:
            hi_a = a
        else:
            lo_a = a
    cloud = sel & (rng5.random(N) < 1 / (1 + np.exp(-(a + eta))))      # identical draw to analyze.py Q5
    ya2, da2, yb2, db2, sp_imp = [], [], [], [], []
    for ci, (y, t, l_) in enumerate(zip(Ys, ts, lcs)):
        Y = y.copy()
        if ci in hi_set:
            tg = Y[:, NCTX:]; tg[cloud[offs[ci]:offs[ci + 1]].reshape(-1, NT)] = np.nan; Y[:, NCTX:] = tg
            sp_imp.append(clear_pairs(Y, t, l_))
        a1, b1, c1, d1 = neighbours(Y, t)
        ya2.append(a1.ravel()); da2.append(b1.ravel()); yb2.append(c1.ravel()); db2.append(d1.ravel())
    ya2, da2, yb2, db2 = (np.concatenate(x) for x in (ya2, da2, yb2, db2))
    sp_imp = np.vstack(sp_imp)
    e3 = {"n_pairs_implanted_cubes": int(len(sp_imp))}
    for q in (0.9, 0.95, 0.99):
        tab = vtable(sp_imp, q)
        lo, hi, _ = interval(ya2[cloud], da2[cloud], yb2[cloud], db2[cloud], vcell(tab, lc[cloud]))
        e3[f"v_{q}"] = {str(k): v for k, v in tab.items()}
        e3[f"coverage_v{q}"] = float(((Yt[cloud] >= lo - 1e-9) & (Yt[cloud] <= hi + 1e-9)).mean())
    # coverage curves over q: speed from all cubes after the implant (pre-registered calibration) and from the
    # implanted cubes only (strict)
    sp_post = np.vstack([clear_pairs(Ys[ci], ts[ci], lcs[ci]) for ci in range(C) if ci not in hi_set] + [sp_imp])
    qgrid = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.995]
    curve = {"q": qgrid, "post": [], "strict": [], "median_width_post": [], "median_width_strict": []}
    for q in qgrid:
        for nm, spx in (("post", sp_post), ("strict", sp_imp)):
            lo, hi, _ = interval(ya2[cloud], da2[cloud], yb2[cloud], db2[cloud], vcell(vtable(spx, q), lc[cloud]))
            curve[nm].append(float(((Yt[cloud] >= lo - 1e-9) & (Yt[cloud] <= hi + 1e-9)).mean()))
            curve["median_width_" + nm].append(float(np.median(hi - lo)))
    e3["curve"] = curve
    # truth speeds on the same cubes before implant, for reference
    sp_true = np.vstack([clear_pairs(Ys[ci], ts[ci], lcs[ci]) for ci in hi_c])
    e3["v_0.99_truth_same_cubes"] = {str(k): v for k, v in vtable(sp_true, 0.99).items()}
    res["E3"] = e3
    out_json.write_text(json.dumps(res, indent=1))
    print("E3 done", json.dumps(e3)[:300], flush=True)

    # ---- E1: sharp vs outer bounds on a pixel subsample
    rng = np.random.default_rng(7)
    subY, subT, subLC, subP = [], [], [], {m: [] for m in models}
    for ci, (y, t, l_) in enumerate(zip(Ys, ts, lcs)):
        k = min(n_sub, y.shape[0])
        ix = np.sort(rng.choice(y.shape[0], k, replace=False))
        subY.append(y[ix]); subT.append(np.broadcast_to(t, (k, NS))); subLC.append(l_[ix])
        for m in models:
            subP[m].append(P[m][ci][ix])
    Ysub = np.vstack(subY); LCsub = np.concatenate(subLC); Psub = {m: np.vstack(v) for m, v in subP.items()}
    Tsub = np.vstack(subT)
    n = Ysub.shape[0]
    miss_t = ~np.isfinite(Ysub[:, NCTX:])
    seg_tr, seg_cell = segment_speeds(Ysub, Tsub[0])
    ya, da, yb, db = neighbours(Ysub, Tsub[0])  # common 5-day axis (time offsets identical per cube)
    grid = np.linspace(-1, 1, G).astype(np.float64); h = grid[1] - grid[0]

    def vpix(q):
        return vcell(vtable(sp, q), LCsub)

    def vcellmat(q):                       # per target cell, as in analyze.py's convention (line point if infeasible)
        return np.maximum(vpix(q)[:, None], seg_cell * (1 + 1e-9))

    def kstep(q):                          # per transition
        v = np.maximum(vpix(q)[:, None], seg_tr * (1 + 1e-9))
        return (np.ceil(v * STEP_DAYS / h) + 1).astype(np.int64)

    obs_sub = {}
    for m in models:
        e = (Psub[m][:, :] - np.nan_to_num(Ysub[:, NCTX:])) ** 2
        obs_sub[m] = np.where(~miss_t, e, 0.0).sum()
    Nsub = miss_t.size

    def cell_iv(q):
        """Per-cell interval at every target cell (hidden cells only matter), pre-registered convention."""
        v = vcellmat(q)
        lo = np.full((n, NT), -1.0); hi = np.full((n, NT), 1.0)
        l_, h_, bad = interval(ya[miss_t], da[miss_t], yb[miss_t], db[miss_t], v[miss_t])
        lo[miss_t] = l_; hi[miss_t] = h_
        return lo, hi, int(bad.sum())

    def outer_pix_lin(q, coef_a, coef_b):
        lo, hi, _ = cell_iv(q)
        e1_, e2_ = coef_a + coef_b * lo, coef_a + coef_b * hi
        return (np.where(miss_t, np.minimum(e1_, e2_), 0.0).sum(1), np.where(miss_t, np.maximum(e1_, e2_), 0.0).sum(1))

    def outer_pix_sq(q, p):
        lo, hi, _ = cell_iv(q)
        mn, mx = sq_bounds(p, lo, hi)
        return np.where(miss_t, mn, 0.0).sum(1), np.where(miss_t, mx, 0.0).sum(1)

    def levels(q):
        lo, hi, _ = cell_iv(q)
        return (np.clip(np.floor((lo + 1) / h - 1e-9), 0, G - 1).astype(np.int64),
                np.clip(np.ceil((hi + 1) / h + 1e-9), 0, G - 1).astype(np.int64))

    def chain_pix(q, fval):
        """Per-pixel chain min and max of sum over hidden target cells of fval(idx, j) (shape (len(idx), G))."""
        kp = kstep(q); llo, lhi = levels(q)

        def f(sgn):
            def fs(s, idx):
                if s < NCTX:
                    return None
                j = s - NCTX
                mm = miss_t[idx, j]
                if not mm.any():
                    return None
                return np.where(mm[:, None], sgn * fval(idx, j), 0.0)
            return fs
        mx = chain_max(Ysub, kp, f(1.0), grid, llo, lhi)
        mn = -chain_max(Ysub, kp, f(-1.0), grid, llo, lhi)
        assert np.isfinite(mx).all() and np.isfinite(mn).all(), "infeasible chain"
        return mn, mx

    # The grid DP is an outer approximation of the sharp chain set; so is the cellwise bound. Their per-pixel
    # intersection is therefore also valid, nested in the cellwise bound, and converges to the sharp set as h -> 0.
    def chain_sum(q, coef_a, coef_b):
        mn_c, mx_c = chain_pix(q, lambda idx, j: coef_a[idx, j][:, None] + coef_b[idx, j][:, None] * grid[None, :])
        mn_o, mx_o = outer_pix_lin(q, coef_a, coef_b)
        return np.maximum(mn_c, mn_o).sum(), np.minimum(mx_c, mx_o).sum(), mn_c.sum(), mx_c.sum()

    def chain_sq(q, p):
        mn_c, mx_c = chain_pix(q, lambda idx, j: (p[idx, j][:, None] - grid[None, :]) ** 2)
        mn_o, mx_o = outer_pix_sq(q, p)
        return np.maximum(mn_c, mn_o).sum(), np.minimum(mx_c, mx_o).sum(), mn_c.sum(), mx_c.sum()

    e1 = {"rmse_bounds": {}, "pairs": {}}
    for m in models:
        p = Psub[m]
        row = {"rmse_obs_cells": float(np.sqrt(obs_sub[m] / (~miss_t).sum()))}
        for q in (0.95, 0.99):
            mn_o, mx_o = (x.sum() for x in outer_pix_sq(q, p))
            mn_s, mx_s, mn_g, mx_g = chain_sq(q, p)
            rt = lambda x: float(np.sqrt((obs_sub[m] + x) / Nsub))
            row[f"outer_v{q}"] = [rt(mn_o), rt(mx_o)]
            row[f"sharp_v{q}"] = [rt(mn_s), rt(mx_s)]
            row[f"grid_only_v{q}"] = [rt(mn_g), rt(mx_g)]
        e1["rmse_bounds"][m] = row
        res["E1"] = e1; out_json.write_text(json.dumps(res, indent=1))
        print("E1 rmse", m, row, flush=True)

    def bisect(contains0, lo=0.5, hi=0.999, it=8):
        if contains0(lo):
            return f"<={lo}"
        if not contains0(hi):
            return ">0.999"
        for _ in range(it):
            mid = (lo + hi) / 2
            if contains0(mid):
                hi = mid
            else:
                lo = mid
        return round(hi, 4)

    dec = [m for m in DECISION if m in models]
    for i, m in enumerate(dec):
        for k in dec[i + 1:]:
            pm, pk = Psub[m], Psub[k]
            yo = np.nan_to_num(Ysub[:, NCTX:])
            dobs = np.where(~miss_t, (pm - yo) ** 2 - (pk - yo) ** 2, 0.0).sum()
            ca = pm ** 2 - pk ** 2; cb = -2 * (pm - pk)
            c_out = lambda q: (lambda r: (dobs + r[0].sum()) <= 0 <= (dobs + r[1].sum()))(outer_pix_lin(q, ca, cb))
            c_shp = lambda q: (lambda r: (dobs + r[0]) <= 0 <= (dobs + r[1]))(chain_sum(q, ca, cb))
            qo = bisect(c_out, it=12)
            # sharp bounds lie inside the outer ones, so q*_sharp >= q*_outer: bracket from q*_outer
            lo_s = 0.5 if isinstance(qo, str) else max(0.5, float(qo) - 0.0002)
            if isinstance(qo, str) and qo == ">0.999":
                qs = ">0.999"
            elif lo_s <= 0.5 and c_shp(lo_s):
                qs = "<=0.5"
            else:
                hi_s = min(0.999, lo_s + 0.08)
                if not c_shp(hi_s):
                    hi_s = 0.999
                qs = ">0.999" if not c_shp(hi_s) else bisect(c_shp, lo=lo_s, hi=hi_s, it=7)
            e1["pairs"][f"{m}|{k}"] = {"dMSE_obs_cells": float(dobs / (~miss_t).sum()), "q_star_outer": qo, "q_star_sharp": qs}
            res["E1"] = e1; out_json.write_text(json.dumps(res, indent=1))
            print("E1 pair", m, k, qo, qs, flush=True)
    res["E1"] = e1
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print("written", out_json)


if __name__ == "__main__":
    main()
