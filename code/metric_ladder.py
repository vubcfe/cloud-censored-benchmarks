"""Addendum 8 (exploratory): ladder under the benchmark's HQ selection and aggregation, propensity from weather before the
acquisition, sampling uncertainty of q*. Plan: preregistration/PREREG_ADDENDUM8_METRIC.md, written before this script was run.

Usage: python3 -I metric_ladder.py <extract_dir> <pred_dir> <out_json> [--max-cubes K]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import LCS, NCTX, NT, TRIM, clear_pairs, fit_pi, interval, vcell, vtable
from ladder import DEC, calibrate, gap_bin, gap_weights, interp, load
from ladder_ci import groups_with_ids, wq

NB = 1000
PAIRS = [(a, b) for i, a in enumerate(DEC) for b in DEC[i + 1:]]
QG = np.r_[np.arange(0.50, 0.981, 0.02), 0.99]


def ci(v):
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def main():
    args = sys.argv[1:]
    maxc = int(args[args.index("--max-cubes") + 1]) if "--max-cubes" in args else None
    ex, pr, out_json = Path(args[0]), Path(args[1]), Path(args[2])
    files = sorted(ex.glob("*.npz"))[:maxc]
    _, loc = np.unique([f.stem.split("__")[-1] for f in files], return_inverse=True); NL = int(loc.max()) + 1
    V, P, cubes = load(ex, pr, maxc)
    C = len(cubes); Yv, cube, lc, step = V["Y"], V["cube"].astype(np.int64), V["lc"].astype(np.int64), V["step"]
    hq = np.concatenate([np.load(f)["hq"] for f in files]).astype(bool)
    R = np.isfinite(Yv); NPX = len(hq)
    yi, side, G = interp(V["ya"], V["da"], V["yb"], V["db"])
    hid = ~R & np.isfinite(yi); ok = R | hid; sid = cube * NT + step
    Yimp = np.where(R, Yv, np.nan_to_num(yi))
    rng = np.random.default_rng(81)
    mult = np.array([np.bincount(rng.integers(0, NL, NL), minlength=NL) for _ in range(NB)]).astype(float)
    res = {"n_cubes": C, "n_locations": NL}

    # ---------------------------------------------------------------- A. benchmark selection and aggregation
    pid = np.arange(R.size) // NT
    h = hq[pid]; idx = np.flatnonzero(h & ok)                             # used cells of HQ pixels
    lcp = lc[::NT]; lop = loc[cube[::NT]]; lck = np.searchsorted(LCS, lcp)
    grp = lop * len(LCS) + lck
    npix_g = np.bincount(grp[hq], minlength=NL * len(LCS)).astype(float)      # pixels per location x class
    present = (npix_g > 0).reshape(NL, len(LCS)); n_l = present.sum(0).astype(float); L = int((n_l > 0).sum())
    nuse = np.bincount(pid[idx], minlength=NPX).astype(float)
    inner = np.zeros(NPX); inner[hq] = 1.0 / npix_g[grp[hq]]                  # within-group pixel weight
    a_l = np.where(n_l > 0, 1.0 / (L * np.maximum(n_l, 1)), 0.0)
    cw = inner[pid[idx]] / nuse[pid[idx]]                                    # cell weight before the class factor
    w_full = cw * a_l[lck[pid[idx]]]
    assert abs(w_full.sum() - 1) < 1e-9, w_full.sum()
    Rh, hh = R[idx], hid[idx]
    loo = np.flatnonzero(h & R & np.isfinite(yi)); hd = idx[hh]
    wg, _ = gap_weights(gap_bin(side[loo], G[loo]), gap_bin(side[hd], G[hd]))
    e = Yv[loo] - yi[loo]
    _, cout = calibrate(e, wg, cube[loo], step[loo], lc[loo], C, np.random.default_rng(31))
    cc = {g: cout[f"{g}_c"]["0.95"] for g in ("cell", "scene", "minicube")}
    x, ids = groups_with_ids(sid[loo], e, wg); o = np.argsort(x); xs, xl = x[o], loc[ids // NT][o]
    cb = np.array([wq(xs, m[xl], 0.95) for m in mult])
    A = {"n_hq_pixels": int(hq.sum()), "hidden_share": float(hh.mean()), "n_scenes_calibration": int(len(x)), "c95": cc,
         "global_upper": cout["global_upper"], "global_mean": cout["global_mean"], "pairs": {}}
    us, sinv = np.unique(sid[idx], return_inverse=True); uc = us // NT; uloc = loc[uc]
    lk = lck[pid[idx]]; nL = len(LCS)
    rep_nl = np.stack([mult @ present[:, k] for k in range(nL)], 1)            # NB x class: groups per class in the resample
    rep_L = (rep_nl > 0).sum(1)
    rep_a = np.where(rep_nl > 0, 1.0 / (rep_L[:, None] * np.maximum(rep_nl, 1)), 0.0)
    # per-pixel RMSE metric with hidden targets moved by shift s (per used cell)
    pix = pid[idx]; wp = inner * a_l[lck]

    def rm(m, s):
        se = np.bincount(pix, weights=(P[m][idx] - Yimp[idx] - s) ** 2, minlength=NPX)
        return np.sqrt(se / np.maximum(nuse, 1))

    grid = np.round(np.arange(-0.30, 0.3001, 0.005), 4)
    met = {m: np.array([(wp * rm(m, np.where(hh, d, 0.0))).sum() for d in grid]) for m in DEC}
    A["metric_interp_rmse"] = {m: float((wp * rm(m, 0.0)).sum()) for m in DEC}
    A["metric_clear_rmse"] = {}
    for m in DEC:
        c_ = idx[Rh]; se = np.bincount(pid[c_], weights=(P[m][c_] - Yv[c_]) ** 2, minlength=NPX); nn = np.bincount(pid[c_], minlength=NPX)
        A["metric_clear_rmse"][m] = float((wp * np.sqrt(se / np.maximum(nn, 1))).sum())
    cgrid = np.round(np.arange(0.0025, 0.30001, 0.0025), 4)
    for a, k in PAIRS:
        pa, pk = P[a][idx], P[k][idx]; y = Yimp[idx]
        d = (pa - y) ** 2 - (pk - y) ** 2; b = np.where(hh, -2 * (pa - pk), 0.0)
        D0 = float((w_full * d).sum()); wb = w_full * b
        Bs = np.bincount(sinv, weights=wb); Bc = np.bincount(cube[idx], weights=wb, minlength=C)
        S = {"cell": np.abs(wb).sum(), "scene": np.abs(Bs).sum(), "minicube": np.abs(Bc).sum(), "global": abs(wb.sum())}
        ds = {g: float(abs(D0) / S[g]) for g in S}
        r = {"D0": D0, "delta_star": ds, "rho": {g: ds[g] / cc[g] for g in cc}}
        # location bootstrap of rho_scene
        Dll = np.bincount(lop[pix] * nL + lk, weights=cw * d, minlength=NL * nL).reshape(NL, nL)
        Bsl = np.bincount(sinv * nL + lk, weights=cw * b, minlength=len(us) * nL).reshape(-1, nL)
        v = []
        for q in range(NB):
            Dq = ((mult[q] @ Dll) * rep_a[q]).sum()
            Sq = (mult[q][uloc] * np.abs(Bsl @ rep_a[q])).sum()
            v.append(abs(Dq) / Sq / cb[q] if np.sign(Dq) == np.sign(D0) else 0.0)
        r["rho_scene_ci"] = ci(v)
        # the metric itself (per-pixel RMSE)
        dm = met[a] - met[k]; i0 = int(np.argmin(np.abs(grid))); s0 = np.sign(dm[i0])
        flips = np.abs(grid[np.sign(dm) != s0])
        ra, rk = rm(a, 0.0), rm(k, 0.0)
        g1 = np.where(hh, wp[pix] / nuse[pix] * (-(pa - y) / np.maximum(ra[pix], 1e-9) + (pk - y) / np.maximum(rk[pix], 1e-9)), 0.0)
        sg = -s0 * np.sign(np.bincount(sinv, weights=g1))[sinv] * hh
        att = None
        for c in cgrid:
            D = float((wp * rm(a, c * sg)).sum() - (wp * rm(k, c * sg)).sum())
            if np.sign(D) != s0:
                att = float(c); break
        r["metric"] = {"D_interp": float(dm[i0]), "common_shift_tip": float(flips.min()) if flips.size else None,
                       "scene_shift_attained": att, "scene_shift_attained_over_c": None if att is None else att / cc["scene"]}
        A["pairs"][f"{a}|{k}"] = r
        print("A", a[:6], k[:6], f"D0={1e3 * D0:.2f}", {g: round(z, 2) for g, z in r["rho"].items()}, [round(z, 2) for z in r["rho_scene_ci"]],
              "glob", round(ds["global"], 3), r["metric"], flush=True)
    res["A"] = A
    out_json.write_text(json.dumps(res, indent=1))

    # ---------------------------------------------------------------- B. propensity variants and weight diagnostics
    rows, prev = [], []
    for f in files:
        z = np.load(f); t = z["time"].astype(float); W = z["W"].astype(np.float64)
        doy = (t[NCTX:] % 365.25) / 365.25 * 2 * np.pi; s = np.column_stack([np.sin(doy), np.cos(doy), np.arange(NT)])
        rows.append(np.column_stack([W[NCTX:], s])); prev.append(np.column_stack([W[NCTX - 1:-1], s]))
    cur, prev = np.vstack(rows), np.vstack(prev)

    def design(X, wcols):
        X = np.column_stack([X[:, wcols], X[:, 6:]]).copy(); miss = (~np.isfinite(X[:, :len(wcols)])).any(1).astype(float)
        for j in range(X.shape[1]):
            col = X[:, j]; col[~np.isfinite(col)] = np.nanmedian(col) if np.isfinite(col).any() else 0.0
            X[:, j] = (col - col.mean()) / (col.std() + 1e-12)
        return np.column_stack([X, miss])

    key = sid * 100 + lc; Y0 = np.nan_to_num(Yv); B = {}
    for nm, X in (("primary", design(cur, list(range(6)))), ("no_radiation", design(cur, [1, 2, 3, 4, 5])), ("previous_step", design(prev, list(range(6))))):
        feat = lambda uk: np.column_stack([X[uk // 100], *((uk % 100) == q for q in LCS)]).astype(float)
        pi, auc, _ = fit_pi(key, R, feat, {"cube": lambda uk: (uk // 100) // NT})
        pi = np.clip(pi, TRIM, 1.0); w = 1.0 / pi[R]
        o = {"auc": auc["cube"], "rel": {}, "kish_cells": float(w.sum() ** 2 / (len(w) * (w ** 2).sum())), "max_weight_over_mean": float(w.max() / w.mean())}
        wc = np.bincount(cube[R], weights=w, minlength=C); o["kish_minicubes"] = float(wc.sum() ** 2 / (C * (wc ** 2).sum()))
        rms = {}
        for m in DEC:
            l = (P[m][R] - Yv[R]) ** 2; n_ = l.mean(); i_ = (w * l).sum() / w.sum(); rms[m] = (n_, i_); o["rel"][m] = float(np.sqrt(i_ / n_) - 1)
        o["order_changes"] = [f"{a}|{k}" for a, k in PAIRS if np.sign(rms[a][0] - rms[k][0]) != np.sign(rms[a][1] - rms[k][1])]
        B[nm] = o; print("B", nm, json.dumps(o), flush=True)
    res["B"] = B
    out_json.write_text(json.dumps(res, indent=1))

    # ---------------------------------------------------------------- C. sampling uncertainty of the cellwise q*
    off = np.concatenate([[0], np.cumsum([n * NT for _, _, n in cubes])])
    sp = np.vstack([clear_pairs(Y, t, lc[off[i]:off[i + 1]:NT]) for i, (Y, t, n) in enumerate(cubes)])
    ms = ~R; lm = loc[cube[ms]]; ym, dm_, ybm, dbm = (V[k][ms] for k in ("ya", "da", "yb", "db")); lcm = lc[ms]
    obs = {p: np.bincount(loc[cube[R]], weights=(P[p[0]][R] - Yv[R]) ** 2 - (P[p[1]][R] - Yv[R]) ** 2, minlength=NL) for p in PAIRS}
    LO = {p: np.zeros((len(QG), NL)) for p in PAIRS}; HI = {p: np.zeros((len(QG), NL)) for p in PAIRS}
    for iq, q in enumerate(QG):
        lo, hi, _ = interval(ym, dm_, ybm, dbm, vcell(vtable(sp, q), lcm))
        mid, hw = (lo + hi) / 2, (hi - lo) / 2
        for p in PAIRS:
            pa, pk = P[p[0]][ms], P[p[1]][ms]; b = -2 * (pa - pk)
            cen = np.bincount(lm, weights=pa ** 2 - pk ** 2 + b * mid, minlength=NL); wd = np.bincount(lm, weights=np.abs(b) * hw, minlength=NL)
            LO[p][iq] = obs[p] + cen - wd; HI[p][iq] = obs[p] + cen + wd
        print("C", round(float(q), 2), flush=True)

    def qstar(lo, hi, s0):
        near = hi if s0 < 0 else -lo                                       # the end that must stay below zero
        if near[0] >= 0:
            return 0.5
        j = np.flatnonzero(near >= 0)
        if not j.size:
            return 0.99
        j = j[0]; return float(QG[j - 1] + (QG[j] - QG[j - 1]) * (-near[j - 1]) / (near[j] - near[j - 1]))

    Cc = {}
    i95 = None
    for p in PAIRS:
        s0 = np.sign(obs[p].sum())
        full = qstar(LO[p].sum(1), HI[p].sum(1), s0)
        bs = np.array([qstar(LO[p] @ m, HI[p] @ m, s0) for m in mult])
        Cc[f"{p[0]}|{p[1]}"] = {"q_cell": full, "ci": ci(bs), "share_identified_at_095": float((bs >= 0.95).mean())}
        print("C", p[0][:6], p[1][:6], Cc[f"{p[0]}|{p[1]}"], flush=True)
    res["C"] = {"grid": QG.tolist(), "pairs": Cc}
    out_json.write_text(json.dumps(res, indent=1)); print("written", out_json, flush=True)


if __name__ == "__main__":
    main()
