"""Second system: clear-sky land surface temperature with known hidden targets (plan: preregistration/PREREG_ADDENDUM9_LST.md, written
before any ERA5 value was downloaded, and preregistration/PREREG_ADDENDUM10_ADJUSTED.md, written before 2021 and 2022 were analysed).

Usage: python lst_ladder.py <data_dir> <out_json> [--years 2021,2022] [--clear 0.2] [--baseline time|weather]
"""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import censorladder as cl  # noqa: E402

TRAIN = (2017, 2018, 2019); ND, NW, LEN, NCTX = 180, 6, 30, 10; NT = LEN - NCTX
EDGES = [2.5, 3.5, 4.5, 5.5, 7.5, 10.5, 15.5]; MIN_N = {"scene": 5, "block": 10}
MODELS = ("persistence", "climatology", "air temperature", "linear regression", "gradient boosting")
PAIRS = [(a, b) for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]


def read(root, years):
    s = np.load(root / "static.npz"); la, lo = np.meshgrid(s["lat"], s["lon"], indexing="ij")
    tile = (np.floor((la - 36) / 2.5) * 100 + np.floor((lo + 9) / 2.5)).astype(int)
    land = s["lsm"] >= 0.9; keep = land & (np.bincount(tile[land], minlength=tile.max() + 1)[tile] >= 5)
    D = {}
    for y in years:
        a = [np.load(root / "days" / f"{date(y, 4, 1) + timedelta(i):%Y%m%d}.npz") for i in range(ND)]
        D[y] = {k: np.stack([d[k][keep] for d in a]).astype(np.float64) for k in ("skt", "tcc", "t2m", "d2m", "ssrd", "u10", "v10")}
    return D, la[keep], lo[keep], s["z"][keep].astype(np.float64), np.unique(tile[keep], return_inverse=True)[1]


def harm():
    d = 2 * np.pi * (90 + np.arange(ND)) / 365.25
    return np.sin(d), np.cos(d)


def features(d, la, lo, z):
    s, c = harm(); n = len(la); one = np.ones((ND, n))
    return np.stack([d["t2m"], d["d2m"], d["ssrd"] / 3600, np.hypot(d["u10"], d["v10"]), one * s[:, None], one * c[:, None],
                     one * la, one * lo, one * z / 9.80665], -1)


def fit(D, la, lo, z, thr):
    """Models fitted on the clear cells of the training years."""
    n = len(la); s, c = harm(); H = np.tile(np.stack([s, c], 1), (len(TRAIN), 1))
    Y = np.concatenate([D[y]["skt"] for y in TRAIN]); R = np.concatenate([D[y]["tcc"] for y in TRAIN]) <= thr
    T2 = np.concatenate([D[y]["t2m"] for y in TRAIN]); X = np.concatenate([features(D[y], la, lo, z) for y in TRAIN])
    clim = np.zeros((ND, n)); off = np.zeros(n); few = 0; gm, go = Y[R].mean(), (Y - T2)[R].mean()
    for i in range(n):
        r = R[:, i]
        if r.sum() < 5:
            clim[:, i] = gm; off[i] = go; few += 1; continue
        h, y = H[r], Y[r, i]; hc = h - h.mean(0)
        b = np.linalg.solve(hc.T @ hc + np.eye(2), hc.T @ (y - y.mean()))        # ridge 1.0 on the harmonic terms only
        clim[:, i] = y.mean() + (np.stack([s, c], 1) - h.mean(0)) @ b; off[i] = (y - T2[r, i]).mean()
    Xr, yr = X[R], Y[R]; mu, sd = Xr.mean(0), Xr.std(0)
    k = np.random.default_rng(0).permutation(len(yr))[:1_000_000]
    lin = LinearRegression().fit((Xr - mu) / sd, yr)
    gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, random_state=0).fit(Xr[k], yr[k])
    info = {"train_clear_share": float(R.mean()), "train_rows": int(len(yr)), "points_with_few_clear": few}
    return clim, off, (lambda x: lin.predict((x - mu) / sd)), gb.predict, info


def window(Yt, R, F, tile, W, res, clipw=0.02, X=None):
    """One 30-day window: Yt truth (n, 30), R clear, F model -> flat forecasts of the target days, W weather (n, 20, k),
    X weather of all 30 days for the weather-adjusted baseline (None: time interpolation only)."""
    n = len(tile); Y = np.where(R, Yt, np.nan); t = np.arange(LEN, dtype=float)
    base = cl.interpolate(Y, t, NCTX, X); y = Y[:, NCTX:].ravel(); tr = Yt[:, NCTX:].ravel(); r = np.isfinite(y)
    blk = np.repeat(tile, NT); day = np.tile(np.arange(NT), n); G = {"cell": None, "scene": blk * NT + day, "block": blk, "all": None}
    cal = cl.Calibration(y, base, G, blk, edges=EDGES, min_n=MIN_N, rng=np.random.default_rng(31)); h = cal.hidden
    Z = np.c_[W.reshape(n * NT, -1), day]; Z = (Z - Z.mean(0)) / Z.std(0)
    pi = np.clip(LogisticRegression(max_iter=3000).fit(Z, r).predict_proba(Z)[:, 1], clipw, 1); w = r / pi
    dev = (tr - base["value"])[h]
    out = {"clear_share": float(r.mean()), "dropped_share_of_hidden": float((~r & ~h).sum() / (~r).sum()), "n_scenes_cal": len(cal.size["scene"][0]),
           "c": {g: cal.c(g) for g in G}, "median_abs_dev_clear": float(cl._wquantile(np.abs(cal.e), cal.w, 0.5)), "median_abs_dev_hidden": float(np.median(np.abs(dev))),
           "mean_dev_clear": float(cal.mean), "mean_dev_hidden": float(dev.mean()), "moved": float(cal.moved), "pairs": {},
           "rmse": {m: {"clear": float(np.sqrt(((F[m] - tr)[r] ** 2).mean())), "ipw": float(np.sqrt((w * (F[m] - tr) ** 2).sum() / w.sum())),
                        "truth": float(np.sqrt(((F[m] - tr) ** 2).mean())), "truth_hidden": float(np.sqrt(((F[m] - tr)[~r] ** 2).mean()))} for m in MODELS}}
    for a, b in PAIRS:
        o = cl.compare(F[a], F[b], y, base, G, cal); T = cl.hidden_term(F[a], F[b], tr, base, cal) / o["N"]
        d = (F[a] - tr) ** 2 - (F[b] - tr) ** 2; used = r | h
        assert abs(d[used].mean() - o["D0"] - T) < 1e-8 * max(1, np.abs(d).mean())
        bb = -2 * (F[a] - F[b])[h]; sc = np.unique(G["scene"][h], return_inverse=True)[1]
        parts = cl.nested_split(bb, dev, [np.zeros(h.sum(), int), blk[h], sc])
        out["pairs"][f"{a}|{b}"] = {**o, "T": T, "D_true_used": o["D0"] + T, "D_true": float(d.mean()), "D_clear": float(d[r].mean()),
                                    "D_ipw": float((w * d).sum() / w.sum()), "parts": [p / o["N"] for p in parts]}
    res.append(out); return out


def summary(W):
    """Criteria C1 and C2 of the plan and the reversals, over all windows."""
    P = [p for w in W for p in w["pairs"].values()]; S = {"n": len(P)}
    f = {"cell": lambda p: p["groups"]["cell"]["bound"], "scene": lambda p: p["groups"]["scene"]["bound"], "block": lambda p: p["groups"]["block"]["bound"],
         "all": lambda p: p["groups"]["all"]["bound"], "scene_matched": lambda p: p["groups"]["scene"]["bound_matched"], "block_matched": lambda p: p["groups"]["block"]["bound_matched"]}
    S["C1"] = {k: {"covered": float(np.mean([abs(p["T"]) <= g(p) for p in P])), "max_ratio": float(max(abs(p["T"]) / g(p) for p in P)),
                   "median_ratio": float(np.median([abs(p["T"]) / g(p) for p in P])), "windows_all_covered": int(sum(all(abs(p["T"]) <= g(p) for p in w["pairs"].values()) for w in W))} for k, g in f.items()}
    rev = lambda p: np.sign(p["D_true_used"]) != np.sign(p["D0"])
    S["C2"] = {}
    for k in ("cell", "scene", "block", "all"):
        ro = [p for p in P if p["groups"][k]["rho"] >= 1]; no = [p for p in P if p["groups"][k]["rho"] < 1]
        S["C2"][k] = {"robust": len(ro), "robust_reversed": int(sum(map(rev, ro))), "not_robust": len(no), "not_robust_reversed": int(sum(map(rev, no)))}
    for k in ("scene", "block"):
        ro = [p for p in P if p["groups"][k]["kappa"] >= 1]; no = [p for p in P if p["groups"][k]["kappa"] < 1]
        S["C2"][k + "_matched"] = {"robust": len(ro), "robust_reversed": int(sum(map(rev, ro))), "not_robust": len(no), "not_robust_reversed": int(sum(map(rev, no)))}
    sg = lambda k: int(sum(np.sign(p["D_true"]) != np.sign(p[k]) for p in P))
    S["reversed_against_truth"] = {"clear": sg("D_clear"), "interpolated": sg("D0"), "weighted": sg("D_ipw"), "interpolated_used_cells": int(sum(map(rev, P)))}
    S["parts_abs_share"] = np.median([np.abs(p["parts"]) / np.abs(p["parts"]).sum() for p in P], 0).tolist()
    S["largest_part_count"] = np.bincount([int(np.argmax(np.abs(p["parts"]))) for p in P], minlength=4).tolist()
    return S


def main():
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    root, out = Path(a[0]), Path(a[1]); years = [int(y) for y in opt("--years", "2021,2022").split(",")]; thr = float(opt("--clear", "0.2")); kind = opt("--baseline", "time"); assert kind in ("time", "weather")
    D, la, lo, z, tile = read(root, (*TRAIN, *years)); clim, off, lin, gb, info = fit(D, la, lo, z, thr); n = len(la)
    res = {"baseline": kind, "clear_threshold": thr, "years": years, "n_points": n, "n_tiles": int(tile.max() + 1), **info, "windows": [], "pooled": {}}
    print({k: v for k, v in res.items() if k not in ("windows", "pooled")}, flush=True)
    for y in years:
        X = features(D[y], la, lo, z); Yt, R = D[y]["skt"].T, (D[y]["tcc"] <= thr).T; pl, pg = lin(X.reshape(-1, 9)).reshape(ND, n).T, gb(X.reshape(-1, 9)).reshape(ND, n).T
        for k in range(NW):
            s = slice(k * LEN, (k + 1) * LEN); q = slice(k * LEN + NCTX, (k + 1) * LEN); Yc = np.where(R[:, s], Yt[:, s], np.nan)[:, :NCTX]
            last = clim[q].T.copy()
            for i in range(n):
                v = Yc[i][np.isfinite(Yc[i])]
                if len(v):
                    last[i] = v[-1]
            F = dict(zip(MODELS, (g.ravel() for g in (last, clim[q].T, (D[y]["t2m"][q] + off).T, pl[:, q], pg[:, q]))))
            o = window(Yt[:, s], R[:, s], F, tile, X[q][:, :, :6].transpose(1, 0, 2), res["windows"],
                       X=X[s][:, :, :4].transpose(1, 0, 2) if kind == "weather" else None); o.update(year=y, window=k + 1)
            print(y, k + 1, "clear", round(o["clear_share"], 3), "c", {g: round(v, 2) for g, v in o["c"].items()}, "mean dev hidden", round(o["mean_dev_hidden"], 2),
                  "rmse clear/truth", {m[:4]: (round(v["clear"], 2), round(v["truth"], 2)) for m, v in o["rmse"].items()}, flush=True)
    res["summary"] = summary(res["windows"]); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1)); print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
