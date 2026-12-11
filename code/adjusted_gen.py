"""GreenEarthNet ladder with the weather-adjusted baseline (exploratory; plan: preregistration/PREREG_ADDENDUM10_ADJUSTED.md).

Same cells, groups, gap matching and calibration as ladder.py; only the baseline changes: the part of NDVI explained by the recorded
daily weather (radiation, precipitation, relative humidity, mean and maximum temperature; missing values set to the median) is taken
out before the interpolation and put back after it. With --implant the value-dependent implant of ladder.py is repeated and the true
hidden terms are compared with the bounds, for both baselines.

Usage: python3 -I adjusted_gen.py <extract_dir> <pred_dir> <out_json> [--implant]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import censorladder as cl  # noqa: E402
from analyze import B_QQ, C_DY, IMP_FRAC, NCTX, NT  # noqa: E402
from ladder import DEC, EDGES, load  # noqa: E402

PAIRS = [(a, b) for i, a in enumerate(DEC) for b in DEC[i + 1:]]


def weather(extract_dir, cubes):
    W = np.stack([np.load(f)["W"][:, :5].astype(np.float64) for f in sorted(extract_dir.glob("*.npz"))])          # (cube, 30, 5)
    med = np.nanmedian(W.reshape(-1, 5), 0); share = np.isnan(W).mean((0, 1)).tolist(); W = np.where(np.isnan(W), med, W)
    return np.repeat(W, [n for _, _, n in cubes], 0).astype(np.float32), share


def baseline(Y, T, n, X=None):
    """per-cube acquisition times differ only by the cube; the covariate part is fitted once over all cubes."""
    g = cl.covariate_part(Y, X) if X is not None else np.zeros((len(Y), Y.shape[1]), np.float32); o = np.r_[0, np.cumsum(n)]; parts = []
    for i, t in enumerate(T):
        s = slice(o[i], o[i + 1]); p = cl.interpolate(Y[s] - g[s], t, NCTX); p["value"] = p["value"] + g[s][:, NCTX:].ravel(); parts.append(p)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main():
    ex, pr, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); V, P, cubes = load(ex, pr, None)
    Y = np.concatenate([c[0] for c in cubes]); T = [c[1] for c in cubes]; n = [c[2] for c in cubes]; X, share = weather(ex, cubes)
    cube = V["cube"].astype(np.int64); G = {"cell": None, "scene": cube * NT + V["step"], "minicube": cube, "all": None}; res = {"weather_missing_share": share}
    for kind, x in (("time", None), ("weather", X)):
        base = baseline(Y, T, n, x); cal = cl.Calibration(V["Y"], base, G, cube, edges=EDGES, rng=np.random.default_rng(31))
        res[kind] = {"c": {g: cal.c(g) for g in G}, "mean_dev_clear": float(cal.mean), "pairs": {f"{a}|{b}": cl.compare(P[a], P[b], V["Y"], base, G, cal) for a, b in PAIRS}}
        print(kind, res[kind]["c"], {k[:9]: round(v["groups"]["scene"]["rho"], 2) for k, v in res[kind]["pairs"].items()}, flush=True)
    if "--implant" in sys.argv:
        R = np.isfinite(V["Y"]); pc = np.bincount(cube, R) / np.bincount(cube); hi = np.flatnonzero(pc >= 0.8); sel = np.isin(cube, hi) & R
        dY = np.where(np.isfinite(V["ya"]), V["Y"] - V["ya"], 0.0); qq = V["qq"]; z = lambda v: (v - np.nanmean(v[sel])) / (np.nanstd(v[sel]) + 1e-12)
        zq = z(qq); eta = B_QQ * np.where(np.isfinite(zq), zq, 0.0) + C_DY * (dY - dY[sel].mean()) / (dY[sel].std() + 1e-12); lo, hi_ = -30.0, 30.0
        for _ in range(80):
            a = (lo + hi_) / 2
            if (1 / (1 + np.exp(-(a + eta[sel])))).mean() > IMP_FRAC:
                hi_ = a
            else:
                lo = a
        cloud = sel & (np.random.default_rng(0).random(len(cube)) < 1 / (1 + np.exp(-(a + eta)))); Y2 = Y.copy(); tg = Y2[:, NCTX:].ravel(); tg[cloud] = np.nan
        Y2[:, NCTX:] = tg.reshape(-1, NT); y2 = Y2[:, NCTX:].ravel()
        for kind, x in (("time", None), ("weather", X)):
            base = baseline(Y2, T, n, x); cal = cl.Calibration(y2, base, G, cube, edges=EDGES, hidden=cloud, rng=np.random.default_rng(32)); h = cal.hidden; r = {}
            e = V["Y"][h] - base["value"][h]; ev = np.isin(cube, hi) & R & ~(cloud & ~h); N = ev.sum(); tr = V["Y"]; fill = np.where(h, base["value"], tr); pairs = {}
            for a, b in PAIRS:
                bb = -2 * (P[a] - P[b])[h]; t_ = float((bb * e).sum()); q = {}
                for g, gid in G.items():
                    S = abs(bb.sum()) if g == "all" else np.abs(bb).sum() if gid is None else np.abs(np.bincount(np.unique(gid[h], return_inverse=True)[1], bb)).sum()
                    q[g] = abs(t_) / (cal.c(g) * S)
                d = lambda y: float(((P[a] - y) ** 2 - (P[b] - y) ** 2)[ev].sum() / N); pairs[f"{a}|{b}"] = {"ratio": q, "D_fill": d(fill), "D_true": d(tr)}
            res[f"implant_{kind}"] = {"n_cubes": int(len(hi)), "mean_dev_hidden": float(e.mean()), "c": {g: cal.c(g) for g in G}, "pairs": pairs,
                                      "within": {g: int(sum(p["ratio"][g] <= 1 for p in pairs.values())) for g in G}, "max_ratio": {g: max(p["ratio"][g] for p in pairs.values()) for g in G},
                                      "reversed": [k for k, p in pairs.items() if np.sign(p["D_fill"]) != np.sign(p["D_true"])]}
            print("implant", kind, {k: v for k, v in res[f"implant_{kind}"].items() if k != "pairs"}, flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
