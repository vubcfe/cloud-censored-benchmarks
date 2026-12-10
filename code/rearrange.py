"""Distribution-matched coordination ladder and a direct implant check of every rung's bound (post hoc, exploratory;
plan: preregistration/PREREG_ADDENDUM5_REARRANGE.md, written 2026-12-10 19:50:47 +0700 after the Addendum 4 results were
seen and before this script was run).

Box rung (Addendum 4): every group shifted by c_g(q). Distribution-matched rung: the G_h groups that contain hidden
cells receive shift sizes equal to the G_h quantiles F_g^-1((i - 0.5)/G_h) of the clear-cell calibration
distribution; the adversary chooses which group gets which size and sign. By the rearrangement inequality the largest
hidden term is R_g = N^-1 sum_i |B|_(i) m_(i), both sorted in decreasing order, and the order is robust if
kappa*_g = |D0| / R_g >= 1.

The implant check reuses the planned MNAR implant (same seeds as ladder.py) and compares, pair by pair, the true hidden
term T = N^-1 sum_imp b_ij (Y_ij - interp_ij) with the bound of each rung computed from the post-implant calibration.

Usage: python3 -I rearrange.py <extract_dir> <pred_dir> <out_json> [--implant] [--max-cubes K]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import B_QQ, C_DY, IMP_FRAC, LCS, NCTX, NT, neighbours
from ladder import DEC, calibrate, gap_bin, gap_weights, interp, load, wquantile


def matched_sizes(cal_g, n):
    x, w = cal_g
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum(); xs = x[o]
    p = (np.arange(n) + 0.5) / n
    return np.sort(xs[np.minimum(np.searchsorted(cw, p), len(xs) - 1)])[::-1]


def rearr(B, cal_g):
    """largest |sum_g s_g m_g B_g| over assignments of the matched sizes to the groups (B: per-group sums)."""
    Bs = np.sort(np.abs(B))[::-1]
    return float((Bs * matched_sizes(cal_g, len(Bs))).sum())


def group_sums(gid, b):
    _, inv = np.unique(gid, return_inverse=True)
    return np.bincount(inv, weights=b)


def bounds(b, gid_scene, gid_cube, lcv, cal, cout, q="0.95"):
    """sum-scale bounds (not divided by N) on |sum b delta| for every rung."""
    Bs, Bc = group_sums(gid_scene, b), group_sums(gid_cube, b)
    return {"box_cell": cout["cell_c"][q] * np.abs(b).sum(),
            "box_scene": cout["scene_c"][q] * np.abs(Bs).sum(),
            "box_minicube": cout["minicube_c"][q] * np.abs(Bc).sum(),
            "dm_scene": rearr(Bs, cal["scene"]),
            "dm_minicube": rearr(Bc, cal["minicube"]),
            "class": cout["class_upper"] * sum(abs(b[lcv == L].sum()) for L in LCS),
            "global": cout["global_upper"] * abs(b.sum())}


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
    sid = cube.astype(np.int64) * NT + step
    res = {"n_cubes": C, "n_used": N, "n_hidden": int(hid.sum()),
           "n_scene_groups_hidden": int(np.unique(sid[hid]).size), "n_minicube_groups_hidden": int(np.unique(cube[hid]).size)}

    loo = R & np.isfinite(yi)
    w, _ = gap_weights(gap_bin(side[loo], G[loo]), gap_bin(side[hid], G[hid]))
    cal, cout = calibrate(Yv[loo] - yi[loo], w, cube[loo], step[loo], lc[loo], C, np.random.default_rng(31))
    res["calibration_check"] = {"scene_c95": cout["scene_c"]["0.95"], "minicube_c95": cout["minicube_c"]["0.95"]}
    for g in ("scene", "minicube"):
        n_h = res[f"n_{g}_groups_hidden"]
        m = matched_sizes(cal[g], n_h)
        res[f"matched_sizes_{g}"] = {"n": n_h, "mean": float(m.mean()), "max": float(m.max()), "median": float(np.median(m))}

    Yimp = np.where(R, Yv, np.nan_to_num(yi))
    res["pairs"] = {}
    for i, a in enumerate(DEC):
        for k in DEC[i + 1:]:
            pa, pk = P[a], P[k]
            D0 = np.where(ok, (pa - Yimp) ** 2 - (pk - Yimp) ** 2, 0.0).sum() / N
            b = -2 * (pa[hid] - pk[hid])
            bd = bounds(b, sid[hid], cube[hid], lc[hid], cal, cout)
            r = {"D0": float(D0)}
            for key in ("dm_scene", "dm_minicube", "box_scene", "box_minicube"):
                r[f"R_{key}"] = float(bd[key] / N)
                r[f"kappa_{key}"] = float(abs(D0) / (bd[key] / N)) if bd[key] > 0 else float("inf")
            res["pairs"][f"{a}|{k}"] = r
            print(a[:6], k[:6], f"D0={D0:.5f}", {kk: round(v, 3) for kk, v in r.items() if kk.startswith("kappa")}, flush=True)

    if implant:
        pc = np.bincount(cube, weights=R.astype(float), minlength=C) / np.bincount(cube, minlength=C)
        hi_c = np.flatnonzero(pc >= 0.8); hi_set = set(hi_c.tolist())
        sel = np.isin(cube, hi_c) & R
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
        w2, _ = gap_weights(gap_bin(side2[loo2], G2[loo2]), gap_bin(side2[imp], G2[imp]))
        cal2, cout2 = calibrate(Yv[loo2] - yi2[loo2], w2, cube[loo2], step[loo2], lc[loo2], C, np.random.default_rng(32))
        # evaluation set: truth known in the implant cubes, implanted cells without a neighbour dropped
        E = np.isin(cube, hi_c) & R & ~(cloud & ~imp)
        NE = int(E.sum())
        Yint = np.where(imp, yi2, Yv)
        dev = Yv[imp] - yi2[imp]
        out = {"n_cubes": int(hi_c.size), "n_implanted_used": int(imp.sum()), "n_eval": NE,
               "n_scene_groups": int(np.unique(sid[imp]).size), "n_minicube_groups": int(np.unique(cube[imp]).size),
               "calibration_scene_c95": cout2["scene_c"]["0.95"], "calibration_minicube_c95": cout2["minicube_c"]["0.95"],
               "pairs": {}}
        for i, a in enumerate(DEC):
            for k in DEC[i + 1:]:
                pa, pk = P[a], P[k]
                d_true = ((pa[E] - Yv[E]) ** 2 - (pk[E] - Yv[E]) ** 2).sum() / NE
                d_int = ((pa[E] - Yint[E]) ** 2 - (pk[E] - Yint[E]) ** 2).sum() / NE
                b = -2 * (pa[imp] - pk[imp])
                T = float((b * dev).sum() / NE)
                assert abs(T - (d_true - d_int)) < 1e-9 * max(1.0, abs(T)), (T, d_true - d_int)
                bd = {kk: float(v / NE) for kk, v in bounds(b, sid[imp], cube[imp], lc[imp], cal2, cout2).items()}
                r = {"delta_true": float(d_true), "delta_interp": float(d_int), "T": T,
                     "order_preserved": bool(np.sign(d_true) == np.sign(d_int)),
                     "ratio": {kk: (abs(T) / v if v > 0 else float("inf")) for kk, v in bd.items()},
                     "covered": {kk: bool(abs(T) <= v + 1e-15) for kk, v in bd.items()},
                     "claims_robust": {kk: bool(abs(d_int) > v) for kk, v in bd.items()}}
                r["false_robust"] = {kk: bool(r["claims_robust"][kk] and not r["order_preserved"]) for kk in bd}
                out["pairs"][f"{a}|{k}"] = r
                print("implant", a[:6], k[:6], f"T={T:.5f}", {kk: round(v, 2) for kk, v in r["ratio"].items()},
                      "preserved" if r["order_preserved"] else "REVERSED", flush=True)
        keys = list(next(iter(out["pairs"].values()))["ratio"])
        out["summary"] = {kk: {"covered": sum(p["covered"][kk] for p in out["pairs"].values()),
                               "claims_robust": sum(p["claims_robust"][kk] for p in out["pairs"].values()),
                               "false_robust": sum(p["false_robust"][kk] for p in out["pairs"].values()),
                               "max_ratio": max(p["ratio"][kk] for p in out["pairs"].values())} for kk in keys}
        out["orders_reversed_by_implant"] = sum(not p["order_preserved"] for p in out["pairs"].values())
        res["implant"] = out
        print("implant summary", json.dumps(out["summary"]), flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print("written", out_json, flush=True)


if __name__ == "__main__":
    main()
