"""Sampling uncertainty of the coordination ladder (location bootstrap), persistent-cloud implant and range check
(exploratory; plan: preregistration/PREREG_ADDENDUM6_LADDER_CI.md, written before this script was run).

Usage: python3 -I ladder_ci.py <extract_dir> <pred_dir> <out_json> [--implant] [--max-cubes K]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import NCTX, NT, clear_pairs, interval, neighbours, vcell, vtable
from ladder import DEC, calibrate, gap_bin, gap_weights, interp, load
from rearrange import bounds

NB = 1000
PAIRS = [(a, b) for i, a in enumerate(DEC) for b in DEC[i + 1:]]


def groups_with_ids(gid, e, w, min_n=10):
    """|weighted mean deviation| per group with at least min_n clear cells, and the group ids."""
    sw = np.bincount(gid, weights=w); se = np.bincount(gid, weights=w * e); n = np.bincount(gid)
    ok = np.flatnonzero((n >= min_n) & (sw > 0))
    return np.abs(se[ok] / sw[ok]), ok


def wq(x_sorted, w_sorted, q):
    cw = np.cumsum(w_sorted); i = np.searchsorted(cw / cw[-1], q)
    return x_sorted[min(i, len(x_sorted) - 1)]


def summary(v, full):
    v = np.asarray(v)
    return {"full": float(full), "ci": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]}


def main():
    args = sys.argv[1:]
    implant = "--implant" in args
    maxc = int(args[args.index("--max-cubes") + 1]) if "--max-cubes" in args else None
    extract_dir, pred_dir, out_json = Path(args[0]), Path(args[1]), Path(args[2])
    files = sorted(extract_dir.glob("*.npz"))[:maxc]
    _, loc = np.unique([f.stem.split("__")[-1] for f in files], return_inverse=True)
    NL = int(loc.max()) + 1
    V, P, cubes = load(extract_dir, pred_dir, maxc)
    C = len(cubes); Yv, cube, lc, step = V["Y"], V["cube"].astype(np.int64), V["lc"], V["step"]
    R = np.isfinite(Yv)
    yi, side, G = interp(V["ya"], V["da"], V["yb"], V["db"])
    hid = ~R & np.isfinite(yi); ok = R | hid; N = int(ok.sum())
    sid = cube * NT + step
    loo = R & np.isfinite(yi)
    w, _ = gap_weights(gap_bin(side[loo], G[loo]), gap_bin(side[hid], G[hid]))
    e = Yv[loo] - yi[loo]
    _, cout = calibrate(e, w, cube[loo], step[loo], lc[loo], C, np.random.default_rng(31))
    cc = {g: cout[f"{g}_c"]["0.95"] for g in ("cell", "scene", "minicube")}
    res = {"n_cubes": C, "n_locations": NL, "nboot": NB, "c95": cc}

    # C. range
    h = yi[hid]
    res["range_share_outside"] = {g: float(((np.abs(h) + cc[g]) > 1).mean()) for g in cc}

    # A. location bootstrap
    rng = np.random.default_rng(61)
    mult = np.array([np.bincount(rng.integers(0, NL, NL), minlength=NL) for _ in range(NB)]).astype(float)   # NB x NL
    cal = {}
    for g, gid in (("scene", sid[loo]), ("minicube", cube[loo])):
        x, ids = groups_with_ids(gid, e, w)
        gl = loc[ids // NT] if g == "scene" else loc[ids]
        o = np.argsort(x); cal[g] = (x[o], gl[o])
        assert abs(wq(x[o], np.ones(len(x)), 0.95) - cc[g]) < 1e-9 or abs(np.quantile(x, 0.95) - cc[g]) < 1e-3, g
    cb = {g: np.array([wq(cal[g][0], m[cal[g][1]], 0.95) for m in mult]) for g in cal}
    cb["cell"] = np.full(NB, cc["cell"])
    res["c95_ci"] = {g: [float(np.quantile(cb[g], q)) for q in (0.025, 0.975)] for g in ("scene", "minicube")}
    Yimp = np.where(R, Yv, np.nan_to_num(yi))
    n_loc = np.bincount(loc[cube], weights=ok.astype(float), minlength=NL); Nb = mult @ n_loc
    clear_loc = np.bincount(loc[cube], weights=R.astype(float), minlength=NL); Cb = mult @ clear_loc
    res["pairs"] = {}
    cub_of_scene = np.arange(C * NT) // NT
    for a, b_ in PAIRS:
        d = (P[a] - Yimp) ** 2 - (P[b_] - Yimp) ** 2
        D_l = np.bincount(loc[cube], weights=np.where(ok, d, 0.0), minlength=NL)
        Dc_l = np.bincount(loc[cube], weights=np.where(R, d, 0.0), minlength=NL)
        b = np.where(hid, -2 * (P[a] - P[b_]), 0.0)
        Bs = np.bincount(sid, weights=b, minlength=C * NT); Bc = np.bincount(cube, weights=b, minlength=C)
        S_l = {"cell": np.bincount(loc[cube], weights=np.abs(b), minlength=NL),
               "scene": np.bincount(loc[cub_of_scene], weights=np.abs(Bs), minlength=NL),
               "minicube": np.bincount(loc, weights=np.abs(Bc), minlength=NL)}
        B_l = np.bincount(loc, weights=Bc, minlength=NL)
        D0 = D_l.sum() / N; sgn = np.sign(D0)
        Db = (mult @ D_l) / Nb
        r = {"D0": float(D0), "D0_ci": [float(np.quantile(Db, q)) for q in (0.025, 0.975)]}
        for g in ("cell", "scene", "minicube"):
            rho = np.where(np.sign(Db) == sgn, np.abs(Db) / ((mult @ S_l[g]) / Nb) / cb[g], 0.0)
            r[f"rho_{g}"] = summary(rho, abs(D0) / (S_l[g].sum() / N) / cc[g]); r[f"rho_{g}"]["share_robust"] = float((rho >= 1).mean())
        dg = np.where(np.sign(Db) == sgn, np.abs(Db) / (np.abs(mult @ B_l) / Nb), 0.0)
        r["delta_global"] = summary(dg, abs(D0) / (abs(B_l.sum()) / N))
        # matched scene rung
        nz = np.flatnonzero(np.bincount(sid, weights=hid.astype(float), minlength=C * NT) > 0)
        o = np.argsort(-np.abs(Bs[nz])); Ba = np.abs(Bs[nz])[o]; bl = loc[cub_of_scene[nz]][o]
        xs, xl = cal["scene"]
        def R_of(mB, mX):                       # groups expanded by multiplicity through weights: integrate |B|(p) * size(p)
            cB = np.cumsum(mB); tot = cB[-1]; p = 1 - (cB - mB / 2) / tot                # upper ranks first
            cX = np.cumsum(mX); q = xs[np.minimum(np.searchsorted(cX / cX[-1], p), len(xs) - 1)]
            return float((Ba * mB * q).sum())
        full = abs(D0) / (R_of(np.ones(len(Ba)), np.ones(len(xs))) / N)
        kb = np.array([(abs(Db[k]) / (R_of(m[bl], m[xl]) / Nb[k]) if np.sign(Db[k]) == sgn else 0.0) for k, m in enumerate(mult)])
        r["kappa_scene"] = summary(kb, full); r["kappa_scene"]["share_robust"] = float((kb >= 1).mean())
        nb = (mult @ Dc_l) / Cb
        r["naive_loc_ci"] = [float(np.quantile(nb, q)) for q in (0.025, 0.975)]
        res["pairs"][f"{a}|{b_}"] = r
        print(a[:6], b_[:6], {g: (round(r[g]["full"], 2), [round(x, 2) for x in r[g]["ci"]], round(r[g].get("share_robust", -1), 2))
                              for g in ("rho_cell", "rho_scene", "kappa_scene", "rho_minicube", "delta_global")}, flush=True)

    # B. persistent clouds
    if implant:
        pc = np.bincount(cube, weights=R.astype(float), minlength=C) / np.bincount(cube, minlength=C)
        hi_c = np.flatnonzero(pc >= 0.8)
        off = np.concatenate([[0], np.cumsum([n * NT for _, _, n in cubes])])
        sp_all = {ci: clear_pairs(Y, t, lc[off[ci]:off[ci + 1]:NT]) for ci, (Y, t, n) in enumerate(cubes)}
        rest = np.vstack([sp_all[ci] for ci in range(C) if ci not in set(hi_c.tolist())])
        res["persistent"] = {}
        for L in (4, 8, 12):
            draws = []
            for seed in range(5):
                rs = np.random.default_rng(100 * L + seed)
                cloud = np.zeros_like(R); Ynew = {}
                ya2, da2, yb2, db2 = (V[k].copy() for k in ("ya", "da", "yb", "db"))
                for ci in hi_c:
                    Y, t, n = cubes[ci]; s0 = int(rs.integers(0, NT - L + 1))
                    Yc = Y.copy(); Yc[:, NCTX + s0:NCTX + s0 + L] = np.nan; Ynew[ci] = Yc
                    m = np.zeros((n, NT), bool); m[:, s0:s0 + L] = True
                    sl = slice(off[ci], off[ci + 1]); cloud[sl] = m.ravel() & R[sl]
                    for arr, x in zip((ya2, da2, yb2, db2), neighbours(Yc, t)):
                        arr[sl] = x.ravel()
                yi2, side2, G2 = interp(ya2, da2, yb2, db2)
                imp = cloud & np.isfinite(yi2); R2 = R & ~cloud
                sp = np.vstack([rest] + [clear_pairs(Ynew[ci], cubes[ci][1], lc[off[ci]:off[ci + 1]:NT]) for ci in hi_c])
                o = {"n_implanted": int(imp.sum())}
                for q in (0.95, 0.99):
                    lo, hi = interval(ya2[imp], da2[imp], yb2[imp], db2[imp], vcell(vtable(sp, q), lc[imp]))[:2]
                    o[f"cov_v{q}"] = float(((Yv[imp] >= lo - 1e-9) & (Yv[imp] <= hi + 1e-9)).mean())
                loo2 = R2 & np.isfinite(yi2)
                w2, _ = gap_weights(gap_bin(side2[loo2], G2[loo2]), gap_bin(side2[imp], G2[imp]))
                cal2, cout2 = calibrate(Yv[loo2] - yi2[loo2], w2, cube[loo2], step[loo2], lc[loo2], C, np.random.default_rng(32))
                dev = Yv[imp] - yi2[imp]
                for g, gid in (("scene", sid[imp]), ("minicube", cube[imp])):
                    _, inv = np.unique(gid, return_inverse=True); cnt = np.bincount(inv)
                    gm = np.abs(np.bincount(inv, weights=dev) / cnt)[cnt >= 5]
                    o[f"{g}_cov"] = float((gm <= cout2[f"{g}_c"]["0.95"] + 1e-12).mean()); o[f"{g}_c95"] = cout2[f"{g}_c"]["0.95"]
                o["global_dev"] = float(dev.mean())
                E = np.isin(cube, hi_c) & R & ~(cloud & ~imp); NE = E.sum(); Yint = np.where(imp, yi2, Yv)
                cnts = {}; rev = 0; mx = {}; fr = {}; rp = []
                for a, b_ in PAIRS:
                    b = -2 * (P[a][imp] - P[b_][imp]); T = abs((b * dev).sum())
                    dt = ((P[a][E] - Yv[E]) ** 2 - (P[b_][E] - Yv[E]) ** 2).sum(); di = ((P[a][E] - Yint[E]) ** 2 - (P[b_][E] - Yint[E]) ** 2).sum()
                    flip = np.sign(dt) != np.sign(di); rev += int(flip)
                    if flip:
                        rp.append([f"{a}|{b_}", float(dt / NE), float(di / NE)])
                    for k, v in bounds(b, sid[imp], cube[imp], lc[imp], cal2, cout2).items():
                        cnts[k] = cnts.get(k, 0) + int(T <= v); mx[k] = max(mx.get(k, 0.0), float(T / v))
                        fr[k] = fr.get(k, 0) + int(flip and abs(di) > v)
                o.update(covered=cnts, max_ratio=mx, false_robust=fr, reversed=rev, reversed_pairs=rp)
                draws.append(o)
            mean = {k: float(np.mean([d[k] for d in draws])) for k in ("n_implanted", "cov_v0.95", "cov_v0.99", "scene_cov", "minicube_cov", "scene_c95", "minicube_c95", "global_dev", "reversed")}
            mean["covered"] = {k: float(np.mean([d["covered"][k] for d in draws])) for k in draws[0]["covered"]}
            mean["max_ratio"] = {k: float(np.max([d["max_ratio"][k] for d in draws])) for k in draws[0]["max_ratio"]}
            mean["false_robust"] = {k: int(np.sum([d["false_robust"][k] for d in draws])) for k in draws[0]["false_robust"]}
            res["persistent"][str(L)] = {"mean": mean, "draws": draws}
            print("persistent", L, json.dumps(mean), flush=True)

    out_json.write_text(json.dumps(res, indent=1))
    print("written", out_json, flush=True)


if __name__ == "__main__":
    main()
