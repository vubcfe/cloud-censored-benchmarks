"""Split of the true hidden term on implanted clouds into a part shared within groups and a within-group part
(post hoc, descriptive; plan: preregistration/PREREG_ADDENDUM7_WITHIN.md, written before this script was run).

Usage: python3 -I within_group.py <extract_dir> <pred_dir> <out_json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import B_QQ, C_DY, IMP_FRAC, NCTX, NT, neighbours
from ladder import DEC, calibrate, gap_bin, gap_weights, interp, load
from rearrange import bounds

PAIRS = [(a, b) for i, a in enumerate(DEC) for b in DEC[i + 1:]]


def split(gid, b, e):
    _, inv = np.unique(gid, return_inverse=True)
    n = np.bincount(inv); B = np.bincount(inv, weights=b); E = np.bincount(inv, weights=e)
    shared = float((B * E / n).sum())
    within = float(((b - (B / n)[inv]) * (e - (E / n)[inv])).sum())
    return shared, within


def one(V, P, cubes, hi_c, R, cloud, Ynew):
    """all pairs for one implant; Ynew: cube index -> series with the implanted cells removed"""
    Yv, cube, lc, step = V["Y"], V["cube"].astype(np.int64), V["lc"], V["step"]
    off = np.concatenate([[0], np.cumsum([n * NT for _, _, n in cubes])])
    arrs = [V[k].copy() for k in ("ya", "da", "yb", "db")]
    for ci in hi_c:
        for arr, x in zip(arrs, neighbours(Ynew[ci], cubes[ci][1])):
            arr[off[ci]:off[ci + 1]] = x.ravel()
    yi, side, G = interp(*arrs)
    imp = cloud & np.isfinite(yi); R2 = R & ~cloud; loo = R2 & np.isfinite(yi)
    w, _ = gap_weights(gap_bin(side[loo], G[loo]), gap_bin(side[imp], G[imp]))
    cal, cout = calibrate(Yv[loo] - yi[loo], w, cube[loo], step[loo], lc[loo], len(cubes), np.random.default_rng(32))
    NE = int((np.isin(cube, hi_c) & R & ~(cloud & ~imp)).sum()); dev = Yv[imp] - yi[imp]; sid = cube * NT + step
    out = {}
    for a, k in PAIRS:
        b = -2 * (P[a][imp] - P[k][imp]); T = float((b * dev).sum())
        bd = bounds(b, sid[imp], cube[imp], lc[imp], cal, cout)
        r = {"T": T / NE}
        for g, gid in (("scene", sid[imp]), ("minicube", cube[imp])):
            s, wi = split(gid, b, dev); assert abs(s + wi - T) < 1e-6 * max(1.0, abs(T)), (s, wi, T)
            r[g] = {"shared": s / NE, "within": wi / NE, "box": float(bd[f"box_{g}"] / NE), "matched": float(bd[f"dm_{g}"] / NE)}
        out[f"{a}|{k}"] = r
    return out


def summarize(runs):
    o = {}
    for g in ("scene", "minicube"):
        x = [(r["T"], r[g]["shared"], r[g]["within"], r[g]["box"], r[g]["matched"]) for run in runs for r in run.values()]
        T, s, w, bx, dm = np.abs(np.array(x)).T
        o[g] = {"n": len(T), "sum_abs_shared": float(s.sum()), "sum_abs_within": float(w.sum()),
                "share_within_median": float(np.median(w / (s + w))), "share_within_max": float((w / (s + w)).max()),
                **{f"max_{nm}_over_{bn}": float((v / b).max()) for nm, v in (("T", T), ("shared", s), ("within", w)) for bn, b in (("box", bx), ("matched", dm))},
                "n_within_gt_shared": int((w > s).sum())}
    return o


def main():
    V, P, cubes = load(Path(sys.argv[1]), Path(sys.argv[2]), None)
    C = len(cubes); Yv, cube = V["Y"], V["cube"]; R = np.isfinite(Yv)
    off = np.concatenate([[0], np.cumsum([n * NT for _, _, n in cubes])])
    pc = np.bincount(cube, weights=R.astype(float), minlength=C) / np.bincount(cube, minlength=C)
    hi_c = np.flatnonzero(pc >= 0.8)
    # value-dependent implant, as in rearrange.py
    sel = np.isin(cube, hi_c) & R
    dY = np.where(np.isfinite(V["ya"]), Yv - V["ya"], 0.0); qq = V["qq"]
    zq = (qq - np.nanmean(qq[sel])) / (np.nanstd(qq[sel]) + 1e-12); zq = np.where(np.isfinite(zq), zq, 0.0)
    eta = B_QQ * zq + C_DY * (dY - dY[sel].mean()) / (dY[sel].std() + 1e-12)
    lo, hi = -30.0, 30.0
    for _ in range(80):
        a_ = (lo + hi) / 2
        lo, hi = (lo, a_) if (1 / (1 + np.exp(-(a_ + eta[sel])))).mean() > IMP_FRAC else (a_, hi)
    cloud = sel & (np.random.default_rng(0).random(R.size) < 1 / (1 + np.exp(-((lo + hi) / 2 + eta))))
    Ynew = {}
    for ci in hi_c:
        Yc = cubes[ci][0].copy(); tg = Yc[:, NCTX:]; tg[cloud[off[ci]:off[ci + 1]].reshape(-1, NT)] = np.nan; Yc[:, NCTX:] = tg
        Ynew[ci] = Yc
    res = {"value_dependent": {"pairs": one(V, P, cubes, hi_c, R, cloud, Ynew)}, "persistent": {}}
    res["value_dependent"]["summary"] = summarize([res["value_dependent"]["pairs"]])
    print("value-dependent", json.dumps(res["value_dependent"]["summary"], indent=1), flush=True)
    runs = []
    for L in (4, 8, 12):
        rl = []
        for seed in range(5):
            rs = np.random.default_rng(100 * L + seed); cloud = np.zeros_like(R); Ynew = {}
            for ci in hi_c:
                Y, t, n = cubes[ci]; s0 = int(rs.integers(0, NT - L + 1))
                Yc = Y.copy(); Yc[:, NCTX + s0:NCTX + s0 + L] = np.nan; Ynew[ci] = Yc
                m = np.zeros((n, NT), bool); m[:, s0:s0 + L] = True
                cloud[off[ci]:off[ci + 1]] = m.ravel() & R[off[ci]:off[ci + 1]]
            rl.append(one(V, P, cubes, hi_c, R, cloud, Ynew))
        res["persistent"][str(L)] = {"draws": rl, "summary": summarize(rl)}; runs += rl
        print("persistent", L, json.dumps(res["persistent"][str(L)]["summary"]), flush=True)
    res["persistent"]["summary"] = summarize(runs)
    print("persistent all", json.dumps(res["persistent"]["summary"], indent=1), flush=True)
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1)); print("written", sys.argv[3])


if __name__ == "__main__":
    main()
