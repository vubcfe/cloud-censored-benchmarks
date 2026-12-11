"""Checks of censorladder: (1) the interval is attained and never exceeded on random data; (2) the stored GreenEarthNet ladder
is reproduced. Usage: python test_censorladder.py [extract_dir pred_dir results_dir]"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import censorladder as cl


def synthetic():
    rng = np.random.default_rng(5)
    for trial in range(200):
        n, T = 6, 8; Y = np.cumsum(rng.normal(0, 0.3, (n, T)), 1); M = rng.random((n, T)) < 0.5; M[:, 0] = True
        Z = np.where(M, Y, np.nan); t = np.arange(T); fa, fb = (Y + rng.normal(0, 0.4, Y.shape) for _ in range(2))
        fa, fb = fa.ravel(), fb.ravel(); row = np.repeat(np.arange(n), T)
        G = {"cell": None, "row": row, "all": None}; base = cl.interpolate(Z, t)
        cal = cl.Calibration(Z, base, G, row, edges=[2.5, 4.5], min_n=1); r = cl.compare(fa, fb, Z, base, G, cal)
        h = cal.hidden; use = np.isfinite(Z.ravel()) | h; ident = use & ~(~np.isfinite(Z.ravel()) & ~h)
        diff = lambda tgt: ((fa - tgt) ** 2 - (fb - tgt) ** 2)[ident].sum() / r["N"]
        tgt0 = np.where(np.isfinite(Z.ravel()), Z.ravel(), base["value"])
        assert abs(diff(tgt0) - r["D0"]) < 1e-12
        assert abs(diff(np.where(h, Y.ravel(), tgt0)) - r["D0"] - cl.hidden_term(fa, fb, Y, base, cal) / r["N"]) < 1e-10
        c = 0.17; vals = []
        for s in itertools.product((-1, 1), repeat=n):                       # every sign pattern over rows
            vals.append(diff(tgt0 + np.where(h, c * np.array(s)[row], 0)))
        S = r["groups"]["row"]["S"]
        assert abs(max(vals) - (r["D0"] + c * S)) < 1e-10 and abs(min(vals) - (r["D0"] - c * S)) < 1e-10
        d = [r["groups"][g]["delta_star"] for g in ("cell", "row", "all")]
        assert d[0] <= d[1] + 1e-12 and d[1] <= d[2] + 1e-12
        b = -2 * (fa - fb)[h]; e = (Y.ravel() - base["value"])[h]
        assert abs(sum(cl.nested_split(b, e, [np.zeros(h.sum(), int), row[h]])) - (b * e).sum()) < 1e-10
    print("synthetic checks passed (200 trials)")


def greenearthnet(ex, pr, res):
    from ladder import DEC, EDGES, NCTX, NT, load
    for split, pd_ in (("ood-t", pr[0]), ("val", pr[1])):
        V, P, cubes = load(Path(ex) / f"{split}_chopped", Path(pd_), None)
        L = json.load(open(Path(res) / f"ladder_{split}.json")); K = json.load(open(Path(res) / f"rearrange_{split}.json"))
        parts = [cl.interpolate(Y, t, NCTX) for Y, t, _ in cubes]
        base = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        cube = V["cube"].astype(np.int64); G = {"cell": None, "scene": cube * NT + V["step"], "minicube": cube, "all": None}
        cal = cl.Calibration(V["Y"], base, G, cube, edges=EDGES, rng=np.random.default_rng(31)); worst = 0.0
        for key, r in L["pairs"].items():
            a, b = key.split("|"); o = cl.compare(P[a], P[b], V["Y"], base, G, cal)
            rel = [abs(o["D0"] / r["D0"] - 1)] + [abs(o["groups"][g]["delta_star"] / r["delta_star"][{"all": "global"}.get(g, g)] - 1) for g in G]
            rel += [abs(o["groups"][g]["q_star"] - r[f"q_star_{g}"]) for g in ("cell", "scene", "minicube")]
            rel += [abs(o["groups"][g]["kappa"] / K["pairs"][key][f"kappa_dm_{g}"] - 1) for g in ("scene", "minicube")]
            worst = max(worst, *rel)
        for g in ("cell", "scene", "minicube"):
            worst = max(worst, abs(cal.c(g) / L["calibration"][f"{g}_c"]["0.95"] - 1))
        print(split, "largest relative difference to the stored ladder:", f"{worst:.1e}", "| limit of the mean", round(cal.limit, 6), "stored", round(L["calibration"]["global_upper"], 6))
        assert worst < 1e-9


if __name__ == "__main__":
    synthetic()
    if len(sys.argv) > 3:
        greenearthnet(sys.argv[1], sys.argv[2].split(","), sys.argv[3])
