"""Implanted gaps on the clear cells of Case 1 (preregistration/ADDENDUM13_IMPLANT_LST.md). Uses no hidden value.
Usage: python3 -I lst_implant.py <data_dir> <out_json>"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lst_fills import analog, cl, ll, orig, radiation, weather, windows  # noqa: E402

win, tile, n = windows(sys.argv[1])
FILLS = {"time": lambda Y, t, s, X: orig(Y, t, s), "weather": weather, "radiation": radiation, "analog": analog}
rng = np.random.default_rng(0); t = np.arange(ll.LEN, dtype=float); out = {}; zs = lambda v, r: (v - v[r].mean()) / v[r].std(); hidden = {}
for i, w in enumerate(win):
    Y = np.where(w["R"], w["Yt"], np.nan); r = w["R"][:, ll.NCTX:].ravel(); y = Y[:, ll.NCTX:].ravel(); prev = np.full(Y.shape, np.nan); v = np.full(n, np.nan)
    for j in range(ll.LEN):
        prev[:, j] = v; v = np.where(np.isfinite(Y[:, j]), Y[:, j], v)
    dy = y - prev[:, ll.NCTX:].ravel(); ok = r & np.isfinite(dy); zd = np.where(ok, (dy - dy[ok].mean()) / dy[ok].std(), 0.0); lo_ = -zs(w["X"][:, ll.NCTX:, 2].ravel(), r) - zd
    a, b = -30.0, 30.0
    for _ in range(60):
        m = (a + b) / 2; a, b = (m, b) if (1 / (1 + np.exp(-(m + lo_[r])))).mean() < 0.5 else (a, m)
    h1 = r & (rng.random(len(r)) < 1 / (1 + np.exp(-(a + lo_))))
    Z = np.c_[w["W"].reshape(n * ll.NT, -1), np.tile(np.arange(ll.NT), n)]; Z = (Z - Z.mean(0)) / Z.std(0); pi = LogisticRegression(max_iter=3000).fit(Z, r).predict_proba(Z)[:, 1]; h2 = r & (pi <= np.quantile(pi[r], 1 / 3))
    hidden[i] = (h1, h2)
blk = np.repeat(tile, ll.NT); day = np.tile(np.arange(ll.NT), n); G = {"cell": None, "scene": blk * ll.NT + day, "block": blk, "all": None}
for name, f in FILLS.items():
    for rule in (0, 1):
        rows = []
        for i, w in enumerate(win):
            h = hidden[i][rule]; M = w["R"].copy(); M[:, ll.NCTX:] &= ~h.reshape(n, ll.NT); Y = np.where(M, w["Yt"], np.nan); base = f(Y, t, ll.NCTX, w["X"]); y = Y[:, ll.NCTX:].ravel(); tr = w["Yt"][:, ll.NCTX:].ravel()
            cal = cl.Calibration(y, base, G, blk, edges=ll.EDGES, min_n=ll.MIN_N, hidden=h, rng=np.random.default_rng(31)); dev = float((tr - base["value"])[cal.hidden].mean())
            yy = np.where(np.isfinite(y) | cal.hidden, np.where(np.isfinite(y), y, np.nan), np.nan)
            for a, b in ll.PAIRS:
                keep = np.isfinite(y) | cal.hidden; o = cl.compare(w["F"][a], w["F"][b], yy, base, G, cal); T = cl.hidden_term(w["F"][a], w["F"][b], tr, base, cal) / o["N"]
                rows.append({"window": i, "pair": f"{a}|{b}", "T": T, "D0": o["D0"], "mean_dev": dev, "n_hidden": float(h.sum()), **{g: [o["groups"][g]["bound"], o["groups"][g]["rho"]] for g in G}})
        cov = {g: float(np.mean([abs(e["T"]) <= e[g][0] for e in rows])) for g in G}; rob = [e for e in rows if e["scene"][1] >= 1]; bad = [e for e in rows if np.sign(e["D0"]) != np.sign(e["D0"] + e["T"])]
        out[f"{name}_rule{rule + 1}"] = {"covered": cov, "max_ratio_scene": float(max(abs(e["T"]) / e["scene"][0] for e in rows)), "robust": len(rob), "robust_wrong": sum(e in bad for e in rob), "wrong": len(bad), "mean_dev": [rows[k * 10]["mean_dev"] for k in range(12)], "rows": rows}
        print(name, rule + 1, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[f"{name}_rule{rule + 1}"].items() if k not in ("rows", "mean_dev")}, "mean dev", round(float(np.mean([rows[k * 10]["mean_dev"] for k in range(12)])), 2), flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
