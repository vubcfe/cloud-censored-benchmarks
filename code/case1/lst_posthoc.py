"""Post hoc comparison of the ladder with standard practice (preregistration/ADDENDUM11_POSTHOC.md).
Usage: python3 -I lst_posthoc.py <data_dir> <lst_weather.json> <out_json>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lst_ladder as ll  # noqa: E402

root, res, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]); thr = res["clear_threshold"]; years = res["years"]
cap = []; orig = ll.window
D, la, lo, z, tile = ll.read(root, (*ll.TRAIN, *years)); clim, off, lin, gb, _ = ll.fit(D, la, lo, z, thr); n = len(la); rng = np.random.default_rng(7); C = tile.max() + 1; it = 0; rows = []
from sklearn.linear_model import LogisticRegression  # noqa: E402
for y in years:
    X = ll.features(D[y], la, lo, z); Yt, R = D[y]["skt"].T, (D[y]["tcc"] <= thr).T; pl, pg = lin(X.reshape(-1, 9)).reshape(ll.ND, n).T, gb(X.reshape(-1, 9)).reshape(ll.ND, n).T
    for k in range(ll.NW):
        s = slice(k * ll.LEN, (k + 1) * ll.LEN); q = slice(k * ll.LEN + ll.NCTX, (k + 1) * ll.LEN); Yc = np.where(R[:, s], Yt[:, s], np.nan)[:, :ll.NCTX]; last = clim[q].T.copy()
        for i in range(n):
            v = Yc[i][np.isfinite(Yc[i])]
            if len(v):
                last[i] = v[-1]
        F = dict(zip(ll.MODELS, (g.ravel() for g in (last, clim[q].T, (D[y]["t2m"][q] + off).T, pl[:, q], pg[:, q])))); tr = Yt[:, q].ravel(); r = R[:, q].ravel(); T = np.repeat(tile, ll.NT)
        Z = np.c_[X[q][:, :, :6].transpose(1, 0, 2).reshape(n * ll.NT, -1), np.tile(np.arange(ll.NT), n)]; Z = (Z - Z.mean(0)) / Z.std(0)
        w = r / np.clip(LogisticRegression(max_iter=3000).fit(Z, r).predict_proba(Z)[:, 1], 0.02, 1)
        B = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(1000)]).astype(float); W = res["windows"][it]; it += 1
        for a, b in ll.PAIRS:
            d = (F[a] - tr) ** 2 - (F[b] - tr) ** 2; p = W["pairs"][f"{a}|{b}"]; e = {"window": it, "pair": f"{a}|{b}", "D_true": float(d.mean()), "D0": p["D0"], "D_true_used": p["D_true_used"], "rho": p["groups"]["scene"]["rho"]}
            for nm, ww in (("clear", r.astype(float)), ("weighted", w)):
                nu, de = np.bincount(T, ww * d, C), np.bincount(T, ww, C); pt = nu.sum() / de.sum(); bo = (B @ nu) / (B @ de); ci = np.quantile(bo, [0.025, 0.975])
                mse = min((ww * (F[m] - tr) ** 2).sum() / ww.sum() for m in (a, b)); e[nm] = {"D": float(pt), "ci": ci.tolist(), "z": float(abs(pt) / bo.std()), "rel": float(abs(pt) / mse)}
            assert abs(e["clear"]["D"] - p["D_clear"]) < 1e-9 and abs(e["weighted"]["D"] - p["D_ipw"]) < 1e-9; rows.append(e)
S = {}; wrong = lambda e, v: bool(np.sign(v) != np.sign(e["D_true"])); rb = [e for e in rows if e["rho"] >= 1]; m = len(rb)
for nm in ("clear", "weighted"):
    sig = [e for e in rows if e[nm]["ci"][0] * e[nm]["ci"][1] > 0]; S[nm] = {"significant": len(sig), "significant_wrong": sum(wrong(e, e[nm]["D"]) for e in sig), "wrong": sum(wrong(e, e[nm]["D"]) for e in rows)}
    for key in ("z", "rel"):
        top = sorted(rows, key=lambda e: -e[nm][key])[:m]; S[nm][f"top_{key}_wrong"] = sum(wrong(e, e[nm]["D"]) for e in top)
        o = np.array([wrong(e, e[nm]["D"]) for e in rows]); x = np.array([e[nm][key] for e in rows]); S[nm][f"auc_{key}"] = float(np.mean(x[~o][:, None] > x[o][None]))
o = np.array([np.sign(e["D0"]) != np.sign(e["D_true_used"]) for e in rows]); x = np.array([e["rho"] for e in rows])
S["ladder"] = {"robust": m, "robust_wrong_used": int(sum(np.sign(e["D0"]) != np.sign(e["D_true_used"]) for e in rb)), "robust_wrong_all_cells": sum(wrong(e, e["D0"]) for e in rb), "auc_rho": float(np.mean(x[~o][:, None] > x[o][None])),
               "by_pair": {f"{a}|{b}": {"robust": sum(e["pair"] == f"{a}|{b}" for e in rb), "wrong_fill": int(sum(np.sign(e["D0"]) != np.sign(e["D_true_used"]) for e in rows if e["pair"] == f"{a}|{b}")),
                                        "wrong_clear": sum(wrong(e, e["clear"]["D"]) for e in rows if e["pair"] == f"{a}|{b}"),
                                        "sig_clear": sum(e["clear"]["ci"][0] * e["clear"]["ci"][1] > 0 for e in rows if e["pair"] == f"{a}|{b}"),
                                        "sig_clear_wrong": sum(e["clear"]["ci"][0] * e["clear"]["ci"][1] > 0 and wrong(e, e["clear"]["D"]) for e in rows if e["pair"] == f"{a}|{b}")} for a, b in ll.PAIRS}}
out.write_text(json.dumps({"summary": S, "rows": rows}, indent=1)); print(json.dumps(S, indent=1))
