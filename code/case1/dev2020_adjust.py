"""Development on 2020 only: does a weather-adjusted baseline repair the ladder where clouds change the target?

baseline = g(x) + time interpolation of the residuals y - g(x); g is a regression on the recorded weather fitted on the observed
cells of the window itself. Usage: python dev2020_adjust.py <data_dir> <out_json>
"""
import json
import sys
from pathlib import Path

import numpy as np

import lst_ladder as ll
cl = ll.cl

orig_interp = cl.interpolate
STATE = {}


def adj_interp(kind):
    def f(Y, t, start=0, X_unused=None):
        X = STATE["X"]; n, T, k = X.shape; R = np.isfinite(Y); A = X.reshape(n * T, k); r = R.ravel(); y = Y.ravel()
        if kind == "pooled":                                   # least squares on all observed cells
            mu, sd = A[r].mean(0), A[r].std(0) + 1e-9; Z = np.c_[np.ones(n * T), (A - mu) / sd]
            g = Z @ np.linalg.solve(Z[r].T @ Z[r] + np.diag([0] + [1.0] * k), Z[r].T @ y[r])
        else:                                                  # within-place slopes: place means removed
            p = np.repeat(np.arange(n), T); c = np.bincount(p[r], minlength=n).clip(1)
            m = np.stack([np.bincount(p[r], A[r, j], n) / c for j in range(k)], 1); ym = np.bincount(p[r], y[r], n) / c
            D = A - m[p]; keep = D[r].std(0) > 1e-9; sd = np.where(keep, D[r].std(0), 1); D = D / sd * keep
            g = D @ np.linalg.solve(D[r].T @ D[r] + np.eye(k), D[r].T @ (y - ym[p])[r])
        g = g.reshape(n, T); b = orig_interp(np.where(R, Y - g, np.nan), t, start); b["value"] = b["value"] + g[:, start:].ravel(); return b
    return f


def run(root, out, years, kinds, thr=0.2):
    D, la, lo, z, tile = ll.read(root, (*ll.TRAIN, *years)); clim, off, lin, gb, info = ll.fit(D, la, lo, z, thr); n = len(la); res = {}
    for kind in kinds:
        cl.interpolate = orig_interp if kind == "time only" else adj_interp(kind); W = []
        for y in years:
            X = ll.features(D[y], la, lo, z); Yt, R = D[y]["skt"].T, (D[y]["tcc"] <= thr).T
            pl, pg = lin(X.reshape(-1, 9)).reshape(ll.ND, n).T, gb(X.reshape(-1, 9)).reshape(ll.ND, n).T
            for k in range(ll.NW):
                s = slice(k * ll.LEN, (k + 1) * ll.LEN); q = slice(k * ll.LEN + ll.NCTX, (k + 1) * ll.LEN); Yc = np.where(R[:, s], Yt[:, s], np.nan)[:, :ll.NCTX]
                last = clim[q].T.copy()
                for i in range(n):
                    v = Yc[i][np.isfinite(Yc[i])]
                    if len(v):
                        last[i] = v[-1]
                F = dict(zip(ll.MODELS, (g.ravel() for g in (last, clim[q].T, (D[y]["t2m"][q] + off).T, pl[:, q], pg[:, q]))))
                STATE["X"] = X[s][:, :, [0, 1, 2, 3, 6, 7, 8]].transpose(1, 0, 2)
                o = ll.window(Yt[:, s], R[:, s], F, tile, X[q][:, :, :6].transpose(1, 0, 2), W); o.update(year=y, window=k + 1)
        S = ll.summary(W); res[kind] = {"summary": S, "windows": W}
        print("==", kind, "| dropped", [round(w["dropped_share_of_hidden"], 3) for w in W], "| mean dev hidden", [round(w["mean_dev_hidden"], 2) for w in W], "| clear", [round(w["mean_dev_clear"], 2) for w in W])
        print("   c scene", [round(w["c"]["scene"], 2) for w in W], "c all", [round(w["c"]["all"], 2) for w in W], "| med |dev| hidden", [round(w["median_abs_dev_hidden"], 2) for w in W], "clear", [round(w["median_abs_dev_clear"], 2) for w in W])
        print("   C1", {g: (round(v["covered"], 3), round(v["max_ratio"], 2), round(v["median_ratio"], 2)) for g, v in S["C1"].items()})
        print("   C2", {g: tuple(v.values()) for g, v in S["C2"].items()}); print("   reversed", S["reversed_against_truth"], "parts", np.round(S["parts_abs_share"], 2), S["largest_part_count"], flush=True)
    cl.interpolate = orig_interp; Path(out).write_text(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], [2020], ["time only", "pooled", "within"])
