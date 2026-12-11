"""Windows and alternative fills of Case 1, shared by lst_checks.py and lst_implant.py (preregistration: Addenda 12 and 13)."""
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lst_ladder as ll  # noqa: E402

cl = ll.cl; orig = cl.interpolate; YEARS = (2021, 2022); THR = 0.2; K = 50


def anomalies(Y, X):
    """Observed cells and covariates with the mean of each place (over its observed cells) removed, covariates standardized."""
    n, T, k = X.shape; A = X.reshape(n * T, k); y = Y.ravel(); r = np.isfinite(y); p = np.repeat(np.arange(n), T); c = np.bincount(p[r], minlength=n).clip(1)
    m = np.stack([np.bincount(p[r], A[r, j], n) / c for j in range(k)], 1); ym = np.bincount(p[r], y[r], n) / c
    D = A - m[p]; return D / D[r].std(0), y - ym[p], r


def analog(Y, t, start=0, X=None):
    """Fill by the mean target anomaly of the K observed cells with the most similar weather, then interpolation of the rest."""
    D, a, r = anomalies(Y, X); nn = NearestNeighbors(n_neighbors=K + 1, n_jobs=4).fit(D[r]); idx = nn.kneighbors(D, return_distance=False); ar = a[r]; own = np.full(len(r), -1); own[r] = np.arange(r.sum())
    v = ar[idx]; self_ = idx == own[:, None]; has = self_.any(1); v = np.where(self_, 0.0, v); v[~has, -1] = 0.0; g = (v.sum(1) / K).reshape(Y.shape)
    b = orig(np.where(np.isfinite(Y), Y - g, np.nan), t, start); b["value"] = b["value"] + g[:, start:].ravel(); return b


def radiation(Y, t, start=0, X=None):
    g = cl.covariate_part(Y, X[:, :, 2:3]); b = orig(Y - g, t, start); b["value"] = b["value"] + g[:, start:].ravel(); return b


def weather(Y, t, start=0, X=None):
    """The chosen fill, independent of what cl.interpolate points to."""
    g = cl.covariate_part(Y, X); b = orig(Y - g, t, start); b["value"] = b["value"] + g[:, start:].ravel(); return b


def windows(root):
    """The twelve windows of 2021 and 2022 with targets, masks, forecasts and covariates; also the tiles and the number of points."""
    D, la, lo, z, tile = ll.read(Path(root), (*ll.TRAIN, *YEARS)); clim, off, lin, gb, _ = ll.fit(D, la, lo, z, THR); n = len(la); win = []
    for y in YEARS:
        X = ll.features(D[y], la, lo, z); Yt, R = D[y]["skt"].T, (D[y]["tcc"] <= THR).T; pl, pg = lin(X.reshape(-1, 9)).reshape(ll.ND, n).T, gb(X.reshape(-1, 9)).reshape(ll.ND, n).T
        for k in range(ll.NW):
            s = slice(k * ll.LEN, (k + 1) * ll.LEN); q = slice(k * ll.LEN + ll.NCTX, (k + 1) * ll.LEN); Yc = np.where(R[:, s], Yt[:, s], np.nan)[:, :ll.NCTX]; last = clim[q].T.copy()
            for i in range(n):
                v = Yc[i][np.isfinite(Yc[i])]
                if len(v):
                    last[i] = v[-1]
            F = dict(zip(ll.MODELS, (g.ravel() for g in (last, clim[q].T, (D[y]["t2m"][q] + off).T, pl[:, q], pg[:, q]))))
            win.append({"y": y, "k": k, "Yt": Yt[:, s], "R": R[:, s], "F": F, "W": X[q][:, :, :6].transpose(1, 0, 2), "X": X[s][:, :, :4].transpose(1, 0, 2)})
    return win, tile, n
