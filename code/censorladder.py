"""censorladder: how coordinated must hidden targets be to overturn the order of two models?

Squared-error comparison of two models whose targets y are observed only where a mask is true. Hidden targets are written as a
baseline plus a deviation. With deviations shared inside groups and bounded by c, the mean squared error difference lies in
[D0 - c S, D0 + c S] with S = N^-1 sum_g |sum_{hidden in g} b|, b = -2 (f_a - f_b). The module gives, for any grouping,

  tipping shift  delta* = |D0| / S          smallest shared deviation that ties the two models
  size           c(q)                       q-quantile of the deviations measured on observed cells
  rho            delta* / c(q)              >= 1: the order is robust at this level
  kappa          |D0| / R                   the same with the whole distribution of sizes, assigned by an adversary

Only numpy is needed. Cells are the entries of a (series, time) array; every function works on flat arrays.

    base = interpolate(Y, t, X=weather)                   # baseline from observed neighbours in time and recorded covariates
    cal  = Calibration(Y, base, groups, cluster)          # deviations on observed cells, gap matched
    out  = compare(fa, fb, Y, base, groups, cal)          # dict per grouping
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------------------------------- baseline
def covariate_part(Y, X, ridge=1.0):
    """Part of Y explained by covariates X (n, T, k) that are recorded for every cell: least-squares slopes common to all places,
    fitted on the observed cells after removing the mean of each place. Returns (n, T); place levels are left to interpolate."""
    Y = np.asarray(Y, float); X = np.asarray(X, float); n, T, k = X.shape; A = X.reshape(n * T, k); y = Y.ravel(); r = np.isfinite(y)
    p = np.repeat(np.arange(n), T); c = np.maximum(np.bincount(p[r], minlength=n), 1)
    m = np.stack([np.bincount(p[r], A[r, j], n) / c for j in range(k)], 1); ym = np.bincount(p[r], y[r], n) / c
    D = A - m[p]; sd = D[r].std(0); keep = sd > 1e-9; D = D / np.where(keep, sd, 1.0) * keep
    return (D @ np.linalg.solve(D[r].T @ D[r] + ridge * np.eye(k), D[r].T @ (y - ym[p])[r])).reshape(n, T)


def interpolate(Y, t, start=0, X=None):
    """Baseline for hidden targets: time-linear interpolation between the nearest observed neighbours, the cell itself excluded
    (nearest value if only one side is observed). With covariates X (n, T, k) the part of Y that they explain is taken out before
    and put back after, so that the baseline follows them inside the gap. Y (n, T) with NaN where hidden; t (T,). Returns flat
    arrays for the steps >= start: value, side (2 both, 1 one, 0 none), gap (total distance for two sides, distance for one)."""
    if X is not None:
        g = covariate_part(Y, X); out = interpolate(np.asarray(Y, float) - g, t, start); out["value"] = out["value"] + g[:, start:].ravel()
        return out
    Y = np.asarray(Y, float); t = np.asarray(t, float); n, T = Y.shape
    ya = np.full((n, T), np.nan); da = ya.copy(); yb = ya.copy(); db = ya.copy()
    v = np.full(n, np.nan); s = v.copy()
    for j in range(T):
        ya[:, j] = v; da[:, j] = t[j] - s
        ok = np.isfinite(Y[:, j]); v = np.where(ok, Y[:, j], v); s = np.where(ok, t[j], s)
    v = np.full(n, np.nan); s = v.copy()
    for j in range(T - 1, -1, -1):
        yb[:, j] = v; db[:, j] = s - t[j]
        ok = np.isfinite(Y[:, j]); v = np.where(ok, Y[:, j], v); s = np.where(ok, t[j], s)
    ya, da, yb, db = (a[:, start:].ravel() for a in (ya, da, yb, db))
    fa, fb = np.isfinite(ya), np.isfinite(yb); both = fa & fb
    w = np.where(both, da / np.where(both, da + db, 1.0), 0.0)
    value = np.where(both, ya + (yb - ya) * w, np.where(fa, ya, yb))
    side = 2 * both.astype(int) + (fa ^ fb)
    gap = np.where(both, da + db, np.where(fa, da, db))
    return {"value": value, "side": side, "gap": gap}


def _gap_weights(side, gap, obs, hid, edges):
    """Weight of each observed cell = share of hidden cells in its (side, gap) bin / share of observed cells in it. Hidden
    mass in bins without observed cells goes to the nearest bin that has some, same side first."""
    m = len(edges) + 1
    b = np.digitize(np.nan_to_num(gap), edges) + np.where(side == 2, m, 0)
    hc = np.bincount(b[hid], minlength=2 * m).astype(float); oc = np.bincount(b[obs], minlength=2 * m).astype(float)
    have = np.flatnonzero(oc > 0); moved = 0.0
    for k in np.flatnonzero((hc > 0) & (oc == 0)):
        same = have[(have >= m) == (k >= m)]
        to = min(same if len(same) else have, key=lambda x: abs(x - k))
        hc[to] += hc[k]; moved += hc[k]; hc[k] = 0
    r = np.divide(hc / hc.sum(), oc / oc.sum(), out=np.zeros(2 * m), where=oc > 0)
    return r[b[obs]], moved / hc.sum()


# ------------------------------------------------------------------------------------------------ calibration
def _wquantile(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.minimum(np.searchsorted(cw, q), len(x) - 1)]


class Calibration:
    """Sizes of the deviation from the baseline on observed cells, per grouping.

    groups: dict name -> group id per cell, or None for single cells; the name "all" (id None) stands for one common shift and
    is calibrated by the 97.5% limit of the absolute mean over a bootstrap of `cluster`. min_n: least observed cells a group
    needs. edges: gap-bin edges in the unit of t (no gap matching if None)."""

    def __init__(self, Y, base, groups, cluster, edges=None, min_n=10, observed=None, hidden=None, n_boot=1000, rng=None):
        y = np.asarray(Y, float).ravel(); f = np.isfinite(base["value"])
        self.hidden = (~np.isfinite(y) if hidden is None else hidden) & f
        obs = (np.isfinite(y) if observed is None else observed) & f
        self.e = y[obs] - base["value"][obs]
        self.w, self.moved = (np.ones(obs.sum()), 0.0) if edges is None else \
            _gap_weights(base["side"], base["gap"], obs, self.hidden, np.asarray(edges, float))
        self.size = {}
        for g, gid in groups.items():
            if g == "all":
                continue
            if gid is None:
                self.size[g] = (np.abs(self.e), self.w); continue
            k = min_n[g] if isinstance(min_n, dict) else min_n
            i = np.asarray(gid)[obs]
            sw = np.bincount(i, self.w); se = np.bincount(i, self.w * self.e); ok = (np.bincount(i) >= k) & (sw > 0)
            a = np.abs(se[ok] / sw[ok]); self.size[g] = (a, np.ones(len(a)))
        c = np.asarray(cluster); C = int(c.max()) + 1; c = c[obs]
        W, E = np.bincount(c, self.w, C), np.bincount(c, self.w * self.e, C)
        rng = np.random.default_rng(0) if rng is None else rng
        B = [np.bincount(rng.integers(0, C, C), minlength=C).astype(float) for _ in range(n_boot)]
        boot = np.array([(r @ E) / (r @ W) for r in B if r @ W > 0])             # a resample may miss every observed cell
        self.mean = E.sum() / W.sum(); self.limit = np.abs(np.quantile(boot, [0.025, 0.975])).max()

    def c(self, g, q=0.95):
        return float(self.limit if g == "all" else _wquantile(*self.size[g], q))

    def cdf(self, g, v):
        x, w = self.size[g]
        return float(w[x <= v].sum() / w.sum())

    def matched(self, g, n):
        """n sizes at the quantiles (i - 0.5) / n of the calibration distribution, largest first."""
        return np.sort(_wquantile(*self.size[g], (np.arange(n) + 0.5) / n))[::-1]


# ------------------------------------------------------------------------------------------------- comparison
def compare(fa, fb, Y, base, groups, cal, q=0.95):
    """Order of two forecasts fa, fb (flat, aligned with the cells of `base`). D0 < 0: fa has the smaller error."""
    y = np.asarray(Y, float).ravel(); hid = cal.hidden; use = np.isfinite(y) | hid; N = int(use.sum())
    target = np.where(np.isfinite(y), y, base["value"])
    D0 = float(((fa - target) ** 2 - (fb - target) ** 2)[use].sum() / N)
    b = -2 * (fa - fb)[hid]
    out = {"D0": D0, "N": N, "groups": {}}
    for g, gid in groups.items():
        B = np.array([b.sum()]) if g == "all" else b if gid is None else \
            np.bincount(np.unique(np.asarray(gid)[hid], return_inverse=True)[1], b)
        S = float(np.abs(B).sum() / N); tip = abs(D0) / S if S > 0 else np.inf
        r = {"S": S, "delta_star": tip, "c": cal.c(g, q), "rho": tip / cal.c(g, q), "bound": cal.c(g, q) * S}
        if g != "all":
            r["q_star"] = cal.cdf(g, tip)
            if gid is not None:
                R = float((np.sort(np.abs(B))[::-1] * cal.matched(g, len(B))).sum() / N)
                r["kappa"] = abs(D0) / R; r["bound_matched"] = R
        out["groups"][g] = r
    return out


def hidden_term(fa, fb, truth, base, cal):
    """T = N^-1 sum_hidden b (truth - baseline) times N, for checks where the truth is known."""
    h = cal.hidden
    return float((-2 * (fa - fb)[h] * (np.asarray(truth, float).ravel()[h] - base["value"][h])).sum())


def nested_split(b, e, ids):
    """Split sum b e into the parts carried by deviations shared at each level of `ids` (coarsest first) and the remainder."""
    out = []; prev = np.zeros_like(e)
    for i in ids:
        i = np.unique(i, return_inverse=True)[1]
        m = (np.bincount(i, e) / np.bincount(i))[i]; out.append(float((b * (m - prev)).sum())); prev = m
    return out + [float((b * (e - prev)).sum())]
