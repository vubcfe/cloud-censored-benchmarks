"""Check for Addendum 8, A2(ii): are the attained scene-shift reversals of the benchmark's RMSE still reversals when every
shifted hidden value is clipped to [-1, 1]? Recomputes the metric at the smallest reversing c stored by metric_ladder.py.

Usage: python3 -I metric_clip_check.py <extract_dir> <pred_dir> <metric_json> <out_json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import LCS, NT
from ladder import interp, load

ex, pr, mj, out = map(Path, sys.argv[1:5])
files = sorted(ex.glob("*.npz")); _, loc = np.unique([f.stem.split("__")[-1] for f in files], return_inverse=True)
V, P, cubes = load(ex, pr, None); A = json.load(open(mj))["A"]
hq = np.concatenate([np.load(f)["hq"] for f in files]).astype(bool); n = len(hq); L = len(LCS)
Y, cube, lc = V["Y"], V["cube"].astype(np.int64), V["lc"].astype(np.int64); R = np.isfinite(Y)
yi = interp(V["ya"], V["da"], V["yb"], V["db"])[0]; hid = ~R & np.isfinite(yi)
pid = np.arange(Y.size) // NT; idx = np.flatnonzero(hq[pid] & (R | hid)); pix = pid[idx]; hh = hid[idx]
grp = loc[cube[::NT]] * L + np.searchsorted(LCS, lc[::NT]); cnt = np.bincount(grp[hq], minlength=grp.max() + 1)
ng = np.bincount(np.flatnonzero(cnt) % L, minlength=L)
wp = np.where(hq, 1.0 / ((ng > 0).sum() * np.maximum(ng[grp % L], 1) * np.maximum(cnt[grp], 1)), 0.0)
use = np.maximum(np.bincount(pix, minlength=n), 1); y = np.where(R, Y, np.nan_to_num(yi))[idx]
_, s = np.unique(cube[idx] * NT + V["step"][idx], return_inverse=True)
rm = lambda m, t: np.sqrt(np.bincount(pix, weights=(P[m][idx] - t) ** 2, minlength=n) / use)
res = {}
for k, p in A["pairs"].items():
    c = p["metric"]["scene_shift_attained"]
    if c is None:
        continue
    a, b = k.split("|"); ra, rb = rm(a, y), rm(b, y); D0 = float((wp * (ra - rb)).sum())
    assert abs(D0 - p["metric"]["D_interp"]) < 1e-9, (k, D0)
    g = np.where(hh, wp[pix] / use[pix] * (-(P[a][idx] - y) / np.maximum(ra[pix], 1e-9) + (P[b][idx] - y) / np.maximum(rb[pix], 1e-9)), 0.0)
    sh = y - np.sign(D0) * np.sign(np.bincount(s, weights=g))[s] * hh * c; t = np.clip(sh, -1, 1)
    D = float((wp * (rm(a, t) - rm(b, t))).sum())
    res[k] = {"c": c, "share_outside": float((np.abs(sh[hh]) > 1).mean()), "D_interp": D0, "D_clipped": D, "still_reversed": bool(D * D0 < 0)}
    print(k, res[k], flush=True)
out.write_text(json.dumps(res, indent=1))
