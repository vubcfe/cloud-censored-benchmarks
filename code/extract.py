"""Stage A extractor for the W1 pilot (PREREG_PILOT.md, frozen 2026-12-10 15:04:49 +0700).

For each GreenEarthNet chopped minicube: sample up to N vegetation pixels (seeded by cube name), store their 30-step
NDVI series (NaN where not clear, mask exactly as eval.py), land cover, the benchmark's HQ flag, the per-step E-OBS
covariates and two stage-A baselines (persistence, linear trend). Stage B adds model predictions at the same pixels.

Usage: python3 -I extract.py <split_dir> <out_dir> [n_pix=512] [workers=4]
"""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

STEPS = np.arange(4, 150, 5)          # 30 S2 steps (daily axis indices with s2_avail)
NCTX = 10                             # 10 context steps, 20 target steps
CLEAR_SCL = [1, 2, 4, 5, 6, 7]
VEG_LC = [10, 20, 30, 40]
EOBS = ["eobs_qq", "eobs_rr", "eobs_hu", "eobs_tg", "eobs_tx", "eobs_fg"]


def _read(f, k, idx=None):
    d = f[k]
    x = d[:] if idx is None else d[idx]
    x = x.astype(np.float64)
    fv = d.attrs.get("_FillValue")
    if fv is not None:
        x[x == fv[0]] = np.nan
    sc = d.attrs.get("scale_factor", [1.0])[0]
    of = d.attrs.get("add_offset", [0.0])[0]
    return x * sc + of


def process(args):
    path, out_dir, n_pix = args
    name = f"{Path(path).parent.name}__{Path(path).stem}"   # same location recurs across period folders
    out = Path(out_dir) / f"{name}.npz"
    if out.exists():
        return name, "skip"
    try:
        with h5py.File(path, "r") as f:
            nir = _read(f, "s2_B8A", STEPS)
            red = _read(f, "s2_B04", STEPS)
            scl = f["s2_SCL"][STEPS]
            dl = f["s2_dlmask"][STEPS]
            lc = f["esawc_lc"][:]
            time = f["time"][:][STEPS]
            W = np.stack([_read(f, k)[STEPS] for k in EOBS], axis=1)            # (30, 6)
            rr = _read(f, "eobs_rr")
            rr5 = np.array([np.nansum(rr[max(0, s - 5):s]) for s in STEPS])     # exploratory
    except Exception as e:  # noqa: BLE001
        return name, f"error {e}"
    ndvi = np.clip((nir - red) / (nir + red + 1e-8), -1, 1)
    clear = (dl < 1) & np.isin(scl, CLEAR_SCL) & np.isfinite(ndvi)
    veg = np.isin(lc, VEG_LC)
    pix = np.flatnonzero(veg.ravel())
    if pix.size == 0:
        return name, "no veg"
    rng = np.random.default_rng(int(hashlib.sha256(Path(path).stem.encode()).hexdigest()[:8], 16))  # same pixels per location
    if pix.size > n_pix:
        pix = np.sort(rng.choice(pix, n_pix, replace=False))
    Y = np.where(clear, ndvi, np.nan).reshape(30, -1)[:, pix].T.astype(np.float32)   # (n, 30)
    lcs = lc.ravel()[pix].astype(np.int16)

    # benchmark HQ flag (eval.py, subset_hq): per pixel
    tg = Y[:, NCTX:]
    n_obs = np.isfinite(tg).sum(1)
    n_obs_full = np.isfinite(Y).sum(1)
    with np.errstate(all="ignore"):
        sig = np.nanstd(tg, axis=1)
        mn = np.nanmin(Y, axis=1)
    hq = (lcs < 41) & (mn > 0.0) & (n_obs >= 10) & ((n_obs_full - n_obs) >= 3) & (sig > 0.1)

    # stage-A baselines
    ctx = Y[:, :NCTX]
    tctx = time[:NCTX] - time[0]
    ttg = time[NCTX:] - time[0]
    pers = np.full((Y.shape[0], 20), np.nan, np.float32)
    trend = np.full_like(pers, np.nan)
    for i in range(Y.shape[0]):
        ok = np.isfinite(ctx[i])
        if ok.any():
            last = ctx[i][ok][-1]
            pers[i] = last
            trend[i] = last
            if ok.sum() >= 3:
                b, a = np.polyfit(tctx[ok], ctx[i][ok], 1)
                trend[i] = np.clip(a + b * ttg, -1, 1)
    np.savez_compressed(out, Y=Y, lc=lcs, hq=hq, pix=pix.astype(np.int32), time=time, W=W.astype(np.float32),
                        rr5=rr5.astype(np.float32), pers=pers, trend=trend.astype(np.float32))
    return name, "ok"


if __name__ == "__main__":
    split_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    n_pix = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in split_dir.rglob("*.nc"))
    stat = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, s in ex.map(process, [(p, out_dir, n_pix) for p in files], chunksize=8):
            stat[s.split()[0]] = stat.get(s.split()[0], 0) + 1
            if s.startswith("error"):
                print(name, s, flush=True)
    print(len(files), stat, flush=True)
