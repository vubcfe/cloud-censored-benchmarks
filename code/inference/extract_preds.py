"""Stage B: pull each model's NDVI forecast at the stage-A sampled pixels.

Usage: python extract_preds.py <extract_dir> <preds_root> <out_dir> model_dir1 [model_dir2 ...]
  preds_root/<model_dir>/<period>/<stem>.nc holds ndvi_pred (time=20, lat, lon); output <out_dir>/<period>__<stem>.npz
  with one (n_pix, 20) array per model (key = model_dir).
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ext, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
mods = sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
miss = {m: 0 for m in mods}
for f in sorted(ext.glob("*.npz")):
    period, stem = f.stem.split("__")
    pix = np.load(f)["pix"]
    arrs = {}
    for m in mods:
        pf = root / m / period / f"{stem}.nc"
        if not pf.exists():
            miss[m] += 1
            continue
        with xr.open_dataset(pf) as ds:
            v = ds["ndvi_pred"]
            v = v.transpose("time", *[d for d in v.dims if d != "time"])
            a = v.values.reshape(v.shape[0], -1)
        assert a.shape[0] == 20, a.shape
        arrs[m] = a[:, pix].T.astype(np.float32)
    if len(arrs) == len(mods):
        np.savez_compressed(out / f.name, **arrs)
print("missing per model:", miss)
