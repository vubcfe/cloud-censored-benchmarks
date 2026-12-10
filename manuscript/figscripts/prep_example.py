"""Data prep for Figure 1 (needs h5py; run with anaconda python3 -I). Writes example/example.npz."""
import sys

import h5py
import numpy as np

CUBE_DIR, CUBE = "MJJ21", "minicube_226_34TET_46.98_21.74"
NC = f"{sys.argv[1]}/ood-t_chopped/{CUBE_DIR}/{CUBE}.nc"  # argument: GreenEarthNet data folder
STEPS = np.arange(4, 150, 5)


def rd(f, k, idx=None):
    d = f[k]; x = (d[:] if idx is None else d[idx]).astype(float)
    fv = d.attrs.get("_FillValue")
    if fv is not None:
        x[x == fv[0]] = np.nan
    return x * d.attrs.get("scale_factor", [1.0])[0] + d.attrs.get("add_offset", [0.0])[0]


with h5py.File(NC, "r") as f:
    b = {k: rd(f, k, STEPS).astype(np.float32) for k in ("s2_B02", "s2_B03", "s2_B04", "s2_B8A")}
    scl = f["s2_SCL"][STEPS]; dl = f["s2_dlmask"][STEPS]; lc = f["esawc_lc"][:]; t = f["time"][:][STEPS]
with h5py.File("example/pred_contextformer_contextformer6M.nc", "r") as f:
    cfp = f["ndvi_pred"][:]
np.savez_compressed("example/example.npz", B02=b["s2_B02"], B03=b["s2_B03"], B04=b["s2_B04"], B8A=b["s2_B8A"],
                    scl=scl, dl=dl, lc=lc, t=t, cfp=cfp, cube=f"{CUBE_DIR}/{CUBE}")
print("ok")
