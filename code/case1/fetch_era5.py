"""Download the ERA5 fields of Addendum 9 from the public ARCO archive and keep the European 0.5-degree land subset.

Usage: python fetch_era5.py <out_dir> [workers=4]      (needs numpy and blosc; resumes: one file per day)
"""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import blosc
import numpy as np

BASE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARS = {"skt": "skin_temperature", "tcc": "total_cloud_cover", "t2m": "2m_temperature", "d2m": "2m_dewpoint_temperature",
        "ssrd": "surface_solar_radiation_downwards", "u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind"}
LAT = 90 - 0.25 * np.arange(721); LON = 0.25 * np.arange(1440)
ROWS = np.flatnonzero((LAT <= 61) & (LAT >= 36))[::2]
COLS = np.r_[np.flatnonzero(LON >= 351), np.flatnonzero(LON <= 24)][::2]          # 9 W ... 24 E


def field(var, hour):
    for k in range(6):
        try:
            raw = urllib.request.urlopen(f"{BASE}/{var}/{hour}.0.0", timeout=120).read()
            return np.frombuffer(blosc.decompress(raw), "<f4").reshape(721, 1440)[np.ix_(ROWS, COLS)].copy()
        except Exception as e:                                                   # noqa: BLE001
            err = e; time.sleep(2 * 2 ** k)
    raise err


def day(d, out):
    f = out / f"{d:%Y%m%d}.npz"
    if f.exists():
        return
    h = int((datetime(d.year, d.month, d.day, 12) - datetime(1900, 1, 1)).total_seconds() // 3600)
    a = {k: field(v, h) for k, v in VARS.items()}
    np.savez(f.with_suffix(".tmp.npz"), **a); f.with_suffix(".tmp.npz").rename(f)


if __name__ == "__main__":
    out = Path(sys.argv[1]); (out / "days").mkdir(parents=True, exist_ok=True)
    if not (out / "static.npz").exists():
        h = int((datetime(2020, 6, 1, 12) - datetime(1900, 1, 1)).total_seconds() // 3600)
        np.savez(out / "static.npz", lat=LAT[ROWS], lon=(LON[COLS] + 180) % 360 - 180, lsm=field("land_sea_mask", h),
                 z=field("geopotential_at_surface", h))
    D = [date(y, 4, 1) + timedelta(i) for y in range(2017, 2023) for i in range(180)]
    with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as ex:
        for i, _ in enumerate(ex.map(lambda d: day(d, out / "days"), D)):
            if i % 60 == 0:
                print(f"{time.strftime('%T')} {i}/{len(D)}", flush=True)
    print("ALLDONE", len(list((out / "days").glob("2*.npz"))))
