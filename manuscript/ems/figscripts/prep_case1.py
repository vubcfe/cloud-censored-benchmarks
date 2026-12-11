"""Data for Figure 2: one evaluation window of Case 1 with both baselines. Run with anaconda python (-I)."""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[3] / "code"; sys.path[:0] = [str(R), str(R / "case1")]
import censorladder as cl, lst_ladder as ll  # noqa: E402
ERA = Path(sys.argv[1])  # folder written by code/case1/fetch_era5.py
; D, la, lo, z, tile = ll.read(ERA, (2021,)); D = D[2021]; k = 3; s = slice(k * 30, (k + 1) * 30)
X = ll.features(D, la, lo, z)[s][:, :, :4].transpose(1, 0, 2); Yt = D["skt"][s].T; C = (D["tcc"][s] <= 0.2).T; Y = np.where(C, Yt, np.nan); t = np.arange(30.)
bt, bw = (cl.interpolate(Y, t, 0, x)["value"].reshape(Y.shape) for x in (None, X)); h = ~C; h[:, :10] = False
print("window", k + 1, "clear share of target days", C[:, 10:].mean().round(3)); e1, e2 = ((b - Yt)[h & np.isfinite(b)] for b in (bt, bw)); print("baseline minus truth on hidden target cells", e1.mean().round(2), e2.mean().round(2))
np.savez(Path(__file__).resolve().parent / "case1.npz", lat=la, lon=lo, tile=tile, Y=Yt, C=C, bt=bt, bw=bw, first=90)
# candidate points: 35-45% clear, two-sided gaps, error change close to the median over points
g = np.array([np.nanmean(np.abs(bt[i] - Yt[i])[h[i]]) - np.nanmean(np.abs(bw[i] - Yt[i])[h[i]]) for i in range(len(la))]); cs = C.mean(1); ok = (cs > 0.35) & (cs < 0.45) & C[:, -3:].any(1) & C[:, :5].any(1)
i = np.flatnonzero(ok); i = i[np.argsort(np.abs(g[i] - np.nanmedian(g)))][:8]; print([(int(j), la[j], lo[j], round(cs[j], 2), round(g[j], 2)) for j in i], "median gain", np.nanmedian(g).round(2))
for d in range(10, 30):
    print(d, round(C[:, d].mean(), 2), end=" ")
