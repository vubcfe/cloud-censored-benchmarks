"""Data prep for Figure 4a: histogram of NDVI speeds between consecutive clear acquisitions (gap <= 30 d), by land
cover, test track. Same pairs as analyze.py Q3. Writes speed.npz."""
import glob
import sys
from pathlib import Path

import numpy as np

OUT = sys.argv[1]  # folder that holds the extracts: <OUT>/ood-t_chopped/*.npz
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from analyze import clear_pairs  # noqa: E402

edges = np.arange(0, 0.2000001, 0.0005)
out = {"edges": edges}
for split in ("ood-t_chopped",):
    H = {L: np.zeros(edges.size - 1) for L in (10, 20, 30, 40)}
    over = {L: 0 for L in H}
    for f in sorted(glob.glob(f"{OUT}/{split}/*.npz")):
        d = np.load(f)
        sp = clear_pairs(d["Y"].astype(np.float64), d["time"].astype(np.float64), d["lc"])
        if sp.size == 0:
            continue
        v = sp[:, 2] / sp[:, 1]
        for L in H:
            s = sp[:, 0] == L
            h, _ = np.histogram(v[s], bins=edges)
            H[L] += h
            over[L] += int((v[s] >= edges[-1]).sum())
    for L in H:
        out[f"h{L}"] = H[L]; out[f"over{L}"] = over[L]
    print(split, {L: int(H[L].sum() + over[L]) for L in H})
np.savez(Path(__file__).resolve().parent / "speed.npz", **out)
