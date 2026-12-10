"""Data prep for Figures 2-3 (site map; selection diagnostics). Reads the stage-A extracts; writes sel.npz."""
import glob, re, sys
import numpy as np
ROOT = sys.argv[1]  # folder that holds the extracts: <OUT>/<split>/*.npz
out = {}
for split in ("ood-t_chopped", "val_chopped"):
    lat, lon, pc, period, qq, rr, R, lead, hqshare = [], [], [], [], [], [], [], [], []
    for f in sorted(glob.glob(f"{ROOT}/{split}/*.npz")):
        d = np.load(f); name = f.split("/")[-1][:-4]
        per, stem = name.split("__")
        m = re.search(r"_(-?\d+\.\d+)_(-?\d+\.\d+)$", stem)
        lat.append(float(m.group(1))); lon.append(float(m.group(2))); period.append(per)
        Rt = np.isfinite(d["Y"][:, 10:])
        pc.append(Rt.mean()); hqshare.append(d["hq"].mean())
        W = d["W"][10:]
        qq.append(np.repeat(W[None, :, 0], Rt.shape[0], 0).ravel()); rr.append(np.repeat(W[None, :, 1], Rt.shape[0], 0).ravel())
        R.append(Rt.ravel()); lead.append(np.tile(np.arange(20), Rt.shape[0]))
    qq = np.concatenate(qq); rr = np.concatenate(rr); R = np.concatenate(R); lead = np.concatenate(lead)
    # binned P(clear) vs radiation deciles and rain classes (cells with weather available)
    ok = np.isfinite(qq)
    qe = np.quantile(qq[ok], np.linspace(0, 1, 11)); qb = np.clip(np.searchsorted(qe, qq[ok], "right") - 1, 0, 9)
    p_qq = np.array([R[ok][qb == k].mean() for k in range(10)]); x_qq = np.array([np.median(qq[ok][qb == k]) for k in range(10)])
    okr = np.isfinite(rr)
    rb_edges = [-0.1, 0.05, 2, 10, 1e9]  # dry, (0,2], (2,10], >10 mm
    rb = np.digitize(rr[okr], rb_edges) - 1
    p_rr = np.array([R[okr][rb == k].mean() for k in range(4)]); n_rr = np.array([(rb == k).mean() for k in range(4)])
    p_lead = np.array([R[lead == k].mean() for k in range(20)])
    key = split.split("_")[0]
    out.update({f"{key}_lat": lat, f"{key}_lon": lon, f"{key}_pc": pc, f"{key}_period": period, f"{key}_hq": hqshare,
                f"{key}_p_qq": p_qq, f"{key}_x_qq": x_qq, f"{key}_p_rr": p_rr, f"{key}_n_rr": n_rr,
                f"{key}_p_lead": p_lead, f"{key}_share_qq_ok": ok.mean()})
    print(split, len(pc), "P(clear) by qq decile", np.round(p_qq, 3), "by rain class", np.round(p_rr, 3))
np.savez("sel.npz", **{k: np.asarray(v) for k, v in out.items()})
