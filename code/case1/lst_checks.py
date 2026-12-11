"""Further checks of Case 1 (preregistration/ADDENDUM12_CHECKS.md). Usage: python3 -I lst_checks.py <data_dir> <lst_weather.json> <lst_posthoc.json> <out_json>"""
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lst_fills import YEARS, analog, cl, ll, orig, radiation, windows  # noqa: E402

win, tile, n = windows(sys.argv[1])
out = {}; hard = lambda p: len({"persistence", "climatology"} & set(p.split("|"))) != 1
pick = lambda S: {"C1_scene": S["C1"]["scene"], "C2_scene": S["C2"]["scene"], "C1": {g: v["covered"] for g, v in S["C1"].items()}, "reversed": S["reversed_against_truth"]}
for name, f in (("check_weather", orig), ("radiation", radiation), ("analog", analog)):
    cl.interpolate = f; W = []
    for w in win:
        ll.window(w["Yt"], w["R"], w["F"], tile, w["W"], W, X=w["X"])
    S = ll.summary(W); out[name] = {**pick(S), "robust_similar": sum(p["groups"]["scene"]["rho"] >= 1 for v in W for q, p in v["pairs"].items() if hard(q)), "c_scene": [v["c"]["scene"] for v in W],
                                    "mean_dev_hidden": [v["mean_dev_hidden"] for v in W], "lin_minus_gb_D0": [v["pairs"]["linear regression|gradient boosting"]["D0"] for v in W]}
    print(name, json.dumps({k: v for k, v in out[name].items() if k not in ("c_scene", "mean_dev_hidden", "lin_minus_gb_D0")}), flush=True)
cl.interpolate = orig; ref = json.loads(Path(sys.argv[2]).read_text()); assert out["check_weather"]["C2_scene"] == ref["summary"]["C2"]["scene"] and abs(out["check_weather"]["C1_scene"]["max_ratio"] - ref["summary"]["C1"]["scene"]["max_ratio"]) < 1e-9
# 2. sampling over days, Holm
P = json.loads(Path(sys.argv[3]).read_text())["rows"]; rng = np.random.default_rng(11); B = np.stack([np.bincount(rng.integers(0, ll.NT, ll.NT), minlength=ll.NT) for _ in range(2000)]).astype(float); it = iter(P); wr = lambda e: np.sign(e["clear"]["D"]) != np.sign(e["D_true"]); sig = []
for w in win:
    tr, r = w["Yt"][:, ll.NCTX:].ravel(), w["R"][:, ll.NCTX:].ravel(); day = np.tile(np.arange(ll.NT), n)
    for a, b in ll.PAIRS:
        e = next(it); assert e["pair"] == f"{a}|{b}"; d = (w["F"][a] - tr) ** 2 - (w["F"][b] - tr) ** 2; nu, de = np.bincount(day, r * d, ll.NT), np.bincount(day, r, ll.NT); bo = (B @ nu) / (B @ de); lo_, hi = np.quantile(bo, [0.025, 0.975]); sig.append(lo_ * hi > 0)
pv = np.array([2 * (1 - NormalDist().cdf(e["clear"]["z"])) for e in P]); o = np.argsort(pv); adj = np.empty(len(pv)); adj[o] = np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[o]); W_ = np.array([wr(e) for e in P]); sig = np.array(sig)
out["days"] = {"significant": int(sig.sum()), "significant_wrong": int((sig & W_).sum()), "wrong": int(W_.sum())}; out["holm_tiles"] = {"significant": int((adj < 0.05).sum()), "significant_wrong": int(((adj < 0.05) & W_).sum())}
print(out["days"], out["holm_tiles"])
# 3. cost of a wrong choice
ch = []
for v in ref["windows"]:
    rm = v["rmse"]; best = lambda key: min(rm, key=lambda m: rm[m][key]); t = min(rm[m]["truth"] for m in rm); ms = list(ll.MODELS)
    sc = {m: sum((v["pairs"][f"{a}|{b}"]["D0"] * (1 if a == m else -1)) for a, b in ll.PAIRS if m in (a, b)) for m in ms}; fill = min(sc, key=sc.get)
    ch.append({"truth": best("truth"), **{nm: {"model": m, "excess": rm[m]["truth"] / t - 1} for nm, m in (("clear", best("clear")), ("weighted", best("ipw")), ("filled", fill))}})
out["choice"] = {"windows": ch, **{nm: {"wrong": sum(c[nm]["model"] != c["truth"] for c in ch), "max_excess": max(c[nm]["excess"] for c in ch), "mean_excess": float(np.mean([c[nm]["excess"] for c in ch]))} for nm in ("clear", "weighted", "filled")}}
print({k: v for k, v in out["choice"].items() if k != "windows"}, [c["truth"] for c in ch])
# 4. six windows of a year pooled
for kind in ("time", "weather"):
    rows = []
    for y in YEARS:
        V = [w for w in win if w["y"] == y]; N = n * ll.NT; parts = [orig(np.where(w["R"], w["Yt"], np.nan), np.arange(ll.LEN, dtype=float), ll.NCTX, w["X"] if kind == "weather" else None) for w in V]; base = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        tr = np.concatenate([w["Yt"][:, ll.NCTX:].ravel() for w in V]); r = np.concatenate([w["R"][:, ll.NCTX:].ravel() for w in V]); Y = np.where(r, tr, np.nan); C = int(tile.max()) + 1; blk = np.concatenate([np.repeat(tile, ll.NT) + i * C for i in range(len(V))]); day = np.tile(np.tile(np.arange(ll.NT), n), len(V))
        G = {"cell": None, "scene": blk * ll.NT + day, "block": blk, "all": None}; cal = cl.Calibration(Y, base, G, blk % C, edges=ll.EDGES, min_n=ll.MIN_N, rng=np.random.default_rng(31))
        for a, b in ll.PAIRS:
            Fa, Fb = (np.concatenate([w["F"][m] for w in V]) for m in (a, b)); o_ = cl.compare(Fa, Fb, Y, base, G, cal); T = cl.hidden_term(Fa, Fb, tr, base, cal) / o_["N"]; d = (Fa - tr) ** 2 - (Fb - tr) ** 2
            rows.append({"year": y, "pair": f"{a}|{b}", "T": T, "D0": o_["D0"], "D_true": float(d.mean()), "D_true_used": o_["D0"] + T, "D_clear": float(d[r].mean()), "bound": o_["groups"]["scene"]["bound"], "rho": o_["groups"]["scene"]["rho"]})
    rv = lambda e: np.sign(e["D0"]) != np.sign(e["D_true_used"]); out[f"pooled_{kind}"] = {"rows": rows, "scene_covered": int(sum(abs(e["T"]) <= e["bound"] for e in rows)), "robust": int(sum(e["rho"] >= 1 for e in rows)), "robust_wrong": int(sum(e["rho"] >= 1 and rv(e) for e in rows)), "fill_wrong": int(sum(map(rv, rows))), "clear_wrong": int(sum(np.sign(e["D_clear"]) != np.sign(e["D_true"]) for e in rows))}
    print("pooled", kind, {k: v for k, v in out[f"pooled_{kind}"].items() if k != "rows"})
# 5. rungs by type of pair
for g, key in (("cell", "rho"), ("scene", "rho"), ("scene", "kappa")):
    c = {t: [0, 0] for t in ("similar", "dissimilar")}
    for v in ref["windows"]:
        for q, p in v["pairs"].items():
            if p["groups"][g][key] >= 1:
                t = "similar" if hard(q) else "dissimilar"; c[t][0] += 1; c[t][1] += int(np.sign(p["D0"]) != np.sign(p["D_true_used"]))
    out[f"accepted_{g}_{key}"] = c; print(g, key, c)
Path(sys.argv[4]).write_text(json.dumps(out, indent=1))
