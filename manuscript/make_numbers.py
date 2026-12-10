"""Write numbers.tex, table_audit.tex and table_pairs.tex from the result files. Every number in the paper that is
not a fixed design constant comes from here.

Usage (from paper/):  python3 -I make_numbers.py
"""
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
SEL = HERE / "figscripts" / "sel.npz"

MODELS = ["contextformer_contextformer6M", "simvp_simvp6M", "predrnn_predrnn1M", "convlstm_convlstm1M", "persistence",
          "trend"]
SHORT = {"contextformer_contextformer6M": "CF", "simvp_simvp6M": "SV", "predrnn_predrnn1M": "PR",
         "convlstm_convlstm1M": "CL", "persistence": "PE", "trend": "TR"}
NAME = {"contextformer_contextformer6M": "Contextformer", "simvp_simvp6M": "SimVP", "predrnn_predrnn1M": "PredRNN",
        "convlstm_convlstm1M": "ConvLSTM", "persistence": "Persistence", "trend": "Linear trend"}
NAME_LC = dict(NAME, persistence="persistence", trend="linear trend")
LEARNED = MODELS[:4]
DECISION = MODELS[:5]

out = {}
missing = []


def put(k, v):
    out[k] = v


def load(name):
    f = RES / name
    if not f.exists():
        missing.append(name)
        return None
    return json.loads(f.read_text())


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def f2(x, d=2):
    return f"{x:.{d}f}"


def qfmt(q, d=2):
    if isinstance(q, str):
        return {"<=0.5": "$\\le$0.50", ">0.999": "$>$0.999"}.get(q, q.replace("<=", "$\\le$"))
    return f"{q:.{d}f}"


def mm(t):
    """typographic minus for numbers in text mode"""
    import re
    return re.sub(r"(?<![\\$\w])-(?=\d)", "$-$", t)


def qval(q):
    if isinstance(q, str):
        return 0.5 if q.startswith("<=") else 1.0
    return float(q)


def pair(js, a, b):
    """dMSE of a minus b, with CIs, from a JSON keyed 'x|y' (sorted)."""
    k = f"{a}|{b}" if f"{a}|{b}" in js["Q4_pairs"] else f"{b}|{a}"
    r = js["Q4_pairs"][k]
    sgn = 1.0 if k == f"{a}|{b}" else -1.0
    fl = lambda ci: sorted([sgn * ci[0], sgn * ci[1]])
    return {"naive": sgn * r["dMSE_naive"], "naive_ci": fl(r["dMSE_naive_ci"]), "ipw": sgn * r["dMSE_ipw"],
            "ipw_ci": fl(r["dMSE_ipw_ci"]), "ipw_ci_loc": fl(r["dMSE_ipw_ci_loc_secondary"]), "q": r["breakdown_q"]}


def ci_txt(c, scale=1e3, d=2):
    return f"[{c[0] * scale:.{d}f}, {c[1] * scale:.{d}f}]"


# ------------------------------------------------------------------------------------------- test track
ot = load("stageB_ood-t.json")
q1, q2, q3, q4, q5 = ot["Q1"], ot["Q2"], ot["Q3"], ot["Q4"], ot["Q5"]
put("OtNcubes", f"{ot['n_cubes']:,}".replace(",", "\\,"))
put("OtNloc", str(ot["n_locations"]))
put("OtPclearPct", pct(q1["p_clear_target"], 0))
put("OtPclear", f2(q1["p_clear_target"]))
put("OtHQpixPct", pct(q1["share_pixels_HQ"]))
put("OtHQcubePct", pct(q1["share_cubes_with_HQ_pixel"], 0))
put("OtHQclearPct", pct(q1["p_clear_target_on_HQ_pixels"], 0))
put("OtPcubeMedPct", pct(q1["p_cube_q10_25_50_75_90"][2], 0))
put("OtPcubeTenPct", pct(q1["p_cube_q10_25_50_75_90"][0], 0))
put("OtNpix", f"{q1['n_pixels']:,}".replace(",", "\\,"))
put("OtNpixPerCube", str(int(round(q1["n_pixels"] / ot["n_cubes"]))))
put("OtNcellsM", f"{q1['n_cells'] / 1e6:.1f}")
put("OtAUC", f2(q2["auc_groupcv5"]["cube"]))
put("OtAUCloc", f2(q2["auc_groupcv5"]["location_secondary"]))
put("OtPiLo", f2(q2["pi_q01_05_50_95"][0]))
put("OtPiHi", f2(q2["pi_q01_05_50_95"][3]))
put("OtTrimPct", pct(q2["share_cells_trimmed"]))
put("OtNpairsM", f"{q3['n_pairs'] / 1e6:.1f}")
for L, nm in ((10, "Tree"), (20, "Shrub"), (30, "Grass"), (40, "Crop")):
    put(f"OtVnf{nm}", f"{q3['v95'][str(L)]:.3f}")
    put(f"OtVnn{nm}", f"{q3['v99'][str(L)]:.3f}")
put("OtVnfTenDay", f2(10 * q3["v95"]["all"]))
bw = q3["bound_width_on_missing"]
put("OtWnf", f2(bw["0.95"]["median_width"]))
put("OtWnn", f2(bw["0.99"]["median_width"]))
put("OtInfeasPct", pct(bw["0.95"]["share_infeasible"]))
put("OtInfeasNNPct", pct(bw["0.99"]["share_infeasible"], 2))
put("OtNoNbPct", pct(bw["0.95"]["share_no_neighbour"], 3))
put("OtImpCubes", str(q5["n_cubes"]))
put("OtImpCellsK", f"{q5['n_cells_truth'] / 1e3:.0f}")
put("OtImpFracPct", pct(q5["implanted_frac"], 0))
put("OtCovNN", f"{q5['coverage_post_v0.99']:.3f}")
put("OtCovNF", f"{q5['coverage_post_v0.95']:.3f}")
rn = [q5[m]["relerr_naive"] for m in DECISION]; ri = [q5[m]["relerr_ipw"] for m in DECISION]
put("ImpNaiveMin", pct(min(rn))); put("ImpNaiveMax", pct(max(rn)))
put("ImpIpwMin", pct(min(ri))); put("ImpIpwMax", pct(max(ri)))
put("ImpNaiveMAE", pct(np.mean(np.abs(rn)))); put("ImpIpwMAE", pct(np.mean(np.abs(ri))))
put("ImpAllIn", "all" if all(q5[m][f"mse_full_in_bounds_v{q}"] for m in MODELS for q in (0.95, 0.99)) else "not all")

rel = {m: q4[m]["rel_change_ipw_vs_naive"] for m in MODELS}
for m in MODELS:
    put(f"OtRel{SHORT[m]}", pct(rel[m]))
put("OtRelMin", pct(min(rel[m] for m in LEARNED))); put("OtRelMax", pct(max(rel[m] for m in LEARNED)))
for m in MODELS:
    put(f"OtNaive{SHORT[m]}", f"{q4[m]['rmse_naive']:.3f}")
    put(f"OtIpw{SHORT[m]}", f"{q4[m]['rmse_ipw']:.3f}")
put("OtBndCFlo", f"{q4[MODELS[0]]['allsky_rmse_bounds_v0.95'][0]:.3f}")
put("OtBndCFhi", f"{q4[MODELS[0]]['allsky_rmse_bounds_v0.95'][1]:.3f}")
put("OtBndPElo", f"{q4['persistence']['allsky_rmse_bounds_v0.95'][0]:.3f}")
put("OtBndPEhi", f"{q4['persistence']['allsky_rmse_bounds_v0.95'][1]:.3f}")
ipw_in = all(q4[m]["allsky_rmse_bounds_v0.95"][0] <= q4[m]["rmse_ipw"] <= q4[m]["allsky_rmse_bounds_v0.95"][1] for m in MODELS)
put("OtIpwInBounds", "Each interval contains the weighted estimate" if ipw_in else "Not every interval contains the weighted estimate")
ipw_ci_above = all(q4[m]["rmse_ipw_ci_pi_fixed"][0] > q4[m]["rmse_naive"] for m in DECISION)
assert ipw_ci_above, "text claims IPW CIs lie above the clear-sky value"

ps = pair(ot, "simvp_simvp6M", "predrnn_predrnn1M")      # negative = SimVP better
put("OtSPnaive", "$" + ci_txt(ps["naive_ci"]) + "\\times10^{-3}$")
put("OtSPipw", "$" + ci_txt(ps["ipw_ci"]) + "\\times10^{-3}$")
put("OtSPipwLoc", "$" + ci_txt(ps["ipw_ci_loc"]) + "\\times10^{-3}$")
flips = []
for i, a in enumerate(DECISION):
    for b in DECISION[i + 1:]:
        r = pair(ot, a, b)
        if np.sign(r["naive"]) != np.sign(r["ipw"]):
            flips.append((a, b))
assert not flips, f"order flips under IPW: {flips} (text says none)"
sig_lost = []
for i, a in enumerate(DECISION):
    for b in DECISION[i + 1:]:
        r = pair(ot, a, b)
        nz = r["naive_ci"][0] > 0 or r["naive_ci"][1] < 0
        iz = r["ipw_ci"][0] > 0 or r["ipw_ci"][1] < 0
        if nz and not iz:
            sig_lost.append((a, b))
assert sig_lost == [("simvp_simvp6M", "predrnn_predrnn1M")], sig_lost

qs = {}
for i, a in enumerate(DECISION):
    for b in DECISION[i + 1:]:
        qs[(a, b)] = pair(ot, a, b)["q"]
kmin = min(qs, key=lambda k: qval(qs[k])); kmax = max(qs, key=lambda k: qval(qs[k]))
put("OtQmin", qfmt(qs[kmin])); put("OtQmax", qfmt(qs[kmax]))
put("OtQminPair", f"{NAME[kmin[0]]}--{NAME[kmin[1]]}")
put("OtQmaxPair", f"{NAME[kmax[0]]}--{NAME_LC[kmax[1]]}")
assert all(qval(v) < 0.95 for v in qs.values())
tq = [qval(pair(ot, a, "trend")["q"]) for a in DECISION]
put("OtQtrendMin", f"{min(tq):.3f}")
cp = pair(ot, MODELS[0], "persistence")
put("OtCFPEpct", pct(-cp["naive"] / q4[MODELS[0]]["rmse_naive"] ** 2, 0))   # relative to the better model
put("OtCFPEq", qfmt(cp["q"]))

for m in ("persistence", "convlstm_convlstm1M"):
    put(f"BenchAll{SHORT[m]}", f"{q4[m]['rmse_bench_allveg']:.3f}")
    put(f"BenchHQ{SHORT[m]}", f"{q4[m]['rmse_bench_HQ']:.3f}")

# ------------------------------------------------------------------------------------------- official eval
off = {}
for f in glob.glob(str(RES / "official_eval_ood-t" / "*.json")):
    off[Path(f).stem] = json.loads(Path(f).read_text())["rmse"]
for m in LEARNED:
    put(f"Off{SHORT[m]}", f"{off[m]:.3f}")
put("OffSampleDiff", f"{max(abs(off[m] - q4[m]['rmse_bench_HQ']) for m in LEARNED):.3f}")
assert sorted(LEARNED, key=lambda m: off[m]) == LEARNED, "official order differs from CF<SV<PR<CL"

# ------------------------------------------------------------------------------------------- selection (figure data)
sel = np.load(SEL)
put("OtPqqLow", f2(sel["ood-t_p_qq"][0])); put("OtPqqHigh", f2(sel["ood-t_p_qq"][-1]))
put("OtPdry", f2(sel["ood-t_p_rr"][0])); put("OtPrain", f2(sel["ood-t_p_rr"][-1]))
put("VaPqqLow", f2(sel["val_p_qq"][0])); put("VaPqqHigh", f2(sel["val_p_qq"][-1]))

# ------------------------------------------------------------------------------------------- validation track
va = load("stageB_val.json")
if va is not None:
    put("VaNcubes", str(va["n_cubes"]))
    put("VaPclearPct", pct(va["Q1"]["p_clear_target"], 0))
    put("VaHQpixPct", pct(va["Q1"]["share_pixels_HQ"]))
    put("VaAUC", f2(va["Q2"]["auc_groupcv5"]["cube"]))
    vrel = {m: va["Q4"][m]["rel_change_ipw_vs_naive"] for m in MODELS}
    put("VaRelMin", pct(min(vrel[m] for m in LEARNED))); put("VaRelMax", pct(max(vrel[m] for m in LEARNED)))
    put("VaCovNN", f"{va['Q5']['coverage_post_v0.99']:.3f}")
    vq = {}
    for i, a in enumerate(DECISION):
        for b in DECISION[i + 1:]:
            vq[(a, b)] = pair(va, a, b)["q"]
    kmin = min(vq, key=lambda k: qval(vq[k])); kmax = max(vq, key=lambda k: qval(vq[k]))
    put("VaQmin", qfmt(vq[kmin])); put("VaQmax", qfmt(vq[kmax]))
    put("VaQmaxPair", f"{NAME[kmax[0]]}--{NAME_LC[kmax[1]]}")
    put("VaNbelow", str(sum(qval(v) < 0.95 for v in vq.values())))
    vflips, vlost, vgain = [], [], []
    for i, a in enumerate(DECISION):
        for b in DECISION[i + 1:]:
            r = pair(va, a, b)
            if np.sign(r["naive"]) != np.sign(r["ipw"]):
                vflips.append(f"{NAME_LC[a]}--{NAME_LC[b]}")
            nz = r["naive_ci"][0] > 0 or r["naive_ci"][1] < 0
            iz = r["ipw_ci"][0] > 0 or r["ipw_ci"][1] < 0
            if nz and not iz:
                vlost.append(f"{NAME_LC[a]}--{NAME_LC[b]}")
    vorder_naive = sorted(DECISION, key=lambda m: va["Q4"][m]["rmse_naive"])
    vorder_ipw = sorted(DECISION, key=lambda m: va["Q4"][m]["rmse_ipw"])
    put("VaOrderNaive", ", ".join(NAME_LC[m] for m in vorder_naive))
    put("VaOrderIpw", ", ".join(NAME_LC[m] for m in vorder_ipw))
    put("VaFlips", ", ".join(vflips) if vflips else "none")
    put("VaLost", ", ".join(vlost) if vlost else "none")
    psv = pair(va, "simvp_simvp6M", "predrnn_predrnn1M")
    put("VaSPnaive", "$" + ci_txt(psv["naive_ci"]) + "\\times10^{-3}$")
    put("VaSPipw", "$" + ci_txt(psv["ipw_ci"]) + "\\times10^{-3}$")
    assert all(va["Q4"][m]["rmse_ipw_ci_pi_fixed"][0] > va["Q4"][m]["rmse_naive"] for m in DECISION)
    assert not vflips
    pcs = pair(va, MODELS[0], "simvp_simvp6M")
    put("VaCSnaive", "$" + ci_txt(pcs["naive_ci"]) + "\\times10^{-3}$")
    put("VaQtrendMin", f"{min(qval(pair(va, a, 'trend')['q']) for a in DECISION):.3f}")
    for m in MODELS:
        put(f"VaRel{SHORT[m]}", pct(vrel[m]))
    rel_rank_va = max(LEARNED, key=lambda m: vrel[m])
    put("VaRelTop", NAME[rel_rank_va])

# ------------------------------------------------------------------------------------------- helpers (exploratory)
WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
PAIRS = [(a, b) for i, a in enumerate(DECISION) for b in DECISION[i + 1:]]
PH = "\\textbf{??}"


def pfmt(p, nb):
    """Holm-adjusted bootstrap p; a zero bootstrap p is only known to be below 10 x 2/B after adjustment"""
    return f"$<${20 / nb:.2f}" if p == 0 else f"{p:.3f}"


def q_of(js, a, b):
    return pair(js, a, b)["q"]


# ------------------------------------------------------------------------------------------- explore (E1-E3, test)
ex = load("explore_ood-t.json")
e1p = {}
if ex is not None:
    e3 = ex.get("E3")
    if e3:
        put("StrictCovNN", f"{e3['coverage_v0.99']:.3f}")
        put("StrictCovNF", f"{e3['coverage_v0.95']:.3f}")
    e1 = ex.get("E1", {})
    if e1.get("rmse_bounds"):
        # chain bound only ever lowers an upper end (intersection with the cellwise bound); report that change
        gap = max(r[f"outer_v{q}"][1] - r[f"sharp_v{q}"][1] for m, r in e1["rmse_bounds"].items()
                  if m in DECISION for q in ("0.95", "0.99"))
        assert all(r[f"sharp_v{q}"][0] >= r[f"outer_v{q}"][0] - 1e-9 and r[f"sharp_v{q}"][1] <= r[f"outer_v{q}"][1] + 1e-9
                   for r in e1["rmse_bounds"].values() for q in ("0.95", "0.99"))
        put("SharpGapMax", f"{gap:.3f}")
    if len(e1.get("pairs", {})) == 10:
        e1p = e1["pairs"]
        qg = max(qval(r["q_star_sharp"]) - qval(r["q_star_outer"]) for r in e1p.values())
        assert all(qval(r["q_star_sharp"]) >= qval(r["q_star_outer"]) - 1e-9 for r in e1p.values())
        put("SharpQgap", f"{qg:.3f}")

# ------------------------------------------------------------------------------------------- robustness (R0-R8)
rbs = {"Ot": load("robust_ood-t.json"), "Va": load("robust_val.json")}
stb = {"Ot": ot, "Va": va}


def rob_macros(pre, rb, js):
    r1 = rb["R1"]
    nb = rb["nboot"]
    put("Nboot", f"{nb:,}".replace(",", "\\,"))
    for m in MODELS:   # the exploratory refit must reproduce the planned point estimates
        assert abs(np.sqrt(r1["models"][m]["mse_obs"]) - js["Q4"][m]["rmse_naive"]) < 5e-4, m
        d = abs(r1["models"][m]["rel_rmse"] - js["Q4"][m]["rel_change_ipw_vs_naive"])
        assert d < 2e-3, (pre, m, d)
    dm = {m: 1e3 * r1["models"][m]["dmse"] for m in DECISION}
    assert max(dm, key=dm.get) == "persistence", dm
    put(f"{pre}DmsePE", f"{dm['persistence']:.2f}")
    put(f"{pre}DmseMinLearned", f"{min(dm[m] for m in LEARNED):.2f}")
    put(f"{pre}DmseMaxLearned", f"{max(dm[m] for m in LEARNED):.2f}")
    pr = r1["pairs"]
    widen = [k for k in pr if abs(pr[k]["d_ipw"]) > abs(pr[k]["d_naive"])]
    put(f"{pre}Nwiden", WORDS[len(widen)])
    narrow = [k for k in pr if k not in widen]
    print(pre, "narrowing pairs:", narrow)
    sgn = lambda p: sum(1 for k in pr if pr[k][p] < 0.05)
    put(f"{pre}NsigNaiveHolm", WORDS[sgn("p_naive_holm")])
    put(f"{pre}NsigIpwHolm", WORDS[sgn("p_ipw_holm")])
    sp = pr["simvp_simvp6M|predrnn_predrnn1M"]
    # same refitted bootstrap as table_ipw.tex (overrides the stage-B intervals set above)
    put(f"{pre}SPnaive", "$" + ci_txt(sp["d_naive_ci"]) + "\\times10^{-3}$")
    put(f"{pre}SPipw", "$" + ci_txt(sp["d_ipw_ci_refit"]) + "\\times10^{-3}$")
    assert (sp["d_naive_ci"][1] < 0) and (sp["d_ipw_ci_refit"][1] > 0), "text: SV-PR clear-sky CI excludes zero, IPW CI does not"
    put(f"{pre}SPchange", f"${1e3 * sp['change']:.2f}$ " + "$" + ci_txt(sp["change_ci"]) + "\\times10^{-3}$")
    # R2-R3, R8
    r2 = rb.get("R2")
    if r2:
        put(f"{pre}QqMissPct", pct(r2["flags_per_variable"]["share_cells_qq_missing"]))
        put(f"{pre}AUCcellW", f2(r2["cell_auc_groupcv5"]["weather"]))
        put(f"{pre}AUCcellWN", f2(r2["cell_auc_groupcv5"]["weather_neighbours_forecast"]))
        put(f"{pre}NcellSubM", f"{min(js['Q1']['n_cells'], 3_000_000) / 1e6:.1f}")
        fl = [r2["flags_per_variable"]["rel_rmse"][m] for m in LEARNED]
        nbr = [r2["ipw_weather_neighbours"][m]["rel_rmse"] for m in LEARNED]
        put(f"{pre}RelFlagMin", pct(min(fl))); put(f"{pre}RelFlagMax", pct(max(fl)))
        put(f"{pre}RelNbMin", pct(min(nbr))); put(f"{pre}RelNbMax", pct(max(nbr)))
    r3 = rb.get("R3")
    if r3:
        ii = [r3["models"][m]["rel_rmse"] for m in LEARNED]
        put(f"{pre}RelInterpMin", pct(min(ii))); put(f"{pre}RelInterpMax", pct(max(ii)))
        # Definition 2 relies on the interpolated order being the clear-sky order for every pair
        bad = [k for k in r3["pairs"] if np.sign(r3["pairs"][k]["d"]) != np.sign(pr[k]["d_naive"])]
        assert not bad, f"interpolated order differs from clear-sky order: {bad}"
    r8 = rb.get("R8")
    if r8:
        put(f"{pre}HalfKeptPct", pct(r8["share_clear_cells_kept"], 0))
        hh = [r8[m]["rel_rmse_vs_full_naive"] for m in LEARNED]
        put(f"{pre}RelHalfMin", pct(min(hh))); put(f"{pre}RelHalfMax", pct(max(hh)))
    r0 = rb.get("R0")
    if r0:
        put(f"{pre}ViolNF", pct(r0["share_pixels_with_clear_pair_faster_than_v0.95"], 0))
        put(f"{pre}ViolNN", pct(r0["share_pixels_with_clear_pair_faster_than_v0.99"], 0))
    r4 = rb.get("R4")
    if r4:
        put(f"{pre}EnvQgapMax", f"{max(qval(r['q_env']) - qval(r['q_cell']) for r in r4['pairs'].values()):.3f}")
        assert all(qval(r["q_env"]) >= qval(r["q_cell"]) - 1e-9 for r in r4["pairs"].values())
        put(f"{pre}EnvRmseGap", f"{max(r4['rmse_upper'][f'{m}|0.95']['outer'] - r4['rmse_upper'][f'{m}|0.95']['inner'] for m in DECISION):.3f}")
        for k, r in r4["pairs"].items():   # bisection grid of robust.py vs analyze.py: must agree on q_cell
            a, b = k.split("|")
            assert abs(qval(r["q_cell"]) - qval(q_of(js, a, b))) < 0.006, (pre, k, r["q_cell"], q_of(js, a, b))
    r6 = rb.get("R6")
    if r6:
        put(f"{pre}ModWidth", f2(r6["median_width_0.95"]))
        mq = [r6["pairs"][f"{a}|{b}"] for a, b in PAIRS]
        put(f"{pre}ModQmin", qfmt(min(mq, key=qval))); put(f"{pre}ModQmax", qfmt(max(mq, key=qval)))
    r7 = rb.get("R7")
    if r7 and pre == "Ot":
        mn = r7["mnar_prereg"]
        assert abs(mn["cov_v0.99"] - js["Q5"]["coverage_post_v0.99"]) < 0.005, (mn["cov_v0.99"], js["Q5"]["coverage_post_v0.99"])
        put("ImpMcarCovNN", f"{r7['mcar']['cov_v0.99']:.3f}")
        put("ImpAbsCovNN", f"{r7['abs_dy']['cov_v0.99']:.3f}")
        put("ImpRunMean", f"{mn['mean_run_len']:.1f}")
        put("ImpCovRunOneNN", f"{mn['cov_v0.99_by_run']['1']:.3f}")
        put("ImpCovRunThreeNN", f"{mn['cov_v0.99_by_run']['3+']:.3f}")
        it = [mn[m]["relerr_interp"] for m in DECISION]
        put("ImpInterpMin", pct(min(it))); put("ImpInterpMax", pct(max(it)))
        put("RealRunMean", f"{r7['real_runs']['mean_run_len_cells']:.1f}")
        put("RealRunThreePct", pct(r7["real_runs"]["share_cells_in_run_3plus"], 0))
    r5 = rb.get("R5")
    if r5 and pre == "Ot":
        for s, b in zip("abcd", ("0.02", "0.05", "0.1", "0.2")):
            put(f"PcB{s}", b if len(b) > 3 else b + "0" if b == "0.1" or b == "0.2" else b)
            put(f"PcR{s}", pct(r5[b]["d_naive_rel_to_cf_mse"], 0))
            put(f"PcQ{s}", qfmt(r5[b]["q_cell"]))
        put("PcBmid", "0.05"); put("PcQmid", qfmt(r5["0.05"]["q_cell"]))
        assert qval(r5["0.05"]["q_cell"]) < 0.95, "abstract: the 0.05 control also breaks down below the 95th pct"
        cpq = qval(q_of(js, MODELS[0], "persistence"))
        bks = [b_ for b_ in r5 if b_ != "shift_sign"]
        nearest = min(bks, key=lambda b: abs(qval(r5[b]["q_cell"]) - cpq))
        put("OtCFPEnearB", nearest)
        # smallest relative clear-sky MSE gap of a constant shift whose order survives v(0.95): interpolate in log gap
        bs = sorted(bks, key=float)
        gx = np.array([r5[b_]["d_naive_rel_to_cf_mse"] for b_ in bs]); gy = np.array([qval(r5[b_]["q_cell"]) for b_ in bs])
        k = np.flatnonzero(gy >= 0.95)
        if len(k) and k[0] > 0:
            i0 = k[0] - 1
            lx = np.interp(0.95, [gy[i0], gy[k[0]]], np.log([gx[i0], gx[k[0]]]))
            put("PcGapNF", pct(float(np.exp(lx)), 0))
        else:
            put("PcGapNF", ("$>$" + pct(gx[-1], 0)) if not len(k) else ("$<$" + pct(gx[0], 0)))
    return r1


R1s = {}
for pre, rb in rbs.items():
    if rb is not None and stb[pre] is not None:
        R1s[pre] = rob_macros(pre, rb, stb[pre])
if R1s:
    allpos = all(r["models"][m]["rel_rmse_ci"][0] > 0 for r in R1s.values() for m in MODELS)
    ciz = [(p_, m) for p_ in R1s for m in MODELS if R1s[p_]["models"][m]["rel_rmse_ci"][0] <= 0]
    assert ciz == [("Ot", "trend")], ("text: only the linear trend on the test track has an interval that includes zero", ciz)
    put("OtRelCIall", ("exclude zero for every forecast on " + ("both tracks" if len(R1s) == 2 else "the test track"))
        if allpos else "do not all exclude zero")
    if "Ot" in R1s:
        pr = R1s["Ot"]["pairs"]
        for k in ("contextformer_contextformer6M|predrnn_predrnn1M", "simvp_simvp6M|predrnn_predrnn1M"):
            assert abs(pr[k]["d_ipw"]) < abs(pr[k]["d_naive"]), f"text: gap of PredRNN to the leaders narrows ({k})"
if va is not None:
    put("VaCovNF", f"{va['Q5']['coverage_post_v0.95']:.3f}")
    put("VaNmedian", WORDS[sum(qval(q_of(va, a, b)) <= 0.5 for a, b in PAIRS)])

# ------------------------------------------------------------------------------------------- coordination ladder
LEV = ["cell", "scene", "minicube"]
lads = {"Ot": load("ladder_ood-t.json"), "Va": load("ladder_val.json")}


def lad_ratio(ld, k, g):
    """tipping shift / calibrated size at q = 0.95 (cell, scene, minicube) or the bootstrap upper limit (class, global)"""
    r = ld["pairs"][k]; c = ld["calibration"]
    den = c[f"{g}_c"]["0.95"] if g in LEV else c[f"{g}_upper"]
    return r["delta_star"][g] / den


for pre, ld in lads.items():
    if ld is None:
        continue
    cal = ld["calibration"]
    rob = {g: [k for k in ld["pairs"] if ld["pairs"][k][f"q_star_{g}"] >= 0.95] for g in LEV}
    rob["class"] = [k for k in ld["pairs"] if ld["pairs"][k]["robust_class"]]
    rob["global"] = [k for k in ld["pairs"] if ld["pairs"][k]["robust_global"]]
    for g, nm in (("cell", "Cell"), ("scene", "Scene"), ("minicube", "Cube"), ("class", "Class"), ("global", "Global")):
        put(f"{pre}LadNrob{nm}", WORDS[len(rob[g])])
        put(f"{pre}LadNrob{nm}Num", str(len(rob[g])))
    pname = lambda k: f"{NAME[k.split('|')[0]]}--{NAME_LC[k.split('|')[1]]}"
    # text: no order among the four learned models is robust at the scene box rung (Discussion, Conclusions)
    put(f"{pre}LadNrobSceneLearned", WORDS[sum(1 for k in rob["scene"] if "persistence" not in k)])
    assert not [k for k in rob["scene"] if "persistence" not in k], (pre, "a learned pair is robust at scene level: fix the text")
    put(f"{pre}LadNonRobScene", ", ".join(pname(k) for k in ld["pairs"] if k not in rob["scene"]) or "none")
    put(f"{pre}LadRobScene", ", ".join(pname(k) for k in rob["scene"]) or "none")
    put(f"{pre}LadNonRobCube", ", ".join(pname(k) for k in ld["pairs"] if k not in rob["minicube"]) or "none")
    put(f"{pre}LadCellMed", f"{cal['cell_c']['0.5']:.3f}")
    kmin = min(ld["pairs"], key=lambda k: ld["pairs"][k]["delta_star"]["global"])
    put(f"{pre}LadGlobDminPair", pname(kmin))
    kcls = min(ld["pairs"], key=lambda k: ld["pairs"][k]["delta_star"]["class"])
    put(f"{pre}LadClassDmin", f"{ld['pairs'][kcls]['delta_star']['class']:.3f}"); put(f"{pre}LadClassDminPair", pname(kcls))
    for g, nm in (("cell", "Cell"), ("scene", "Scene"), ("minicube", "Cube")):
        put(f"{pre}LadC{nm}", f"{cal[f'{g}_c']['0.95']:.3f}")
        qq_ = [ld["pairs"][k][f"q_star_{g}"] for k in ld["pairs"]]
        put(f"{pre}LadQ{nm}Min", f2(min(qq_))); put(f"{pre}LadQ{nm}Max", f2(max(qq_)))
        put(f"{pre}LadN{nm}", f"{cal[f'{g}_n']:,}".replace(",", "\\,"))
    put(f"{pre}LadGlobMean", f"{cal['global_mean']:.4f}"); put(f"{pre}LadGlobUp", f"{cal['global_upper']:.4f}")
    put(f"{pre}LadClassUp", f"{cal['class_upper']:.4f}")
    put(f"{pre}LadGapClear", f"{cal['median_gap_clear_loo']:.0f}"); put(f"{pre}LadGapHidden", f"{cal['median_gap_hidden']:.0f}")
    ds = [ld["pairs"][k]["delta_star"]["global"] for k in ld["pairs"]]
    put(f"{pre}LadGlobDmin", f"{min(ds):.3f}")
    put(f"{pre}LadOutsideMax", pct(max(ld["pairs"][k]["global_share_outside_pm1"] for k in ld["pairs"])))
    # every rung is at least as permissive as the coarser ones (Proposition 4)
    for k, r in ld["pairs"].items():
        d = r["delta_star"]
        assert d["cell"] <= d["scene"] + 1e-12 <= d["minicube"] + 2e-12 and d["minicube"] <= d["global"] + 1e-9 and d["class"] <= d["global"] + 1e-9, (pre, k, d)
    # D0 sign must equal the clear-sky sign (interpolated order = clear-sky order)
    js = stb[pre]
    for k, r in ld["pairs"].items():
        a, b = k.split("|")
        assert np.sign(r["D0"]) == np.sign(pair(js, a, b)["naive"]), (pre, k)
    if "implant" in ld:
        im = ld["implant"]
        for g, nm in (("cell", "Cell"), ("scene", "Scene"), ("minicube", "Cube")):
            put(f"ImpLad{nm}Cov", f"{im[f'{g}_cov_0.95']:.3f}")
            put(f"ImpLad{nm}CovNF", f"{im[f'{g}_cov_0.9']:.3f}")
            put(f"ImpLad{nm}N", str(im[f"{g}_n_groups"]))
        put("ImpLadGlobDev", f"{im['global_dev']:.4f}"); put("ImpLadGlobUp", f"{im['global_upper']:.4f}")
        put("ImpLadClassDevMax", f"{max(abs(v) for v in im['class_dev'].values()):.4f}"); put("ImpLadClassUp", f"{im['class_upper']:.4f}")
        put("ImpLadGlobRatio", f"{abs(im['global_dev']) / im['global_upper']:.0f}")
        put("ImpLadDminRatio", f"{min(ld['pairs'][k]['delta_star']['global'] for k in ld['pairs']) / abs(im['global_dev']):.1f}")
        assert min(ld["pairs"][k]["delta_star"]["global"] for k in ld["pairs"]) > abs(im["global_dev"]), "text: every global tipping shift exceeds the implant's"
        put("ImpLadAdequate", "adequate" if min(im["scene_cov_0.95"], im["minicube_cov_0.95"]) >= 0.90 else "not adequate")
    # identification ambiguity versus sampling uncertainty (cellwise speed bound at v(0.95), robust.py R4)
    rb = rbs.get(pre)
    if rb is not None and "R4" in rb:
        amb, sam, amb_s = [], [], []
        for a, b in PAIRS:
            k = f"{a}|{b}"
            o = rb["R4"]["pairs"][k]["v95_outer"]; ci = rb["R1"]["pairs"][k]["d_naive_ci"]
            amb.append((o[1] - o[0]) / 2); sam.append((ci[1] - ci[0]) / 2)
            amb_s.append(ld["pairs"][k]["halfwidth_scene_q95"])
        rr = np.array(amb) / np.array(sam); rs = np.array(amb_s) / np.array(sam)
        put(f"{pre}AmbRatioMin", f"{rr.min():.0f}"); put(f"{pre}AmbRatioMax", f"{rr.max():.0f}")
        put(f"{pre}AmbSceneRatioMin", f"{rs.min():.1f}"); put(f"{pre}AmbSceneRatioMax", f"{rs.max():.1f}")

# ------------------------------------------------------------------------------------------- distribution-matched rung (Addendum 5, post hoc)
rars = {"Ot": load("rearrange_ood-t.json"), "Va": load("rearrange_val.json")}
RUNGS = [("box_cell", "box, cell"), ("box_scene", "box, scene"), ("dm_scene", "matched, scene"),
         ("box_minicube", "box, minicube"), ("dm_minicube", "matched, minicube"), ("class", "class"), ("global", "global")]
for pre, ra in rars.items():
    if ra is None:
        continue
    ld = lads[pre]
    for g, nm in (("scene", "Scene"), ("minicube", "Cube")):
        ks = [ra["pairs"][k][f"kappa_dm_{g}"] for k in ra["pairs"]]
        put(f"{pre}DmNrob{nm}", WORDS[sum(x >= 1 for x in ks)])
        put(f"{pre}DmNrob{nm}Num", str(sum(x >= 1 for x in ks)))
        put(f"{pre}DmK{nm}Min", f2(min(ks))); put(f"{pre}DmK{nm}Max", f2(max(ks)))
        put(f"{pre}DmRob{nm}", ", ".join(f"{NAME[k.split('|')[0]]}--{NAME_LC[k.split('|')[1]]}" for k in ra["pairs"] if ra["pairs"][k][f"kappa_dm_{g}"] >= 1) or "none")
        put(f"{pre}DmMean{nm}", f"{ra[f'matched_sizes_{g}']['mean']:.3f}")
        put(f"{pre}DmNgroups{nm}", f"{ra[f'matched_sizes_{g}']['n']:,}".replace(",", "\\,"))
        # same calibration as the ladder run, and the box rung reproduces its q* >= 0.95 verdict
        assert abs(ra["calibration_check"][f"{g}_c95"] - ld["calibration"][f"{g}_c"]["0.95"]) < 1e-12, (pre, g)
        for k in ra["pairs"]:
            assert abs(ra["pairs"][k]["D0"] - ld["pairs"][k]["D0"]) < 1e-12, (pre, k)
    put(f"{pre}DmKCFCL", f2(ra["pairs"]["contextformer_contextformer6M|convlstm_convlstm1M"]["kappa_dm_scene"]))
    if "implant" in ra:
        im = ra["implant"]; sm = im["summary"]
        # text: the implant reversed no order; every T lies inside the cell, scene and minicube bounds
        assert im["orders_reversed_by_implant"] == 0 and all(sm[k_]["covered"] == 10 for k_ in ("box_cell", "box_scene", "dm_scene", "box_minicube", "dm_minicube"))
        for key, _ in RUNGS:
            nm = "".join(w.capitalize() for w in key.split("_"))
            put(f"ImpRung{nm}Cov", str(sm[key]["covered"])); put(f"ImpRung{nm}Rob", str(sm[key]["claims_robust"]))
            put(f"ImpRung{nm}False", str(sm[key]["false_robust"])); put(f"ImpRung{nm}MaxRatio", f2(sm[key]["max_ratio"]) if sm[key]["max_ratio"] < 10 else f"{sm[key]['max_ratio']:.0f}")
        put("ImpRungReversed", WORDS[im["orders_reversed_by_implant"]])
        put("ImpRungNscene", f"{im['n_scene_groups']:,}".replace(",", "\\,")); put("ImpRungNcube", str(im["n_minicube_groups"]))
        assert im["n_implanted_used"] == lads["Ot"]["implant"]["n_implanted_used"], "rearrange and ladder implants differ"

if all(v is not None for v in rars.values()):
    lrn = [k for k in rars["Ot"]["pairs"] if "persistence" not in k]
    both = [k for k in lrn if all(rars[p_]["pairs"][k]["kappa_dm_scene"] >= 1 for p_ in rars)]
    assert not both, ("text: no learned pair passes the matched scene rung on both tracks", both)
    gd = abs(lads["Ot"]["implant"]["global_dev"])
    assert all(min(v["delta_star"]["global"] for v in lads[p_]["pairs"].values()) > gd for p_ in lads), "text: all orders survive an implant-sized common shift on both tracks"
    cd = max(abs(v) for v in lads["Ot"]["implant"]["class_dev"].values())
    assert min(v["delta_star"]["class"] for v in lads["Ot"]["pairs"].values()) > cd
    assert sum(v["delta_star"]["class"] <= cd for v in lads["Va"]["pairs"].values()) == 1, "text: one validation order fails an implant-sized class shift"

# ------------------------------------------------------------------------------------------- ladder: sampling uncertainty, persistent clouds (Addendum 6)
cis = {"Ot": load("ladder_ci_ood-t.json"), "Va": load("ladder_ci_val.json")}


def ci2(d):
    return f"{d['full']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"


gdev = abs(lads["Ot"]["implant"]["global_dev"])
for pre, c in cis.items():
    P_ = c["pairs"]; ra = rars[pre]["pairs"]; ld = lads[pre]
    for k, r in P_.items():
        assert abs(r["kappa_scene"]["full"] - ra[k]["kappa_dm_scene"]) < 0.01 * max(1, ra[k]["kappa_dm_scene"]), (pre, k)
        assert abs(r["delta_global"]["full"] - ld["pairs"][k]["delta_star"]["global"]) < 1e-9 * max(1, r["delta_global"]["full"]), (pre, k)
    yes = [k for k in P_ if P_[k]["rho_scene"]["ci"][0] >= 1]; no = [k for k in P_ if P_[k]["rho_scene"]["ci"][1] < 1]
    und = [k for k in P_ if k not in yes and k not in no]
    nm_ = lambda k: f"{NAME[k.split('|')[0]]}--{NAME_LC[k.split('|')[1]]}"
    put(f"{pre}CiSceneYes", WORDS[len(yes)]); put(f"{pre}CiSceneNo", WORDS[len(no)]); put(f"{pre}CiSceneUnd", WORDS[len(und)])
    put(f"{pre}CiSceneUndList", ", ".join(map(nm_, und)) or "none"); put(f"{pre}CiSceneYesList", ", ".join(map(nm_, yes)))
    put(f"{pre}CiLearnNo", WORDS[sum("persistence" not in k for k in no)])
    put(f"{pre}CiKappaYes", WORDS[sum(P_[k]["kappa_scene"]["ci"][0] >= 1 for k in P_)])
    put(f"{pre}CiGlobYes", WORDS[sum(P_[k]["delta_global"]["ci"][0] > gdev for k in P_)])
    put(f"{pre}OutCell", pct(c["range_share_outside"]["cell"])); put(f"{pre}OutScene", pct(c["range_share_outside"]["scene"]))
    js = stb[pre]
    wid = []
    for a, b in PAIRS:
        q_ = pair(js, a, b); wid.append((q_["ipw_ci_loc"][1] - q_["ipw_ci_loc"][0]) / (q_["ipw_ci"][1] - q_["ipw_ci"][0]))
        assert (q_["ipw_ci_loc"][0] * q_["ipw_ci_loc"][1] > 0) == (q_["ipw_ci"][0] * q_["ipw_ci"][1] > 0), "text: location resampling changes no zero-exclusion"
    put(f"{pre}LocWidMin", f"{min(wid):.1f}"); put(f"{pre}LocWidMax", f"{max(wid):.1f}")
    rl = []
    for a, b in PAIRS:
        o = rbs[pre]["R4"]["pairs"][f"{a}|{b}"]["v95_outer"]; n_ = P_[f"{a}|{b}"]["naive_loc_ci"]; rl.append((o[1] - o[0]) / (n_[1] - n_[0]))
    put(f"{pre}AmbLocMin", f"{min(rl):.0f}"); put(f"{pre}AmbLocMax", f"{max(rl):.0f}")
# text: no learned pair is robust at the scene level once sampling is counted, on either track, under either rung
assert all(not (v[g]["ci"][0] >= 1) for c in cis.values() for k, v in c["pairs"].items() if "persistence" not in k for g in ("rho_scene", "kappa_scene"))
kcl = "contextformer_contextformer6M|convlstm_convlstm1M"
put("OtCiKCFCL", ci2(cis["Ot"]["pairs"][kcl]["kappa_scene"]))
pst = cis["Ot"]["persistent"]
tot = {L: sum(d["reversed"] for d in pst[L]["draws"]) for L in pst}
assert tot["4"] == 0 and tot["8"] == 0, tot
assert {x[0] for L in pst for d in pst[L]["draws"] for x in d["reversed_pairs"]} == {"convlstm_convlstm1M|persistence"}, "text: one pair only"
put("PstRev", WORDS[int(sum(tot.values()))]); put("PstRevCap", WORDS[int(sum(tot.values()))].capitalize()); put("PstDrawsRev", WORDS[sum(d["reversed"] > 0 for d in pst["12"]["draws"])])
for g in ("box_cell", "box_scene", "dm_scene", "box_minicube", "dm_minicube"):
    assert sum(pst[L]["mean"]["false_robust"][g] for L in pst) == 0, g
assert all(sum(pst[L]["mean"]["false_robust"][g] for L in pst) == sum(tot.values()) for g in ("class", "global")), "text: class and global called every reversed order robust"
assert all(pst[L]["mean"]["covered"][g] == 10 for L in pst for g in ("box_cell", "box_scene", "dm_scene", "box_minicube"))
put("PstCovNNMin", f"{min(pst[L]['mean']['cov_v0.99'] for L in pst):.3f}"); put("PstCovNFMin", f"{min(pst[L]['mean']['cov_v0.95'] for L in pst):.3f}")
put("PstSceneMin", f"{min(pst[L]['mean']['scene_cov'] for L in pst):.3f}"); put("PstCubeMin", f"{min(pst[L]['mean']['minicube_cov'] for L in pst):.3f}")
put("PstSceneCa", f"{pst['4']['mean']['scene_c95']:.3f}"); put("PstSceneCc", f"{pst['12']['mean']['scene_c95']:.3f}")
put("PstMaxScene", f2(max(pst[L]["mean"]["max_ratio"]["box_scene"] for L in pst))); put("PstMaxDmScene", f2(max(pst[L]["mean"]["max_ratio"]["dm_scene"] for L in pst)))

sm = rars["Ot"]["implant"]["summary"]
rat = lambda x: f"{x:.2f}" if x < 10 else f"{x:.0f}"
ti = ["\\footnotesize", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccccc}", "\\toprule",
      " & \\multicolumn{2}{c}{Value-dependent} & \\multicolumn{3}{c}{Persistent} \\\\",
      "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
      "Rung & within & max ratio & within & max ratio & missed \\\\", "\\midrule"]
for key, lab in RUNGS:
    cov = int(round(sum(d["covered"][key] for L in pst for d in pst[L]["draws"])))
    ti.append(f"{lab.capitalize()} & {sm[key]['covered']}/10 & {rat(sm[key]['max_ratio'])} & {cov}/150 & "
              f"{rat(max(pst[L]['mean']['max_ratio'][key] for L in pst))} & {sum(pst[L]['mean']['false_robust'][key] for L in pst)}/{int(sum(tot.values()))} \\\\")
ti += ["\\bottomrule", "\\end{tabular*}"]
(HERE / "table_ladimp.tex").write_text("\n".join(ti) + "\n")

ld = lads["Ot"]; c = ld["calibration"]
tl = ["\\scriptsize\\setlength{\\tabcolsep}{2pt}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lrccccccc}", "\\toprule",
      " & & \\multicolumn{6}{c}{Test track} & Validation \\\\", "\\cmidrule(lr){3-8}\\cmidrule(lr){9-9}",
      " & & \\multicolumn{3}{c}{$q^*_{\\mathcal G}$} & $\\rho_{\\mathcal G}$ & $\\kappa^*_{\\mathcal G}$ & $\\delta^*_{\\mathcal G}$ & $\\rho_{\\mathcal G}$ \\\\",
      "\\cmidrule(lr){3-5}\\cmidrule(lr){6-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-8}\\cmidrule(lr){9-9}",
      "Pair & $D^0$ & cell & scene & cube & scene & scene & all & scene \\\\", "\\midrule"]
for a, b in PAIRS:
    k = f"{a}|{b}"; r = ld["pairs"][k]; x = cis["Ot"]["pairs"][k]; y = cis["Va"]["pairs"][k]
    assert abs(r["delta_star"]["class"] - r["delta_star"]["global"]) < 1e-12, "caption: class and global coincide on the test track"
    tl.append(mm(f"{SHORT[a]}--{SHORT[b]} & {1e3 * r['D0']:.2f} & {r['q_star_cell']:.3f} & {r['q_star_scene']:.3f} & {r['q_star_minicube']:.3f} & "
                 f"{ci2(x['rho_scene'])} & {ci2(x['kappa_scene'])} & {r['delta_star']['global']:.3f} & {ci2(y['rho_scene'])} \\\\"))
tl += ["\\midrule", f"$c_{{\\mathcal G}}$ & & {c['cell_c']['0.95']:.3f} & {c['scene_c']['0.95']:.3f} & {c['minicube_c']['0.95']:.3f} & & & "
       f"{c['global_upper']:.4f} & {lads['Va']['calibration']['scene_c']['0.95']:.3f} \\\\", "\\bottomrule", "\\end{tabular*}"]
(HERE / "table_ladder.tex").write_text("\n".join(tl) + "\n")

# ------------------------------------------------------------------------------------------- seeds
seeds = [load(f"stageB_ood-t_s{s}.json") for s in (97, 27)]
if all(s is not None for s in seeds):
    rels, qss = [], []
    for s in seeds:
        rels += [s["Q4"][m]["rel_change_ipw_vs_naive"] for m in LEARNED]
        for a, b in PAIRS:
            qss.append(qval(q_of(s, a, b)))
    put("SeedRelMin", pct(min(rels))); put("SeedRelMax", pct(max(rels)))
    put("SeedQmin", "$\\le$0.50" if min(qss) <= 0.5 else f2(min(qss))); put("SeedQmax", f2(max(qss)))
    put("SeedNpairs", WORDS[len(qss) // len(seeds)])

# ------------------------------------------------------------------------------------------- tables
def audit_rows(js, r1):
    rows = []
    for m in MODELS:
        r = js["Q4"][m]
        b5, b9 = r["allsky_rmse_bounds_v0.95"], r["allsky_rmse_bounds_v0.99"]
        if r1 is not None:
            c = np.sqrt(r1["models"][m]["mse_ipw_ci_refit"]); dc = 100 * np.array(r1["models"][m]["rel_rmse_ci"])
            ipw = f"{r['rmse_ipw']:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
            dl = f"{100 * r['rel_change_ipw_vs_naive']:.1f} [{dc[0]:.1f}, {dc[1]:.1f}]"
        else:
            ipw, dl = f"{r['rmse_ipw']:.3f} {PH}", f"{100 * r['rel_change_ipw_vs_naive']:.1f} {PH}"
        rows.append(mm(f"{NAME[m]} & {r['rmse_bench_HQ']:.3f} & {r['rmse_naive']:.3f} & {ipw} & {dl} & "
                       f"[{b5[0]:.3f}, {b5[1]:.3f}] & [{b9[0]:.3f}, {b9[1]:.3f}] \\\\"))
    return rows


tab = ["\\footnotesize\\setlength{\\tabcolsep}{2pt}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccccc}", "\\toprule",
       "Model & Bench. & Clear-sky & IPW [95\\% CI] & $\\Delta$\\% [95\\% CI] & Bound $v(0.95)$ & Bound $v(0.99)$ \\\\",
       "\\midrule", "\\multicolumn{7}{l}{\\emph{Test track (ood-t, 2021--2022)}} \\\\"]
tab += audit_rows(ot, R1s.get("Ot"))
if va is not None:
    tab += ["\\midrule", "\\multicolumn{7}{l}{\\emph{Validation track (val, 2020)}} \\\\"] + audit_rows(va, R1s.get("Va"))
tab += ["\\bottomrule", "\\end{tabular*}"]
(HERE / "table_audit.tex").write_text("\n".join(tab) + "\n")


def ci3(x, c):
    return f"{1e3 * x:.2f} [{1e3 * c[0]:.2f}, {1e3 * c[1]:.2f}]"


ti = ["\\footnotesize\\setlength{\\tabcolsep}{2pt}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccc}", "\\toprule",
      "Pair & Clear-sky & IPW & Change & $p_{\\mathrm H}$ clear / IPW \\\\", "\\midrule"]
for pre, lab in (("Ot", "Test track (ood-t, 2021--2022)"), ("Va", "Validation track (val, 2020)")):
    ti.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{lab}}}}} \\\\")
    r1 = R1s.get(pre)
    for a, b in PAIRS:
        nm = f"{SHORT[a]}--{SHORT[b]}"
        if r1 is None:
            ti.append(f"{nm} & {PH} & {PH} & {PH} & {PH} \\\\"); continue
        r = r1["pairs"][f"{a}|{b}"]; nb = rbs[pre]["nboot"]
        ti.append(mm(f"{nm} & {ci3(r['d_naive'], r['d_naive_ci'])} & {ci3(r['d_ipw'], r['d_ipw_ci_refit'])} & "
                     f"{ci3(r['change'], r['change_ci'])} & {pfmt(r['p_naive_holm'], nb)} / {pfmt(r['p_ipw_holm'], nb)} \\\\"))
    if pre == "Ot":
        ti.append("\\midrule")
ti += ["\\bottomrule", "\\end{tabular*}"]
(HERE / "table_ipw.tex").write_text("\n".join(ti) + "\n")

tq = ["\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccccc}", "\\toprule",
      " & \\multicolumn{4}{c}{Test track} & \\multicolumn{2}{c}{Validation track} \\\\",
      "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
      "Pair & Cellwise & Envelope & Chain (subsample) & Gap-dependent & Cellwise & Envelope \\\\", "\\midrule"]
for a, b in PAIRS:
    k = f"{a}|{b}"
    ek = k if k in e1p else f"{b}|{a}"                 # explore.py stores pairs in sorted order; q* is symmetric in the pair
    ch = f"{qfmt(e1p[ek]['q_star_outer'], 3)} / {qfmt(e1p[ek]['q_star_sharp'], 3)}" if ek in e1p else PH
    env_t = qfmt(rbs["Ot"]["R4"]["pairs"][k]["q_env"], 3) if rbs["Ot"] and "R4" in rbs["Ot"] else PH
    mod_t = qfmt(rbs["Ot"]["R6"]["pairs"][k], 3) if rbs["Ot"] and "R6" in rbs["Ot"] else PH
    env_v = qfmt(rbs["Va"]["R4"]["pairs"][k]["q_env"], 3) if rbs["Va"] and "R4" in rbs["Va"] else PH
    tq.append(f"{SHORT[a]}--{SHORT[b]} & {qfmt(q_of(ot, a, b), 3)} & {env_t} & {ch} & {mod_t} & "
              f"{qfmt(q_of(va, a, b), 3)} & {env_v} \\\\")
tq += ["\\bottomrule", "\\end{tabular*}"]
(HERE / "table_qstar.tex").write_text("\n".join(tq) + "\n")


# ------------------------------------------------------------------------------------------- benchmark metric, propensity variants, q* intervals (Addendum 8)
mts = {"Ot": load("metric_ood-t.json"), "Va": load("metric_val.json")}
LEARN = [(a, b) for a, b in PAIRS if b != "persistence"]
names = lambda ks: ", ".join(f"{NAME[a]}--{NAME_LC[b]}" for a, b in ks) or "none"
for pre, mt in mts.items():
    A = mt["A"]; pp = {p_: A["pairs"]["|".join(p_)] for p_ in PAIRS}
    rs_ = {p_: pp[p_]["rho"]["scene"] for p_ in PAIRS}; lo_ = {p_: pp[p_]["rho_scene_ci"][0] for p_ in PAIRS}; hi_ = {p_: pp[p_]["rho_scene_ci"][1] for p_ in PAIRS}
    put(f"{pre}MtHid", f"{100 * A['hidden_share']:.0f}\\%"); put(f"{pre}MtCScene", f"{A['c95']['scene']:.3f}")
    put(f"{pre}MtNrobScene", WORDS[sum(v >= 1 for v in rs_.values())]); put(f"{pre}MtNrobSceneNum", str(sum(v >= 1 for v in rs_.values())))
    put(f"{pre}MtCiYes", WORDS[sum(v >= 1 for v in lo_.values())]); put(f"{pre}MtNonRob", names([q for q in PAIRS if rs_[q] < 1]))
    put(f"{pre}MtCiYesList", names([q for q in PAIRS if lo_[q] >= 1])); put(f"{pre}MtNrobCell", WORDS[sum(pp[q]["rho"]["cell"] >= 1 for q in PAIRS)])
    tip = {q: pp[q]["metric"]["common_shift_tip"] for q in PAIRS}; tf = [v for v in tip.values() if v is not None]
    put(f"{pre}MtTipMin", f"{min(tf):.3f}"); put(f"{pre}MtTipMinPair", names([min((q for q in PAIRS if tip[q] is not None), key=lambda q: tip[q])]))
    put(f"{pre}MtGlobMin", f"{min(pp[q]['delta_star']['global'] for q in PAIRS):.3f}")
    att = {q: pp[q]["metric"]["scene_shift_attained_over_c"] for q in PAIRS}
    put(f"{pre}MtAttIn", WORDS[sum(v is not None and v <= 1 for v in att.values())]); put(f"{pre}MtAttInList", names([q for q in PAIRS if att[q] is not None and att[q] <= 1]))
    # the script reproduces the benchmark aggregation of analyze.py on clear steps
    b4 = {"Ot": ot, "Va": va}[pre]["Q4"]
    assert all(abs(A["metric_clear_rmse"][m] - b4[m]["rmse_bench_HQ"]) < 1e-6 for m in A["metric_clear_rmse"]), {m: (A["metric_clear_rmse"][m], b4[m]["rmse_bench_HQ"]) for m in A["metric_clear_rmse"]}
    put(f"{pre}MtCF", f2(A["metric_clear_rmse"][MODELS[0]], 3)); put(f"{pre}MtSV", f2(A["metric_clear_rmse"][MODELS[1]], 3))
    top = [("contextformer_contextformer6M", "simvp_simvp6M"), ("contextformer_contextformer6M", "predrnn_predrnn1M"), ("simvp_simvp6M", "predrnn_predrnn1M")]
    assert all(rs_[q] < 1 and att[q] is not None and att[q] < 1 for q in top), "text: the top-three orders are not robust and are reversed by explicit scene shifts"
    assert min(tf) > gdev, "text: common shifts of the implant size change no order of the metric"
    assert all(lo_[q] >= 1 for q in PAIRS if q[1] == "persistence"), "text: orders against persistence"
    Bm = mt["B"]; L4 = [m for m in Bm["primary"]["rel"] if m != "persistence"]
    assert all(abs(Bm["primary"]["rel"][m] - b4[m]["rel_change_ipw_vs_naive"]) < 1e-6 for m in L4)
    for nm, tg in (("no_radiation", "NoRad"), ("previous_step", "Prev")):
        v = [Bm[nm]["rel"][m] for m in L4]
        put(f"{pre}{tg}Min", f"{100 * min(v):.1f}\\%"); put(f"{pre}{tg}Max", f"{100 * max(v):.1f}\\%"); put(f"{pre}{tg}Auc", f2(Bm[nm]["auc"]))
        put(f"{pre}{tg}Flips", names([tuple(q.split("|")) for q in Bm[nm]["order_changes"]]))
    sh = [Bm["previous_step"]["rel"][m] / Bm["primary"]["rel"][m] for m in L4]; put(f"{pre}PrevShMin", f"{100 * min(sh):.0f}\\%"); put(f"{pre}PrevShMax", f"{100 * max(sh):.0f}\\%")
    put(f"{pre}PrevPE", f"{100 * Bm['previous_step']['rel']['persistence']:.1f}\\%")
    put(f"{pre}Kish", f"{100 * Bm['primary']['kish_cells']:.0f}\\%"); put(f"{pre}KishCube", f"{100 * Bm['primary']['kish_minicubes']:.0f}\\%"); put(f"{pre}WMax", f"{Bm['primary']['max_weight_over_mean']:.0f}")
    Cq = mt["C"]["pairs"]
    put(f"{pre}QciHiMax", f2(max(v["ci"][1] for v in Cq.values()))); put(f"{pre}QciShareMax", f"{100 * max(v['share_identified_at_095'] for v in Cq.values()):.1f}\\%")
assert all(mts["Ot"]["A"]["pairs"]["|".join(q)]["rho_scene_ci"][0] >= 1 for q in PAIRS if "convlstm" in q[0] + q[1]), "text: ConvLSTM orders on the test track"
assert out["OtMtNrobScene"] == out["OtMtCiYes"] == "seven" and out["VaMtCiYes"] == "four" and out["VaMtNrobScene"] == "five"
assert all(not mts[p_]["B"][b_]["order_changes"] for p_ in mts for b_ in mts[p_]["B"]), "text: no propensity variant changes the order"
assert sum(mts[p_]["A"]["pairs"]["|".join(q)]["rho_scene_ci"][1] >= 1 for p_ in mts for q in top) == 2, "text: two of six intervals reach above 1"
fa = lambda v: "--" if v is None else f"{v:.2f}"
tm = ["\\scriptsize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccccccc}", "\\toprule",
      " & \\multicolumn{4}{c}{Test track} & \\multicolumn{4}{c}{Validation track} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
      " & pooled & \\multicolumn{3}{c}{benchmark (HQ)} & pooled & \\multicolumn{3}{c}{benchmark (HQ)} \\\\", "\\cmidrule(lr){2-2}\\cmidrule(lr){3-5}\\cmidrule(lr){6-6}\\cmidrule(lr){7-9}",
      "Pair & $\\rho$ & $D$ & $\\rho$ & rev. & $\\rho$ & $D$ & $\\rho$ & rev. \\\\", "\\midrule"]
for a, b in PAIRS:
    k = f"{a}|{b}"; row = [f"{SHORT[a]}--{SHORT[b]}"]
    for pre in ("Ot", "Va"):
        r = mts[pre]["A"]["pairs"][k]
        row += [f2(cis[pre]["pairs"][k]["rho_scene"]["full"]), f"{1e3 * r['metric']['D_interp']:.1f}",
                f"{r['rho']['scene']:.2f} [{r['rho_scene_ci'][0]:.2f}, {r['rho_scene_ci'][1]:.2f}]", fa(r["metric"]["scene_shift_attained_over_c"])]
    tm.append(mm(" & ".join(row) + " \\\\"))
tm += ["\\bottomrule", "\\end{tabular*}"]
(HERE / "table_metric.tex").write_text("\n".join(tm) + "\n")


clip = [v for f_ in ("metric_clip_ood-t.json", "metric_clip_val.json") for v in load(f_).values()]
assert all(v["still_reversed"] for v in clip); put("MtClipN", str(len(clip)))


def card_col(pre, js):
    q1_, q2_, q3_, q5_ = js["Q1"], js["Q2"], js["Q3"], js["Q5"]
    rel = [js["Q4"][m]["rel_change_ipw_vs_naive"] for m in LEARNED]
    qq = [q_of(js, a, b) for a, b in PAIRS]
    r1 = R1s.get(pre)
    flips = sum(np.sign(pair(js, a, b)["naive"]) != np.sign(pair(js, a, b)["ipw"]) for a, b in PAIRS)
    sig = (f"{sum(r1['pairs'][k]['p_naive_holm'] < 0.05 for k in r1['pairs'])} / "
           f"{sum(r1['pairs'][k]['p_ipw_holm'] < 0.05 for k in r1['pairs'])}") if r1 else PH
    rcl = (f"{100 * min(r1['models'][m]['rel_rmse_ci'][0] for m in LEARNED):.1f} to "
           f"{100 * max(r1['models'][m]['rel_rmse_ci'][1] for m in LEARNED):.1f}") if r1 else PH
    pc = qfmt(rbs["Ot"]["R5"]["0.05"]["q_cell"]) if (pre == "Ot" and rbs["Ot"] and "R5" in rbs["Ot"]) else "--"
    return [f"{q1_['p_clear_target']:.2f}", f"{100 * q1_['share_pixels_HQ']:.1f}\\%",
            f"{q2_['auc_groupcv5']['cube']:.2f}",
            f"{100 * min(rel):.1f} to {100 * max(rel):.1f}\\%", rcl, f"{out[f'{pre}PrevMin']} to {out[f'{pre}PrevMax']}".replace("\\%", "", 1),
            f"{flips} / {sig}",
            f"{bw_(q3_, '0.95')} / {bw_(q3_, '0.99')}",
            f"{q5_['coverage_post_v0.95']:.3f} / {q5_['coverage_post_v0.99']:.3f}",
            f"{qfmt(min(qq, key=qval))} to {qfmt(max(qq, key=qval))}", pc] + ladder_card(pre)


def ladder_card(pre):
    ld = lads.get(pre)
    if ld is None:
        return [PH, PH, PH]
    P_ = ld["pairs"]
    nr = [sum(P_[k][f"q_star_{g}"] >= 0.95 for k in P_) for g in LEV] + [sum(P_[k]["robust_global"] for k in P_)]
    im = ld.get("implant")
    cov = f"{im['scene_cov_0.95']:.3f} / {im['minicube_cov_0.95']:.3f}" if im else "--"
    rb = rbs.get(pre); js = stb[pre]
    if rb is not None and "R4" in rb:
        rr = [(rb["R4"]["pairs"][f"{a}|{b}"]["v95_outer"][1] - rb["R4"]["pairs"][f"{a}|{b}"]["v95_outer"][0])
              / (rb["R1"]["pairs"][f"{a}|{b}"]["d_naive_ci"][1] - rb["R1"]["pairs"][f"{a}|{b}"]["d_naive_ci"][0]) for a, b in PAIRS]
        amb = f"{min(rr):.0f} to {max(rr):.0f}"
    else:
        amb = PH
    return [" / ".join(map(str, nr[:3])), PH, cov, PH, amb]


def bw_(q3_, q):
    return f"{q3_['bound_width_on_missing'][q]['median_width']:.2f}"


items = ["Clear share of vegetation target cells", "Pixels kept by the quality (HQ) filter",
         "AUC of clear sky from weather (grouped CV)", "RMSE change by weighting, learned models",
         "\\quad 95\\% CI range (paired, refitted)$^\\dagger$", "\\quad with weather from before the acquisition$^\\dagger$", "Order flips by weighting / pairs significant (Holm)$^\\dagger$, clear / IPW",
         "Median interval width at $v(0.95)$ / $v(0.99)$", "Implant coverage at $v(0.95)$ / $v(0.99)$",
         "Breakdown quantiles $q^*$, ten pairs", "$q^*$ of positive control ($b=0.05$)$^\\dagger$",
         "Robust orders (of ten)$^\\dagger$: cell / scene / minicube rung", "\\quad scene rung, benchmark's HQ metric$^\\dagger$", "Implant coverage$^\\dagger$, scene / minicube rung",
         "Smallest common shift that ties an order (NDVI)$^\\dagger$",
         "Ambiguity / sampling half-width (locations)$^\\dagger$, $v(0.95)$"]
ct, cv = card_col("Ot", ot), card_col("Va", va)
for c_, p_ in ((ct, "Ot"), (cv, "Va")):
    c_[-4] = out[f"{p_}MtNrobSceneNum"]; c_[-2] = f"{out[f'{p_}LadGlobDmin']}"
ct[-1] = f"{out['OtAmbLocMin']} to {out['OtAmbLocMax']}"; cv[-1] = f"{out['VaAmbLocMin']} to {out['VaAmbLocMax']}"
tc = ["\\footnotesize", "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcc}", "\\toprule",
      "Item & Test (2021--22) & Validation (2020) \\\\", "\\midrule"]
for it, a, b in zip(items, ct, cv):
    tc.append(mm(f"{it} & {a} & {b} \\\\"))
tc += ["\\bottomrule", "\\end{tabular*}"]
(HERE / "table_card.tex").write_text("\n".join(tc) + "\n")
old = HERE / "table_pairs.tex"
if old.exists():
    old.unlink()

# ------------------------------------------------------------------------------------------- level of sharing at equal size; split of T (Addendum 7)
for pre in ("Ot", "Va"):
    gs_ = [r["delta_star"]["global"] / r["delta_star"]["scene"] for r in lads[pre]["pairs"].values()]
    put(f"{pre}GSMin", f"{min(gs_):.1f}"); put(f"{pre}GSMax", f"{max(gs_):.0f}")
wi = load("within_ood-t.json")
put("WiImpMed", f"{100 * wi['value_dependent']['summary']['scene']['share_within_median']:.0f}\\%")
wp = wi["persistent"]
put("WiPstMedA", f"{100 * wp['4']['summary']['scene']['share_within_median']:.0f}\\%"); put("WiPstMedC", f"{100 * wp['12']['summary']['scene']['share_within_median']:.0f}\\%")
assert wp["summary"]["scene"]["n"] == 150 and wp["4"]["summary"]["scene"]["share_within_median"] < wp["8"]["summary"]["scene"]["share_within_median"] < wp["12"]["summary"]["scene"]["share_within_median"]
put("WiPstGt", str(wp["summary"]["scene"]["n_within_gt_shared"])); put("WiPstSharedMax", f2(wp["summary"]["scene"]["max_shared_over_box"]))
assert abs(wp["summary"]["scene"]["max_T_over_box"] - max(pst[L]["mean"]["max_ratio"]["box_scene"] for L in pst)) < 1e-9, "Addenda 6 and 7 use the same implants"
nrev = nsh = 0
for i, d in enumerate(pst["12"]["draws"]):
    for k, dt, di in d["reversed_pairs"]:
        nrev += 1; s_ = wp["12"]["draws"][i][k]["scene"]["shared"]; nsh += int(np.sign(di + s_) != np.sign(di))
assert WORDS[nrev] == out["PstRev"]
put("WiRevShared", WORDS[nsh])

# ------------------------------------------------------------------------------------------- write
import re as _re
used = set(_re.findall(r"\\([A-Z][A-Za-z]+)", (HERE / "main.tex").read_text())) if (HERE / "main.tex").exists() else set()
undef = sorted(k for k in used if k not in out and _re.match(r"(Ot|Va|Sharp|Strict|Imp|Lead|Seed|Off|Bench|Pc|Real|Nboot|Lad|Pst|Wi|Mt)", k))
for k in undef:
    out[k] = PH
if undef:
    print("PLACEHOLDERS:", undef)
lines = ["% generated by make_numbers.py from results/*.json -- do not edit"]
for k, v in out.items():
    v = mm(v) if "$" not in v else v
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(HERE / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"{len(out)} macros; missing result files: {missing or 'none'}")
