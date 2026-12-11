# Case 1 numbers (executed by make_numbers_es.py)
CK, IM = load("lst_checks.json"), load("lst_implant.json")
T_, W_ = load("lst_time.json"), load("lst_weather.json"); Sx, Sw = T_["summary"], W_["summary"]; DV = load("lst_dev2020.json"); PH_ = load("lst_posthoc.json")["summary"]; PO = load("lst_weather_pooled.json")["pooled"]["summary"]
n_ = Sw["n"]; assert n_ == Sx["n"] == 120 and len(W_["windows"]) == 12
pc = lambda x: f"{100 * x:.1f}\\%" if abs(100 * x - round(100 * x)) > 1e-9 else f"{100 * x:.0f}\\%"
put("LsPoints", f"{W_['n_points']:,}".replace(",", "\\,")); put("LsTiles", str(W_["n_tiles"])); put("LsTrain", f"{W_['train_rows']:,}".replace(",", "\\,"))
cs = [w["clear_share"] for w in W_["windows"]]; put("LsClearMin", f"{100 * min(cs):.0f}\\%"); put("LsClearMax", f"{100 * max(cs):.0f}\\%")
ds = [w["dropped_share_of_hidden"] for w in W_["windows"]]; put("LsDropMin", f"{100 * min(ds):.0f}\\%"); put("LsDropMax", f"{100 * max(ds):.0f}\\%")
for k_, r_ in (("Time", T_), ("Wea", W_)):
    d = [-w["mean_dev_hidden"] for w in r_["windows"]]; assert min(d) > 0; put(f"Ls{k_}DevMin", f"{min(d):.1f}"); put(f"Ls{k_}DevMax", f"{max(d):.1f}")
    c = [w["c"]["scene"] for w in r_["windows"]]; put(f"Ls{k_}CMin", f"{min(c):.1f}"); put(f"Ls{k_}CMax", f"{max(c):.1f}")
    for g, G_ in (("cell", "Cell"), ("scene", "Scene"), ("block", "Block"), ("all", "All"), ("scene_matched", "SceneM"), ("block_matched", "BlockM")):
        put(f"Ls{k_}Cov{G_}", pc(r_["summary"]["C1"][g]["covered"])); put(f"Ls{k_}MaxR{G_}", f"{r_['summary']['C1'][g]['max_ratio']:.2f}")
    put(f"Ls{k_}Wrong", str(r_["summary"]["reversed_against_truth"]["interpolated_used_cells"]))
c2 = Sw["C2"]["scene"]; put("LsRob", str(c2["robust"])); put("LsRobWrong", word(c2["robust_reversed"])); put("LsNot", str(c2["not_robust"])); put("LsNotWrong", str(c2["not_robust_reversed"]))
assert c2["robust_reversed"] == 0 and Sx["C2"]["scene"]["robust"] == 0 and c2["not_robust_reversed"] == int(out["LsWeaWrong"])
assert Sw["C1"]["scene"]["covered"] >= 0.95 and c2["not_robust_reversed"] / c2["not_robust"] > 0 and int(out["LsWeaWrong"]) <= Sw["reversed_against_truth"]["clear"], "C1-C3 met"
assert all(v["robust_reversed"] >= 0 for v in Sw["C2"].values()); put("LsBlockRob", str(Sw["C2"]["block"]["robust"])); put("LsBlockRobWrong", word(Sw["C2"]["block"]["robust_reversed"])); put("LsAllRob", str(Sw["C2"]["all"]["robust"])); put("LsAllRobWrong", word(Sw["C2"]["all"]["robust_reversed"]))
put("LsShareAll", f"{100 * Sw['parts_abs_share'][0]:.0f}\\%"); put("LsLargestAll", str(Sw["largest_part_count"][0]))
put("LsTimeRobAll", str(Sx["C2"]["all"]["robust"])); put("LsTimeRobAllWrong", str(Sx["C2"]["all"]["robust_reversed"])); assert Sw["C1"]["scene"]["max_ratio"] < 1.045
ob = [sum(not (abs(p["T"]) <= p["groups"]["scene"]["bound"]) for p in w["pairs"].values()) for w in W_["windows"]]; put("LsFailN", word(sum(ob))); put("LsFailWin", word(sum(x > 0 for x in ob)))
put("LsClearWrong", str(PH_["clear"]["wrong"])); put("LsClearSig", str(PH_["clear"]["significant"])); put("LsClearSigWrong", str(PH_["clear"]["significant_wrong"])); put("LsWtWrong", str(PH_["weighted"]["wrong"])); put("LsWtSig", str(PH_["weighted"]["significant"])); put("LsWtSigWrong", str(PH_["weighted"]["significant_wrong"]))
assert PH_["clear"]["wrong"] == PH_["clear"]["significant_wrong"] == Sw["reversed_against_truth"]["clear"], "text: every wrong clear-sky order is significant"
put("LsTopZ", word(PH_["clear"]["top_z_wrong"])); put("LsTopRel", word(PH_["clear"]["top_rel_wrong"])); assert PH_["ladder"]["robust_wrong_all_cells"] == 0
EASY = [k for k in PH_["ladder"]["by_pair"] if len({"persistence", "climatology"} & set(k.split("|"))) == 1]; bp = PH_["ladder"]["by_pair"]; assert len(EASY) == 6 and all(bp[k]["robust"] == 12 and bp[k]["wrong_clear"] == bp[k]["wrong_fill"] == 0 for k in EASY), "text: the 72 easy comparisons"
hard = [k for k in bp if k not in EASY]; put("LsHardRob", word(sum(bp[k]["robust"] for k in hard))); put("LsHardSig", str(sum(bp[k]["sig_clear"] for k in hard))); assert sum(bp[k]["robust"] for k in hard) + 72 == c2["robust"]
assert sum(bp[k]["sig_clear_wrong"] for k in hard) == PH_["clear"]["wrong"]
rho_bad = [p["groups"]["scene"]["rho"] for w in W_["windows"] for p in w["pairs"].values() if np.sign(p["D0"]) != np.sign(p["D_true_used"])]; put("LsRhoBadMax", f"{max(rho_bad):.2f}")
for c_, nm in (("0.1", "Lo"), ("0.5", "Hi")):
    s_ = load(f"lst_weather_clear{c_}.json")["summary"]; t_ = load(f"lst_time_clear{c_}.json")["summary"]; put(f"Ls{nm}Cov", pc(s_["C1"]["scene"]["covered"])); put(f"Ls{nm}Rob", str(s_["C2"]["scene"]["robust"])); put(f"Ls{nm}Wrong", str(s_["C2"]["scene"]["not_robust_reversed"]))
    assert s_["C2"]["scene"]["robust_reversed"] == 0 and s_["C1"]["scene"]["covered"] >= 0.95 and t_["C1"]["scene"]["covered"] < 0.95 and t_["C2"]["scene"]["robust"] == 0; put(f"Ls{nm}TimeCov", pc(t_["C1"]["scene"]["covered"]))
assert out["LsLoRob"] == out["LsHiRob"]; put("LsPoCov", pc(PO["C1"]["scene"]["covered"])); put("LsPoRob", str(PO["C2"]["scene"]["robust"])); assert PO["C2"]["scene"]["robust_reversed"] == 0
a_, b_ = DV["time only"]["summary"], DV["within"]["summary"]; put("DvTimeCov", f"{100 * a_['C1']['scene']['covered']:.0f}\\%"); put("DvTimeWrong", str(a_["reversed_against_truth"]["interpolated_used_cells"])); put("DvWeaCov", f"{100 * b_['C1']['scene']['covered']:.0f}\\%"); put("DvWeaRob", str(b_["C2"]["scene"]["robust"])); put("DvWeaWrong", str(b_["reversed_against_truth"]["interpolated_used_cells"])); assert b_["C2"]["scene"]["robust_reversed"] == 0
rm = {m: ([w["rmse"][m]["clear"] for w in W_["windows"]], [w["rmse"][m]["truth"] for w in W_["windows"]]) for m in W_["windows"][0]["rmse"]}; rt = [t / c for c, t in zip(*map(np.ravel, zip(*rm.values())))]; put("LsInflMin", f"{min(rt):.1f}"); put("LsInflMax", f"{max(rt):.1f}"); assert min(rt) > 1
rows = []
for g, lab in (("cell", "Cell"), ("scene", "Scene"), ("block", "Block"), ("all", "All hidden cells")):
    r = [lab]
    for s_ in (Sx, Sw):
        q = s_["C2"][g]; r += [pc(s_["C1"][g]["covered"]), str(q["robust"]), str(q["robust_reversed"])]
    rows.append(" & ".join(r) + " \\\\")
table("table_case1.tex", "lcccccc", [" & \\multicolumn{3}{c}{Interpolation in time} & \\multicolumn{3}{c}{Weather-adjusted} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Rung & Bound holds & Robust & Wrong & Bound holds & Robust & Wrong \\\\"], rows)
rows = [f"Observed cells, every order & 120 & {PH_['clear']['wrong']} & 48 & {sum(bp[k]['wrong_clear'] for k in hard)} \\\\",
        f"Observed cells, 95\\% interval excludes zero & {PH_['clear']['significant']} & {PH_['clear']['significant_wrong']} & {sum(bp[k]['sig_clear'] for k in hard)} & {sum(bp[k]['sig_clear_wrong'] for k in hard)} \\\\"]
R_ = load("lst_posthoc.json")["rows"]; ish = lambda e: e["pair"] in hard; ws = [e for e in R_ if e["weighted"]["ci"][0] * e["weighted"]["ci"][1] > 0]; wr = lambda e: np.sign(e["weighted"]["D"]) != np.sign(e["D_true"])
assert len(ws) == PH_["weighted"]["significant"] and sum(map(wr, ws)) == PH_["weighted"]["significant_wrong"]
rows += [f"Weighted to all cells, every order & 120 & {sum(map(wr, R_))} & 48 & {sum(wr(e) for e in R_ if ish(e))} \\\\", f"Weighted, 95\\% interval excludes zero & {len(ws)} & {sum(map(wr, ws))} & {sum(map(ish, ws))} & {sum(wr(e) for e in ws if ish(e))} \\\\",
         f"Filled targets (weather-adjusted), every order & 120 & {c2['not_robust_reversed']} & 48 & {sum(bp[k]['wrong_fill'] for k in hard)} \\\\",
         f"Filled targets, robust at the cell rung & {CK['accepted_cell_rho']['similar'][0] + CK['accepted_cell_rho']['dissimilar'][0]} & 0 & {CK['accepted_cell_rho']['similar'][0]} & 0 \\\\",
         f"Filled targets, robust at the scene rung & {c2['robust']} & 0 & {sum(bp[k]['robust'] for k in hard)} & 0 \\\\"]
table("table_accept.tex", "lcccc", [" & \\multicolumn{2}{c}{All comparisons} & \\multicolumn{2}{c}{Similar models} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Orders accepted & Number & Wrong & Number & Wrong \\\\"], rows)
AD = {"Ot": load("adjusted_ood-t.json"), "Va": load("adjusted_val.json")}
for p_, a_ in AD.items():
    q0 = {k: v["groups"]["scene"]["rho"] for k, v in a_["time"]["pairs"].items()}; q1 = {k: v["groups"]["scene"]["rho"] for k, v in a_["weather"]["pairs"].items()}
    assert {k for k in q0 if q0[k] >= 1} == {k for k in q1 if q1[k] >= 1}, "text: the adjusted baseline keeps the set of robust orders"; assert all(abs(q0[k] - rho[p_][k]["full"]) < 1e-6 for k in q0)
    assert all(np.sign(a_["time"]["pairs"][k]["D0"]) == np.sign(a_["weather"]["pairs"][k]["D0"]) for k in q0); put(f"Adj{p_}Max", f"{max(abs(q1[k] - q0[k]) for k in q0):.2f}")
assert AD["Ot"]["implant_weather"]["within"]["scene"] == 10
put("AdjCTime", f"{AD['Ot']['time']['c']['scene']:.3f}"); put("AdjCWea", f"{AD['Ot']['weather']['c']['scene']:.3f}"); put("AdjCTimeVa", f"{AD['Va']['time']['c']['scene']:.3f}"); put("AdjCWeaVa", f"{AD['Va']['weather']['c']['scene']:.3f}")
mc_ = [int(round(sum(d["covered"][k] for L_ in pst for d in pst[L_]["draws"]))) for k in ("dm_scene", "dm_minicube")]; put("MatPstScene", str(mc_[0])); put("MatPstBlock", str(mc_[1]))
cut_ = [w["c"]["scene"] / t["c"]["scene"] for w, t in zip(W_["windows"], T_["windows"])]; put("LsCutMin", f"{100 * min(cut_):.0f}\\%"); put("LsCutMax", f"{100 * max(cut_):.0f}\\%")
assert all(np.sign(p["D_true_used"]) == np.sign(p["D_true"]) for w in W_["windows"] for p in w["pairs"].values()), "text: left-out cells change no sign"

# ---- further checks (Addenda 12 and 13)
assert CK["accepted_cell_rho"]["similar"][1] == CK["accepted_cell_rho"]["dissimilar"][1] == 0 == CK["accepted_scene_kappa"]["similar"][1] == CK["accepted_scene_kappa"]["dissimilar"][1]
put("CkCellRob", str(sum(v[0] for v in CK["accepted_cell_rho"].values()))); put("CkCellHard", word(CK["accepted_cell_rho"]["similar"][0])); put("CkMatRob", str(sum(v[0] for v in CK["accepted_scene_kappa"].values()))); put("CkMatHard", str(CK["accepted_scene_kappa"]["similar"][0]))
assert int(out["LsRob"]) - int(out["CkCellRob"]) == 7 and int(out["CkMatRob"]) - int(out["LsRob"]) == 10 and Sw["C1"]["cell"]["covered"] == 1
put("CkSratioMed", f"{np.median([p['groups']['cell']['S'] / p['groups']['scene']['S'] for w in W_['windows'] for p in w['pairs'].values()]):.2f}")
put("CkPoolWeaCov", str(CK["pooled_weather"]["scene_covered"])); put("CkPoolTimeCov", str(CK["pooled_time"]["scene_covered"])); put("CkPoolWeaRob", word(CK["pooled_weather"]["robust"])); assert CK["pooled_weather"]["scene_covered"] == 20 and CK["pooled_time"]["robust"] == CK["pooled_weather"]["robust_wrong"] == 0
an, rd = CK["analog"], CK["radiation"]; put("CkRadCov", pc(rd["C1_scene"]["covered"])); assert rd["C2_scene"]["robust"] == 0 and 0.9 < rd["C1_scene"]["covered"] < 0.95
put("CkAnaCov", pc(an["C1_scene"]["covered"])); put("CkAnaRob", str(an["C2_scene"]["robust"])); put("CkAnaRobWrong", word(an["C2_scene"]["robust_reversed"])); put("CkAnaCMin", f"{min(an['c_scene']):.1f}"); put("CkAnaCMax", f"{max(an['c_scene']):.1f}")
put("CkAnaDevMin", f"{min(-x for x in an['mean_dev_hidden']):.1f}"); put("CkAnaDevMax", f"{max(-x for x in an['mean_dev_hidden']):.1f}"); assert max(an["mean_dev_hidden"]) < 0
put("ImAnaTwo", pc(IM["analog_rule2"]["covered"]["scene"])); assert IM["analog_rule2"]["covered"]["scene"] < 0.95 <= min(IM[f"{f}_rule{k}"]["covered"]["scene"] for f in ("time", "weather", "radiation") for k in (1, 2)) and min(IM[f"time_rule{k}"]["covered"]["scene"] for k in (1, 2)) == 1
put("CkDaySigWrong", str(CK["days"]["significant_wrong"])); put("CkHolmSigWrong", str(CK["holm_tiles"]["significant_wrong"]))
ch = CK["choice"]; assert all(c["clear"]["model"] == "gradient boosting" for c in ch["windows"]); put("CkBestWrong", word(ch["clear"]["wrong"])); put("CkBestRight", word(12 - ch["clear"]["wrong"])); put("CkRegretMax", pc(ch["clear"]["max_excess"]))
sc_ = [w["n_scenes_cal"] / (W_["n_tiles"] * 20) for w in W_["windows"]]; put("CkScMin", f"{100 * min(sc_):.0f}\\%"); put("CkScMax", f"{100 * max(sc_):.0f}\\%")
po_ = load("lst_weather_pooled.json")["pooled"]["windows"]; med = lambda v: f"{np.median(v):.1f}"; mea = lambda v: mm(f"{np.mean(v):.1f}"); rows = []
for lab, c1, c2_, cs_, dv, im in (("Interpolation in time", Sx["C1"]["scene"], Sx["C2"]["scene"], [w["c"]["scene"] for w in T_["windows"]], [w["mean_dev_hidden"] for w in T_["windows"]], "time"),
        ("Weather-adjusted (chosen)", Sw["C1"]["scene"], Sw["C2"]["scene"], [w["c"]["scene"] for w in W_["windows"]], [w["mean_dev_hidden"] for w in W_["windows"]], "weather"),
        ("Weather and location, linear", PO["C1"]["scene"], PO["C2"]["scene"], [w["c"]["scene"] for w in po_], [w["mean_dev_hidden"] for w in po_], None),
        ("Solar radiation only, linear", rd["C1_scene"], rd["C2_scene"], rd["c_scene"], rd["mean_dev_hidden"], "radiation"), ("Mean of 50 similar days", an["C1_scene"], an["C2_scene"], an["c_scene"], an["mean_dev_hidden"], "analog")):
    rows.append(" & ".join([lab, pc(c1["covered"]), str(c2_["robust"]), str(c2_["robust_reversed"]), med(cs_), mea(dv), pc(min(IM[f"{im}_rule{k}"]["covered"]["scene"] for k in (1, 2))) if im else "not run"]) + " \\\\")
table("table_fills.tex", "lcccccc", ["Fill & Bound holds & Robust & Wrong & Size (K) & Bias (K) & Implants \\\\"], rows)
# ---- Case 2 additions
for p_ in ("Ot", "Va"):
    r_ = [L[p_]["pairs"][k]["halfwidth_scene_q95"] / (np.diff(CI[p_]["pairs"][k]["naive_loc_ci"])[0] / 2) for k in L[p_]["pairs"]]; put(f"LocRat{p_}Min", f"{min(r_):.1f}"); put(f"LocRat{p_}Max", f"{max(r_):.1f}")
und = [k for k, v in CI["Ot"]["pairs"].items() if v["rho_scene"]["ci"][0] < 1 <= v["rho_scene"]["ci"][1]]; assert sorted(und) == sorted([f"{MODELS[0]}|{MODELS[3]}", f"{MODELS[1]}|{MODELS[4]}", f"{MODELS[2]}|{MODELS[4]}"]), "text: undecided orders"
assert not [k for k, v in CI["Va"]["pairs"].items() if v["rho_scene"]["ci"][0] < 1 <= v["rho_scene"]["ci"][1]]
assert sum(L[p_]["pairs"][k]["global_share_outside_pm1"] > 0.45 for p_ in L for k in L[p_]["pairs"]) == 7, "text: seven of twenty"
opp = [(p_, k) for p_ in L for k in L[p_]["pairs"] if np.sign(M[p_]["A"]["pairs"][k]["metric"]["D_interp"]) != np.sign(L[p_]["pairs"][k]["D0"])]; assert opp == [("Va", f"{MODELS[0]}|{MODELS[1]}")], opp
put("ScoreCFSV", f"{M['Va']['A']['pairs'][opp[0][1]]['rho']['scene']:.2f}")
wi = load("within_ood-t.json")["persistent"]; WI = [q["scene"] for k in ("4", "8", "12") for d in wi[k]["draws"] for q in d.values() if isinstance(q, dict) and "scene" in q]; assert len(WI) == 150; put("WithinN", str(sum(abs(q["within"]) > abs(q["shared"]) for q in WI)))
put("ImSceneP", pct(L["Ot"]["implant"]["scene_cov_0.95"])); put("ImCubeP", pct(L["Ot"]["implant"]["minicube_cov_0.95"]))
assert all(min(sd[s], key=lambda m: sd[s][m]["rmse_naive"]) == CFn for s in sd), "text: Contextformer first for every seed"
