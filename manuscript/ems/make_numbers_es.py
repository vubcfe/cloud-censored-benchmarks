"""Numbers and tables of the Environmental Modelling & Software version that the first version did not have.
Reads only result files (../../results) and two tables of ../make_numbers.py. Writes numbers_es.tex and table_*.tex.

Usage: python3 -I make_numbers_es.py
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; RES = HERE.parents[1] / "results"
load = lambda n: json.loads((RES / n).read_text())
MODELS = ["contextformer_contextformer6M", "simvp_simvp6M", "predrnn_predrnn1M", "convlstm_convlstm1M", "persistence"]
SHORT = dict(zip(MODELS, ["CF", "SV", "PR", "CL", "PE"])); NAME = dict(zip(MODELS, ["Contextformer", "SimVP", "PredRNN", "ConvLSTM", "Persistence"]))
PAIRS = [(a, b) for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]; WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
out = {}; put = lambda k, v: out.__setitem__(k, v)
mm = lambda t: re.sub(r"(?<![\\$\w])-(?=\d)", "$-$", t)
pct = lambda x, d=1: f"{100 * x:.{d}f}\\%"
word = lambda n: WORDS[n] if n < len(WORDS) else str(n)


def table(name, spec, head, rows, size="\\footnotesize"):
    (HERE / name).write_text("\n".join([size, "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}" + spec + "}", "\\toprule", *head, "\\midrule", *rows,
                                        "\\bottomrule", "\\end{tabular*}"]) + "\n")


# ------------------------------------------------------------------------------------------------ Case 2 (GreenEarthNet)
B = {"Ot": load("stageB_ood-t.json"), "Va": load("stageB_val.json")}; E1 = {"Ot": load("robust_ood-t.json"), "Va": load("robust_val.json")}
L = {"Ot": load("ladder_ood-t.json"), "Va": load("ladder_val.json")}; CI = {"Ot": load("ladder_ci_ood-t.json"), "Va": load("ladder_ci_val.json")}
M = {"Ot": load("metric_ood-t.json"), "Va": load("metric_val.json")}; RA = load("rearrange_ood-t.json")
old = (HERE.parent / "table_audit.tex").read_text(); rows = []
for part, lab in zip(re.split(r"\\midrule", old)[1:], ("Test track (2021--2022)", "Validation track (2020)")):
    rows += (["\\midrule"] if rows else []) + [f"\\multicolumn{{4}}{{l}}{{\\emph{{{lab}}}}} \\\\"]
    for ln in part.splitlines():
        c = [x.strip() for x in ln.replace("\\\\", "").split("&")]
        if len(c) == 7 and c[0] in NAME.values():
            rows.append(" & ".join((c[0], c[2], c[3], c[4])) + " \\\\")
assert len(rows) == 13
table("table_errors.tex", "lccc", ["Model & Observed cells & Weighted to all cells & Change (\\%) \\\\"], rows)

rho = {p: {f"{a}|{b}": CI[p]["pairs"][f"{a}|{b}"]["rho_scene"] for a, b in PAIRS} for p in CI}
for p in CI:
    v = [rho[p][k]["full"] for k in rho[p] if "persistence" not in k]; assert max(v) < 1
    put(f"RhoLearn{p}Min", f"{min(v):.2f}"); put(f"RhoLearn{p}Max", f"{max(v):.2f}")
put("RhoSVPR", f"{rho['Ot'][f'{MODELS[1]}|{MODELS[2]}']['full']:.2f}"); put("RhoSVCL", f"{rho['Ot'][f'{MODELS[1]}|{MODELS[3]}']['full']:.2f}")
sd = {s: {m: load(f"stageB_ood-t_s{s}.json")["Q4"][m] for m in MODELS} for s in (27, 97)}; CFn, SVn, PRn, CLn, _ = MODELS
assert all(sd[s][PRn]["rmse_naive"] < sd[s][SVn]["rmse_naive"] for s in sd) and [sd[s][CLn]["rmse_naive"] < sd[s][SVn]["rmse_naive"] for s in (27, 97)] == [False, True], "text: seeds"
for s in sd:
    assert sorted(MODELS, key=lambda m: sd[s][m]["rmse_naive"]) == sorted(MODELS, key=lambda m: sd[s][m]["rmse_ipw"]), "text: weighting keeps the order for every seed"

rows = []
for a, b in PAIRS:
    k = f"{a}|{b}"; r = [f"{SHORT[a]}--{SHORT[b]}"]
    for p in ("Ot", "Va"):
        x, y = rho[p][k], M[p]["A"]["pairs"][k]; ci = lambda v, c: ("\\textbf{%.2f}" if v >= 1 else "%.2f") % v + f" [{c[0]:.2f}, {c[1]:.2f}]"
        r += [f"{1e3 * L[p]['pairs'][k]['D0']:.1f}", f"{L[p]['pairs'][k]['delta_star']['global']:.3f}", ci(x["full"], x["ci"]), ci(y["rho"]["scene"], y["rho_scene_ci"]) + ("$^\\dagger$" if np.sign(y["metric"]["D_interp"]) != np.sign(L[p]["pairs"][k]["D0"]) else "")]
    rows.append(mm(" & ".join(r)) + " \\\\")
table("table_ladder_es.tex", "lrccc@{\\hspace{6pt}}rccc", [" & \\multicolumn{4}{c}{Test track} & \\multicolumn{4}{c}{Validation track} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
      "Pair & $D^0$ & $\\delta^*_{\\mathrm{all}}$ & $\\rho$ (pooled) & $\\rho$ (score) & $D^0$ & $\\delta^*_{\\mathrm{all}}$ & $\\rho$ (pooled) & $\\rho$ (score) \\\\"], rows, "\\scriptsize\\setlength{\\tabcolsep}{2pt}")

pst = CI["Ot"]["persistent"]; sm = RA["implant"]["summary"]; tot = sum(d["reversed"] for L_ in pst for d in pst[L_]["draws"]); rat = lambda x: f"{x:.2f}" if x < 10 else f"{x:.0f}"; rows = []
for key, lab in (("box_cell", "Cell"), ("box_scene", "Scene"), ("box_minicube", "Block"), ("global", "All hidden cells")):
    cov = int(round(sum(d["covered"][key] for L_ in pst for d in pst[L_]["draws"])))
    rows.append(f"{lab} & {sm[key]['covered']} of 10 & {rat(sm[key]['max_ratio'])} & {cov} of 150 & {rat(max(pst[L_]['mean']['max_ratio'][key] for L_ in pst))} & "
                f"{int(sum(pst[L_]['mean']['false_robust'][key] for L_ in pst))} of {int(tot)} \\\\")
table("table_implant_es.tex", "lccccc", [" & \\multicolumn{2}{c}{Cells hidden by value} & \\multicolumn{3}{c}{Whole scenes hidden} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
      "Rung & Within & Largest & Within & Largest & Missed \\\\"], rows)
rows = []; o = (HERE.parent / "table_qstar.tex").read_text()
for ln in o.splitlines():
    c = [x.strip() for x in ln.replace("\\\\", "").split("&")]
    if len(c) == 7 and "--" in c[0]:
        rows.append(" & ".join((c[0], c[1], c[2], c[5], c[6])) + " \\\\")
assert len(rows) == 10
table("table_qstar_es.tex", "lcccc", [" & \\multicolumn{2}{c}{Test track} & \\multicolumn{2}{c}{Validation track} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
      "Pair & Guaranteed & Attained & Guaranteed & Attained \\\\"], rows)
MODTOP = [f"{a}|{b}" for a, b in PAIRS if not {a, b} & {MODELS[3], MODELS[4]}]
v = [M[p]["A"]["pairs"][k]["metric"]["scene_shift_attained_over_c"] for p in M for k in MODTOP]; put("RevMin", f"{min(v):.2f}"); put("RevMax", f"{max(v):.2f}"); assert max(v) < 1

exec((HERE / "numbers_lst.py").read_text()) if (HERE / "numbers_lst.py").exists() else None
(HERE / "numbers_es.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(out.items())) + "\n"); print(len(out), "numbers")
