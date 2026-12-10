# PREREG_PILOT for W1 (cloud-censored EO world-model leaderboards)

Written 2026-12-10 15:04:49 +0700, before any score, weight or model output was computed. Only one minicube was
opened to read the time axis (30 S2 steps at 5-day spacing: 10 context, 20 target; daily E-OBS covariates).

## Data and models
- GreenEarthNet (earthnet2021x on the public MPI-BGC S3), split `ood-t_chopped` (1904 minicubes, 2021–2022 targets).
  `val_chopped` (952) is a second split, used only if `ood-t_chopped` passes.
- Target pixels: vegetation land cover (esawc_lc in {10, 20, 30, 40}), as in the benchmark.
- Clear indicator R (pixel, target step): `s2_dlmask < 1` and SCL in {1, 2, 4, 5, 6, 7}, exactly as in eval.py.
- Models:
  - stage A, available now: persistence (last clear context NDVI per pixel) and a linear-trend extrapolation of
    the context;
  - stage B, after the weights download: Contextformer 6M, ConvLSTM, PredRNN and SimVP. Use seed 42 only; the
    other seeds are exploratory. Inference runs on aitlab with `taskset -c 0-7,12-31`.
- Climatology needs multi-year cubes and is exploratory if it can be built.

## Quantities (frozen)
- Q1: clear fraction p of target pixel-steps, overall and per cube; share of cubes that the benchmark's HQ filter
  keeps.
- Q2: selection on weather. Fit a logistic model of R on the acquisition day's E-OBS (qq, rr, hu, tg, tx, fg), DOY,
  lead and land cover. Report its AUC by 5-fold CV grouped by cube.
- Q3: temporal-speed bound. Let v_q be the q-quantile (q = 0.95, 0.99) of |ΔNDVI|/Δt over pairs of clear
  observations of the same pixel. Use consecutive clear pairs within the cube, by land cover and gap length up to
  30 days. Report the bound width on the missing targets.
- Q4: per model, report the following on the 20 target steps:
  - naive RMSE: clear pixels only, all cubes and the HQ subset;
  - IPW RMSE: weights 1/π̂ from Q2, π̂ trimmed at 0.02, cube-cluster bootstrap 1000;
  - Lipschitz bounds on the all-sky RMSE at v_0.95 and v_0.99.

  For each pair of models, report the bounds on the difference in all-sky MSE (endpoint extremes per missing
  pixel-step) and the breakdown speed v*, the smallest v at which the pair's bound contains 0.
- Q5: implant check. Take cubes whose target clear fraction is at least 0.8. On their clear target pixel-steps,
  implant clouds as Bernoulli(π_imp) with logit π_imp = a + b·z(qq) + c·z(ΔNDVI over the step), so the mechanism
  is MNAR in Y and is not the estimator's model. Set the implanted cloud fraction to 0.5. Report:
  - the recovery error of naive and IPW against the known full RMSE;
  - the coverage of the Lipschitz bounds at v_0.99 (share of implanted pixel-steps whose truth lies in the bound).

## Decision rule (frozen)
- **PASS-strong**, which means continue to the full paper: both of the following hold.
  - For at least one pair among the stage B models and persistence, the naive and IPW orders disagree, or
    v* < v_0.95.
  - The implant coverage at v_0.99 is at least 0.95.
- **PASS-weak**: no pair satisfies the condition above, but |IPW − naive|/naive ≥ 5% for at least one model, and the
  implant coverage at v_0.99 is at least 0.95. The paper is then about bias magnitude plus a robustness
  certificate. Report to the user before writing.
- **FAIL**: |IPW − naive|/naive < 2% for every model and v* > v_0.99 for every pair. Stop and report.
- **Implant coverage < 0.95**: the speed assumption is wrong as stated. Revise the assumption, for example to a
  speed bound conditional on land cover or a mixture with violation mass, and log it as round 2. Do not tune v on
  the confirmatory split.
- Stage A runs first and gives Q1–Q3, Q5 and Q4 for the two baselines. It is a mechanism check only and cannot
  trigger PASS-strong by itself.

## Exploratory (labelled as such)
Climatology, seeds other than 42, per-climate-region Γ*/v*, the MSM Γ analysis, and val_chopped.

## Addendum 1 (written 2026-12-10 15:10:27 +0700, before analyze.py was run on any ood-t_chopped data)
The frozen sections above are unchanged; this fixes implementation details they left open.
- Q5 implant: b = −1 on z(qq) and c = +1 on z(ΔNDVI). qq is the acquisition-day E-OBS radiation; z is standardised
  over the implant cells; a missing qq gives z = 0. ΔNDVI = Y_t minus the nearest earlier clear NDVI of the same pixel
  in the original series (context included; 0 if none), signed, so clouds hide greening. a is solved by bisection so
  that the mean π_imp over the implant cells is 0.5. Bernoulli draws use numpy seed 0.
- Q5 coverage uses v re-estimated from the post-implant clear pairs (what an analyst would see). Coverage with the
  pre-implant v is reported as secondary. The decision uses the post-implant v at q = 0.99.
- v* in Q4: v_q is the per-land-cover q-quantile of the speeds; v* is found by bisection on q in [0.5, 0.999], and
  "v* < v_0.95" means q* < 0.95. If the bound already contains 0 at q = 0.5, q* is reported as ≤ 0.5.
- Bound construction: a missing cell with neighbours farther apart than v allows (infeasible) takes the point on the
  line between its neighbours, and the share of such cells is reported; a cell with no clear neighbour takes [−1, 1].
- Q2 is fit on binomial counts aggregated by cube × step × land cover (the same likelihood as the cell-level
  logistic, since the covariates are constant within a group). A missing E-OBS value is imputed by the median and
  flagged by an indicator column.
- Disclosure: the 10-cube extractor test printed per-cube clear and HQ fractions for 10 ood-t_chopped cubes (Q1
  descriptives only; no decision depends on them). The analysis code is smoke-tested on train-split cubes, which are
  not a confirmatory split.

## Addendum 2 (written 2026-12-10 15:16:49 +0700, before analyze.py was run on any ood-t_chopped data)
- Data structure found while extracting: ood-t_chopped holds 238 locations, each in 8 period folders (MAM21, MJJ21,
  JAS21, SON21, MAM22, MJJ22, JAS22, SON22), so 1904 minicubes. A minicube is identified by (period, file); the same
  pixels are sampled for a location in every period.
- The primary analyses stay as frozen: the cluster unit is the minicube (Q2 grouped CV and Q4 bootstrap).
- Secondary, reported next to the primary: the same Q2 AUC and Q4 bootstrap with the location (238 clusters) as the
  unit, because periods of one location are dependent. The decision rule does not use the secondary numbers, except
  that a sign flip reported as PASS evidence will be flagged if its location-cluster CI includes 0.

## Addendum 3 (written 2026-12-10 16:07:02 +0700, before any stage-B prediction was scored)
- Stage-B models as run: Contextformer 6M, ConvLSTM 1M, PredRNN 1M, SimVP 6M, seed 42, official checkpoints
  (Zenodo 10.5281/zenodo.10793870), loaded with an explicit strict state-dict load (0 missing keys for all four).
- Decision pairs are the pairs among {Contextformer, ConvLSTM, PredRNN, SimVP, persistence} (10 pairs). Pairs with the
  linear trend are reported but not used for the decision.
- PASS-weak's "|IPW − naive|/naive ≥ 5% for at least one model" is read as one of the four stage-B models; persistence
  alone reaching 5% (stage A: +5.4%) does not make PASS-weak.
- The benchmark-faithful RMSE (bench_rmse) groups by (location, land cover), as eval.py does (its id is the file stem,
  shared by the 8 periods of a location). It is descriptive and not used for the decision. The official eval.py score
  on all pixels is reported next to it as a check of the inference.
