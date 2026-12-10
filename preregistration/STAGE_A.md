# Stage A results, ood-t_chopped (1904 minicubes, 238 locations)

Source: `results/stageA_ood-t.json` (analyze.py, run 2026-12-10). Stage A is a mechanism check only (PREREG_PILOT.md); it cannot trigger PASS-strong.

## Q1 selection by clouds and by the HQ filter
- Clear share of target pixel-steps: 0.430; per-cube quantiles 10/25/50/75/90%: 0.20, 0.28, 0.41, 0.56, 0.71.
- Vegetation pixels kept by the benchmark HQ filter: 0.071; minicubes with at least one HQ pixel: 0.472; clear share on HQ pixels: 0.617.

## Q2 weather predicts clear sky
- Grouped 5-fold AUC: by minicube 0.783 (primary), by location 0.782 (secondary).
- π̂ quantiles 1/5/50/95%: 0.021, 0.063, 0.417, 0.846; share of cells trimmed at 0.02: 0.0094.
- E-OBS wind (fg) is missing in every minicube of this split (coefficient 0); the missing flag is constant.

## Q3 NDVI speed bound
- 11,316,457 consecutive clear pairs (gap ≤ 30 d). v_0.95 by land cover 10/20/30/40: 0.0170, 0.0149, 0.0167, 0.0210; v_0.99: 0.0354, 0.0318, 0.0345, 0.0372 NDVI/day.
- Bound on missing targets at v_0.95: median width 0.210, mean 0.340, infeasible 0.0096, no neighbour 5.6e-05.
- Bound on missing targets at v_0.99: median width 0.372, mean 0.625, infeasible 0.0006, no neighbour 5.6e-05.

## Q4 baselines
| Model | bench RMSE (HQ) | bench RMSE (all veg) | naive RMSE [95% CI] | IPW RMSE [95% CI] | IPW/naive − 1 | all-sky RMSE bounds v_0.95 | v_0.99 |
|---|---|---|---|---|---|---|---|
| persistence | 0.219 | 0.133 | 0.182 [0.177, 0.186] | 0.192 [0.186, 0.197] | +5.4% | [0.147, 0.310] | [0.132, 0.445] |
| trend | 0.387 | 0.233 | 0.331 [0.319, 0.342] | 0.332 [0.322, 0.343] | +0.5% | [0.287, 0.431] | [0.264, 0.545] |

Pair persistence|trend: ΔMSE naive -0.0762, IPW -0.0735; order flip False; breakdown quantile q* = 0.998.

## Q5 implant check (Addendum 1)
- 66 minicubes with target clear share ≥ 0.8, 573,663 cells with truth, implanted cloud share 0.500.
- Coverage of the speed bound on implanted cells (v from post-implant pairs): v_0.95 0.955, **v_0.99 0.991** (pass bar 0.95). With pre-implant v: 0.991.
- persistence: full RMSE 0.166; naive error +0.3%, IPW error -0.3%; full MSE inside the v_0.99 bounds: True.
- trend: full RMSE 0.255; naive error -2.5%, IPW error -1.1%; full MSE inside the v_0.99 bounds: True.

## Reading (stage A only)
- Mechanism works: weather predicts clear sky (AUC ≈ 0.78), the benchmark scores 7% of vegetation pixels, and the speed bound covers the implanted truth at the pre-set bar.
- Caveat on Q5: only 66 of 1904 minicubes are implanted, so the speed calibration barely changes after the implant (v_0.99 post ≈ pre). The check is therefore mild; a stricter exploratory variant calibrates v on the implanted minicubes only.
- The decision waits for stage B (four trained models).
