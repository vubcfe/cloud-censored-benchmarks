# Addendum 4: identification ambiguity and the coordination ladder (exploratory)

Written 2026-12-10 18:42:04 +0700, before ladder.py was run on any data other than a 20-minicube smoke test of the code. Not part of the
frozen plan (PREREG_PILOT.md); everything below is exploratory and will be labelled so. It fixes, before the numbers are
seen, what is computed and how each pair is classified.

## Motivation
The planned speed bound lets every hidden cell move independently in the direction that hurts the leading model, and
no order among the published models survives it at v(0.95). That verdict mixes the size of the hidden deviations with
their coordination. The ladder separates the two and calibrates the size at each level of coordination on the
clear-sky record.

## Quantities (both tracks: ood-t_chopped confirmatory-style, val_chopped replication)
1. Interpolated difference D0_mk: hidden target cells with at least one clear neighbour are set to the time-linear
   interpolation of their nearest clear neighbours (nearest value if one-sided); cells without a neighbour are
   dropped; D0 is the pooled MSE difference over clear + imputed cells (N cells).
2. Shift model at level g: Y_ij = interp_ij + delta_g, one shift per group, |delta_g| <= c. Levels: cell; scene
   (minicube x target step); minicube; land-cover class; global. Then
   Delta_mk lies in [D0 - c S_g, D0 + c S_g] with S_g = N^-1 sum_groups |sum_{hidden in group} b_ij|,
   b_ij = -2 (Yhat_m - Yhat_k), and the interval is sharp. Tipping shift delta*_g = |D0| / S_g.
3. Calibration on clear cells: e_ij = Y_ij - interp_ij from the clear neighbours excluding the cell itself.
   Gap matching: cells are binned by sidedness (two-sided / one-sided) and total neighbour distance (two-sided:
   d- + d+; one-sided: d) in bins 10, 15, 20, 25, 30, 35-40, 45-50, 55-70, >70 days; each clear cell gets weight
   (share of hidden cells in its bin) / (share of clear cells in its bin). Level statistic: weighted mean of e over
   the clear cells of a group; groups with at least 10 clear cells (cell level: each cell). F_g = empirical CDF of
   |weighted group mean| across groups (cell level: weighted CDF of |e|).
4. Calibrated breakdown quantile q*_g = F_g(delta*_g) for cell, scene and minicube levels. For class and global
   levels (4 and 1 groups) report delta*_g against |weighted mean e| at that level and its 97.5% minicube-bootstrap
   upper limit.
5. Classification, fixed now: an order is "robust at level g" if q*_g >= 0.95 (cell, scene, minicube) or if delta*_g
   exceeds the bootstrap upper limit (class, global).
6. Ambiguity versus sampling: for each pair, the half-width of the planned cellwise speed-bound interval for Delta at
   v(0.95) divided by the half-width of the clear-sky 95% paired-bootstrap CI (robust.py R1); and the same for the
   scene-level interval at c = F_scene^-1(0.95). Reported as ranges over the 10 pairs.
7. Validation by implant (test track): the planned MNAR implant (same cubes, coefficients and seed as analyze.py);
   calibration recomputed from the clear cells that remain after the implant, with gap weights from the implanted
   hidden cells; coverage = share of implanted groups (scenes and minicubes with at least 5 implanted cells; cells)
   whose |mean deviation of implanted cells from interpolation| <= c_g(q), q in {0.9, 0.95, 0.99}.
   Criterion fixed now: the scene and minicube calibrations are called adequate if coverage at q = 0.95 is at least
   0.90; otherwise the group levels are reported as not supported by the implant.

## Not done
No new model runs; no change to any planned quantity; no clipping to [-1, 1] in the shift model (share of shifted
values outside [-1, 1] at the tipping shift is reported).
