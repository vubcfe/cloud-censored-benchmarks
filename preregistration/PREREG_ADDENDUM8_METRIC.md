# Addendum 8: the benchmark's own selection and aggregation, weather before the acquisition, sampling error of q* (exploratory)

Written 2026-12-11 06:02:17 +0700, after all earlier results and [further internal feedback on the draft] had been seen, before metric_ladder.py was
run. Exploratory. Whatever comes out is reported, also if it contradicts the pooled results.

## A. Ladder under the benchmark's pixel selection and aggregation (both tracks)
Pixels: the benchmark's HQ filter. Aggregation: mean over pixels of a location x land-cover group (windows pooled, as in the
official script), then over groups of a class, then over classes. All 20 target steps of a pixel count; hidden targets are
interpolated (cells without a clear neighbour dropped).
A1 (additive, per-pixel MSE): the pooled formulas hold with cell weights; report D0, tipping shifts at the cell, scene,
   minicube and all-cells levels, c_G(0.95) recalibrated on the clear cells of HQ pixels with their gap weights, rho_G, and
   location-bootstrap 95% intervals of rho_scene (1000 resamples, weights recomputed, gap weights fixed).
A2 (the metric itself, per-pixel RMSE): not additive. (i) Common shift: evaluate the metric difference exactly on
   delta = -0.30, -0.295, ..., 0.30 and report the smallest |delta| at which the interpolated order is tied or reversed (or
   "none up to 0.30"). (ii) Scene shifts: signs from the first-order effect of each scene's shift, common size c, metric
   difference evaluated exactly for c on 0.0025, 0.005, ..., 0.30; the smallest c at which the order reverses is an attained
   reversal, hence an upper bound on the scene tipping shift; report it over c_scene(0.95) of HQ pixels.
Ten pairs among the four models and persistence.

## B. Clear-sky probability without acquisition-day radiation, and from weather before the acquisition (both tracks)
B1: primary model without radiation. B2: weather of the previous step (5 days earlier) instead of the acquisition day, plus
season, lead and land cover. Report grouped-CV AUC, weighted RMSE relative to clear-sky RMSE for all models, order changes.
Weight diagnostics of the primary model: Kish effective sample share (sum w)^2 / (n sum w^2) over clear cells, largest
weight, and the same at the level of minicubes (weights summed per minicube).

## C. Sampling uncertainty of the cellwise breakdown quantiles (both tracks)
Speed quantiles fixed at full-sample values. Bounds of every pair summed per location on q = 0.50, 0.52, ..., 0.98, 0.99;
1000 resamples of locations; q* by linear interpolation of the bound that reaches zero; 95% percentile interval, and the
share of resamples in which the order is identified at q = 0.95. A resample whose interpolated order is reversed counts as q* = 0.50.
