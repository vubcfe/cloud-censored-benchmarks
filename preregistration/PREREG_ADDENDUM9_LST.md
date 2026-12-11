# Addendum 9: a second system with known hidden targets, clear-sky land surface temperature (criteria fixed in advance)

Written 2026-12-11 10:09:10 +0700, after all GreenEarthNet results had been seen, and before any ERA5 value used here was downloaded (only the
archive's metadata had been read). The ladder (Addenda 4 and 5) was designed on GreenEarthNet; this is its first test on new
data with criteria fixed beforehand, and the hidden targets are known, so its statements can be checked directly.

## System
Thermal-infrared satellites see the land surface temperature only under clear sky. The reanalysis gives it everywhere, so the
satellite's view can be imitated and the hidden part looked up. The hidden values are reanalysis values, not observations.

## Data
- ERA5 hourly 0.25 degrees (public ARCO archive), 12:00 UTC, 1 April to 27 September (180 days), 2017 to 2022.
- Area of GreenEarthNet: 36 to 61 N, 9 W to 24 E; grid points with land fraction >= 0.9 on every second row and column (0.5
  degrees).
- Target Y: skin temperature (K). Clear: total cloud cover <= 0.2. Everything else is hidden from the analyst.
- Six windows of 30 days per season: 10 context days, 20 target days. Training 2017-2019; 2020 only to test the code;
  evaluation 2021 and 2022 (12 windows).
- Groups: tile of 2.5 x 2.5 degrees (at most 25 points; tiles with fewer than 5 land points are dropped); scene = tile x day;
  block = tile x window (the counterpart of the minicube); all hidden cells of a window.

## Models (fitted on clear cells of 2017-2019 only, as a satellite product would allow)
1. Persistence: last clear value of the context; if there is none, the climatology.
2. Climatology: per grid point, mean plus first annual harmonic (ridge 1.0 on the harmonic terms).
3. Air temperature plus the point's mean clear-sky difference between skin and air temperature.
4. Linear regression on 2 m temperature, 2 m dew point, hourly solar radiation, 10 m wind speed, sine and cosine of the day
   of year, latitude, longitude, surface geopotential.
5. Gradient boosting on the same inputs (scikit-learn HistGradientBoostingRegressor, 300 iterations, learning rate 0.1, 31
   leaves, seed 0), at most 1,000,000 training rows drawn with seed 0.
The weather inputs are known on all days, as in GreenEarthNet. Five models give 10 pairs; 12 windows give 120 comparisons.

## Analysis (per window, as for GreenEarthNet)
Pooled MSE over the target cells. Interpolation between the nearest clear days of the same point within the window. Hidden
cells without a clear day in the window are dropped from D0 and T, and their share is reported. Calibration on clear target
cells with leave-one-out interpolation and gap matching (sidedness x total neighbour distance, bin edges 2.5, 3.5, 4.5, 5.5,
7.5, 10.5, 15.5 days); groups need at least 5 clear cells (scene) or 10 (block). Rungs: box at q = 0.95 for cell, scene and
block; distribution-matched for scene and block; all cells at the 97.5% limit of the absolute mean (1000 tile bootstraps).
True hidden term T = N^-1 sum_hidden b (Y - interpolation); true difference = D0 + T.

## Criteria
- C1, support: a rung is supported if |T| <= its bound in at least 95% of the 120 comparisons.
- C2, screening: the ladder is useful if at least 95% of the orders called robust at the scene rung (box, rho >= 1) keep the
  interpolated order in truth, and the share reversed is larger among the orders not called robust.
Reported without a criterion: reversals of the clear-sky order, of the interpolated order and of the weighted order (inverse
probability weights from a logistic model on the weather inputs and lead day, trimmed at 0.02) against the truth; the nested
split of T into parts shared by all cells, blocks, scenes, and the remainder; both outcomes per window, because the pairs of a
window are dependent.

## Expectation
Clouds cool the surface at midday, so hidden values should lie below the interpolated ones. The rung "all cells", calibrated
on clear days, is therefore expected to fail C1; whether the scene rung holds is open.

## Exploratory
Clear thresholds 0.1 and 0.5; pooling the six windows of a year.

Whatever comes out is reported, also if the ladder fails.
