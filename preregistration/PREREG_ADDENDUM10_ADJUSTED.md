# Addendum 10: a weather-adjusted baseline, developed on 2020, tested on 2021 and 2022

Written 2026-12-11 10:25:03 +0700, after the code check on 2020 (development year of Addendum 9) and before any result for 2021 or 2022 was
computed. Addendum 9 is unchanged and will be run and reported as written.

## What 2020 showed (60 comparisons, six windows)
- With the planned baseline (interpolation in time) the ladder failed on 2020. The scene bound held the true hidden term in 38%
  of the comparisons, the cell bound in 90%, blocks in 27%, all cells in 5%; matched versions 33% (scene) and 13% (block).
  The order computed with interpolated hidden targets was wrong in 46 of 60 comparisons; the order on clear cells in 8, the
  weighted order in 5.
- Reason: hidden values lie 3.1 to 5.1 K below the interpolated ones. Cloud cools the surface on the day itself, and the weather
  of that day, which is recorded, says so; the baseline ignores it.
- Addendum 9 meant 2020 only for testing the code. Using it to choose a new baseline goes beyond that, so it is declared here.

## The change
Before interpolating, take out the part of the target explained by the recorded weather, and put it back afterwards:
baseline = g(x) + interpolation in time of (y - g(x)), with g linear in 2 m temperature, 2 m dew point, hourly solar radiation and
10 m wind speed, slopes common to all places, fitted by least squares (ridge 1 on standardized inputs) on the clear cells of the
window itself after removing place means. No hidden value, no other year and no model under comparison is used. Everything else
(groups, gap matching, calibration, bounds, models) stays as in Addendum 9. Code: censorladder.interpolate(..., X=...),
lst_ladder.py --baseline weather.

## Everything tried on 2020
1. time interpolation only (planned): above.
2. g fitted on pooled cells with latitude, longitude and elevation added: scene bound held in 98%, 42 of 60 orders robust at the
   scene rung, none of them wrong; 1 of 18 others wrong.
3. g with place means removed (chosen): scene bound held in 100% (largest ratio 0.73), 43 of 60 robust, none wrong; 1 of 17 others
   wrong. Matched scene version 87%; block 43%; all cells 2%.
Variant 3 was chosen over 2 because it needs no static inputs and its scene bound had more room.

## Criteria for 2021 and 2022 (12 windows, 120 comparisons), one run
- C1 and C2 of Addendum 9, for the scene rung with the weather-adjusted baseline.
- C3: the order computed with the filled targets is wrong in no more comparisons than the order on clear cells.
The matched versions and the rungs block and all are reported; 2020 suggests that they fail.
Secondary: variant 2; clear thresholds 0.1 and 0.5 with both baselines.

## GreenEarthNet (exploratory)
The same adjustment is applied to the ladder of both tracks, with the daily weather that the clear-sky model already uses
(radiation, precipitation, relative humidity, mean and maximum temperature; missing values set to the median), and the scene rung is
reported next to the version with interpolation only. No expectation about the result is stated.

Whatever comes out is reported, including a failure of the adjusted version.
