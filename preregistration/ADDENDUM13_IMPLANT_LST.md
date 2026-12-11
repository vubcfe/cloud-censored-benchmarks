# Addendum 13: can an evaluator without the hidden values tell a bad fill from a good one?

Written 2026-12-11 10:57:00 +0700, after the results of Addendum 12 and before the numbers below were computed. Post hoc.

Addendum 12 showed that the ladder depends on the fill: with a fill from the 50 most similar observed days the scene bound held in 28% of the
comparisons of 2021 and 2022 and four of 77 robust orders were wrong. An evaluator of real satellite data has no hidden values. The
second test of the paper (implanted gaps) uses observed cells only. Would it have warned?

- Fills: interpolation in time; weather-adjusted (chosen); radiation only; 50 most similar days.
- Implant, rule 1 (the rule of Case 2 with the sign that cloud has on temperature): hide a clear target cell with log-odds
  a - z(radiation) - z(dy), dy the change since the previous clear value of the point, a set for a hidden share of one half; cells without a
  previous clear value get z(dy) = 0. Seed 0.
- Implant, rule 2 (weather only, no draw): hide the third of the clear target cells of the window with the lowest estimated probability of
  being clear (the logistic model used for the weights).
- Fill, calibration and bound from the clear cells that are left. True hidden term on the implanted cells. 12 windows x 10 pairs.
- Reading fixed now: a fill passes if the scene bound holds in at least 95% of the 120 comparisons under both rules. The test is useful if
  it passes the chosen fill and rejects interpolation in time and the 50 most similar days. Whatever comes out is reported.
