# Addendum 12: further checks of the temperature case

Written 2026-12-11 10:55:46 +0700, after all results of Addenda 9 to 11 had been seen and before the numbers below were computed.
Everything here is post hoc, except item 4, which Addendum 9 named as exploratory and which had not been run.

1. Fills with another structure. The chosen fill is linear in air temperature, dew point, radiation and wind, and two of the compared models
   use the same inputs. Repeat the ladder on 2021 and 2022 with (a) a fill linear in solar radiation only, and (b) a fill without a
   functional form: the mean target anomaly of the 50 observed cells of the window with the most similar weather (place means
   removed, inputs standardized, the cell itself excluded). Both are followed by interpolation in time of what is left. Report C1,
   C2 and C3 as for the chosen fill, whatever comes out.
2. Sampling over days. The intervals of Addendum 11 resample tiles. Repeat them with resampled target days, and apply a Holm correction
   to the tile-based ones (normal approximation). How many of the wrong clear-cell orders stay significant?
3. Cost of a wrong choice. Per window: the model with the smallest error on clear cells, by weighting and with filled targets, and its true error
   over all cells relative to the truly best model.
4. The six windows of a year pooled (20 comparisons), for both baselines.
5. The cell rung and the matched version, counted separately for similar and dissimilar pairs (from the stored results).
