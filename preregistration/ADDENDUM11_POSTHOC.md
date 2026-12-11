# Addendum 11: post hoc comparisons for the temperature case

Written 2026-12-11 10:29:59 +0700, after the results of Addenda 9 and 10 for 2021 and 2022 had been seen (weather-adjusted scene rung: 97.5% of hidden
terms within the bound, 80 of 120 orders robust, none reversed; 13 of the other 40 reversed) and before the numbers below were computed.
Everything here is post hoc.

1. Standard practice: for each comparison a 95% interval of the score difference on clear cells from resampling tiles (1000
   resamples), and the same for the weighted difference (weights fixed). How many orders are "significant", and how many of
   these are wrong over all cells?
2. Simple rules at the same number of accepted orders as the ladder: the largest relative score differences on clear cells, and
   the largest ratios of the difference to its bootstrap standard error. How many accepted orders are wrong?
3. Which pairs of models the robust orders belong to, and the orders over all cells including hidden cells without a clear day.
