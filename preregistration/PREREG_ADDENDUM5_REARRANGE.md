# Addendum 5: distribution-matched ladder and a direct implant check of the bounds (post hoc, exploratory)

Written 2026-12-10 19:50:47 +0700. This addendum is written AFTER the Addendum 4 results for ladder_ood-t.json were seen (19:49 +0700)
and before the analyses below were run. It is therefore post hoc; it will be reported as such.

## What was seen
Box calibration (Addendum 4), test track: robust pairs 0/10 (cell), 1/10 (scene), 8/10 (minicube), 10/10 (class,
global). Implant coverage at q = 0.95: cell 0.970, scene 0.990, minicube 0.818 (below the 0.90 criterion). Under the
MNAR implant the implanted cells deviate from interpolation by +0.015 NDVI on average, while the clear-cell global
upper limit is 0.0007: the clear-cell calibration of the class and global levels does not hold under value-dependent
selection.

## Why a further analysis
The box bound lets every group sit at the q-quantile of the clear-day deviations at once, with adversarial signs, so
it is conservative (scene coverage 0.99 at q = 0.95). A less conservative and still adversarial rung transports the
distribution of the deviation sizes, not only a quantile.

## Distribution-matched bound (scene and minicube levels; both tracks)
Let G_h be the number of groups that contain hidden cells and B_g = sum of b_ij over the hidden cells of group g.
The sizes |delta_g| are the G_h quantiles F_g^-1((i - 0.5)/G_h), i = 1..G_h, of the clear-day calibration
distribution of Addendum 4; an adversary chooses which group gets which size and sign. By the rearrangement
inequality the largest hidden term is R = N^-1 sum_i |B|_(i) m_(i), both sorted in decreasing order. The tipping
factor kappa* = |D0| / R is the factor by which all sizes must be scaled to tie or reverse the order. An order is
called robust under this rung if kappa* >= 1.

## Direct implant check of the bounds (test track)
On the planned MNAR implant, for each of the 10 pairs: true hidden term T = sum over implanted cells of
b_ij (Y_ij - interp_ij) (interp from the clear cells left after the implant), and the bound on |T| from each rung,
computed from the post-implant calibration and the groups of the implanted cells: box at q = 0.95 (cell, scene,
minicube), distribution-matched (scene, minicube), box at the class and global upper limits. Report |T| / bound per
pair. A rung is called supported by the implant if |T| <= bound for all 10 pairs.

## Reporting
Both Addendum 4 (as planned) and this addendum (as post hoc) are reported; neither replaces the other.
