# Addendum 6: sampling uncertainty of the ladder, and a persistent-cloud implant (exploratory)

Written 2026-12-11 05:41:52 +0700, after the Addendum 4 and 5 results and [internal feedback on the draft] had been seen, before
ladder_ci.py was run. Everything below is exploratory and will be labelled so.

## A. Sampling uncertainty (both tracks)
1000 bootstrap resamples of the 238 LOCATIONS (all windows of a location together). In every resample recompute D0, S_G
and the calibrated size c_G(0.95) (cell: skipped for c, fixed at the full-sample value; scene and minicube: group
distribution resampled with its location), hence rho_G = delta*_G / c_G(0.95) for cell, scene and minicube, kappa* for
the matched scene rung, and delta*_global. Gap weights stay fixed. Report percentile 95% intervals and the share of
resamples in which the order is robust (rho >= 1 or kappa >= 1) AND D0 keeps its full-sample sign. An order is called
"robust with sampling uncertainty" at a level if the lower limit is >= 1, "not robust" if the upper limit is < 1,
otherwise "undecided". Also recompute the ambiguity / sampling ratio with location-resampled clear-sky differences.

## B. Persistent-cloud implant (test track)
Same 66 minicubes (>= 80% clear). In every minicube one block of L consecutive target steps, with a random start, is
hidden completely (whole scenes), L = 4, 8, 12; five random draws per L (seeds 0-4). As an analyst would, recompute the
speed quantiles from the remaining clear pairs and the ladder calibration from the remaining clear cells with gap weights
from the implanted cells. Report, averaged over draws: coverage of I_ij at v(0.95) and v(0.99); share of implanted scenes
and minicubes whose mean deviation from interpolation is within c(0.95); for how many of the ten pairs the true hidden
term is within the box and matched bounds (cell, scene, minicube); number of orders reversed.
Criteria, as before: interval coverage at v(0.99) >= 0.95; scene coverage at q = 0.95 >= 0.90. A failure is reported as a
failure, and then the scene rung is described as supported for short runs only.

## C. Range
Share of hidden cells whose interpolated value moved by +-c_G(0.95) would leave [-1, 1], per level.
