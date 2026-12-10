# Addendum 7: how much of the hidden term is shared within a group? (exploratory, post hoc, descriptive)

Written 2026-12-11 05:53:17 +0700, after the Addendum 4-6 results and the second prior-art hunt had been seen, before within_group.py was run.

Assumption "coordinated shift" makes every deviation in a group equal. Real deviations also vary inside a group, and that
variation enters the hidden term when it is correlated with the model disagreement b_ij. On implanted clouds the truth is
known, so the hidden term can be split exactly:

  T = T_shared + T_within,  T_shared = N^-1 sum_g B_g ebar_g  (ebar_g: mean true deviation of group g),
  T_within = N^-1 sum_g sum_{ij in g} (b_ij - bbar_g)(e_ij - ebar_g).

For groups = scenes and groups = minicubes, for the value-dependent implant (Addendum 5, same seeds) and the persistent
implant (Addendum 6, L = 4, 8, 12, same five seeds), report for each of the ten pairs: T, T_shared, T_within, the box bound
at q = 0.95 and the matched bound of the rung, and the ratios |T_shared|/bound, |T_within|/bound, |T|/bound.
No pass criterion. Whatever comes out is reported: if |T_within| is a large part of |T| or exceeds the bound in any
comparison, the text must say that the rung bounds only the shared part and that its success on T is empirical.
