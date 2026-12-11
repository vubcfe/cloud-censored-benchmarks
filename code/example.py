"""Worked example of censorladder on simulated data: daily temperature at 60 places on 60 days, cloud hides the target and cools it.

The places lie in 12 blocks of five that share the weather. A and B are models of similar skill, C ignores the weather. The truth is
simulated, so the last column can tell whether the order is right. Needs only NumPy; runs in a second: python3 example.py"""
import numpy as np

from censorladder import Calibration, compare, interpolate

rng = np.random.default_rng(1)
n, T = 60, 60; place, day = np.indices((n, T)); block = place // 5; t = np.arange(T, dtype=float)

# weather of each block and day, shared by its five places
front = np.zeros((12, T))
for j in range(1, T):
    front[:, j] = 0.7 * front[:, j - 1] + rng.normal(0, 1, 12)
sun = -front[block, day] + rng.normal(0, 0.3, (n, T))                          # recorded everywhere, also under cloud
truth = 20 + 0.1 * day + 2.0 * sun + rng.normal(0, 0.8, (12, T))[block, day] + rng.normal(0, 0.5, (n, T))
Y = np.where(sun + rng.normal(0, 0.5, (n, T)) > 0, truth, np.nan)              # dull cells are hidden

models = {"A": 20 + 0.1 * day + 1.6 * sun, "B": 20.3 + 0.1 * day + 2.2 * sun, "C": 23.0 + 0.0 * day}
models = {k: v.ravel() for k, v in models.items()}

scene = (block * T + day).ravel()                                              # one block on one day
groups = {"cell": None, "scene": scene, "block": block.ravel(), "all": None}
base = interpolate(Y, t, X=sun[..., None])                                     # fill that follows the recorded weather
cal = Calibration(Y, base, groups, cluster=block.ravel(), edges=[2.5, 4.5, 8.5], min_n={"scene": 3, "block": 10})

print(f"hidden: {np.isnan(Y).mean():.0%}   size of the deviation:", "  ".join(f"{g} {cal.c(g):.2f}" for g in groups))
mse = lambda f, m: ((f - truth.ravel())[m] ** 2).mean()
obs = np.isfinite(Y).ravel(); every = np.ones(n * T, bool)
print("pair   observed cells     D0   rho cell  rho scene   reading             all cells (truth)")
for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
    r = compare(models[a], models[b], Y, base, groups, cal); g = r["groups"]
    ok = g["scene"]["rho"] >= 1; first = a if r["D0"] < 0 else b
    print(f"{a}-{b}   {mse(models[a], obs) - mse(models[b], obs):+14.2f} {r['D0']:+6.2f} {g['cell']['rho']:10.2f} {g['scene']['rho']:10.2f}"
          f"   {first + ' first, ' + ('robust' if ok else 'not robust'):19s} {mse(models[a], every) - mse(models[b], every):+.2f}")
