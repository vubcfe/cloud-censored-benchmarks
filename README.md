# cloud-censored-benchmarks

Archive (all versions): https://doi.org/10.5281/zenodo.25074078

Software, analysis plans, code and result files for the article *Could the missing observations overturn a model ranking? A
calibrated robustness test for environmental models* (Cao Vu Bui, Thien-Nhat-Quang Le; not yet
published).

Environmental models are compared where observations exist. `censorladder` asks whether the missing observations could reverse
the order of two models: how large would the deviation of the hidden values from a fill have to be, and how widely shared,
and how does that compare with the deviations measured on observed cells?

## The module

`code/censorladder.py` is one file and needs only NumPy (Python 3.9 or later). Copy it into your project, or install it from a
clone of this repository with `pip install ./code`.

```python
from censorladder import Calibration, compare, interpolate

base = interpolate(Y, t, X=weather)                       # Y (places, times), NaN where hidden; weather (places, times, k) or None
cal  = Calibration(Y, base, groups, cluster, edges=bins)  # groups: {"cell": None, "scene": ids, "block": ids, "all": None}
out  = compare(f_a, f_b, Y, base, groups, cal)            # flat predictions of two models
out["D0"], out["groups"]["scene"]["delta_star"], out["groups"]["scene"]["rho"]    # robust if rho >= 1
```

`python3 code/example.py` runs a complete example on simulated data (60 places, 60 days, cloud hides and cools the target). It
prints

```
hidden: 48%   size of the deviation: cell 2.46  scene 1.83  block 0.22  all 0.12
pair   observed cells     D0   rho cell  rho scene   reading             all cells (truth)
A-B            +0.01  +0.25       0.23       0.32   B first, not robust +0.12
A-C           -12.62 -11.36       2.27       3.08   A first, robust     -10.69
B-C           -12.63 -11.61       1.99       2.71   B first, robust     -10.82
```

Models A and B are similar. The observed cells and the filled targets both put B first, but a deviation of 0.32 times the calibrated
size, shared within scenes, would already tie them, so the order is not robust. The two orders against model C, which ignores the weather,
survive deviations of the full calibrated size. The last column, which is known only because the data are simulated, agrees.

`python3 code/test_censorladder.py` checks the bounds on simulated data with known answers.

Notation: the code calls `b` what the article calls *w*, the disagreement -2(f_a - f_b). `kappa` is the margin of the matched version in
Appendix B of the article.

**Read the result with care.** The margins are only as good as the fill. In Case 1 of the article, a fill that took the mean of 50 days
with similar weather led to four wrong orders among 77 called robust. Test the fill on data where the hidden values are known.

## Contents

| Path | Content |
|---|---|
| `code/censorladder.py`, `code/example.py`, `code/test_censorladder.py`, `code/pyproject.toml` | The module, a worked example, its test and the file for `pip` |
| `code/case1/` | Case 1, ERA5 skin temperature with known hidden values: `fetch_era5.py` (download from the public ARCO-ERA5 archive), `lst_ladder.py`, `dev2020_adjust.py` (variants tried on the development year), `run_pooled.py`, `lst_posthoc.py` (comparison with common practice), `lst_checks.py` (other fills, resampled days, pooled years), `lst_implant.py` (implanted gaps), `lst_fills.py` (shared by the last two) |
| `code/*.py` | Case 2, GreenEarthNet: `extract.py`, `analyze.py`, `explore.py`, `robust.py` (observed shares, weighting, rate-of-change bounds), `ladder.py`, `rearrange.py`, `ladder_ci.py`, `within_group.py`, `metric_ladder.py`, `metric_clip_check.py`, `adjusted_gen.py` (ladder with the weather-adjusted baseline), `get_s3.py` (download) |
| `code/inference/` | Case 2: inference with the published checkpoints, extraction of the forecasts at the sampled pixels, official scoring |
| `results/` | All result files (JSON). `lst_*`: Case 1. `ood-t`, `val`: test and validation track of Case 2; `s27`, `s97`: further training seeds |
| `preregistration/` | Analysis plan, thirteen dated addenda and their hashes; see `preregistration/HASHES.md` |
| `manuscript/` | `make_numbers.py`, then `ems/make_numbers_es.py` write every number and table of the article from `results/`; `ems/figscripts/` draws the figures |

The plan of Case 1 (Addendum 9) was written before any ERA5 value was downloaded, and the weather-adjusted baseline with its
criteria (Addendum 10) before any result for 2021 or 2022 was computed. Addenda 11 to 13 are post hoc. `results/lst_dev2020.json`
was written again after the evaluation run, by the same script; it agrees with the figures given in Addendum 10. In Case 2, analyses that the
plan does not name are exploratory: Addendum 4 was written after the planned results had been seen, Addenda 5 to 8 after the
ladder results had been seen.

## Reproducing

Numbers and tables from the stored results (seconds, no data needed):

```
cd manuscript && python3 make_numbers.py && cd ems && python3 make_numbers_es.py
```

Case 1 (CPU, about 0.2 GB of data; `ERA` is a folder of your choice):

```
cd code/case1
python3 fetch_era5.py $ERA
python3 lst_ladder.py $ERA ../../results/lst_time.json --baseline time
python3 lst_ladder.py $ERA ../../results/lst_weather.json --baseline weather      # also with --clear 0.1 and --clear 0.5
python3 run_pooled.py $ERA ../../results/lst_weather_pooled.json
python3 lst_posthoc.py $ERA ../../results/lst_weather.json ../../results/lst_posthoc.json
python3 lst_checks.py $ERA ../../results/lst_weather.json ../../results/lst_posthoc.json ../../results/lst_checks.json
python3 lst_implant.py $ERA ../../results/lst_implant.json
```

Case 2 (CPU, about 1 GB of extracts and forecasts). `DATA` holds the GreenEarthNet splits, `OUT` the extracts, `PRED` the
forecasts at the sampled pixels:

```
cd code
(cd $DATA && python3 get_s3.py ood-t_chopped val_chopped)      # copy get_s3.py there first
python3 extract.py $DATA/ood-t_chopped $OUT/ood-t_chopped
# forecasts: see code/inference/run_models.sh and extract_preds.py
python3 analyze.py $OUT/ood-t_chopped ../results/stageB_ood-t.json $PRED/ood-t
python3 robust.py $OUT/ood-t_chopped $PRED/ood-t ../results/robust_ood-t.json 1000
python3 ladder.py $OUT/ood-t_chopped $PRED/ood-t ../results/ladder_ood-t.json --implant
python3 rearrange.py $OUT/ood-t_chopped $PRED/ood-t ../results/rearrange_ood-t.json --implant
python3 ladder_ci.py $OUT/ood-t_chopped $PRED/ood-t ../results/ladder_ci_ood-t.json --implant
python3 within_group.py $OUT/ood-t_chopped $PRED/ood-t ../results/within_ood-t.json
python3 metric_ladder.py $OUT/ood-t_chopped $PRED/ood-t ../results/metric_ood-t.json
python3 adjusted_gen.py $OUT/ood-t_chopped $PRED/ood-t ../results/adjusted_ood-t.json --implant
```

The validation track uses the same commands with `val_chopped`, without `within_group.py` and `--implant`. Random draws are
seeded. Software used: Python 3.12, numpy 2.0, scipy 1.17, scikit-learn 1.9, h5py 3.16 and matplotlib 3.11 for the analysis;
earthnet-models-pytorch 0.1.0 for inference (timm 0.6.12, and timm 0.9 for Contextformer).

## Data and third-party material

- ERA5 hourly data on single levels: Copernicus Climate Change Service, https://doi.org/10.24381/cds.adbb2d47, read from
  https://github.com/google-research/arco-era5. Not redistributed here, except the fields of one 30-day window needed for
  Figure 2 of the article (contains modified Copernicus Climate Change Service information).
- GreenEarthNet minicubes and model checkpoints: Benson et al. (2024), https://github.com/vitusbenson/greenearthnet and
  https://doi.org/10.5281/zenodo.10793870. Neither is redistributed here.
- `code/inference/test_vi.py` and `test_vi9.py` are modified copies of `test.py` from the GreenEarthNet repository (MIT
  License, Copyright (c) 2024 Vitus Benson; text in `code/inference/LICENSE-greenearthnet`).
- `manuscript/figscripts/land110m.npz`: coastlines from Natural Earth (public domain).

## Changes

- 1.1.0: the module `censorladder` with its test and example, Case 1, the weather-adjusted baseline, Addenda 9 to 13, scripts of the
  revised article.
- 1.0.0: Case 2.

## License

MIT (see `LICENSE`).
