# cloud-censored-benchmarks

Archive: https://doi.org/10.5281/zenodo.25074079

Code, analysis plan and result files for the article *When clouds hide the targets: identification ambiguity and ranking
robustness in Earth-observation world-model benchmarks* (Cao Vu Bui, Thien-Nhat-Quang Le; manuscript under review).

Optical targets of satellite forecasting benchmarks exist only under clear sky. This repository measures what
cloud-censored scores identify about the all-sky error of a model and about the order of two models, on
[GreenEarthNet](https://github.com/vitusbenson/greenearthnet) (Benson et al., CVPR 2024):

- **inverse-probability weighting**, if clear sky is random given daily weather;
- **speed bounds** on hidden NDVI, with the breakdown quantile q\* of every pair of models;
- **the coordination ladder**: the smallest deviation of the hidden values, shared within cells, scenes, minicubes, land
  cover classes or all cells, that reverses an order, compared with the deviations measured on clear days.

## Contents

| Path | Content |
|---|---|
| `code/extract.py` | Minicubes to one `.npz` per minicube (512 vegetation pixels, NDVI, clear mask, weather, baselines) |
| `code/analyze.py` | Planned analysis Q1–Q5: clear share, selection on weather, speed quantiles, clear-sky / weighted / bounded errors, breakdown quantiles, implant check |
| `code/explore.py`, `code/robust.py` | Exploratory: chain bound by dynamic programming, results by lead time and land cover, paired bootstrap, propensity variants, envelope bounds, positive controls, implant variants |
| `code/ladder.py` | Coordination ladder (Addendum 4) |
| `code/rearrange.py` | Distribution-matched rung and direct implant check of every rung (Addendum 5) |
| `code/ladder_ci.py` | Location-bootstrap intervals of the ladder, persistent-cloud implant (Addendum 6) |
| `code/within_group.py` | Shared and within-group parts of the hidden term (Addendum 7) |
| `code/metric_ladder.py`, `code/metric_clip_check.py` | Ladder under the benchmark's own pixel selection and aggregation, propensity from earlier weather, intervals of q\* (Addendum 8) |
| `code/get_s3.py` | Download of a GreenEarthNet split from the public MPI-BGC object store |
| `code/inference/` | Inference with the published checkpoints, extraction of the forecasts at the sampled pixels, official scoring |
| `results/` | All result files (JSON). `ood-t`: test track; `val`: validation track; `s27`, `s97`: further seeds; `official_eval_ood-t/`: output of the benchmark's scoring script |
| `preregistration/` | Analysis plan, eight dated addenda, hashes, stage-A report and pilot decision; see `preregistration/HASHES.md` |
| `manuscript/` | `make_numbers.py` writes every number and table of the article from `results/`; `figscripts/` draws the figures |

Analyses that the plan does not name are exploratory. Addendum 4 was written after the planned results had been seen;
Addenda 5–8 were written after the ladder results had been seen and are post hoc.

## Reproducing

Numbers and tables from the stored results (seconds, no data needed):

```
cd manuscript && python3 make_numbers.py
```

Figures 2–8 also need only the files in this repository:

```
cd manuscript/figscripts && python3 fig_map_selection.py && python3 fig_results.py && python3 fig_method.py
```

The example figure needs one GreenEarthNet minicube and the Contextformer forecast for it (`prep_example.py`, then
`fig_example.py`); imagery is not redistributed here.

Full analysis (CPU; about 1 GB of extracts and forecasts). `DATA` holds the GreenEarthNet splits, `OUT` the extracts,
`PRED` the forecasts at the sampled pixels:

```
cd code
(cd $DATA && python3 get_s3.py ood-t_chopped val_chopped)      # copy get_s3.py there first
python3 extract.py $DATA/ood-t_chopped $OUT/ood-t_chopped
python3 analyze.py $OUT/ood-t_chopped ../results/stageA_ood-t.json
# forecasts: see code/inference/run_models.sh and extract_preds.py
python3 analyze.py $OUT/ood-t_chopped ../results/stageB_ood-t.json $PRED/ood-t
python3 explore.py $OUT/ood-t_chopped $PRED/ood-t ../results/explore_ood-t.json 64 401
python3 robust.py $OUT/ood-t_chopped $PRED/ood-t ../results/robust_ood-t.json 1000
python3 ladder.py $OUT/ood-t_chopped $PRED/ood-t ../results/ladder_ood-t.json --implant
python3 rearrange.py $OUT/ood-t_chopped $PRED/ood-t ../results/rearrange_ood-t.json --implant
python3 ladder_ci.py $OUT/ood-t_chopped $PRED/ood-t ../results/ladder_ci_ood-t.json --implant
python3 within_group.py $OUT/ood-t_chopped $PRED/ood-t ../results/within_ood-t.json
python3 metric_ladder.py $OUT/ood-t_chopped $PRED/ood-t ../results/metric_ood-t.json
python3 metric_clip_check.py $OUT/ood-t_chopped $PRED/ood-t ../results/metric_ood-t.json ../results/metric_clip_ood-t.json
```

The validation track uses the same commands with `val_chopped`, without `explore.py`, `within_group.py` and the
`--implant` option. Random draws are seeded. Software used: Python 3.12, numpy 2.0, scipy 1.17, scikit-learn 1.9, h5py 3.16
and matplotlib 3.11 for the analysis; earthnet-models-pytorch 0.1.0 for inference (timm 0.6.12, and timm 0.9 for
Contextformer).

## Data and third-party material

- GreenEarthNet minicubes and model checkpoints: Benson et al. (2024), https://github.com/vitusbenson/greenearthnet and
  https://doi.org/10.5281/zenodo.10793870. Neither is redistributed here.
- `code/inference/test_vi.py` and `test_vi9.py` are modified copies of `test.py` from the GreenEarthNet repository (MIT
  License, Copyright (c) 2024 Vitus Benson; text in `code/inference/LICENSE-greenearthnet`).
- `manuscript/figscripts/land110m.npz`: coastlines from Natural Earth (public domain).

## Licence

MIT (see `LICENSE`).
