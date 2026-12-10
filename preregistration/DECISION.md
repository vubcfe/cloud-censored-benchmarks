# Pilot decision (applied 2026-12-10 16:19 +0700)

Rule: PREREG_PILOT.md (frozen 2026-12-10 15:04:49 +0700) with Addenda 1–3. Source: results/stageB_ood-t.json.

- Condition 1 (some decision pair has a naive/IPW order flip or v* < v_0.95): **met**. No order flips, but all 10
  decision pairs among {Contextformer, ConvLSTM, PredRNN, SimVP, persistence} have breakdown quantile q* < 0.95
  (range 0.50 to 0.85; Contextformer vs persistence 0.851).
- Condition 2 (implant coverage at post-implant v_0.99 ≥ 0.95): **met**, 0.991.
- **Decision: PASS-strong.** Continue to the full paper. Per the PREREG, val_chopped is now run as the second split.

Inference check: official eval.py on all pixels gives RMSE Contextformer 0.1410, PredRNN 0.1477, SimVP 0.1447,
ConvLSTM 0.1663 (results/official_eval_ood-t/), matching the sampled benchmark RMSE
(0.1398, 0.1437, 0.1431, 0.1651).

Caveats to carry into the paper:
- The pre-registered bound is the per-cell outer bound; it is not sharp when the adversarial endpoint alternates
  between steps of one pixel. A sharp chain bound is computed afterwards as an exploratory refinement.
- The implant changes the speed calibration little (66 of 1904 minicubes implanted).
- PredRNN vs SimVP: naive ΔMSE CI excludes 0, IPW CI includes 0 (cube and location clusters).
