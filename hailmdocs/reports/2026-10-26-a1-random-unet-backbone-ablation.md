# A1: pretrained vs random-init UNet backbone on NB

Date: 2026-10-26. Run on 2026-10-25 15:52 → 2026-10-26 06:38 on the RTX 3090 (training) and
both GPUs (inference). This answers reviewer R1 for the SOICT revision: under the paper's own
regime (frozen backbone, ControlNet-only training), do the SD1.5 UNet weights matter?

Plan: [docs/plans/2026-10-25-revision-code-plan.md](../plans/2026-10-25-revision-code-plan.md) §A1.

**Short answer.** No measurable benefit from the pretrained weights. On the headline metric
(learned MLP datum) the random-init arm is nominally better, but the paired 95 % CI on ΔMAE
spans 0 (random wins 23/42 rasters). On the fixed datum and on validation RMSE the random arm
is better with a CI that excludes 0. One seed per arm.

---

## 1. Setup

Two arms, identical except for the frozen UNet weights.

| | Pretrained arm (reference) | Random arm (new) |
|---|---|---|
| Experiment | `nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6` (trained 2026-08-11) | `nb_dtm_pixel_loss_10k_random_unet_lr1e-6` |
| Frozen UNet | SD1.5 `unet` weights | `UNet2DConditionModel.from_config(<SD1.5 unet config>)`, seed 42, saved to `<exp>/unet_random/` |
| ControlNet init | `ControlNetModel.from_unet(pretrained UNet)` | `ControlNetModel.from_unet(random UNet)` |
| UNet fingerprint | — | `e2af6c8b4c6a8f0b` (identical in dry run, all 3 pilots and the full run) |

Shared by both arms:
- VAE: NB LoRA VAE `models/vae_model_lora_nb_dtm_p1p99/best_model` (pretrained SD VAE + LoRA; the
  random arm does **not** randomise the VAE);
- text encoder: SD1.5, frozen, empty prompt;
- data: NB `train_ready_01m` patches, crop 512, `percentile` p1/p99, augmentation on;
- loss `pixel` (MAE 1.0 + Sobel grad 0.5), `prediction_type: sample`;
- batch 10 × grad-accum 2, fp16, seed 42, lr 1e-6, 10k updates, validation every 1000;
- best checkpoint by validation RMSE;
- MLP bound estimator `mlp_p1p99_v1`. It is DSM-only, so the random arm reuses the
  reference arm's trained MLP via `tools/rebind_bound_calibrator.py` (no retraining), then
  re-runs the end-to-end deployment gate against the random-arm ControlNet;
- test inference: 42 NB test rasters, single grid, tile 512 / overlap 128, `linear` blend,
  10 DDPM steps; one pass writes the learned-datum (`pred_dtm.tif`) and fixed-datum
  Δ = 1.2 m (`pred_dtm_legacy.tif`) predictions.

The random arm was launched with
`tools/train.py --config experiments/nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6/config.yaml --lr 1e-6 --set model.unet_init=random`,
i.e. the reference arm's frozen config plus the one flag. Inference loads the saved random
UNet through `model.unet_path`.

## 2. Learning-rate pilot

Three 1k-update pilots at lr ∈ {1e-6, 1e-5, 1e-4}, ranked by validation RMSE at step 1000
(one-step x̂0 with reference bounds; no test data used).

| lr | Val RMSE @1000 (m) | Outcome |
|---|---|---|
| **1e-6** | **1.3568** | stable; 0 skipped updates; loss 0.597 at step 1000 |
| 1e-5 | NaN | learned faster at first (loss 0.393 vs 0.940 for 1e-6 at step 300), then fp16 overflow at ~step 400: GradScaler scale → 0, 166 skipped updates, NaN loss |
| 1e-4 | NaN | diverged within 100 updates (scale 128 → 0, 166 skipped updates) |

**Caveat for the paper.** 1e-6 was chosen because it was the only lr that stayed finite in
fp16, not because it beat the others on a fair ranking. It also equals the reference arm's
lr, so the two arms are matched. Do not describe this as a three-way lr ranking. A
random arm trained with a stable higher lr (bf16, lower GradScaler growth, or gradient
clipping) could be better still; that was not tried.

Record: `experiments/nb_a1_random_unet_lr_choice.txt`. The NaN rows in that file contain
whole log lines instead of a number (parser quirk in `scripts/run_a1_random_unet.sh`
`pilot_report`); the choice itself is correct.

## 3. Training

| | Pretrained arm | Random arm |
|---|---|---|
| Val RMSE @1000 | 1.6698 | 1.3568 |
| Val RMSE @5000 | 1.0352 | 0.6723 |
| Val RMSE @10000 (= best) | 0.7991 | **0.5548** |
| Train loss @10000 | 0.3283 | 0.2879 |
| Skipped updates (10k) | — | 1 |
| Wall clock | 37 723 s | 38 120 s (incl. validation) |
| Peak VRAM (3090) | not recorded | 23 877 MiB |

The random arm's validation RMSE is lower at every checkpoint. Neither curve has
plateaued at 10k. Validation RMSE uses reference (target-derived) bounds, so it measures shape
only, not deployable accuracy.

Full random-arm curve (m): 1.357, 1.070, 0.882, 0.750, 0.672, 0.611, 0.584, 0.595, 0.563, 0.555.

## 4. Deployment gate (validation, 42 parents)

Both arms pass. One deterministic centre patch per validation parent; no test pixels read.

| Arm | Learned datum MAE / RMSE | Fixed datum MAE / RMSE |
|---|---|---|
| Pretrained | 2.1594 / 3.0652 | 4.2391 / 6.0587 |
| Random | 2.1279 / 2.7999 | 4.1573 / 5.9496 |

## 5. Test results (NB, 42 rasters, pixel-global)

| Datum | Arm | MAE | RMSE | ME | σ | \|e\| > 5 m |
|---|---|---|---|---|---|---|
| Learned (MLP p1/p99) | Pretrained | 1.8164 | 2.5208 | +0.4659 | 2.4774 | 5.51 % |
| Learned (MLP p1/p99) | **Random** | **1.7966** | **2.4249** | −0.2581 | 2.4111 | 4.80 % |
| Fixed (p5 + 1.2 m) | Pretrained | 4.5139 | 6.1005 | +3.6962 | 4.8533 | 40.52 % |
| Fixed (p5 + 1.2 m) | **Random** | **4.4442** | **6.0126** | +3.5217 | 4.8733 | 40.14 % |

\|e\| > 5 m = `frac_error_gt_5 + frac_error_lt_minus_5`. The pretrained-arm numbers are the
existing `results.json` files from 2026-08-12, not re-evaluated.

### Paired analysis (random − pretrained; negative = random better)

Per-raster deltas, bootstrap over the 42 rasters, 10 000 resamples, seed 0.

| Datum | MAE wins (random / pretrained) | ΔMAE mean [95 % CI] | RMSE wins | ΔRMSE mean [95 % CI] |
|---|---|---|---|---|
| Learned | 23 / 19 | −0.020 [−0.084, +0.042] | 23 / 19 | −0.078 [−0.165, +0.005] |
| Fixed | 33 / 9 | −0.070 [−0.090, −0.048] | 36 / 6 | −0.073 [−0.091, −0.053] |

The bootstrap ΔRMSE is the mean of per-raster RMSE deltas (−0.078), which differs from the
pixel-global RMSE difference in the table above (−0.096).

Files: `experiments/nb_dtm_pixel_loss_10k_random_unet_lr1e-6/comparison_vs_pretrained_{mlp,legacy}/comparison.json`.
In those files `calibrated` = random arm and `legacy` = pretrained arm (the tool's
argument names, not the datum).

## 6. Interpretation

- **Headline (learned datum): not distinguishable.** The CI on ΔMAE spans 0 and the win count
  is 23/42. Per the wording rules fixed in the plan before the run, this is the "CI spans 0"
  case: in the frozen-backbone regime, pretraining was not shown to matter; the gains come from
  the formulation and the datum.
- **Everything else leans towards random.** Fixed-datum CIs exclude 0 in favour of random,
  validation RMSE is 31 % lower, and the end-to-end gate is better. The paper must not claim
  the SD1.5 UNet weights are necessary.
- **A plausible reason (not tested).** With the UNet frozen and the ControlNet copied from it,
  the ControlNet does all the learning. A frozen random UNet is a fixed random feature mixer,
  and a ControlNet initialised from a random encoder has no natural-image prior to unlearn on
  single-channel elevation data. This is a hypothesis only; no experiment here isolates it.
- **What stays pretrained in both arms:** the LoRA-adapted VAE and the text encoder. A1 says
  nothing about whether the VAE prior matters.

## 7. Limits to state in the paper

- One seed per arm. The bootstrap CI covers raster-to-raster variation only, not training
  seed variation. No seed study was run, so the fixed-datum effect (≈ 0.07 m) may fall within
  seed noise.
- The lr pilot only showed that 1e-6 is the only stable lr in fp16 (§2).
- Frozen-backbone regime only. Training all ~1.2 B UNet + ControlNet parameters from scratch
  was out of budget.
- Both arms share the pretrained, LoRA-adapted VAE.
- NB only; no Potsdam/DALES repeat.

## 8. Runtime and memory (reviewer R4)

| Stage | GPU | Peak VRAM | Wall clock |
|---|---|---|---|
| Training, batch 10 × 2, fp16 | RTX 3090 | 23 877 MiB | 38 120 s |
| Inference, 42 rasters, 10 steps, 2 shards | RTX 5070 Ti + RTX 3090 | 14 726 MiB / 9 937 MiB | ≈ 3 120 s (05:36:46 → 06:28:47) |

From `gpu_train/gpu_peaks.json` and `gpu_infer/gpu_peaks.json`, sampled by
`scripts/monitor_gpu.py`. The 1 008 MiB on the 5070 Ti during training is the idle desktop, not
the run. Peaks are whole-device usage as reported by nvidia-smi, not just this process.

## 9. Provenance

- Commit `88f266c`, **dirty** (A1 code uncommitted at run time). Every stage's `git status`,
  working-tree diff and exact command are in
  `experiments/nb_dtm_pixel_loss_10k_random_unet_lr1e-6/provenance/`.
- Chain log: `logs/a1_all_20261025-1552.log`. Driver: `scripts/run_a1_random_unet.sh all`.
- Pilots: `experiments/nb_a1_random_unet_pilot1k_lr{1e-6,1e-5,1e-4}/`.
- Code added for A1: `model.unet_init` / `model.unet_path` config keys
  (`src/utils/config.py`), random-UNet + `from_unet` ControlNet path (`src/training/trainer.py`),
  `unet_path` threaded through `load_all_models` and the 7 model-loading tools,
  `tools/rebind_bound_calibrator.py`, the paired bootstrap CI in `tools/compare_evaluations.py`,
  `tests/test_unet_init.py`.

## 10. Paper fill-in (`main.tex`, `A1-PENDING`)

`tab:prior` panel (b), random-arm row:

| Learned MAE | Learned RMSE | σ | \|e\|>5 m | Fixed MAE | Fixed RMSE | Best val RMSE |
|---|---|---|---|---|---|---|
| 1.797 | 2.425 | 2.411 | 4.80 % | 4.444 | 6.013 | 0.555 |

Text: lr 1e-6 (1e-5 and 1e-4 diverged under fp16); random wins 23/42 rasters on learned-datum
MAE, ΔMAE −0.020 m, 95 % CI [−0.084, +0.042]. Use the "CI spans 0" wording, and report the
fixed-datum and validation results as favouring the random arm.
