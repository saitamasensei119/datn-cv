# All-datasets results summary — diffusion model vs. morphological and segmentation baselines

**Date:** 2026-09-09
**Status:** point-in-time roundup of every result currently on disk, across all three
approaches (diffusion ControlNet, PMF-DTM morphological filter, UperNet segmentation) and
all datasets (Potsdam, DALES, NB, plus the two out-of-domain scenes Des Moines and Kho
Xang/ISUT). Like all reports in this directory, it is **not** kept in sync with the code —
numbers here reflect the experiment/result directories as they existed on this date. Every
number is cited to its source file; where an older narrative report disagreed with the
current primary file, that is flagged rather than silently resolved.

All metrics are in metres unless noted. "DTM" = absolute bare-earth elevation target;
"nDSM" = height-above-ground target (`nDSM = DSM − DTM`). Where a method's evaluation
target differs (e.g. the segmentation baseline reports nDSM where the diffusion model's
comparable run reports DTM), both rows are kept and labelled — don't average across
target types.

## 1. The three approaches

| Approach | What it does | Frozen method report |
|---|---|---|
| **Diffusion (ControlNet + SD1.5)** | The project's primary model: LoRA-tuned single-channel VAE + frozen SD1.5 UNet/text-encoder, ControlNet trained to denoise DTM/nDSM conditioned on the DSM. | (this repo's main model; see [AGENTS.md](../../AGENTS.md), [README.md](../../README.md)) |
| **PMF-DTM (morphological filter)** | Classical baseline: progressive grayscale morphological opening with growing window sizes and a slope-scaled height threshold to classify ground vs. non-ground, then nearest-neighbor/IDW fill + light Gaussian smoothing. | [2026-06-27-pmf-dtm-morphological-baseline](2026-06-27-pmf-dtm-morphological-baseline.md) |
| **Segmentation (UperNet + ConvNeXt)** | Alternative baseline: binary ground/non-ground pixel classifier, DTM reconstructed by keeping DSM elevation at ground pixels and EDT-filling + smoothing the rest; nDSM derived as `DSM − DTM_pred`. | [2026-06-27-segmentation-dtm-baseline](2026-06-27-segmentation-dtm-baseline.md) |

## 2. Master comparison table

Best/authoritative run per dataset × approach, MAE (RMSE) in metres, all on held-out
test data unless noted otherwise.

| Dataset / scene | Target | Diffusion (best) | PMF-DTM (current, bug-fixed) | Segmentation (UperNet) |
|---|---|---|---|---|
| **Potsdam** (14 test tiles, in-domain) | DTM | **0.6047 (1.2264)** | 4.262 (10.354) | — |
| Potsdam | nDSM | **0.3994 (1.1631)** (derived, clipped) | — | 1.2141 (3.2511) |
| **DALES** (11 held-out tiles, in-domain) | DTM | 0.6092 (1.0433); 0.4827 with shifted-max fusion | **0.307 (1.330)** | 0.4004 (1.0121) |
| DALES | nDSM | — | — | 0.3981 (1.0083) |
| **NB** (42 held-out tiles, in-domain) | DTM | **1.8164 (2.5208)** (MLP-calibrated) | 3.840 (5.529) | 2.3085 (3.9389) |
| NB | nDSM | — | — | 2.2786 (3.8528) |
| **Des Moines** (cross-dataset, Potsdam-trained model) | DTM | **2.1904** | 1.076 (4.587) | — |
| Des Moines | nDSM | 2.1369 (clipped) | — | 1.0955 (3.1909) |
| **Kho Xang / ISUT** (cross-dataset, Potsdam-trained model) | DTM | 0.4148 | 0.656 (5.700) | — |
| Kho Xang / ISUT | nDSM | **0.3632** (clipped) | — | **0.6307 (1.4294)** |

**Reading this table:**
- **Potsdam (in-domain):** diffusion wins clearly on both targets — PMF is ~7× worse on
  DTM, segmentation ~3× worse on nDSM. Potsdam is the densest urban scene (largest
  buildings), which is exactly where PMF's height-correlated error grows fastest (see
  §4.2) and where a learned generative prior helps most.
- **DALES (in-domain): the two baselines actually beat the currently-reported diffusion
  run** (PMF 0.307 m, segmentation 0.40 m, vs. diffusion's default-config 0.609 m). The
  diffusion model does catch up with post-hoc shifted-grid fusion (0.483 m,
  `evaluation_full_test_shifted_max`), but that isn't the default reported configuration.
  DALES is comparatively open/low-relief terrain, which favors classical/segmentation
  methods; this is the one dataset where the diffusion model is not the strongest option
  out of the box.
- **NB (in-domain):** diffusion wins again, but only once MLP bound-calibration is
  applied (1.82 m); the uncalibrated base run (4.46 m) is *worse* than both baselines.
  NB is a hard, heavily-vegetated dataset for every method — PMF's error is large and
  height-correlated (§4.2), segmentation's MAE (2.3 m) is also markedly worse than on
  DALES, and even the calibrated diffusion model's 1.82 m is well above its Potsdam/DALES
  numbers.
- **Cross-dataset generalization (Des Moines, Kho Xang/ISUT):** all three methods here
  are using a **Potsdam-trained** model/filter/segmenter evaluated zero-shot on unrelated
  scenes. PMF and segmentation edge out the Potsdam-trained diffusion model on Des Moines;
  on Kho Xang/ISUT the diffusion model's nDSM number (0.3632 m) is the best single result
  in this whole report, but segmentation's DTM-equivalent number is close behind. No
  DALES- or NB-trained model has been cross-tested on these two scenes.

## 3. Per-dataset detail

### 3.1 Potsdam

- Best diffusion model: `experiments/potsdam_dtm_pixel_loss_20k` (pixel loss, mae+grad,
  20k iters, percentile normalization, DTM target). DTM MAE 0.6047 m, RMSE 1.2264 m
  (`experiments/potsdam_dtm_pixel_loss_20k/potsdam_eval/dtm/evaluation/results.json`);
  derived nDSM (clipped ≥0) MAE 0.3994 m, RMSE 1.1631 m (`.../ndsm_clipped/evaluation/results.json`).
- Second-best: `potsdam_dtm_msdag_loss_20k` (msdag loss instead of pixel), DTM MAE
  0.6181 m — consistently ~2–5% worse than pixel loss on every scene tested.
  `potsdam_dtm_pixel_l1_l2` and `potsdam_dtm_pixel_l1_l2_grad` are earlier loss-weight
  ablations, both superseded.
- Directly nDSM-trained models (`potsdam_msdag_loss_20k`, `potsdam_pixel_loss_fixed_20k`,
  both `log_global` norm) are far worse (MAE 2.6–4.0 m on Potsdam test, MAE 10–12 m on
  Des Moines) than deriving nDSM from the DTM-target model. `potsdam_ndsm_msdag_percentile`
  (percentile norm on nDSM target) and `potsdam_noise_loss` (epsilon-prediction loss) are
  **failed/degenerate runs** (MAE 29 m and 38 m respectively) — listed for completeness,
  not usable results.
- Fusion-mode ablation on the best model (`potsdam_blending_experiment/*/evaluation_dtm`):
  linear 0.6338, max 0.7616, mean 0.6317, median 0.6277, min 0.5433 m. `min` is
  numerically best but is not the adopted default (`linear`).
- PMF-DTM: `results/outputs/morphological_baseline/` — Potsdam Test Aggregate MAE
  4.262 m, RMSE 10.354 m, mean error +3.965 m (systematic overshoot — PMF over-estimates
  ground height under buildings). Best params: windows [2,4,8,16,32] m,
  initial_threshold 0.5 m, slope 0.05, max_threshold 2.0 m.
- Segmentation: `segmentation/evaluation_rasters/results.json` — nDSM MAE 1.2141 m, RMSE
  3.2511 m, 14 tiles, dated 2026-06-27 (unchanged since the frozen report).
- **Doc-drift flag:** `docs/reports/2026-06-06-potsdam-dtm-vs-ndsm-target-20k.md` cites
  Potsdam-test nDSM MAE 0.42257 m for this same model, from an evaluation directory layout
  (`evaluation_potsdam_tiles_ndsm_full_metrics/`) that no longer exists in the current
  tree. The current primary file gives 0.3994 m (clipped). Treat the number in this report
  as current; the June doc's decimal is stale.

### 3.2 DALES

- Best full-test-set diffusion model: `dales_dtm_pixel_loss_20k_resume12000_aug_20260702_121826`
  (pixel loss, lr 5e-6, 20k iters, resumed from a 12k checkpoint, percentile norm). Full
  test (11 images, 273.5M px): MAE 0.6092 m, RMSE 1.0433 m
  (`.../dales_01m_dtm/evaluation_full_test/results.json`). With `shifted_max` bias-corrected
  fusion: MAE 0.4827 m (`evaluation_full_test_shifted_max/results.json`) — best number found
  for this checkpoint, but not the default reported config.
- Newer run `dales_dtm_pixel_loss_10k_vae_potsdam_p1p99_lr1e6_leakfree_20260815` uses a
  leakage-free split and has **no full-test aggregate** — only single-tile diagnostics, and
  its own MLP-calibration deployment gate **failed**
  (`calibration/mlp_p1p99_v1/deployment_gate.json`: `"end_to_end_gate_passed": false`,
  calibrated MAE 0.888 m vs. legacy-bound MAE 0.639 m on a 5-tile sample). This is the
  newest DALES training run but is blocked/in-progress, not a reportable result.
- `dales_dtm_pixel_percentile_1024_lr1e6_baseweights_from_best_2000_20260706` (2k
  fine-tune from an earlier checkpoint): full-test steps10 MAE 1.1993 m — worse than the
  20k-resume run, superseded.
- PMF-DTM (bug-fixed, current): `results/baselines/morph_dales/` — MAE 0.307 m, RMSE
  1.330 m, 11 scenes, 273.5M px. Best params: windows [2,4,8,16,32] m, initial_threshold
  0.15 m, slope 0.05, max_threshold 1.0 m. Errors stay under RMSE 4 m even in the tallest
  height bin (10–15 m) — DALES terrain is comparatively open, which is why PMF does so
  well here relative to Potsdam.
- Segmentation (new, produced 2026-09-09, not in the frozen report): DTM MAE 0.4004 m,
  RMSE 1.0121 m; nDSM MAE 0.3981 m, RMSE 1.0083 m
  (`segmentation/runs/dales_seg/evaluation_full_test_{dtm,ndsm}/results.json`). Training:
  UperNet+ConvNeXt, 30 epochs, best mIoU 0.9022 @ epoch 23.
- **Bug-fix flag:** an uncommitted fix to `results/baselines/run_morphological_baseline.py`
  (`fill_nodata`) replaced a `0.0`-prefill before `rasterio.fill.fillnodata` with an EDT
  nearest-neighbor prefill. The old prefill left large non-ground holes (e.g. whole
  forested tiles) at elevation 0 m for gaps wider than the 10 m search radius. The
  pre-fix run (`results/baselines/morph_dales_prefill_bug/`) shows MAE 0.481 m, RMSE
  3.356 m — clearly worse, especially in RMSE (outlier-sensitive). The fixed run above is
  the authoritative one.

### 3.3 NB (New Brunswick)

- Best diffusion model: `nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6` (pixel loss, lr 1e-6,
  10k iters, NB-specific VAE) **with MLP bound-calibration**: full test (42 images, 1.04B
  px) MAE 1.8164 m, RMSE 2.5208 m
  (`.../evaluation_nb_test_mlp_p1p99_linear/results.json`). Its own calibration validation
  gate passed (`calibration/mlp_p1p99_v1/validation_metrics.json`:
  `bound_gate_passed: true`, MLP RMSE 2.18–2.51 m vs. legacy 7.5–8.1 m). The
  legacy-bound-estimate variant of the *same* checkpoint is markedly worse: MAE 4.5139 m
  (`evaluation_nb_test_legacy_p5_plus_1p2_linear/results.json`) — calibration is what makes
  this model competitive, not the checkpoint alone.
- Earlier/uncalibrated diffusion baseline `nb_dtm_pixel_loss_20k_base_steps10` (Potsdam
  VAE, 20k iters): full test MAE 4.4614 m, RMSE 6.0406 m — *worse than both baselines*
  below, and generalizes very poorly off-domain (Kho Xang cross-eval: MAE 80.6 m).
  `nb_dtm_pixel_loss_20k_vae_nb_p1p99` (NB-specific VAE, no calibration) has **no
  evaluation directory at all** — trained but never evaluated.
- PMF-DTM (bug-fixed, current): `results/baselines/morph_nb/` — MAE 3.840 m, RMSE
  5.529 m, mean error −3.785 m, 42 scenes, 1.04B px. Best params: windows
  [2,4,8,16,32] m, initial_threshold 0.15 m, slope 0.03, max_threshold 1.0 m. Even the
  fixed run shows large, height-correlated negative bias (0–2 m bin: MAE 0.22 m; 15–20 m
  bin: MAE 8.43 m) — NB's forested/vegetated terrain is genuinely hard for PMF, separate
  from the fillnodata bug.
- Pre-fix run (`morph_nb_prefill_bug/`) was catastrophically worse: MAE 18.673 m, RMSE
  61.521 m, mean error +12.62 m — same 0.0-prefill bug as DALES, much more severe here
  because NB has larger contiguous non-ground (canopy) regions. Superseded; not usable.
- Segmentation (new, produced 2026-09-09, not in the frozen report): DTM MAE 2.3085 m,
  RMSE 3.9389 m; nDSM MAE 2.2786 m, RMSE 3.8528 m
  (`segmentation/runs/nb_seg/evaluation_full_test_{dtm,ndsm}/results.json`). Training:
  UperNet+ConvNeXt, 30 epochs, best mIoU 0.7941 @ epoch 30 (visibly harder to segment than
  DALES's 0.9022).

### 3.4 Cross-dataset scenes (Des Moines, Kho Xang/ISUT)

Both are single external rasters with no dedicated training run; they test zero-shot
generalization of the **Potsdam-trained** diffusion model (`potsdam_dtm_pixel_loss_20k`),
the **Potsdam-fit** PMF parameters, and the **Potsdam-trained** segmentation model.
"ISUT" and "Kho Xang" refer to the same private scene (confirmed by the PMF baseline
report's "ISUT (Khoxang)" naming).

- Des Moines: diffusion DTM MAE 2.1904 m / nDSM-clipped 2.1369 m; PMF MAE 1.076 m, RMSE
  4.587 m; segmentation nDSM MAE 1.0955 m, RMSE 3.1909 m.
- Kho Xang/ISUT: diffusion DTM MAE 0.4148 m / nDSM-clipped **0.3632 m** (best cross-dataset
  number in this report); PMF MAE 0.656 m, RMSE 5.700 m; segmentation nDSM MAE 0.6307 m,
  RMSE 1.4294 m.
- No DALES- or NB-trained model, PMF fit, or segmentation model has been cross-tested on
  these two scenes — all cross-dataset numbers above are Potsdam-origin only.
- Qualitative full-scene renders exist for these two scenes plus Potsdam tile `02_13` in
  `results/thesis_images/` and `results/sample_gt_pred_data/` (diffusion model only); no
  equivalent DALES/NB qualitative panels exist yet.

## 4. Known gaps, failed runs, and things to re-verify

1. **`nb_dtm_pixel_loss_20k_vae_nb_p1p99`** (diffusion, NB) — trained but never evaluated;
   no `evaluation*` directory exists under it.
2. **`dales_dtm_pixel_loss_10k_vae_potsdam_p1p99_lr1e6_leakfree_20260815`** (diffusion,
   newest DALES leakage-free run) — no full-test aggregate; its own calibration
   deployment gate failed. Blocked, not a result.
3. **`potsdam_ndsm_msdag_percentile`** and **`potsdam_noise_loss`** (diffusion) — failed/
   degenerate training runs (MAE 29 m and 38 m). Kept for completeness only.
4. **Morphological baseline bug fix is uncommitted** — `results/baselines/run_morphological_baseline.py`'s
   `fill_nodata` EDT-prefill fix has not been committed to git as of this report. The
   `*_prefill_bug` result directories are the pre-fix numbers and should not be cited as
   current DALES/NB PMF performance.
5. **Segmentation DALES/NB results are new and uncommitted** — produced by untracked
   `segmentation/train_segmentation.py` and `run_seg_pipeline.sh`, and by a modified
   `segmentation/run_raster_inference_evaluation.py` / `tools/evaluate.py`. Not yet folded
   into the 2026-06-27 frozen segmentation report (which only covers Potsdam/Des
   Moines/Kho Xang).
6. **No segmentation or PMF result exists for a hypothetical "ISUT-trained" or
   "DALES/NB → Des Moines/Kho Xang" cross-check** — every cross-dataset number in this
   report is Potsdam-origin.
7. **Doc drift**: `docs/reports/2026-06-06-potsdam-dtm-vs-ndsm-target-20k.md`'s Potsdam-test
   nDSM decimal (0.42257 m) no longer matches the current primary evaluation file
   (0.3994 m) and cites a directory layout that no longer exists. Per this repo's
   "verify before asserting" convention, the number in §3.1 above (sourced from the
   current `results.json`) is what should be quoted going forward.
8. **Pipeline v2** (`docs/reports/2026-08-09-pipeline-v2-fix-plan.md`) is an approved but
   unimplemented redesign — every result in this report is on the legacy (v1) pipeline.

## Sources

All numbers above were extracted directly from primary metric files (`results.json`,
`results_summary.txt`, `*_metrics_aggregate.csv`, `training_summary.json`,
`deployment_gate.json`, `validation_metrics.json`) under `experiments/`,
`results/baselines/`, `results/outputs/morphological_baseline/`, and `segmentation/`, with
exact paths cited inline above. Frozen narrative reports in this directory were used only
for method descriptions and cross-checking, never as a substitute for reading the current
files.
