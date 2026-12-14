# Experiments, Results and Baselines

**Date:** 2026-09-12 · **Scope:** a consolidated record of every experiment on disk —
the ControlNet/diffusion runs with their exact parameters, the classical and
segmentation baselines with their results, and a description of how each baseline
method works.

This is a frozen report: it describes the state of the repository on the date above and
is not kept in sync with later code changes. For the method itself see
[Technical Design](../technical_design.md).

**Part A — [Experimental Results](#experimental-results)** · **Part B — [Baseline methods](#baseline-methods)**

---

## Experimental Results

Consolidated record of every experiment on disk in this repository as of **2026-09-12**:
the diffusion (ControlNet + SD1.5) runs, the classical filter baselines (PMF, SMRF, SBM)
and the semantic-segmentation baseline (UperNet + ConvNeXt).

**Provenance rule used here.** Every number below was read from a primary metric file
(`results.json`, `morph_test_metrics_aggregate.{json,csv}`, `validation_metrics.json`,
`best_parameters.json`) or from a frozen report in `docs/reports/`, and the source is
cited in-line. Where a report and a primary file disagree, both are shown and the
disagreement is flagged. Missing numbers are marked "not run" / "not evaluated" rather
than estimated.

All values are in **metres** unless stated. Sign convention: `error = pred − gt`, so
positive bias = prediction too high. Aggregation is `pixel_global` (pooled over all
pixels of all test rasters) unless noted.

---

### 1. Datasets

Sources: `docs/datasets.md`, `configs/datasets/*.yaml`, and the pixel counts recorded in
the evaluation `results.json` files.

| Dataset | Native res. | Raw form | Target(s) | Unit | `crop_size` / tile | Splits used | Test size (as evaluated) | Overlay |
|---|---|---|---|---|---|---|---|---|
| **Potsdam** (ISPRS) | 0.05 m | `.copc.laz` point clouds → rasters | DTM and nDSM | m | 512 | Geographic: val = `_12` column; ISPRS test tiles held out. 5472 patches at stride 512 (train 2592 / val 864 / test 2016) | 14 rasters, 503,994,000 px | `potsdam_dtm.yaml`, `potsdam_ndsm.yaml` |
| **DALES** | 0.1 m | MATLAB `.mat` rasters (georef reconstructed from filenames) | DTM and nDSM | m | 512, overlap 256 | original `split_dataset.json` (train 6859 / val 1000 patches, 19 train parents / 10 val parents) **and** `split_dataset_leakage_free_v1.json` (train 6859 / val 500, 5 val parents) | 11 rasters (original `test_full_split_dataset.json`), 273,461,746 px in diffusion eval / 273,471,729 px in baseline eval; **6 rasters** (leak-free), 149,056,086 px | `dales_01m_dtm.yaml`, `dales_01m_ndsm.yaml` |
| **NB** (New Brunswick) | 0.1 m | MATLAB `.mat` rasters | DTM and nDSM | m | 512, overlap 256 | `split_dataset.json` | 42 rasters, 1,043,708,400 px | `nb_01m_dtm.yaml`, `nb_01m_ndsm.yaml` |
| **Des Moines** | 1.0 m | single large GeoTIFF (~900 MB, 15000×15000) | evaluated as DTM and nDSM | m | tiled inference only | no training split — zero-shot scene | 1 raster, 225,000,000 px | none (external scene) |
| **Kho Xang / ISUT** | 0.3 m | single GeoTIFF `Khoxang_H6_DSM_resample_03m.tif` | evaluated as DTM and nDSM | m | tiled inference only | no training split — zero-shot scene | 1 raster, 6,110,151 px | none (external scene) |
| **US** (`new_data`) | not recorded in the tracked configs | GeoTIFF DSM/nDSM pairs | nDSM | **ft** | 704 | `datasets/new_data/split_dataset.json` | **no evaluation results exist on disk** | `us_new_data.yaml` |

Notes:
- "Kho Xang" and "ISUT (Khoxang)" are the same private scene; the baseline scripts label
  it `ISUT (Khoxang)`.
- The US dataset is wired into the config system (`us_new_data.yaml`: `dsm_global_min
  760.0`, `dsm_global_max 1450.0`, `dtm_global_min 0.0`, `dtm_global_max 650.0`, unit
  `ft`) but **no experiment directory or metric file for it exists** in this checkout. The
  2026-06-02 report explicitly excluded `us_new_data` runs for lacking inference/eval
  outputs. Treat US as an unreported dataset.
- Potsdam global bounds used for `log_global` (`potsdam_ndsm.yaml`): DSM [0, 107] m, nDSM
  [0, 73] m. The 2026-07-10 normalization report additionally derives DTM global max
  ≈ 50.60 m (rounded to 51 m) from the train patches; that bound is not in a tracked
  config.
- DALES/NB test rasters are deliberately kept whole (not cropped), forcing the tiled
  inference path at evaluation time (`docs/datasets.md`).

#### Elevation bins (per-height-bin reporting)

From `configs/datasets/*.yaml`:

| Dataset | `evaluation.elevation_bins` |
|---|---|
| Potsdam DTM | `[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]` |
| Potsdam nDSM | `[-50, 0, 2, 5, 10, 20, 40, 80, 120, 160]` |
| DALES DTM | `[-50, 0, 10, 20, 30, 40, 50, 75, 100, 125, 150]` |
| DALES nDSM | `[-50, 0, 2, 5, 10, 20, 40, 80, 120, 160]` |
| NB DTM | `[-50, 0, 25, 50, 75, 100, 150, 200, 250, 300, 350, 400]` |
| NB nDSM | `[-50, 0, 2, 5, 10, 20, 40, 80, 120, 200, 300]` |

---

### 2. Metrics and evaluation variants

#### 2.1 Metrics actually implemented

Read from `src/evaluation/metrics.py` (`MetricAccumulator.metrics()`). Every evaluation
`results.json` in this repo carries exactly this set.

| Key | Definition |
|---|---|
| `mae` | mean of `|pred − gt|` |
| `mse` | mean of `(pred − gt)²` |
| `rmse` | `sqrt(mse)` |
| `mean_error` | mean of `pred − gt` (signed bias) |
| `median_error` | median of `pred − gt` |
| `std_error` | `sqrt(max(mse − mean_error², 0))` |
| `p95_abs_error`, `p99_abs_error` | 95th / 99th percentile of `|pred − gt|` |
| `frac_error_gt_2`, `frac_error_lt_minus_2` | fraction of pixels with error `> +2 m` / `< −2 m` |
| `frac_error_gt_5`, `frac_error_lt_minus_5` | fraction of pixels with error `> +5 m` / `< −5 m` |
| `count` / `valid_pixels` | number of pixels entering the statistics |
| `aggregation` | always `"pixel_global"` |
| `quantile_method` | always `"histogram_approx"` |
| `hist_bin_width` | `0.01` (m) |

Implementation details that matter when quoting numbers:
- **Exact vs. approximate.** MAE, MSE, RMSE, mean error and the four fractions are exact
  streaming sums. **Median, P95 and P99 are histogram approximations** on a fixed grid
  (signed range [−1000, 1000] m, absolute range [0, 1000] m, bin width 0.01 m), which is
  why percentile values in the JSONs always land on `x.xx5` boundaries.
- **Valid mask** (`_valid_mask`): a pixel counts only if both `pred` and `gt` pass
  `src/data/nodata.valid_mask` *and* are `< 10000`. The segmentation report documents the
  same `(−10000, 10000)` convention.
- **Shape mismatch** falls back to a top-left crop with a warning (`_align_shapes`) — a
  silent-corruption risk if rasters are not co-registered.
- **Per-elevation-bin metrics** (`calculate_metrics_by_elevation`) bin by the GT array,
  or by a supplied `bin_arr` (the classical baselines bin DTM error by reference nDSM
  height). Output goes to `elevation_analysis.csv` / `morph_height_bin_metrics.csv`.
- Two aggregations are written into each `results.json` summary: `avg_*` (pixel-global,
  used throughout this document) and `tile_avg_*` (unweighted mean over rasters). They
  differ noticeably for RMSE — e.g. Potsdam best model `avg_rmse` 1.2264 vs
  `tile_avg_rmse` 1.0882.

#### 2.2 The three evaluation variants

A DTM-target model is reported three ways (directories `…/dtm/`, `…/ndsm_unclipped/`,
`…/ndsm_clipped/`; `nDSM = DSM − DTM`):

| Variant | What is compared | Relationship |
|---|---|---|
| **DTM** | `pred_dtm` vs GT DTM | the model's native output |
| **nDSM unclipped** | `DSM − pred_dtm` vs GT nDSM | numerically identical to DTM in MAE/RMSE, **bias flips sign** (confirmed on every pair on disk, e.g. Potsdam 0.6047/1.2264 bias +0.5943 → 0.6047/1.2264 bias −0.5943) |
| **nDSM clipped** | `max(0, DSM − pred_dtm)` vs GT nDSM | clipping negative heights to 0 removes part of the error; always the most favourable number (Potsdam 0.3994/1.1630) |

Because of this, **an nDSM-clipped number is not comparable with a DTM number** and the
two must never be averaged. The target label and prediction filename are resolved from
`data.dtm_dir` by `src/utils/target.py`, and each `results.json` summary records
`target`, `target_slug` and `prediction_filename`.

---

### 3. Master results tables

#### 3.1 Diffusion (ControlNet + SD1.5) — Potsdam

Shared setup for all Potsdam runs (`experiments/*/config.yaml`): SD1.5 base,
LoRA VAE `models/vae_model_lora_potsdam/best_model`, 3 conditioning channels,
crop 512, tile 512, overlap 128, `fusion_mode: none`, seed 42, fp16,
`dtm_relief_delta: 1.2`.

| Run | Target | Norm | Loss (weights) | lr | steps | batch × accum | infer steps | Blend/fusion | Eval set | MAE | RMSE | bias | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `potsdam_dtm_pixel_loss_20k` | DTM | percentile P1/P99 | pixel, mae 1.0 / grad 0.5 | 5e-6 | 20 000 (resumed from ckpt-8000) | 10 × 2 | 50 | shifted_median | Potsdam test (14) | **0.6047** | 1.2264 | +0.5943 | `potsdam_eval/dtm/evaluation/results.json` |
| ↑ same, nDSM-clipped view | nDSM | — | — | — | — | — | 50 | shifted_median | Potsdam test | **0.3994** | 1.1630 | −0.3890 | `potsdam_eval/ndsm_clipped/…/results.json` |
| ↑ same, nDSM-unclipped view | nDSM | — | — | — | — | — | 50 | shifted_median | Potsdam test | 0.6047 | 1.2264 | −0.5943 | `potsdam_eval/ndsm_unclipped/…/results.json` |
| ↑ same, `fusion none` + linear blend | DTM | — | — | — | — | — | 50 | linear, fusion none | Potsdam test | 0.6331 | 1.4057 | +0.6067 | `calib_potsdam/evaluation_dtm_legacy/results.json` |
| `potsdam_dtm_msdag_loss_20k` | DTM | percentile | msdag, mae 1.0 / grad 0.5, scales 1.0,0.5,0.25 | 5e-6 | 20 000 (best = step 14000) | 10 × 2 | 50 | shifted_median | Potsdam test | 0.6181 | 1.2352 | +0.6101 | `potsdam_eval/dtm/evaluation/results.json` |
| ↑ nDSM-clipped | nDSM | — | — | — | — | — | 50 | — | Potsdam test | 0.4189 | 1.1755 | −0.4109 | `.../ndsm_clipped/…` |
| `potsdam_dtm_pixel_l1_l2` | DTM | percentile | pixel, mae 1.0 / mse 1.0 / grad 0.5 | 5e-6 | 20 000 | 10 × 2 | 50 | — | Potsdam test (nDSM view) | 0.4349 | 1.1602 | −0.4155 | `evaluation/results.json` |
| `potsdam_dtm_pixel_l1_l2_grad` | DTM | percentile | pixel, mae 1.0 / mse 1.0 / grad 1.0 | 5e-6 | 20 000 | 10 × 2 | 50 | — | Potsdam test (nDSM view) | 0.4424 | 1.1672 | −0.4254 | `evaluation/results.json` |
| `potsdam_pixel_loss_fixed_20k` | **nDSM** | log_global | pixel, mae 1.0 / grad 0.5 | 5e-6 | 20 000 | 10 × 2 | 50 | — | Potsdam test | 4.0180 | 5.2448 | +3.5368 | `potsdam_eval/ndsm/evaluation/results.json` |
| `potsdam_msdag_loss_20k` | **nDSM** | log_global | msdag | 5e-6 | 20 000 | 10 × 2 | 50 | — | Potsdam test | 2.6351 | 3.2183 | +2.2028 | `potsdam_eval/ndsm/evaluation/results.json` |
| `potsdam_ndsm_msdag_percentile` | nDSM | **percentile** | msdag | 2e-5 | 10 000 | 4 × 2 | 50 | — | Potsdam test | 29.1074 | 29.6770 | +29.0685 | **degenerate run** — `potsdam_eval/evaluation/results.json` |
| `potsdam_noise_loss` | nDSM | percentile | **noise** (`prediction_type` absent from the frozen config) | 2e-5 | 10 000 | 8 × 2 | 50 | — | Potsdam test | 38.3337 | 38.5572 | n/a | **failed run** — `evaluation/results.json` |

Cross-dataset (zero-shot) evaluation of the two Potsdam DTM models:

| Model | Scene | Variant | MAE | RMSE | bias | Source |
|---|---|---|---|---|---|---|
| `potsdam_dtm_pixel_loss_20k` | Des Moines | DTM | 2.1904 | 3.5302 | −2.0098 | `des_moines_eval/dtm/…` |
| ″ | Des Moines | nDSM clipped | 2.1369 | 3.5249 | +2.0641 | `des_moines_eval/ndsm_clipped/…` |
| ″ | Kho Xang | DTM | 0.4148 | 0.5607 | +0.2358 | `kho_xang_eval/dtm/…` |
| ″ | Kho Xang | nDSM clipped | **0.3632** | 0.5366 | −0.1500 | `kho_xang_eval/ndsm_clipped/…` |
| `potsdam_dtm_msdag_loss_20k` | Des Moines | DTM | 2.1653 | 3.5143 | −1.9925 | `des_moines_eval/dtm/…` |
| ″ | Kho Xang | DTM | 0.4430 | 0.5889 | +0.2750 | `kho_xang_eval/dtm/…` |
| `potsdam_pixel_loss_fixed_20k` (nDSM) | Des Moines | nDSM | 10.6635 | 11.2141 | +9.8852 | `des_moines_eval/ndsm/…` |
| ″ | Kho Xang | nDSM | 6.5601 | 7.6330 | +6.5496 | `kho_xang_eval/ndsm/…` |
| `potsdam_msdag_loss_20k` (nDSM) | Des Moines | nDSM | 12.0802 | 12.5846 | +11.4167 | `des_moines_eval/ndsm/…` |
| ″ | Kho Xang | nDSM | 3.4776 | 4.5920 | +3.3666 | `kho_xang_eval/ndsm/…` |
| `potsdam_ndsm_msdag_percentile` | Kho Xang | nDSM | 11.4774 | 12.1527 | +11.3784 | degenerate run |

> **Doc-drift note.** `docs/reports/2026-06-06-potsdam-dtm-vs-ndsm-target-20k.md` quotes
> Potsdam-test nDSM MAE **0.42257** / RMSE 1.148325 for `potsdam_dtm_pixel_loss_20k`, from
> an evaluation directory (`evaluation_potsdam_tiles_ndsm_full_metrics/`) that no longer
> exists. The current primary files give 0.3994 (clipped) and 0.6047 (unclipped). The
> 2026-06-02 summary's 1.148 / 0.422 is the same stale figure. Its `linear`-fusion twin
> (0.4226 / 1.3439) is on disk under `potsdam_blending_experiment/linear/evaluation_ndsm_clipped/`.
> The 09-09 report flags this drift; the current-file numbers are authoritative.

#### 3.2 Diffusion — DALES

| Run | Split | VAE | Loss | lr | steps | batch × accum | crop/tile | infer steps | Denorm bound | Blend / fusion | Test set | MAE | RMSE | bias | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dales_dtm_pixel_loss_20k_resume12000_aug_20260702_121826` | original (leaky) | Potsdam LoRA | pixel 1.0/0.5 | 5e-6 | 20 000 (resumed from ckpt-12000) | 10 × 2 | 512 / 512, ov 128 | 50 | legacy `dsm_p5 + 1.2` | linear | 11 tiles | 0.6092 | 1.0433 | −0.2962 | `dales_01m_dtm/evaluation_full_test/results.json` |
| ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | **shifted_max** | 11 tiles | **0.4827** | 0.9544 | +0.1207 | `evaluation_full_test_shifted_max/results.json` |
| ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | shifted_median | 11 tiles | 0.5482 | **0.8980** | −0.2717 | `evaluation_full_test_shifted_median/results.json` |
| `dales_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6_leakfree_20260909` | leak-free v1 | **NB LoRA** `vae_model_lora_nb_dtm_p1p99` | pixel 1.0/0.5 | 1e-6 | 10 000 (best = 9000) | 10 × 2 | 512 / 512, ov 128 | 10 | legacy `dsm_p5 + 1.2` | linear / none | **6 clean tiles** | 0.6656 | 1.0004 | −0.2078 | `evaluation_test6_legacy/results.json` |
| ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | **MLP `mlp_p1p99_v1`** | linear | 6 clean tiles | 0.7432 | 1.1019 | +0.3308 | `evaluation_test6_mlp/results.json` |
| ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | ″ | legacy | linear | 11 tiles (comparability) | 0.6569 | 1.0474 | −0.1073 | `evaluation_test11_legacy/results.json` |
| `dales_dtm_pixel_loss_10k_vae_potsdam_p1p99_lr1e6_leakfree_20260815` | leak-free v1 | Potsdam LoRA | pixel 1.0/0.5 | 1e-6 | 10 000 | 10 × 2 | 512 | 10 | — | — | — | **no test inference** | — | — | training + calibration only; deployment gate failed |
| `dales_dtm_pixel_percentile_1024_lr1e6_baseweights_from_best_2000_20260706` | original | Potsdam LoRA | pixel 1.0/0.5 | 1e-6 | 2 000 (fine-tune) | 2 × 10 | **1024** / 1024, ov 256 | 10 | legacy | linear | 11 tiles | 1.1993 | 1.8052 | −1.0174 | `evaluation_full_test_steps10/results.json` |
| `dales_dtm_pixel_loss_1024_base_aug_20260703_135941` | original | Potsdam LoRA | pixel 1.0/0.5 | 5e-6 | 10 000 (from ckpt-4000) | 2 × 10 | **1024** | 5–70 (sweep) | legacy | linear | **1 tile** `5120_54445` | 1.4212–1.4533 | 1.7531–1.7867 | ≈ −1.08 | steps benchmark, §4.4 |

> **Split caveat (supersession).** Every DALES number produced before 2026-09-11 — the
> 20k-resume run, the 1024 runs, and the DALES rows of the 09-09 summary — selected
> `best_model` on validation parents that are **10 of the 11 test tiles**
> (`split_dataset.json` val parents ⊂ test tiles; only `5155_54335` is excluded). Those
> numbers are optimistic and are **not** a clean held-out result. The leak-free split
> (`split_dataset_leakage_free_v1.json` + `test_full_split_dataset_leakage_free_v1.json`,
> 5 val / 6 test tiles) was introduced in the 2026-09-11 report, which produced the first
> clean DALES test evaluation.

Clean-6-tile slice for comparability (2026-09-11 report §2.4; sliced from each run's
existing `individual_results`, nothing re-run):

| Source | 11-tile MAE (RMSE) | 6 clean tiles MAE (RMSE) |
|---|---|---|
| NB VAE, 10k, leak-free, legacy bound | 0.6569 (1.0474) | 0.6647 (0.9980) |
| Potsdam VAE, 20k resume, original split, linear | 0.6092 (1.0433) | 0.6350 (1.0058) |
| ↑ same, shifted_median | 0.5482 (0.8980) | 0.5689 (0.8512) |
| PMF-DTM baseline | 0.3160 (1.3329)† | 0.2286 (1.1123) |
| Segmentation baseline (DTM) | 0.4004 (1.0121) | 0.3754 (0.9109) |

† The 09-11 report quotes 0.3160/1.3329 for `morph_dales`; the file
`results/baselines/morph_dales/morph_test_metrics_aggregate.json` reads **0.30655 /
1.33031**. The RMSE agrees to 3 dp; the MAE does not. Use the JSON value (0.307) and treat
0.316 as a transcription discrepancy.

#### 3.3 Diffusion — NB

| Run | VAE | Loss | lr | steps | batch × accum | infer steps | Denorm bound | Test set | MAE | RMSE | bias | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6` | NB LoRA | pixel 1.0/0.5 | 1e-6 | 10 000 | 10 × 2 | 10 | **MLP `mlp_p1p99_v1`**, linear | 42 rasters | **1.8164** | 2.5208 | +0.4659 | `evaluation_nb_test_mlp_p1p99_linear/results.json` |
| ″ | ″ | ″ | ″ | ″ | ″ | ″ | legacy `dsm_p5 + 1.2`, linear | 42 rasters | 4.5139 | 6.1005 | +3.6962 | `evaluation_nb_test_legacy_p5_plus_1p2_linear/results.json` |
| `nb_dtm_pixel_loss_20k_base_steps10` | Potsdam LoRA | pixel 1.0/0.5 | 5e-6 | 20 000 | 10 × 2 | 10 | legacy | 42 rasters | 4.4614 | 6.0406 | +3.5900 | `evaluation_full_test/results.json` |
| ″ | ″ | ″ | ″ | ″ | ″ | ″ | p0/p100 variant | 42 rasters | 4.4649 | 6.0454 | +3.5965 | `evaluation_full_test_p0_p100/results.json` |
| ″ (zero-shot) | ″ | ″ | ″ | ″ | ″ | ″ | legacy | Kho Xang | 80.5916 | 103.9640 | −80.3486 | `kw_dtm/evaluation/results.json` — catastrophic off-domain failure |
| `nb_dtm_pixel_loss_20k_vae_nb_p1p99` | NB LoRA | pixel 1.0/0.5 | 5e-6 | 20 000 | 10 × 2 | 10 | — | — | **never evaluated** | — | — | no `evaluation*` directory exists |

Single hardest NB tile `nb_2018_2612500_7400500` (24,850,200 px), bound-variant study on
the same checkpoint (`nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6/evaluation_worst_old_*`):

| Bound scheme | MAE | RMSE | bias |
|---|---|---|---|
| oracle GT DTM p1/p99 | **1.1251** | 1.8333 | +0.2450 |
| oracle GT DTM min/max | 1.2414 | 1.9866 | +0.2585 |
| legacy `dsm_p5 + 1.2` (linear) | 11.2774 | 11.4337 | +11.2771 |
| DSM min/max | 14.3707 | 14.9592 | +14.3707 |
| DSM p1/p99 | 15.5984 | 15.8531 | +15.5984 |
| global-test DSM min/max | 70.7445 | 87.7106 | −55.8876 |

#### 3.4 Best-per-dataset roll-up

Compiled from the tables above; the 09-09 report's master table is the narrative source.
Diffusion column reports the best *default-configuration* number, with the best
post-processed number in brackets.

| Dataset / scene | Target | Diffusion (best) | Best classical filter | Segmentation (UperNet) |
|---|---|---|---|---|
| Potsdam test (14) | DTM | **0.6047 (RMSE 1.2264)** | SMRF 0.2571 (0.6955) | — |
| Potsdam test | nDSM | **0.3994 (1.1630)** clipped | — | 1.2141 (3.2511) |
| DALES 11 tiles (leaky split) | DTM | 0.6092 (1.0433); 0.4827 with shifted_max | SMRF **0.2455 (1.1509)** | 0.4004 (1.0121) |
| DALES 6 clean tiles | DTM | 0.6656 (1.0004) | PMF 0.2286 (1.1123) | 0.3754 (0.9109) |
| DALES | nDSM | — (not produced) | — | 0.3981 (1.0083) |
| NB 42 rasters | DTM | **1.8164 (2.5208)** MLP-calibrated (4.5139 uncalibrated) | SMRF 2.9345 (4.5106) | 2.3085 (3.9389) |
| NB | nDSM | — | — | 2.2786 (3.8528) |
| Des Moines (zero-shot) | DTM | 2.1904 (3.5302) | SMRF **0.8954 (4.1834)** | — |
| Des Moines | nDSM | 2.1369 (3.5249) clipped | — | 1.0955 (3.1909) |
| Kho Xang / ISUT (zero-shot) | DTM | 0.4148 (0.5607) | SMRF 0.3644 (0.6712) | — |
| Kho Xang / ISUT | nDSM | **0.3632 (0.5366)** clipped | — | 0.6307 (1.4294) |

Reading: the diffusion model wins clearly on Potsdam; on DALES both baselines beat it on
MAE by a wide margin (it wins on RMSE against PMF only); on NB it wins but **only after
MLP bound calibration**; and it is beaten on Des Moines by both baselines while winning
on Kho Xang nDSM. All Des Moines / Kho Xang numbers, for all three approaches, come from
**Potsdam-trained/Potsdam-tuned** artifacts — no DALES- or NB-origin model has been
cross-tested on them.

---

### 4. Ablations and benchmarks

#### 4.1 DTM target vs nDSM target (Potsdam, 20k budget)

Protocol (2026-06-06 report): same dataset, same 20k budget, `best_model` by validation,
all compared **on nDSM output**; DTM models converted via `nDSM = DSM − DTM_pred`; DTM
uses `percentile`, nDSM uses `log_global`.

| Loss | Train target | Norm | Potsdam test | Des Moines | Kho Xang | Source |
|---|---|---|---|---|---|---|
| pixel | DTM | percentile | 0.4226 (1.1483)* | 2.1510 (3.6640) | 0.3945 (0.5891) | 2026-06-06 report |
| pixel | nDSM | log_global | 4.1292 (5.4228) | 10.6674 (11.2198) | 6.4247 (7.6793) | ″ |
| msdag | DTM | percentile | 0.4394 (1.1630) | 2.1324 (3.6499) | 0.4091 (0.6006) | ″ |
| msdag | nDSM | log_global | 2.7195 (3.3660) | 12.0790 (12.5839) | 3.5500 (4.7832) | ″ |

\* stale directory layout — see the doc-drift note in §3.1. The equivalent current-file
numbers are 0.3994 (clipped) / 0.6047 (unclipped) for pixel-DTM and 4.0180 / 2.6351 for
the two nDSM models (§3.1).

**Conclusion (consistent in both the report and the current files): predicting absolute
DTM and deriving nDSM beats predicting nDSM directly, by roughly an order of magnitude on
Potsdam and 3–5× on the cross-dataset scenes.**

#### 4.2 Normalization: `log_global` vs `percentile`

`docs/reports/2026-07-10-normalization-log-global-vs-percentile.md` is an **analytical**
study (no new trained models) on Potsdam, plus the empirical evidence of §4.1.

Global bounds used: nDSM [0, 73] m, DTM [0, 51] m, DSM [0, 107] m.

Worked example, patch `potsdam_02_10_r00_c00` (P1/P99 per data type):

| Data | P1 | P99 | Span | Fraction of `[-1, 1]` used by `log_global` | Percentile gain |
|---|---|---|---|---|---|
| nDSM | 0.0000 | 13.3759 | 13.3759 | ≈ 61.9 % | ≈ 1.6× |
| DSM | 44.7600 | 59.0000 | 14.2400 | ≈ 5.8 % | ≈ 17× |
| DTM | 44.0335 | 46.1004 | 2.0669 | 1.14 % (normalized width 0.0227) | ≈ 88× |

Sensitivity of `log_global` on DTM bounds [0, 51]: a 1 m change maps to Δ 0.0440 at 10 m
but only Δ 0.0098 at 50 m — under normalized L1 a 1 m error at 45 m is weighted ~4× less
than at 10 m, and ~16× less under normalized MSE.

Potsdam DTM split statistics from the same report: train P50 ≈ 32.28 / P99 ≈ 46.93 / max
50.60 m; val 32.58 / 42.73 / 43.96; test 32.18 / 39.33 / 40.27.

**Conclusion:** `log_global` for nDSM (heights start near 0, bounds are invertible with no
side information), `percentile` for absolute DTM (high baseline + tiny in-patch relief is
the worst case for a log transform). Percentile DTM is however not deployable without a
bound estimator — §4.5. The report's recommended fix, `DTM = anchor + residual` with the
anchor kept separate, is a proposal, **not implemented**.

The one empirical counter-test on disk is `potsdam_ndsm_msdag_percentile` (nDSM target
with percentile norm): MAE 29.1074 — a degenerate run, not a usable measurement of the
normalization effect.

#### 4.3 Blend method and shifted-grid fusion

Verified against `SUPPORTED_BLEND_METHODS` (5) in `src/inference/tiling.py` and
`SUPPORTED_FUSION_MODES` (6, incl. `none`) in `src/inference/fusion.py`.

Potsdam, `potsdam_dtm_pixel_loss_20k/potsdam_blending_experiment/*` (14 tiles):

| Mode | DTM MAE | DTM RMSE | nDSM-clipped MAE |
|---|---|---|---|
| linear | 0.6338 | 1.4055 | 0.4226 |
| mean | 0.6317 | 1.3679 | 0.4208 |
| median | 0.6277 | 1.3580 | 0.4171 |
| max | 0.7616 | 1.7768 | 0.5074 |
| **min** | **0.5433** | **1.2105** | **0.3656** |

`min` is numerically best but is **not** the adopted default (`linear`).

DALES, `dales_dtm_pixel_loss_20k_resume12000_aug…/dales_01m_dtm/` (11 tiles) — note the
two families are different mechanisms (tile blend weight vs. shifted-grid fusion):

| Configuration | MAE | RMSE | bias |
|---|---|---|---|
| blend linear (= `evaluation_full_test`) | 0.6092 | 1.0433 | −0.2962 |
| blend mean | 0.6013 | 1.0175 | −0.2938 |
| blend median | 0.5997 | 1.0167 | −0.2944 |
| blend max | 0.5844 | 1.0474 | −0.0297 |
| blend min | 0.7833 | 1.3037 | −0.5568 |
| no overlap | 0.6675 | 1.1088 | −0.2841 |
| **fusion shifted_max** | **0.4827** | 0.9544 | +0.1207 |
| fusion shifted_median | 0.5482 | **0.8980** | −0.2717 |
| fusion shifted_mean | 0.5526 | 0.8984 | −0.2673 |
| fusion shifted_min | 0.7832 | 1.2438 | −0.6464 |

#### 4.4 Diffusion step-count benchmark (DALES)

`docs/reports/2026-07-06-dales-inference-steps-benchmark.md`, confirmed against
`experiments/dales_dtm_pixel_loss_1024_base_aug_20260703_135941/dales_01m_dtm/inference_steps/steps_*/evaluation/results.json`.
Single tile `5120_54445.tif`, 24,875,150 px, crop/tile 1024.

| Steps | Inference time (s) | MAE | RMSE | bias | P95 abs |
|---|---|---|---|---|---|
| 5 | N/A (cached) | 1.4220 | 1.7566 | −1.0704 | 3.415 |
| 10 | 160.4 | 1.4427 | 1.7747 | −1.1081 | 3.425 |
| 15 | 214.2 | 1.4533 | 1.7834 | −1.1179 | 3.445 |
| 20 | 267.3 | 1.4388 | 1.7702 | −1.0972 | 3.425 |
| 30 | 373.6 | 1.4224 | 1.7555 | −1.0760 | 3.375 |
| **40** | 477.1 | **1.4212** | **1.7531** | −1.0752 | 3.415 |
| 50 | 583.9 | 1.4267 | 1.7639 | −1.0779 | 3.425 |
| 60 | 689.7 | 1.4368 | 1.7681 | −1.1023 | 3.425 |
| 70 | 792.7 | 1.4520 | 1.7867 | −1.1002 | 3.445 |

Total spread across 5→70 steps is 0.032 m MAE (2.2 %), while runtime grows ~5×. Given the
sampler-noise floor measured later (~0.3 % on aggregates, §6), most of this spread is
noise. **10 steps is the operating point adopted for all later DALES/NB runs**
(`inference.num_steps: 10` in those configs), while the Potsdam runs kept 50.

#### 4.5 VAE choice

Encode→decode probe (2026-09-11 report §1), 3 leak-free DALES **test** patches (centre
512² of `5080_54470`, `5140_54390`, `5135_54430`), p1/p99 normalization, latent `mode()`,
fp32. Probe script was session scratch, **not committed**.

| VAE | DTM norm MAE | DTM norm bias | DTM MAE (m) | DSM norm MAE | DSM norm bias | DSM MAE (m) |
|---|---|---|---|---|---|---|
| SD1.5 base, no LoRA | 0.2876 | −0.116 | 0.513 | 0.3689 | +0.287 | 2.787 |
| `vae_model_lora_potsdam` | 0.0572 | −0.053 | 0.096 | 0.1624 | +0.161 | 1.215 |
| `vae_model_lora_dales_dsm` | 0.0624 | −0.059 | 0.102 | 0.1960 | +0.195 | 1.466 |
| **`vae_model_lora_nb_dtm_p1p99`** | **0.0043** | −0.001 | **0.014** | **0.0540** | +0.035 | **0.431** |

The DALES-specific VAE loses to the Potsdam one even on its own DSM domain, despite its
`vae_data/val` containing 5 of the 6 leak-free test parents (i.e. it was early-stopped on
test tiles) and being fine-tuned on DSM crops while the trainer encodes DTM. Its reported
val loss (4.45e-4) is not comparable because `tools/train_vae.py` z-scores each crop.
**Decision: no DALES VAE trained; the DALES ControlNet uses the NB VAE.**

Downstream effect on DALES training (validation with **oracle** GT p1/p99 bounds,
2026-09-11 §2.1):

| step | Potsdam VAE RMSE / MAE | NB VAE RMSE / MAE | ΔRMSE | ΔMAE |
|---|---|---|---|---|
| 1000 | 0.7145 / 0.4173 | 0.7116 / 0.4194 | −0.4 % | +0.5 % |
| 2000 | 0.6352 / 0.3729 | 0.6206 / 0.3660 | −2.3 % | −1.9 % |
| 3000 | 0.6003 / 0.3576 | 0.5616 / 0.3322 | −6.4 % | −7.1 % |
| 5000 | 0.5767 / 0.3362 | 0.5276 / 0.3033 | −8.5 % | −9.8 % |
| 7000 | 0.5404 / 0.3144 | 0.4652 / 0.2675 | −13.9 % | −14.9 % |
| **9000** (best) | 0.5216 / 0.2973 | **0.4177 / 0.2429** | **−19.9 %** | **−18.3 %** |
| 10000 | 0.5047 / 0.2787 | 0.4209 / 0.2374 | −16.6 % | −14.8 % |

The gap **widens with training**, i.e. the benefit is realised during training, not at
decode — consistent with the earlier inference-only VAE swap
(`experiments/vae_nb_p1p99_hardest_tiles/`) moving DALES RMSE by only −0.34 %. That
directory's own numbers: DALES hardest tile MAE 0.5519 / RMSE 1.1839; NB hardest tile MAE
11.2122 / RMSE 11.3707.

**Unmeasured:** the Potsdam-VAE twin (`…_leakfree_20260815`) has no test inference, so the
VAE effect on *test* (as opposed to oracle-bounded validation) is not known.

Training cost for the NB-VAE DALES run: RTX 3090, 8 h 39 m, 3.12 s/it, fp16, seed 42.

#### 4.6 Denormalization-bound sweep

Method (2026-09-11 §4): one inference per model with `inference.save_tiles=true` under the
legacy bound; each saved tile is inverted exactly (`unit = (tile − dsm_p5_tile) / 1.2`),
re-denormalized with an arbitrary `(low, range)` and re-blended with the pipeline's own
`create_blend_weight` / `stitch_tiles` (linear). All schemes share one `unit_pred`, so
comparisons are **paired with zero sampler noise**; the rebuilt legacy scheme matches the
run's `pred_dtm.tif` to 0.00 on all 9 tiles. Neither `dsm_p5` nor `1.2` appears anywhere
in training — both are inference-time inventions.

**DALES, 6 clean test tiles** (`…_20260909/bound_sweep/results_test6.json`):

| Scheme | MAE | RMSE | bias |
|---|---|---|---|
| **legacy `dsm_p5 + 1.2`** | **0.6634** | 0.9963 | −0.206 |
| `dsm_p5 + 1.0` | 0.6710 | 1.0258 | −0.331 |
| `dsm_p5 + 1.5` | 0.6846 | **0.9821** | −0.019 |
| **ORACLE GT DTM p1..p99** | 0.6887 | 0.9649 | +0.352 |
| `dsm_p5 + 0.8` | 0.6979 | 1.0700 | −0.455 |
| `dsm_p5 + 0.6` | 0.7457 | 1.1271 | −0.580 |
| `dsm_p5 + 2.0` | 0.7915 | 1.0403 | +0.293 |
| `dsm_p1 + 2.0` | 0.8078 | 1.1361 | −0.113 |
| `blk16min_p1 + 2.0` | 0.8263 | 1.1790 | −0.281 |
| `dsm_p1 + 1.2` | 0.8477 | 1.2680 | −0.612 |
| `dsm_p5 + 2.35` (train-median DTM relief) | 0.9060 | 1.1345 | +0.511 |
| oracle low + 1.2 | 1.0087 | 1.4483 | −0.874 |
| `dsm_p5 + 2.64` (train-mean relief) | 1.0188 | 1.2381 | +0.692 |
| `dsm_p5` + oracle range | 1.1092 | 1.4994 | +1.021 |
| `dsm_p5 + 3.0` | 1.1765 | 1.3908 | +0.917 |
| `dsm_p1 .. dsm_p99` | 8.7207 | 10.3467 | +8.709 |
| `dsm_min .. dsm_max` | 11.2180 | 12.8670 | +11.213 |

**NB, 3 test tiles** incl. the hardest (`nb_…/bound_sweep/results_test3.json`; tiles
`nb_2018_2612500_7400500`, `nb_2018_2537000_7369000`, `nb_2018_2613000_7402500`):

| Scheme | MAE | RMSE | bias |
|---|---|---|---|
| **ORACLE GT DTM p1..p99** | **1.4429** | 2.3152 | +0.520 |
| oracle low + 1.2 | 2.5496 | 3.8694 | −2.472 |
| `blk16min_p1 + 1.2` | 4.7803 | 5.7572 | +3.126 |
| `dsm_p1 + 1.2` | 6.0996 | 7.1420 | +4.686 |
| `dsm_p5 + 0.6` | 7.3317 | 8.4925 | +6.243 |
| **legacy `dsm_p5 + 1.2`** | 7.5653 | 8.7489 | +6.588 |
| `dsm_p5 + 2.35` | 8.0579 | 9.2591 | +7.248 |
| `dsm_p5` + oracle range | 9.6896 | 11.0427 | +9.580 |
| `dsm_min .. dsm_max` | 11.8698 | 12.8398 | +11.826 |
| `dsm_p1 .. dsm_p99` | 11.9943 | 12.9615 | +11.940 |

Findings:
1. **DSM p1/p99 and DSM min/max as bounds are catastrophic on both datasets** (8.7 m and
   12.0 m MAE on DALES; 12.0 and 11.9 on NB). DSM p99 sits on roofs and canopy, giving a
   range 5–6× the true DTM relief (DALES: DSM p99−p5 ≈ 16.3 m vs DTM p99−p1 ≈ 2.64 m).
   This option is closed.
2. **On DALES the bound is not the bottleneck — the model is.** Perfect GT bounds give MAE
   0.689, *worse* than `dsm_p5 + 1.2` (0.663), and the oracle carries **bias +0.35 m**:
   the ControlNet's `unit_pred` is systematically too high inside the true span (it does
   not fully remove objects) and a too-short range compresses that error. The
   constant-range MAE optimum is exactly at 1.2 (RMSE optimum at 1.5).
3. **On NB the bound is everything.** Oracle is 5.2× better than legacy (1.44 vs 7.57);
   legacy bias is +6.6 m because DSM p5 is on the canopy in forest. Most of the gain is in
   the **low** bound: correct low with the same 1.2 range already reaches 2.55. A single
   hand-crafted feature `blk16min_p1 + 1.2` cuts legacy MAE by 37 % with no training.
4. **Terrain, not model, decides the regime.** The low-relief NB tile behaves like DALES
   (legacy 2.39 ≈ oracle 2.28); the two forest tiles differ by 10× (11.29 → 1.10 and 9.03
   → 0.95, legacy → oracle).
5. **On the "magic number" 1.2**: defensible on DALES as an empirical MAE-optimal shrinkage
   hyperparameter, but the sweep was run on *test* tiles to understand the mechanism, not
   to select a value — it has **not** been re-run on the 5 val tiles, so 1.2 cannot yet be
   quoted as a properly-chosen hyperparameter. On NB it is simply wrong.

#### 4.7 MLP bound calibration

DSM-only MLP predicting per-tile (p1, range) so a percentile-normalized absolute-DTM model
can be denormalized at inference (`src/calibration/`).

| Artifact | Trained on | Data | Best epoch / val loss | Bound gate (`p1_rmse + range_rmse`) | End-to-end deployment gate |
|---|---|---|---|---|---|
| `mlp_p1p99_v1` (NB) | NB | — | epoch 1480, val SmoothL1 0.07062 | **passed**: MLP 4.6934 vs legacy 15.6001 (MLP p1 RMSE 2.1847 / range RMSE 2.5086; legacy p1 RMSE 8.0666 / range RMSE 7.5335) | (not read in this pass) |
| `mlp_p1p99_v1` (DALES, `…_20260909`) | DALES | 5 val parents | — | bound-space p1 RMSE 0.672 vs legacy 1.328; range RMSE 1.285 vs 2.364; gate score 1.957 vs 3.691 | **failed** (5 val patches: MLP 0.882 vs legacy 0.656) |
| `mlp_p1p99_potsdam_v1` | Potsdam | 2592 train / 864 val patches, 18/6 parent-disjoint parents; 2016 test entries never read (`split_audit.json: clean`) | epoch 480, val SmoothL1 0.0884 | **passed**: MLP 2.4345 vs legacy 2.9214 (MLP p1 MAE 0.672 / RMSE 1.358 / bias −0.073, range MAE 0.425 / RMSE 1.077; legacy p1 MAE 0.734 / RMSE 1.941 / bias +0.734, range MAE 0.517 / RMSE 0.980) | **failed**: calibrated 0.3816 / 0.5041 / −0.228 vs legacy 0.3790 / 0.4391 / +0.262 on 6 val-parent centre patches (1.57 M px); worst parent `03_12` 0.870 vs 0.197 |

Sources for the NB gate: `experiments/nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6/calibration/mlp_p1p99_v1/validation_metrics.json`.
Potsdam gate: 2026-09-11 report §3.2, from `…/calibration/mlp_p1p99_potsdam_v1/{validation_metrics,deployment_gate,split_audit}.json`.

**Where it helps and where it collapses:**

| Application | Res. | Pixels | Legacy MAE / RMSE / bias | MLP MAE / RMSE / bias | Verdict |
|---|---|---|---|---|---|
| NB test, 42 rasters | 0.1 m | 1.04 G | 4.5139 / 6.1005 / +3.696 | **1.8164 / 2.5208 / +0.466** | **Large win** — calibration is what makes the NB model competitive |
| DALES 6 clean tiles | 0.1 m | 149 M | **0.6656 / 1.0004 / −0.208** | 0.7432 / 1.1019 / +0.331 | **Loses** on 6/6 tiles (+11.7 % MAE, +10.1 % RMSE) and flips the bias sign |
| Potsdam test, 14 rasters | 0.05 m | 504 M | **0.6331** / 1.4057 / +0.607 | 0.6438 / **1.0856** / −0.291 | **Wash on MAE (−1.7 %), 23 % better RMSE**; MAE wins 6/14 tiles, RMSE 9/14; swaps a uniform +0.4…+1.2 m bias for a uniform −0.2…−0.6 m one. 3584 tiles, 1 OOD (`05_14`), 0 range-clipped |
| Kho Xang (cross-resolution) | 0.3 m | 6.1 M | **0.4400** / 0.6091 / +0.200 | 6.7495 / 8.5114 / +4.498 | **Collapse**; 0 OOD but 32 of 63 tiles range-clipped |
| Des Moines (cross-resolution) | 1.0 m | 225 M | **2.2123** / 3.6690 / −2.011 | 44.8012 / 45.4447 / −44.801 | **Total collapse**; 1519/1519 tiles OOD, 1517 range-clipped |

Cross-resolution failure is a **feature-design limit**, not a training failure: the
`block16_min_*`, `block32_min_*`, `block64_min_*` and `neighbor_absdiff_*` features are
defined over fixed **pixel** windows, so a 16-px block is 0.8 m at Potsdam, 4.8 m at Kho
Xang and 16 m at Des Moines. At 1.0 m every Des Moines tile has `max_abs_feature_z` 38–68
(median 40) against the 8.0 OOD threshold, and the predicted range clips to the floor,
giving a near-constant −45 m offset. A metre-based feature set would be required before
cross-resolution calibration is meaningful.

The calibration runtime also refuses to deploy an artifact on any split other than the one
it was audited against (`full_test_split_sha256` in `src/calibration/runtime.py`) — correct,
since the DALES MLP was early-stopped on the 5 val parents, so "MLP on 11 DALES tiles" was
never produced.

Consistency check performed in the 09-11 report: the Potsdam legacy number here (0.6331,
`fusion none` + linear) matches the 0.6338 `linear` entry of the June fusion ablation, and
the Kho Xang / Des Moines legacy numbers (0.4400, 2.2123) reproduce the June cross-dataset
results (0.4148, 2.1904) up to fusion mode. Harness drift is therefore ruled out; the
residual differences are fusion mode, not code change.

---

### 5. Baselines

#### 5.1 Classical filters — method and tuning

All in `results/baselines/run_morphological_baseline.py` (Potsdam-group scenes) and
`run_morph_baseline_dales_nb.py` (DALES/NB), sharing one grid-search / interpolation /
metrics path (`run_filter`, `build_grid`, `DEFAULT_PARAMS`, `interpolate_ground`).
23 CPU tests in `tests/test_smrf_sbm_filters.py`.

| Method | Algorithm |
|---|---|
| **PMF** | Progressive grayscale morphological opening with growing windows; non-ground if working-surface − opened-surface > `min(T_max, T_init + s·r_k)`; ground interpolated by IDW + nearest-neighbour EDT fill, then light Gaussian smoothing. |
| **SMRF** | Pingel et al. 2013 on a min-elevation grid: progressive opening with a slope-scaled elevation threshold, provisional surface built from the coarse minimum surface. |
| **SBM** | Skewness balancing (Bartels & Wei), raster-native and block-wise: balancing per block on plane-detrended residuals of a block-minimum surface, with an overlapping block grid voted together. |

Tuning target changed mid-project: the `morph_*` PMF directories are **nDSM-MAE-tuned**;
the newer `*_dtm_*` SMRF/SBM directories are **DTM-MAE-tuned** (`metric_target: "DTM"` in
their aggregate JSON). Mixing them in one ranking is approximate, not apples-to-apples —
the 09-12 report says so explicitly.

Grid search: 324 combinations in every completed run. DALES/NB used `--val_patches 32
--grid_downsample 2`; the Potsdam group used `--grid_downsample 10`. SMRF · DALES: 324
combos on 32 val patches in 348 s, best **val** DTM MAE 0.1624. SMRF · NB: best val DTM
MAE 2.6898.

Smoke gates on DALES tile `5080_54400` before any full run (09-11 §2.1): PMF regression
byte-identical to the stored raster; SMRF untuned DTM MAE 0.370 / RMSE 0.766 (2.376 before
two bug fixes); SBM untuned 1.664 / 3.058; truncated 12-combo grid at 0.61 s (SMRF) and
0.41 s (SBM) per combo. The two SMRF bugs caught: chained radius-1 openings are
idempotent so the window never grew (fixed with separable square windows of increasing
size), and the coarse ground mask sampled the full-resolution DSM so canopy leaked into
the provisional surface (now built from the coarse minimum surface).

#### 5.2 Classical filter results

All from `morph_test_metrics_aggregate.{json,csv}` in each directory.

| Method | Dataset / scene | Scenes | Valid px | MAE | RMSE | Mean err | Median err | P95 | P99 | frac > +2 m | frac < −2 m |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PMF (nDSM-tuned) | DALES | 11 | 273,471,729 | 0.3066 | 1.3303 | −0.2191 | −0.0264 | 1.5720 | 2.8316 | 0.16 % | 1.94 % |
| PMF (nDSM-tuned) | NB | 42 | 1,043,708,400 | 3.8400 | 5.5289 | −3.7852 | −3.4706 | 7.7438 | 10.0920 | 0.23 % | 50.57 % |
| PMF (nDSM-tuned) | Potsdam test | 14 | — | 4.262 | 10.354 | +3.965 | — | — | — | — | — |
| **SMRF** | DALES | 11 | 273,471,729 | **0.2455** | 1.1509 | +0.1816 | +0.0136 | 1.4411 | 2.7275 | 1.85 % | 0.04 % |
| **SMRF** | NB | 42 | 1,043,708,400 | **2.9345** | 4.5106 | +2.7211 | +2.5064 | 6.5591 | 8.8104 | 41.96 % | 1.55 % |
| **SMRF** | Potsdam test | 14 | 503,994,000 | **0.2571** | 0.6955 | −0.0003 | 0.0000 | 1.0748 | 2.4553 | 1.11 % | 0.71 % |
| **SMRF** | Des Moines | 1 | 225,000,000 | 0.8954 | 4.1834 | +0.8839 | +0.0049 | 5.6663 | 20.2212 | 6.96 % | 0.007 % |
| **SMRF** | Kho Xang | 1 | 6,110,151 | 0.3644 | 0.6712 | +0.2730 | +0.1634 | 1.0308 | 2.7036 | 1.25 % | 0.22 % |
| SBM | DALES | 11 | 273,471,729 | 0.3678 | 1.3566 | +0.2930 | +0.0199 | 2.0165 | 4.2031 | 3.76 % | 0.08 % |
| SBM | NB | 42 | 1,043,708,400 | 6.9485 | 9.1909 | +6.9189 | +6.3569 | 12.7034 | 15.0672 | 63.45 % | 0.17 % |
| SBM | Potsdam test | 14 | 503,994,000 | 0.4648 | 1.4792 | +0.3130 | +0.0126 | 2.1911 | 5.4326 | 4.62 % | 0.04 % |
| SBM | Kho Xang | 1 | 6,110,151 | 0.9687 | 2.5821 | +0.8624 | +0.0980 | 5.9579 | 12.4227 | 11.26 % | 0.19 % |
| SBM | **Des Moines** | — | — | **not evaluated** — OOM, see §6 | | | | | | | |

Best parameters, from each `best_parameters.json`:

| Run | Parameters |
|---|---|
| PMF · Potsdam (2026-06-27 report) | windows [2, 4, 8, 16, 32] m, `initial_threshold` 0.5 m, slope 0.05, `max_threshold` 2.0 m, σ 1.0 m |
| PMF · DALES (`morph_dales`) | windows [2, 4, 8, 16, 32] m, `initial_threshold_m` 0.15, slope 0.05, `max_threshold_m` 1.0, `gaussian_sigma_m` 1.0 |
| PMF · NB (`morph_nb`) | windows [2, 4, 8, 16, 32] m, `initial_threshold_m` 0.15, **slope 0.03**, `max_threshold_m` 1.0, `gaussian_sigma_m` 1.0 |
| SMRF · DALES | `max_window_radius_m` 18.0, `slope_threshold` 0.15, `elevation_threshold_m` 0.05, `elevation_scaler` 0.0, `gaussian_sigma_m` 0.5 |
| SMRF · NB | `max_window_radius_m` 30.0, `slope_threshold` 0.05, `elevation_threshold_m` 0.05, `elevation_scaler` 0.0, `gaussian_sigma_m` 0.5 |
| SMRF · Potsdam group | `max_window_radius_m` 30.0, `slope_threshold` 0.05, `elevation_threshold_m` 0.5, `elevation_scaler` 0.0, `low_outlier_thresh_m` 1.0, `working_cell_m` 0.5, `radius_step_px` 1, `gaussian_sigma_m` 0.0 |
| SBM · DALES and NB (identical) | `block_size_m` 80.0, `detrend` plane, `elevation_threshold_m` 0.05, `skew_target` −0.15, `gaussian_sigma_m` 0.5 |
| SBM · Potsdam group | `block_size_m` 80.0, `block_overlap_frac` 0.5, `detrend` plane, `min_ground_frac` 0.05, `skew_target` −0.15, `working_cell_m` 0.5, `elevation_threshold_m` 0.05, `elevation_scaler` 1.25, `low_outlier_thresh_m` 1.0, `gaussian_sigma_m` 0.0 |

**Superseded PMF runs (do not cite).** An uncommitted fix to `fill_nodata` replaced a
`0.0`-prefill before `rasterio.fill.fillnodata` with an EDT nearest-neighbour prefill; the
old prefill left non-ground holes wider than the 10 m search radius sitting at 0 m:

| Directory | MAE | RMSE | Mean err | Status |
|---|---|---|---|---|
| `morph_dales_prefill_bug` | 0.4808 | 3.3560 | −0.0325 | superseded by `morph_dales` (0.3066 / 1.3303) |
| `morph_nb_prefill_bug` | 18.6726 | 61.5208 | +12.6222 | superseded by `morph_nb` (3.8400 / 5.5289) |

**PMF behaviour notes.** Potsdam RMSE 10.354 m comes from buildings wider than the 32 m
max window: the flat roof centre reads as ground and the whole building height survives
into the DTM (2026-06-27 report §3.1). NB error is strongly height-correlated even after
the bug fix (0–2 m bin: MAE 0.22 m; 15–20 m bin: MAE 8.43 m; 09-09 report §3.3). DALES
stays under RMSE 4 m even in its tallest bin (10–15 m).

**Ranking:** SMRF is the best classical baseline on every dataset and scene where a
comparison exists (DALES, NB, Potsdam test, Des Moines, Kho Xang), subject to the
nDSM-tuned-vs-DTM-tuned caveat for the PMF rows.

#### 5.3 Segmentation baseline (UperNet + ConvNeXt)

Method (2026-06-27 report): binary ground / non-ground pixel classification, then
geometric reconstruction — keep DSM elevation at ground pixels, mark non-ground as NaN,
nearest-neighbour fill via `scipy.ndimage.distance_transform_edt`, Gaussian smooth
(σ = 5.0), then blend (original DSM elevation at ground pixels, smoothed value in the
filled regions). `nDSM_pred = DSM − DTM_pred`, clipped at 0, nodata restored to −10000.

Architecture: UperNet head over a ConvNeXt backbone, 4 stages at 4×/8×/16×/32×, depths
`[3, 3, 9, 3]`, hidden sizes `[96, 192, 384, 768]`, GELU; 2 classes (0 = ground,
1 = non-ground); Potsdam patches 512 × 512.

| Run | Dataset | Target | Scenes | MAE | RMSE | bias | Source |
|---|---|---|---|---|---|---|---|
| Potsdam (2026-06-27) | Potsdam test | nDSM | 14 | 1.2141 | 3.2511 | −1.2024 | `segmentation/evaluation_rasters/results.json` |
| ″ zero-shot | Des Moines | nDSM | 1 | 1.0955 | 3.1909 | −0.7903 | `segmentation/evaluation_des_moines/results.json` |
| ″ zero-shot | Kho Xang | nDSM | 1 | 0.6307 | 1.4294 | −0.4614 | `segmentation/evaluation_kho_xang/results.json` |
| `dales_seg` (2026-09-09) | DALES | DTM | 11 | 0.4004 | 1.0121 | +0.3668 | `segmentation/runs/dales_seg/evaluation_full_test_dtm/results.json` |
| ″ | DALES | nDSM | 11 | 0.3981 | 1.0083 | −0.3643 | `.../evaluation_full_test_ndsm/results.json` |
| `nb_seg` (2026-09-09) | NB | DTM | 42 | 2.3085 | 3.9389 | +1.8239 | `segmentation/runs/nb_seg/evaluation_full_test_dtm/results.json` |
| ″ | NB | nDSM | 42 | 2.2786 | 3.8528 | −1.7940 | `.../evaluation_full_test_ndsm/results.json` |

DALES/NB segmentation training (09-09 report §3.2/§3.3): UperNet + ConvNeXt, 30 epochs;
best mIoU 0.9022 @ epoch 23 (DALES) and 0.7941 @ epoch 30 (NB). The DALES/NB segmentation
runs are **new and untracked** — produced by untracked `segmentation/train_segmentation.py`
and `run_seg_pipeline.sh` — and were not folded into the frozen 2026-06-27 report, which
covers Potsdam / Des Moines / Kho Xang only.

Potsdam detail from the frozen report (14 rasters, 503,994,000 px): MSE 10.5698 m²,
median error −0.0250 m, P95 5.7950 m, P99 15.1250 m, frac < −2 m 16.11 %, frac < −5 m
5.98 %. Des Moines: 225,000,000 px, MSE 10.1817 m², median −0.0050 m, P95 6.1650, P99
13.7650. Kho Xang: 6,110,151 px, MSE 2.0431 m², median −0.0750 m, P95 2.7850, P99 7.2350.

The DALES/NB segmentation numbers are on the **original (leaky) 11-tile / 42-raster test
sets**, so on DALES they carry the same split caveat as the pre-09-11 diffusion runs.

---

### 6. Known caveats and unresolved items

1. **Inference is not reproducible.** `src/models/pipeline.py:176` calls
   `infer_scheduler.step(noise_pred, t, latents)` without a `generator`; `DDPMScheduler`
   is ancestral and draws fresh noise each step from torch's *global* RNG, which nothing
   in the inference path seeds. Only the initial `randn` honours the per-tile seed.
   Measured on `5140_54390` over three runs: per-pixel difference std 0.19 m, max 0.95 m,
   but tile-level MAE spread only 0.003 m (0.28 %) — runs A 1.0916 / B 1.0885 / repro
   1.0902. **Consequence: unpaired differences below ~0.3 % are noise.** The one-line fix
   (`generator=generator`) plus a determinism unit test is proposed, **not applied**.
2. **DALES pre-leak-free numbers are superseded as clean-test results.** The original
   split's 10 val parents are 10 of the 11 test tiles. Everything DALES before 2026-09-11
   — including the 09-09 master table — selected `best_model` on tiles it then tested on.
   The only clean DALES test evaluation is the 6-tile leak-free one.
3. **SBM cannot process Des Moines.** `_sbm_block_ground` materializes a full-scene
   `(rows, cols)` float64 array to sort column-wise per block-offset; on Des Moines
   (~900 MB GeoTIFF, 1 m/px, working grid ≈ 35250 × 6400 after the 0.5 m downsample) one
   intermediate is 1.68 GiB and several are alive per offset. It was silently OOM-killed
   until re-run under `ulimit -v 20971520`, which surfaced
   `numpy._core._exceptions._ArrayMemoryError: Unable to allocate 1.68 GiB for an array
   with shape (35250, 6400)`. **Not fixed**; needs a tiled/streaming rewrite bounded by
   `block_size_m`. `sbm_potsdam/`'s aggregate therefore covers Potsdam Test + Kho Xang
   only, with the omission recorded in a `"note"` field.
4. **PMF-in-DTM-space × 3 (DALES, NB, Potsdam group) has never been run.** The existing
   `morph_dales` / `morph_nb` PMF runs are nDSM-tuned, so the PMF/SMRF/SBM comparison in
   §5.2 is approximate.
5. **`nb_dtm_pixel_loss_20k_vae_nb_p1p99`** was trained but **never evaluated** — no
   `evaluation*` directory exists.
6. **`dales_dtm_pixel_loss_10k_vae_potsdam_p1p99_lr1e6_leakfree_20260815`** has no test
   inference (its post-train pipeline aborted at the calibration gate), so the VAE effect
   on *test* is unmeasured; only oracle-bounded validation curves exist.
7. **Two degenerate/failed diffusion runs** kept only for completeness:
   `potsdam_ndsm_msdag_percentile` (MAE 29.1) and `potsdam_noise_loss` (MAE 38.3).
8. **The US (`new_data`) dataset has no results at all** in this checkout despite being
   wired into the config system.
9. **No DALES- or NB-origin model, PMF fit, or segmenter has been cross-tested** on
   Des Moines or Kho Xang. Every cross-dataset number in this document is Potsdam-origin.
10. **The MLP calibrator is single-resolution.** Its features are pixel-window-based;
    cross-resolution use collapses (§4.7). A metre-based feature set is required before
    cross-resolution deployment can be evaluated.
11. **Calibrator deployment gates fail everywhere except NB** — DALES and Potsdam both
    failed the end-to-end gate, and the Potsdam inference proceeded only with
    `calibration.require_validation_gate=false` by explicit user decision. The gates reuse
    the same val parents used for early stopping, so they are sanity gates, not
    independent tests.
12. **`1.2 m` was never validated as a hyperparameter.** The DALES constant-range sweep
    that found its optimum was run on *test* tiles; it has not been re-run on the 5 val
    tiles.
13. **The DALES `unit_pred` bias of +0.35 m under oracle bounds** is a training-side, not
    calibration-side, problem and is the concrete target for model work on that dataset.
14. **Substantial code is uncommitted.** The PMF `fill_nodata` EDT fix, the SMRF/SBM
    methods and their aggregate-CSV `DictWriter` fieldname-union fix, the calibration
    resolution threading, `calibration.resolution_override_m`, and two `tools/infer.py`
    bug fixes (`--overlay` silently ignored under `--from_experiment`; `--set` on a
    `None`-valued field storing a raw string) all live in the working tree only.
15. **Pipeline v2** (`docs/reports/2026-08-09-pipeline-v2-fix-plan.md`) is an approved but
    unimplemented redesign — every result in this document is on the legacy (v1) pipeline.
16. **Aggregate CSV loss.** Both SMRF-Potsdam-group and SBM-Potsdam-group crashed at the
    final aggregate write after completing all raster work; the aggregates were
    reconstructed by hand / by re-running `evaluate_scene`, which is why
    `smrf_potsdam/` has no `morph_test_metrics_aggregate.json` (only the `.csv`).
17. **Percentile numbers are histogram approximations** (bin width 0.01 m) — quote median,
    P95 and P99 to at most 2 decimal places.
18. **GPU ordering trap.** PyTorch's default `CUDA_DEVICE_ORDER=FASTEST_FIRST` makes
    `cuda:0` the RTX 3090 and `cuda:1` the RTX 5070 Ti, the reverse of `nvidia-smi`. Older
    scripts omit `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so their "GPU 0" was the 3090.


---

## Baseline methods

Four non-diffusion baselines are used for comparison against the ControlNet/diffusion
DSM→DTM model. Three are classical, non-learning morphological/statistical ground filters
(**PMF**, **SMRF**, **SBM**, plus a degenerate **plain opening** mode) that share a single
driver, and one is a learned **semantic-segmentation + interpolation** pipeline
(UperNet/ConvNeXt).

All classical baselines live in one module:

- `/home/work2/hailm/dsm2dtm/results/baselines/run_morphological_baseline.py` — the filters
  themselves, grid search, metrics, and the Potsdam-test / Des Moines / Kho Xang driver.
- `/home/work2/hailm/dsm2dtm/results/baselines/run_morph_baseline_dales_nb.py` — a thin
  driver that reuses the module's functions for DALES and NB.
- `/home/work2/hailm/dsm2dtm/results/baselines/run_morph_all.sh` — runs all methods × all
  datasets.
- `/home/work2/hailm/dsm2dtm/tests/test_smrf_sbm_filters.py` — CPU unit tests for the
  SMRF/SBM filters and their grids (currently untracked in git).

Note on scope: these files sit under `results/` (git-ignored except the tracked scripts),
**not** under `src/` or `tools/`. There is no `src/` or `tools/` implementation of PMF,
SMRF or SBM; the only baseline-related `tools/` entry points are the shared evaluators
(`tools/evaluate.py`, `tools/eval_single_raster.py`, `tools/compare_evaluations.py`).

### Shared pipeline (all classical filters)

Every classical method goes through the same wrapper, `evaluate_scene()`, so methods differ
only in *how they classify ground*, never in how the raster is prepared, reconstructed,
smoothed or scored.

1. **Read** DSM, reference nDSM and (if present) reference DTM with rasterio; pixel size is
   taken from `profile['transform'][0]` unless overridden.
2. **Valid mask**: finite AND in `(-9900, 10000)` for DSM, reference nDSM and reference DTM.
3. **NoData fill** (`fill_nodata`): invalid pixels are first prefilled by
   `scipy.ndimage.distance_transform_edt` nearest-neighbour, then passed to
   `rasterio.fill.fillnodata(max_search_distance=100 px)`; any residual NaN falls back to
   EDT nearest-neighbour again. Filtering always runs on this hole-free surface.
4. **Filter** (`run_filter`) → provisional DTM.
5. **Gaussian smoothing** of the DTM with `sigma_px = gaussian_sigma_m / pixel_size`,
   applied identically for every method (deliberately kept outside the filters).
6. **nDSM derivation**: `nDSM_pred = clip(DSM - DTM_pred, 0, None)`.
7. **Re-mask**: predictions are set back to NaN wherever the valid mask is False.
8. **Reference DTM resolution** (`resolve_reference_dtm`): use the reference DTM raster if
   one exists, otherwise derive `DTM_ref = DSM - nDSM_ref` (this is how the Potsdam test
   DTMs in `rasters/test/dtm_full_from_dsm_minus_ndsm` were built, and the only option on
   the Potsdam val split, which ships no DTM directory).
9. **Outputs** per scene under `<output_dir>/rasters/<scene>/`: `DTM_pred.tif`,
   `nDSM_pred_clipped.tif`, `error_signed.tif`, `error_abs.tif`; a 3×3 diagnostic figure in
   `figures/`; and `link_predictions()` symlinks them into
   `<output_dir>/predictions/<scene>/{pred_dtm.tif,pred_ndsm.tif}` — exactly the layout
   `tools/evaluate.py` consumes.

Ground-mask → surface reconstruction is also shared (`interpolate_ground`): non-ground
pixels are set to NaN and refilled by the same `fill_nodata` (EDT nearest-neighbour +
`fillnodata`), so a "ground classification" becomes a dense bare-earth raster.

#### The prefill bug

`fill_nodata` originally prefilled invalid pixels with **0.0** before calling
`rasterio.fill.fillnodata`. Because `fillnodata` only propagates
`max_search_distance = 100 px` (10 m at 0.1 m/px), any hole wider than that kept the 0 m
prefill, so large non-ground regions (whole forested tiles) were reconstructed at elevation
0 m — a DTM tens of metres below ground. The fix (current code) prefills with EDT
nearest-neighbour instead. The pre-fix result directories are kept for the record and must
**not** be cited as current numbers:

| Directory | Status | MAE / RMSE (per `docs/reports/2026-09-09-all-datasets-results-summary.md`) |
|---|---|---|
| `results/baselines/morph_dales_prefill_bug/` | pre-fix, superseded | 0.481 m / 3.356 m |
| `results/baselines/morph_dales/` | fixed, authoritative | 0.307 m / 1.330 m |
| `results/baselines/morph_nb_prefill_bug/` | pre-fix, superseded | 18.673 m / 61.521 m |
| `results/baselines/morph_nb/` | fixed, authoritative | 3.840 m / 5.529 m |

### 1. PMF — Progressive Morphological Filter

#### Algorithm

Grayscale morphological opening (`dilation(erosion(z))`) acts as a local minimum-elevation
operator: it removes any structure narrower than the structuring element. PMF applies it
with a window that grows over iterations so small objects are stripped first and terrain
relief is preserved. At iteration *k* with window `W_k` (radius `r_k = W_k / 2`):

```
z_opened   = grey_opening(z_work, W_k)
residual   = z_work - z_opened
threshold_k = min(T_max, T_init + s * r_k)
non_ground = residual > threshold_k          # accumulated across iterations
z_work[non_ground] = z_opened[non_ground]    # the working surface is cut in place
```

Ground mask = pixels never flagged non-ground. With `option = 2` (the default) the DTM is
`interpolate_ground(dsm, ground_mask)`; with `option = 1` the cut working surface itself is
returned.

#### Implementation

`progressive_morphological_dtm()`. Window sizes are given in metres and converted by
`make_odd_window()` to the nearest odd pixel count ≥ 1, so parameters tuned on decimated
rasters transfer to full resolution. `scipy.ndimage.grey_opening` with a square
`(w, w)` footprint is used (separable min/max filters, O(N) per iteration).

The `opening` method in the same module is PMF's degenerate case: a single grayscale
opening at the last window size, no thresholding, no ground mask.

#### Parameters

| Parameter | Meaning | Default (`DEFAULT_PARAMS["pmf"]`) | Grid searched |
|---|---|---|---|
| `window_sizes_m` | Ascending list of opening window sizes (m) | `[1,2,3,5,8,12,16,24,32]` | 3 lists: `[1,2,3,5,8,12,16]`, `[1,2,4,8,16,24]`, `[2,4,8,16,32]` |
| `initial_threshold_m` | `T_init`, height-difference threshold at radius 0 | 0.3 | 0.15, 0.30, 0.50 |
| `slope` | `s`, threshold growth per metre of window radius | 0.05 | 0.03, 0.05, 0.10, 0.20 |
| `max_threshold_m` | `T_max`, threshold cap | 3.0 | 1.0, 2.0, 3.0 |
| `gaussian_sigma_m` | Post-filter smoothing σ (m) | 0.5 | 0.0, 0.5, 1.0 |
| `pmf_option` | 2 = ground mask + interpolate, 1 = working surface | 2 | not searched |

Grid size: 3 × 3 × 4 × 3 × 3 = **324** combinations (asserted by
`test_pmf_grid_is_unchanged`).

Values actually used (`best_parameters.json` in each result dir):

| Run | window_sizes_m | T_init | slope | T_max | σ |
|---|---|---|---|---|---|
| `morph_dales/` | `[2,4,8,16,32]` | 0.15 | 0.05 | 1.0 | 1.0 |
| `morph_nb/` | `[2,4,8,16,32]` | 0.15 | 0.03 | 1.0 | 1.0 |
| Potsdam (frozen 2026-06-27 report) | `[2,4,8,16,32]` | 0.5 | 0.05 | 2.0 | 1.0 |

Caveat recorded in `docs/reports/2026-09-12-smrf-sbm-baseline-completion.md` §5: the
existing `morph_dales/` and `morph_nb/` PMF runs were **tuned on nDSM MAE**, while SMRF/SBM
were tuned on DTM MAE. PMF-in-DTM-space has not been re-run, so PMF-vs-SMRF/SBM comparisons
are approximate.

### 2. SMRF — Simple Morphological Filter (Pingel et al. 2013)

#### Algorithm

SMRF works on a **minimum-elevation surface** gridded from the point cloud, then:

1. **Low-outlier removal.** Downward spikes cannot be seen by an opening (opening ≤ input),
   so they are detected against a morphological *closing* and inpainted.
2. **Progressive opening with a linearly growing window.** For radius `k = 1 … r_max`
   (in working cells), the opening is taken **afresh from the untouched surface** (openings
   are idempotent, so chaining is a no-op) and a cell is an object if

   ```
   z - opening_k(z) > slope_threshold * (k * cell_m) + elevation_threshold_m
   ```

   The threshold grows **without a cap** (unlike PMF's `T_max`).
3. **Interpolate the coarse ground** into a provisional surface.
4. **Full-resolution re-classification** against that provisional surface, with a
   slope-widened tolerance:

   ```
   tol = elevation_threshold_m + elevation_scaler * |grad(prov)| * pixel_size
   ground_full = (dsm - prov) <= tol
   ```

   then the final DTM = `interpolate_ground(dsm, ground_full)`.

#### Implementation

`smrf_dtm()`, helpers `block_min_downsample()`, `low_outlier_mask()`, `disk()`,
`upsample_mask()`, `surface_from_coarse_ground()`.

- Point-cloud min-gridding is emulated on the raster by `block_min_downsample()`: an
  integer block-minimum decimation from `pixel_size` to ≈ `working_cell_m` (factor from
  `_working_factor`), edge-padded to divide evenly.
- The structuring element is a **square**, not the paper's disk: scipy applies a square via
  separable 1-D min/max filters at O(N) per iteration; an explicit disk footprint is
  O(k²·N) and makes the grid search unaffordable. (`disk()` is still used, at radius 1, for
  the closing in the low-outlier stage.)
- Step 4 exists because a coarse ground block still contains roof/canopy pixels at full
  resolution; sampling the full-res DSM directly through an upsampled coarse mask puts the
  DTM metres too high.
- All parameters are metric and converted to pixels inside the function.

#### Parameters

| Parameter | Meaning | Default | Grid searched |
|---|---|---|---|
| `max_window_radius_m` | Largest opening radius (m); caps removable object width | 18.0 | 9, 18, 30 |
| `slope_threshold` | Threshold growth per metre of radius | 0.15 | 0.05, 0.15, 0.25 |
| `elevation_threshold_m` | Constant part of the height threshold, and base tolerance in step 4 | 0.5 | 0.05, 0.10, 0.20, 0.50 |
| `elevation_scaler` | Slope-widening factor of the re-classification tolerance (0 disables) | 1.25 | 0.0, 0.5, 1.25 |
| `low_outlier_thresh_m` | Closing−surface height above which a cell is a downward spike | 1.0 | not searched |
| `working_cell_m` | Target cell size of the block-min working grid (m) | 0.5 | not searched |
| `radius_step_px` | Radius increment per iteration, in working cells | 1 | not searched |
| `gaussian_sigma_m` | Post-filter smoothing σ (m) | 0.5 | 0.0, 0.5, 1.0 |

Grid size: 3 × 3 × 4 × 3 × 3 = **324** combinations. The grid deliberately reaches down to
`elevation_threshold_m = 0.05` because that parameter dominates and its optimum sits low.

Selected values:

| Run | r_max | slope_thr | elev_thr | elev_scaler | σ |
|---|---|---|---|---|---|
| `smrf_dtm_dales/` | 18.0 | 0.15 | 0.05 | 0.0 | 0.5 |
| `smrf_dtm_nb/` | 30.0 | 0.05 | 0.05 | 0.0 | 0.5 |
| `smrf_potsdam/` (Potsdam test + Des Moines + Kho Xang) | 30.0 | 0.05 | 0.50 | 0.0 | 0.0 |

SMRF is the best classical baseline on every dataset/scene evaluated so far (DALES, NB,
Potsdam Test, Des Moines, Kho Xang) per the 2026-09-12 report.

### 3. SBM — Skewness Balancing (Bartels & Wei)

#### Algorithm

Skewness balancing assumes a bare-earth height distribution is roughly symmetric while
objects add a right-hand (positive-skew) tail. Iteratively remove the highest remaining
value and recompute the sample skewness `g1 = m3 / m2^1.5`; stop when `g1 <= skew_target`
(0 in the original). The retained low values are ground.

Applied globally this collapses on real relief: the histogram is shaped by terrain, not by
objects, so it either removes nothing (DTM = DSM) or shaves off hilltops. Our version
therefore balances **per block**, on **plane-detrended residuals**, with an **overlapping
block grid voted together**:

1. Block-min downsample to the working grid; detect and inpaint low outliers (as SMRF).
2. Cut the working grid into `block_px × block_px` blocks at 4 offsets
   (`(0,0), (h,0), (0,h), (h,h)` with `h = block_px * block_overlap_frac`).
3. Optionally detrend each block by a plane fit (`detrend="plane"`), fitted only on the
   **lowest half** of the block so buildings cannot tilt the plane (batched normal
   equations with a 1e-6 ridge for degenerate blocks). `detrend="none"` skips this.
4. Sort residuals ascending; `_skew_prefix_scan()` computes the skewness of **every**
   ascending prefix in O(n) via cumulative moments (naive "remove-highest-and-recompute"
   would be O(n²) per block). Keep the largest prefix whose skewness is `<= skew_target`,
   but never fewer than `ceil(min_ground_frac * n_cells)` cells (ground-fraction floor).
   A degenerate flat prefix (variance ≤ 1e-12) is treated as `-inf`, i.e. acceptable.
5. Majority vote across the offsets (`votes >= ceil(n_offsets/2)`), minus low outliers,
   gives the coarse ground mask.
6. The **same** `surface_from_coarse_ground()` step as SMRF: interpolate coarse ground,
   upsample, re-classify at full resolution with the slope-widened tolerance, interpolate.

#### Implementation

`sbm_dtm()`, `_sbm_block_ground()`, `_skew_prefix_scan()`. `_skew_prefix_scan` is unit
tested against `scipy.stats.skew` (`test_skew_prefix_scan_matches_bruteforce`).

#### Parameters

| Parameter | Meaning | Default | Grid searched |
|---|---|---|---|
| `block_size_m` | Side of the balancing block (m); clamped to ≥ 3 cells and ≤ grid size | 20.0 | 10, 20, 40, 80 |
| `block_overlap_frac` | Offset grid fraction; > 0 gives 4 offsets and majority voting | 0.5 | not searched |
| `detrend` | `"plane"` (lowest-half plane fit) or `"none"` | `"plane"` | `none`, `plane` |
| `min_ground_frac` | Minimum fraction of cells per block kept as ground | 0.05 | not searched |
| `skew_target` | Skewness at/below which the retained set counts as balanced | 0.0 | 0.0, −0.15 |
| `working_cell_m` | Working-grid cell size (m) | 0.5 | not searched |
| `elevation_threshold_m` | Base tolerance of the full-resolution re-classification | 0.5 | 0.05, 0.10, 0.20, 0.50 |
| `elevation_scaler` | Slope-widening factor of that tolerance | 1.25 | not searched |
| `low_outlier_thresh_m` | Downward-spike threshold | 1.0 | not searched |
| `gaussian_sigma_m` | Post-filter smoothing σ (m) | 0.5 | 0.0, 0.5, 1.0 |

Grid size: 4 × 2 × 4 × 2 × 3 = **192** combinations.

Selected values (all three runs agree on the core settings):

| Run | block_size_m | detrend | elev_thr | skew_target | σ |
|---|---|---|---|---|---|
| `sbm_dtm_dales/` | 80.0 | plane | 0.05 | −0.15 | 0.5 |
| `sbm_dtm_nb/` | 80.0 | plane | 0.05 | −0.15 | 0.5 |
| `sbm_potsdam/`, `sbm_potsdam_khoxang_only/` | 80.0 | plane | 0.05 | −0.15 | 0.0 |

### 4. Segmentation + interpolation (UperNet / ConvNeXt)

**Availability caveat:** the implementation lives in `segmentation/`, which is **git-ignored
and not present in the repo**, and no `tools/` script references it. Everything below is
taken from the frozen report
`docs/reports/2026-06-27-segmentation-dtm-baseline.md` (written in Vietnamese) plus
`docs/reports/2026-09-09-all-datasets-results-summary.md`; it could not be verified against
code. The one piece of the pipeline that *is* in `src/` is the interpolation function,
`interpolate_ground_to_grid()` in `/home/work2/hailm/dsm2dtm/src/data/potsdam.py`.

#### Algorithm

Two decoupled stages: **recognition** then **geometric interpolation**.

1. **Binary ground/non-ground semantic segmentation** of the DSM.
   Architecture: UperNet head over a ConvNeXt backbone (4 stages at 4×/8×/16×/32×,
   depths `[3,3,9,3]`, hidden sizes `[96,192,384,768]`, GELU). Two classes: 0 = ground,
   1 = non-ground. Labels are derived from the reference nDSM by thresholding at 0.5 m;
   nodata / extreme-negative pixels default to class 0.
2. **DTM interpolation from the predicted ground mask** (`interpolate_ground_to_grid`,
   `smooth_sigma = 5.0`):
   - place original DSM elevations at predicted-ground pixels, NaN elsewhere;
   - `scipy.ndimage.distance_transform_edt(return_indices=True)` → nearest-ground fill of
     every gap;
   - Gaussian smooth the fully filled grid (σ = 5.0 px) to remove nearest-neighbour
     staircase artefacts;
   - **blend**: keep the original elevation at ground pixels, take the smoothed value at
     gap pixels.
3. `nDSM = DSM - DTM`, negatives clipped to 0, nodata restored on both rasters.

#### Reported training / inference settings

| Setting | Value |
|---|---|
| Training data | ISPRS Potsdam, 512×512 patches (2592 train / 864 val / 2016 test) |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 1e-5, constant |
| Loss | Binary cross-entropy, `ignore_index = 255` |
| Batch size | 4 (training), 16 (inference) |
| Epochs | 100 (Potsdam report); DALES/NB runs used 30 epochs |
| Input normalization | Per-patch min–max to [0, 1], **min/max computed over valid pixels only** so a −10000 nodata value does not crush the dynamic range |
| Tiling at inference | Non-overlapping 512×512 sliding grid; edge windows shifted back to stay 512×512, with offset bookkeeping so only new pixels are written |
| Label threshold | nDSM > 0.5 m → non-ground |
| Interpolation σ | 5.0 px Gaussian |

Reported best mIoU: DALES 0.9022 (epoch 23), NB 0.7941 (epoch 30).

### Reproduction commands

Run every classical method on every dataset (this is the canonical entry point):

```bash
bash results/baselines/run_morph_all.sh              # METHODS defaults to "pmf smrf sbm"
METHODS="smrf" bash results/baselines/run_morph_all.sh
```

That expands to, per method `M`:

```bash
# DALES / NB: tune on 32 val-split patches, evaluate every raster in
# datasets/<DS>/train_ready_01m/full/dsm
python results/baselines/run_morph_baseline_dales_nb.py --dataset DALES --method $M --val_patches 32
python results/baselines/run_morph_baseline_dales_nb.py --dataset NB    --method $M --val_patches 32

# Potsdam test (14 tiles) + Des Moines + Kho Xang, tuned on the Potsdam val split
python results/baselines/run_morphological_baseline.py --method $M --grid_downsample 10 \
    --output_dir results/baselines/${M}_potsdam
```

Useful variants:

```bash
# Reuse previously tuned parameters instead of re-running the grid search
python results/baselines/run_morphological_baseline.py --method smrf \
    --params_json results/baselines/smrf_potsdam/best_parameters.json \
    --output_dir results/baselines/smrf_rerun

# Skip tuning entirely (DALES/NB driver only) and use DEFAULT_PARAMS
python results/baselines/run_morph_baseline_dales_nb.py --dataset NB --method sbm --skip_tuning

# Smoke run: truncate the grid and limit scenes
python results/baselines/run_morph_baseline_dales_nb.py --dataset DALES --method smrf \
    --val_patches 2 --grid_limit 3 --limit_scenes 1 --output_dir /tmp/smoke

# Single scene
python results/baselines/run_morphological_baseline.py --method smrf \
    --input_dsm path/to/dsm.tif --ref_ndsm path/to/ndsm.tif --ref_dtm path/to/dtm.tif \
    --output_dir results/baselines/one_scene

# Override individual parameters (JSON-parsed values, repeatable)
python results/baselines/run_morphological_baseline.py --method sbm \
    --param block_size_m=40 --param detrend='"none"'
```

Parameter precedence in `run_morphological_baseline.py`:
`DEFAULT_PARAMS[method]` < `--params_json` < legacy per-parameter flags
(`--window_sizes_m`, `--initial_threshold_m`, `--slope`, `--max_threshold_m`,
`--gaussian_sigma_m`) < `--param KEY=VALUE`. Any parameter override at all **skips the grid
search**. A `best_parameters.json` carrying a `"method"` field that disagrees with
`--method` raises rather than silently reverting to defaults.

Output naming: `pmf` and `opening` write to `morph_<dataset>` (historic paths cited in
reports stay valid); `smrf`/`sbm` get their own `<method>_<dataset>` directories.

Segmentation baseline: **not reproducible from this repo** — `segmentation/` is git-ignored
and absent. The report references `segmentation/dsm2dtmnb.py`,
`segmentation/run_raster_inference_evaluation.py`, `segmentation/train_segmentation.py` and
`segmentation/run_seg_pipeline.sh`, none of which are tracked.

### Evaluation on the same footing as the diffusion model

- **Same tool.** Because `link_predictions()` mirrors each scene's rasters into
  `<output_dir>/predictions/<scene>/{pred_dtm.tif,pred_ndsm.tif}`, the baseline output tree
  is directly consumable by `tools/evaluate.py --predictions_dir ... --gt_dir ...`, the same
  evaluator used for diffusion experiments (which invoke it via `--from_experiment`). The
  segmentation report states it used `tools/evaluate.py` as well. Example evaluation
  directories exist at `results/baselines/morph_dales/evaluation_dtm/`.
- **Same target.** Metrics are reported in **DTM space** (absolute bare earth); nDSM metrics
  are computed and stored alongside for reference (`ndsm_*` columns). The grid search also
  scores DTM MAE. Prediction filenames follow the project's `pred_dtm.tif` / `pred_ndsm.tif`
  convention, which `src/utils/target.py` resolves for the diffusion side.
- **Same splits.** Potsdam: tuning on the Potsdam val raster split, evaluation on the
  Potsdam test tiles. DALES/NB: tuning on patches from the `val` list of
  `train_ready_01m/split_dataset.json` (the same split file the models train against),
  evaluation on the held-out full rasters in `train_ready_01m/full/dsm`. Des Moines and Kho
  Xang are cross-domain single scenes, evaluated with Potsdam-fit parameters — mirroring
  how the Potsdam-trained diffusion model is cross-tested.
- **Same masks.** The valid mask is `isfinite AND -9900 < v < 10000` on DSM, reference nDSM
  and reference DTM; `tools/evaluate.py` uses the equivalent `(-10000, 10000)` finite mask
  and additionally geo-aligns prediction and ground truth by affine transform before
  intersecting.
- **Same metrics.** MAE, RMSE (and MSE in `tools/evaluate.py`), mean/median signed error,
  P95/P99 absolute error, and the fraction of pixels with error > ±2 m and > ±5 m.
  Aggregation is pixel-count weighted (RMSE via summed squared error), matching the
  evaluator's `pixel_global` aggregation.
- **Height-bin analysis.** `compute_height_bin_metrics()` scores the DTM error but bins it
  by the *reference nDSM* (bins `0,2,5,10,15,20,30,50,75,100,200` m), so "error vs.
  building/canopy height" remains comparable across methods.

### Known limitations

**PMF**
- Buildings wider than the largest window are read as terrain: the flat roof centre is
  classified ground and a residual building block remains in the DTM. This is the dominant
  Potsdam failure mode (frozen 2026-06-27 report: RMSE 10.354 m there).
- The working surface is cut in place across iterations, so an early misclassification
  propagates into every later opening.
- `max_threshold_m` caps the threshold, which limits how much relief can be tolerated.
- Strongly parameter- and domain-dependent: parameters fit on flat terrain fail on hills and
  dense downtown; unlike the learned models, PMF must be retuned per domain.
- Large, height-correlated negative bias on vegetated terrain (NB: mean error −3.785 m;
  0–2 m bin MAE 0.22 m vs. 15–20 m bin MAE 8.43 m).
- The existing DALES/NB PMF runs were tuned on nDSM, not DTM — not apples-to-apples with
  SMRF/SBM.

**SMRF**
- Square structuring element instead of the paper's disk (a speed compromise), so removal is
  slightly anisotropic relative to the published method.
- Raster-native: min-surface gridding is emulated by block-minimum decimation, so it
  operates on a `working_cell_m` grid rather than on points.
- Still capped by `max_window_radius_m`; objects wider than 2·r_max survive.
- Positive bias on hard scenes (NB: mean error +2.721 m, 41.96 % of pixels > +2 m).

**SBM**
- **Memory scaling (open bug).** `_sbm_block_ground()` reshapes the *whole scene* into a 2D
  array and `argsort`/`take_along_axis` along one axis, per block offset — its working set
  scales with scene size, not block size. On Des Moines (≈900 MB GeoTIFF, working grid
  ≈ 35250 × 6400 after the 0.5 m/px downsample) a single intermediate is 1.68 GiB and
  several are alive per offset; the run was silently OOM-killed (no traceback, and the
  tee'd log lost buffered stdout) until reproduced under `ulimit -v 20971520`, which
  surfaced `numpy._core._exceptions._ArrayMemoryError: Unable to allocate 1.68 GiB for an
  array with shape (35250, 6400)`. **Not fixed**; the fix requires a tiled/streaming rewrite
  bounding the working set to the block grid. Consequently `sbm_potsdam/` covers Potsdam
  Test + Kho Xang only, and its aggregate JSON records the Des Moines omission in a `note`
  field.
- Globally the method collapses on real relief; the per-block + detrend + vote construction
  is a deviation from the published global formulation.
- Weakest of the three classical filters on every dataset measured (e.g. NB: MAE 6.949 m,
  RMSE 9.191 m; 63.45 % of pixels > +2 m).

**Segmentation**
- Code is git-ignored and absent from the repo; results are not reproducible here and the
  reported numbers were produced by untracked scripts.
- Strong negative bias — the interpolated DTM sits above true terrain inside large building
  footprints (Potsdam: mean error −1.202 m, 16.11 % of pixels below −2 m, 5.98 % below
  −5 m), because nearest-ground fill cannot recover elevation under wide roofs.
- Median error is near zero (−0.025 m on Potsdam), i.e. errors are concentrated in a small
  number of large structures rather than spread across the terrain.
- Depends on a hard 0.5 m nDSM label threshold, and on a fixed σ = 5 px smoothing that is
  not resolution-aware.

**Shared**
- Every classical method inherits `fill_nodata`'s behaviour: holes wider than the 100 px
  `fillnodata` search radius keep their EDT nearest-neighbour prefill value.
- Grid searches run on decimated rasters (`--grid_downsample`, 10 for Potsdam, 2 for
  DALES/NB patches), so the selected parameters are optimal for the decimated proxy, not
  necessarily for full resolution.
- A `csv.DictWriter` crash on the final aggregate write (fieldnames taken from the first row
  only, while later rows carried extra `ndsm_*` keys) destroyed the aggregate summary of two
  otherwise-complete runs; fixed by taking the union of all row keys plus `restval=""`. The
  fix was uncommitted at the time of the 2026-09-12 report.
