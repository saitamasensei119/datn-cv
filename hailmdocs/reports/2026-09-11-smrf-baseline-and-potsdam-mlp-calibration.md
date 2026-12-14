# SMRF/SBM classical baselines in DTM space, and Potsdam-trained MLP bound calibration on Potsdam / Kho Xang / Des Moines

**Date:** 2026-09-11 (runs 2026-09-10 evening → 2026-09-11)
**Status:** frozen point-in-time record. Numbers are read from the result directories
named below; nothing here is kept in sync with later code or runs.

Companion report from the same period:
[2026-09-11-dales-nb-vae-and-denormalization-bounds](2026-09-11-dales-nb-vae-and-denormalization-bounds.md)
covers the DALES retrain with the NB VAE, the first clean-split DALES test numbers, the
offline denormalization-bound sweep on DALES/NB, and the unseeded `scheduler.step`
reproducibility finding. This report covers the two remaining work streams: new classical
baselines and the Potsdam calibration experiment. Both extend
[2026-09-09-all-datasets-results-summary](2026-09-09-all-datasets-results-summary.md).

All metrics in metres, target absolute DTM, aggregation `pixel_global` unless noted.
"Legacy" = the `dsm_p5 + 1.2 m` denormalization bounds (`inference.dtm_relief_delta`).
"MLP" = the DSM-only MLP bound calibrator in `src/calibration/`.

## 1. Headline findings

1. **SMRF added and tuned in DTM space.** On DALES (11 test tiles) it reaches MAE
   **0.246**, RMSE 1.151, better than the PMF baseline's 0.307 / 1.330. SMRF · NB, the
   Potsdam-group runs and all SBM runs are incomplete (§2).
2. **Grid-search target changed from nDSM MAE to DTM MAE** at the user's request. The
   older `results/baselines/morph_*` directories are nDSM-tuned; the new `*_dtm_*`
   directories are DTM-tuned. Do not mix them in one table without saying so.
3. **MLP calibration trained on Potsdam** (`mlp_p1p99_potsdam_v1`) passes the bound gate
   but fails the end-to-end deployment gate, like every calibrator before it except NB.
   Applied to the 14 Potsdam test rasters anyway, it gives MAE 0.644 vs legacy 0.633
   (worse by 1.7 %) but RMSE **1.086 vs 1.406** (better by 23 %), and it removes the
   uniform +0.6 m legacy bias at the cost of a −0.3 m one (§3.3).
4. **Cross-resolution use of the calibrator is not viable.** The same 0.05 m artifact
   gives MAE 6.75 on Kho Xang (0.3 m) and 44.8 on Des Moines (1.0 m), against 0.44 and
   2.21 for legacy. Its block-minimum and roughness features are defined in pixels, so at
   other resolutions the inputs are out of distribution (Des Moines: 1519/1519 tiles
   flagged OOD) (§3.4).
5. **Two `tools/infer.py` bugs fixed** on the way: `--overlay` files were silently ignored
   under `--from_experiment`, and `--set` on a `None`-valued config field stored the raw
   string. Both are in the uncommitted working tree (§4).

## 2. SMRF / SBM classical baselines

### 2.1 What was added

`results/baselines/run_morphological_baseline.py` now takes `--method pmf|opening|smrf|sbm`
and shares one interpolation / metrics / grid-search path across methods (`run_filter`,
`build_grid`, `DEFAULT_PARAMS`, `interpolate_ground`), plus `--grid_limit`,
`--params_json` and `--param KEY=VALUE`. `results/baselines/run_morph_baseline_dales_nb.py`
was updated to match and `results/baselines/run_morph_all.sh` loops over methods.
`tests/test_smrf_sbm_filters.py` adds 23 CPU tests.

- SMRF follows Pingel et al. 2013 on a min-elevation grid: progressive opening with a
  slope-scaled elevation threshold, provisional surface from the coarse minimum surface.
- SBM is skewness balancing (Bartels & Wei), raster-native and block-wise: balancing is
  done per block on plane-detrended residuals of a block-minimum surface, with an
  overlapping block grid voted together.

Smoke gates on DALES tile `5080_54400` (0.1 m) before any full run:

| gate | result |
|---|---|
| PMF regression | `DTM_pred.tif` byte-identical to `results/baselines/morph_dales/rasters/5080_54400/DTM_pred.tif` |
| SMRF, untuned, after two bug fixes | DTM MAE 0.370, RMSE 0.766 (was 2.376 before the fixes) |
| SBM, untuned | DTM MAE 1.664, RMSE 3.058 |
| truncated grid, 12 combos, 4 val patches | SMRF 0.61 s, SBM 0.41 s per combo |

The two SMRF bugs the smoke gate caught: chained radius-1 openings are idempotent, so the
window never grew (replaced by separable square windows of increasing size); and the
coarse ground mask sampled the full-resolution DSM, so canopy inside "ground" blocks leaked
into the provisional surface (now built from the coarse minimum surface).

### 2.2 Tuning target

`evaluate_scene` now scores `compute_metrics(dtm_pred, ref_dtm)` and the grid search
minimises **DTM MAE**; nDSM metrics are retained as `ndsm_*` columns and height bins use
DTM error binned by reference nDSM. `resolve_reference_dtm()` derives DTM = DSM − nDSM when
a scene has no DTM raster (Potsdam val). Aggregate JSON gains `"method"` and
`"metric_target": "DTM"`.

A first nDSM-scored batch was launched and killed after this change; its partial outputs
were deleted. The second, DTM-scored batch of 9 jobs (smrf, sbm, pmf × DALES, NB,
Potsdam-group; `--val_patches 32 --grid_downsample 2` for DALES/NB, `--grid_downsample 10`
for the Potsdam group) died with the session that launched it.

### 2.3 Results

**SMRF · DALES** — `results/baselines/smrf_dtm_dales/`, 11 test tiles, 273.5 M px
(`morph_test_metrics_aggregate.csv`):

| MAE | RMSE | mean err | median err | p95 | p99 | frac > +2 m | frac < −2 m |
|---|---|---|---|---|---|---|---|
| **0.2455** | 1.1509 | +0.182 | +0.014 | 1.441 | 2.727 | 1.85 % | 0.04 % |

Grid search: 324 combos on 32 val patches in 348 s, best val DTM MAE 0.1624 at
`max_window_radius_m=18, slope_threshold=0.15, elevation_threshold_m=0.05,
elevation_scaler=0.0, gaussian_sigma_m=0.5` (`best_parameters.json`). The optimum sits
at the low edge of the grid for `elevation_threshold_m` and `elevation_scaler`; the grid
had already been widened once after a manual sensitivity sweep and may need widening
again. For context, the nDSM-tuned PMF DALES run in the 09-09 report is 0.307 / 1.330,
and the new DALES ControlNet on the same 11 tiles is 0.657 / 1.047 (legacy bounds).

**SMRF · NB** — `results/baselines/smrf_dtm_nb/`: grid search finished (best val DTM MAE
2.6898 at `max_window_radius_m=30, slope_threshold=0.05, elevation_threshold_m=0.05,
elevation_scaler=0.0, gaussian_sigma_m=0.5`), 30 of 42 test rasters predicted, **no
aggregate metrics**. `logs/smrf_dtm_nb.log` is empty because output was buffered when the
process died.

**Not run:** SMRF · Potsdam-group (Potsdam test + Des Moines + Kho Xang), SBM × 3,
PMF-in-DTM-space × 3.

## 3. MLP bound calibration trained on Potsdam

### 3.1 Motivation

Every cross-dataset number for the Potsdam-trained diffusion model
(`experiments/potsdam_dtm_pixel_loss_20k`) so far used the legacy `dsm_p5 + 1.2`
bounds, while the NB model's headline number relies on an MLP calibrator. The goal was a
like-for-like set: one calibrator trained on Potsdam train patches, applied to Potsdam
test, Des Moines and Kho Xang.

### 3.2 Training and gates

`tools/train_bound_calibrator.py --from_experiment experiments/potsdam_dtm_pixel_loss_20k
--resolution-m 0.05 --dataset-name Potsdam --artifact-name mlp_p1p99_potsdam_v1`, ~50 s.
Artifact: `experiments/potsdam_dtm_pixel_loss_20k/calibration/mlp_p1p99_potsdam_v1/`.

- Data: Potsdam patches, 2592 train / 864 val, 18 / 6 parent-disjoint parents; 2016 test
  entries never read (`split_audit.json: status clean`). No Des Moines or Kho Xang data
  anywhere near the artifact.
- Best epoch 480, val SmoothL1 0.0884.
- **Bound gate passed** (`validation_metrics.json`, metric `p1_rmse + range_rmse`): MLP
  2.4345 vs legacy 2.9214. MLP p1 MAE 0.672 / RMSE 1.358 / bias −0.073, range MAE 0.425 /
  RMSE 1.077; legacy p1 MAE 0.734 / RMSE 1.941 / bias +0.734, range MAE 0.517 / RMSE
  0.980. Margin is far narrower than NB's (4.69 vs 15.60) because Potsdam is flat and the
  legacy 1.2 m relief is already close.
- **End-to-end deployment gate failed** (`deployment_gate.json`, 6 val-parent centre
  patches, 1.57 M px): calibrated MAE 0.3816 / RMSE 0.5041 / bias −0.228 vs legacy 0.3790
  / 0.4391 / +0.262. Worst parent `03_12`: 0.870 vs 0.197. As with the DALES calibrators,
  the same val parents are reused for early stopping and for this gate, so it is a sanity
  gate, not an independent test.

Per user decision the gate failure was recorded and inference proceeded with
`calibration.require_validation_gate=false`.

### 3.3 Potsdam test (in-domain, 0.05 m)

Inference `calib_potsdam/inference/`: 14 rasters, tile 512, overlap 128, blend `linear`,
fusion `none`, 50 steps, seed 42; each raster directory holds `pred_dtm.tif` (MLP),
`pred_dtm_legacy.tif` and `calibration_manifest.json`. GT
`datasets/potsdam_dataset/potsdam/rasters/test/dtm_full_from_dsm_minus_ndsm/`, 504.0 M px.

| bounds | MAE | RMSE | mean err | median err | p95 | p99 | frac > +5 m | frac < −5 m |
|---|---|---|---|---|---|---|---|---|
| legacy p5 + 1.2 | **0.6331** | 1.4057 | +0.607 | +0.405 | 1.715 | 5.265 | 1.06 % | 0.00 % |
| MLP | 0.6438 | **1.0856** | −0.291 | −0.275 | 1.825 | 4.255 | 0.39 % | 0.28 % |

Per tile (`calib_potsdam/comparison_mlp_vs_legacy/comparison.csv`), legacy → MLP:

| tile | MAE | RMSE | bias |
|---|---|---|---|
| 02_13 | 0.484 → 0.465 | 0.669 → 0.638 | +0.46 → −0.00 |
| 02_14 | 1.237 → 0.852 | 1.976 → 1.392 | +1.23 → +0.15 |
| 03_13 | 0.418 → 0.454 | 0.521 → 0.662 | +0.39 → −0.24 |
| 03_14 | 0.562 → 0.582 | 0.804 → 0.874 | +0.54 → −0.29 |
| 04_13 | 0.616 → 0.571 | 1.385 → 1.012 | +0.60 → −0.22 |
| 04_14 | 0.433 → 0.636 | 0.564 → 0.859 | +0.42 → −0.50 |
| 04_15 | 0.599 → 0.582 | 1.033 → 0.847 | +0.57 → −0.25 |
| 05_13 | 0.542 → 0.518 | 1.443 → 0.799 | +0.53 → −0.28 |
| 05_14 | 0.516 → 0.642 | 0.675 → 0.920 | +0.50 → −0.41 |
| 05_15 | 0.446 → 0.530 | 0.676 → 0.721 | +0.42 → −0.34 |
| 06_13 | 0.746 → 0.788 | 1.689 → 1.371 | +0.69 → −0.27 |
| 06_14 | 0.693 → 0.816 | 2.136 → 1.421 | +0.66 → −0.64 |
| 06_15 | 0.562 → 0.550 | 0.898 → 0.713 | +0.53 → −0.40 |
| 07_13 | 1.010 → 1.027 | 2.806 → 2.015 | +0.95 → −0.40 |

MLP wins MAE on 6/14 tiles and RMSE on 9/14. It replaces a uniform positive bias
(+0.4 … +1.2 m, legacy's constant relief is too small for Potsdam's buildings) with a
uniform negative one (−0.2 … −0.6 m), so MAE is a wash, but the large-error tail shrinks
markedly. Calibration manifests: 3584 tiles, 1 OOD (`05_14`), 0 range-clipped.

Consistency check against older numbers: the 09-09 report cites 0.6047 for this
checkpoint from a June run with `shifted_median` fusion. The legacy 0.633 here uses
`fusion none` and matches the 0.6338 `linear` entry of that report's fusion ablation, so
the harness is consistent; the difference is fusion mode, not drift.

### 3.4 Cross-resolution scenes

Same artifact, `calibration.resolution_override_m` set to the scene resolution. GT as in
`tools/run_all_evals.py`.

| scene | res. | px | legacy MAE / RMSE / bias | MLP MAE / RMSE / bias | OOD / clipped tiles |
|---|---|---|---|---|---|
| Kho Xang / ISUT (`kho_xang_infer_eval/Khoxang_H6_DSM_resample_03m.tif`) | 0.3 m | 6.1 M | **0.440** / 0.609 / +0.20 | 6.750 / 8.511 / +4.50 | 0 / 32 of 63 |
| Des Moines (`datasets/des_moines_city/dsm/des_moines.tif`) | 1.0 m | 225 M | **2.212** / 3.669 / −2.01 | 44.80 / 45.44 / −44.8 | 1519 / 1517 of 1519 |

Directories: `calib_kho_xang/`, `calib_des_moines/` under
`experiments/potsdam_dtm_pixel_loss_20k/`, each with `inference/` and
`evaluation_dtm_{calibrated,legacy}/`.

The legacy numbers reproduce the June cross-dataset results (0.4148 and 2.1904 in the
09-09 report, again with a different fusion mode), so the harness is sound. The MLP
collapse is a feature-design limit: `block16_min_*`, `block32_min_*`, `block64_min_*` and
`neighbor_absdiff_*` are computed over fixed pixel windows, so a 16-px block is 0.8 m at
Potsdam, 4.8 m at Kho Xang and 16 m at Des Moines. At 1.0 m every Des Moines tile has a
feature z-score far outside the training range (`max_abs_feature_z` 38–68, median 40,
vs the 8.0 OOD threshold) and the predicted range clips to the floor, giving a near-constant −45 m
offset. A metre-based feature set would be required before cross-resolution calibration
can be evaluated meaningfully.

## 4. Code changes made to get here (all uncommitted)

- `src/calibration/training.py`: resolution no longer hard-coded to 0.1 m
  (`DEFAULT_RESOLUTION_M`, `resolution_m` threaded through);
  `tools/train_bound_calibrator.py --resolution-m/--resolution_m`.
- `configs/features/mlp_bound_calibration_potsdam.yaml` (`expected_resolution_m: 0.05`).
- `tools/validate_bound_calibrator.py` reads `expected_resolution_m` / `expected_tile_size`
  from the artifact instead of the config default.
- `calibration.resolution_override_m` in `src/utils/config.py` and
  `src/models/pipeline.py`; recorded in `calibration_manifest.json`.
- `tools/infer.py` + `src/utils/experiment.py` + `src/utils/config.py`: `--overlay` is
  honoured under `--from_experiment` (`load_experiment_config(..., overlay_paths=)`);
  `apply_dotted_overrides` coerces `--set` values on `None`-valued fields. Tests in
  `tests/test_config.py`, `tests/test_mlp_bound_calibration.py`.
- `results/baselines/run_morphological_baseline.py`,
  `results/baselines/run_morph_baseline_dales_nb.py`, `results/baselines/run_morph_all.sh`,
  `tests/test_smrf_sbm_filters.py` (§2.1).

## 5. Open items

1. Finish the classical-baseline batch: resume SMRF · NB using its `best_parameters.json`
   via `--params_json` to skip re-tuning, then SMRF · Potsdam-group, SBM × 3 and
   PMF-in-DTM-space × 3. Consider widening the SMRF grid below
   `elevation_threshold_m=0.05`.
2. Decide whether the Potsdam MLP's RMSE gain is worth its MAE loss; if so, the negative
   bias it introduces is uniform and could be corrected with a single offset chosen on val.
3. Redesign calibrator features in metres if cross-resolution deployment is wanted;
   otherwise document the calibrator as single-resolution.
4. Update the master table in the 09-09 report once the baseline batch completes; note
   there that new `*_dtm_*` baseline directories are DTM-tuned.
5. Commit the working-tree changes listed in §4.

## Sources

- `results/baselines/smrf_dtm_dales/{best_parameters.json,morph_test_metrics_aggregate.csv,morph_test_metrics_per_scene.csv,morph_validation_grid_search.csv}`
- `results/baselines/smrf_dtm_nb/{best_parameters.json,morph_validation_grid_search.csv,rasters/}`
- `experiments/potsdam_dtm_pixel_loss_20k/calibration/mlp_p1p99_potsdam_v1/{validation_metrics,deployment_gate,split_audit,provenance}.json`
- `experiments/potsdam_dtm_pixel_loss_20k/calib_potsdam/{inference,evaluation_dtm_calibrated,evaluation_dtm_legacy,comparison_mlp_vs_legacy}/`
- `experiments/potsdam_dtm_pixel_loss_20k/calib_kho_xang/{inference,evaluation_dtm_calibrated,evaluation_dtm_legacy}/`
- `experiments/potsdam_dtm_pixel_loss_20k/calib_des_moines/{inference,evaluation_dtm_calibrated,evaluation_dtm_legacy}/`
- `experiments/potsdam_dtm_pixel_loss_20k/potsdam_eval/dtm/` (June reference run, `shifted_median`)
