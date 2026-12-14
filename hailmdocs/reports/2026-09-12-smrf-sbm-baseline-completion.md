# Completing the SMRF/SBM classical-baseline batch, and an SBM memory-scaling limit on large rasters

**Date:** 2026-09-12 (runs 2026-09-11 evening → 2026-09-12)
**Status:** frozen point-in-time record. Numbers are read from the result directories
named below; nothing here is kept in sync with later code or runs.

Follows on from
[2026-09-11-smrf-baseline-and-potsdam-mlp-calibration](2026-09-11-smrf-baseline-and-potsdam-mlp-calibration.md)
§5 open item 1: that session's baseline batch died mid-run with SMRF · NB partial (30/42
rasters, no aggregate), SMRF-Potsdam-group and SBM × 3 not started. This report finishes
that batch (SMRF · NB, SMRF-Potsdam-group, SBM × 3) and records a code bug found and fixed,
and a still-open memory-scaling limitation in the SBM filter. PMF-in-DTM-space × 3 remains
un-run (§4).

All metrics in metres, target absolute DTM, method/metric_target as recorded in each run's
`morph_test_metrics_aggregate.json`/`.csv`.

## 1. Headline findings

1. **SMRF · NB completed**: MAE 2.935, RMSE 4.511 (42 test rasters) — much worse than
   SMRF · DALES (0.246 / 1.151, previous report) but still better than PMF · NB (3.840 /
   5.529, `morph_nb/`) and far better than SBM · NB (6.949 / 9.191). NB is the hardest
   dataset for every classical method tried so far.
2. **SMRF is the best classical baseline on every dataset/scene evaluated**: DALES,
   NB, Potsdam Test, Des Moines and Kho Xang all favor SMRF over PMF/SBM where a
   comparison exists (§2).
3. **A real bug was found and fixed** in `results/baselines/run_morphological_baseline.py`:
   the final aggregate-CSV write crashed with `ValueError: dict contains fields not in
   fieldnames` because `csv.DictWriter`'s fieldnames were taken from the first
   aggregate row only, while later rows (Des Moines / Kho Xang, copied straight from
   per-scene records) carry extra `ndsm_*` columns the hand-built Potsdam-aggregate row
   doesn't have. Both SMRF-Potsdam-group and SBM-Potsdam-group hit this after doing all
   the expensive raster/grid-search work, at the very last step (§3.1).
4. **SBM cannot process the Des Moines raster**: `sbm_dtm`'s per-block skewness step
   (`_sbm_block_ground`) materializes a full-scene `(rows, cols)` float64 array to sort
   column-wise; on Des Moines (~900 MB GeoTIFF, 1 m/px) this needs tens of GB. It was
   silently OOM-killed (no traceback) until re-run under a 20 GB virtual-memory `ulimit`,
   which turned the kill into a catchable `numpy._core._exceptions._ArrayMemoryError:
   Unable to allocate 1.68 GiB for an array with shape (35250, 6400)` — one of several
   same-sized temporaries the function allocates per block-offset iteration. Not fixed;
   `_sbm_block_ground` needs a tiled/streaming rewrite to bound its working set
   independent of scene size (§3.2).
5. **`sbm_potsdam/` therefore excludes Des Moines.** Potsdam Test (14 tiles) and Kho Xang
   were evaluated by reusing the tuned `best_parameters.json` outside the crashed run and
   writing the standard `morph_test_metrics_*` files by hand; the aggregate JSON records
   the omission in a `"note"` field (§3.2).

## 2. Results

### 2.1 DALES / NB (`run_morph_baseline_dales_nb.py`, `--val_patches 32`)

| Method | Dataset | Scenes | MAE | RMSE | Mean err | Median err | p95 | p99 | frac > +2 m | frac < −2 m |
|---|---|---|---|---|---|---|---|---|---|---|
| PMF (nDSM-tuned, prior report) | DALES | 11 | 0.307 | 1.330 | −0.219 | −0.026 | 1.572 | 2.832 | 0.16 % | 1.94 % |
| PMF (nDSM-tuned, prior report) | NB | 42 | 3.840 | 5.529 | −3.785 | −3.471 | 7.744 | 10.092 | 0.23 % | 50.57 % |
| SMRF | DALES | 11 | **0.246** | **1.151** | +0.182 | +0.014 | 1.441 | 2.727 | 1.85 % | 0.04 % |
| **SMRF** | **NB** | **42** | **2.935** | **4.511** | +2.721 | +2.506 | 6.559 | 8.810 | 41.96 % | 1.55 % |
| **SBM** | **DALES** | **11** | 0.368 | 1.357 | +0.293 | +0.020 | 2.017 | 4.203 | 3.76 % | 0.08 % |
| **SBM** | **NB** | **42** | 6.949 | 9.191 | +6.919 | +6.357 | 12.703 | 15.067 | 63.45 % | 0.17 % |

Bold rows are new in this report. PMF rows are nDSM-tuned (`morph_dales/`, `morph_nb/`,
per the 09-09/09-11 reports) and shown only for reference — mixing nDSM-tuned and
DTM-tuned grid search in one number is the mistake the prior report warned against, so
treat the PMF/SMRF/SBM comparison here as approximate, not apples-to-apples.

SMRF · NB best params (`smrf_dtm_nb/best_parameters.json`): `max_window_radius_m=30,
slope_threshold=0.05, elevation_threshold_m=0.05, elevation_scaler=0.0,
gaussian_sigma_m=0.5`. SBM best params, both datasets identical
(`sbm_dtm_{dales,nb}/best_parameters.json`): `block_size_m=80, detrend=plane,
elevation_threshold_m=0.05, skew_target=-0.15, gaussian_sigma_m=0.5`.

### 2.2 Potsdam Test + Des Moines + Kho Xang (`run_morphological_baseline.py`,
`--grid_downsample 10`)

| Method | Scene / split | Scenes | MAE | RMSE | Mean err | p95 | p99 |
|---|---|---|---|---|---|---|---|
| SMRF | Potsdam Test | 14 | **0.257** | **0.696** | −0.0003 | 1.075 | 2.455 |
| SMRF | Des Moines | 1 | 0.895 | 4.183 | +0.884 | 5.666 | 20.221 |
| SMRF | Kho Xang | 1 | **0.364** | **0.671** | +0.273 | 1.031 | 2.704 |
| SBM | Potsdam Test | 14 | 0.465 | 1.479 | +0.313 | 2.191 | 5.433 |
| SBM | Des Moines | — | **not evaluated (OOM, §1.4)** | | | | |
| SBM | Kho Xang | 1 | 0.969 | 2.582 | +0.862 | 5.958 | 12.423 |

SMRF best params (`smrf_potsdam/best_parameters.json`): `max_window_radius_m=30,
slope_threshold=0.05, elevation_threshold_m=0.5, elevation_scaler=0.0,
gaussian_sigma_m=0.0`. SBM best params
(`sbm_potsdam/best_parameters.json`): `block_size_m=80, block_overlap_frac=0.5,
detrend=plane, min_ground_frac=0.05, skew_target=-0.15, working_cell_m=0.5,
elevation_threshold_m=0.05, elevation_scaler=1.25, low_outlier_thresh_m=1.0,
gaussian_sigma_m=0.0`. Both grid searches used the default Potsdam val split at
decimation 10, 324 combinations.

## 3. Two problems found while running the batch

### 3.1 Aggregate-CSV `DictWriter` crash (fixed)

`main()` in `run_morphological_baseline.py` builds `aggregate_results` as a list of
differently-shaped dicts — a hand-built Potsdam-aggregate row (no `ndsm_*` keys) followed
by raw per-scene-record copies for Des Moines/Kho Xang (which do have `ndsm_*` keys, added
earlier in the per-scene loop). The final write used
`keys = aggregate_results[0].keys()`, so `csv.DictWriter.writerows` raised on the second
row:

```
ValueError: dict contains fields not in fieldnames: 'ndsm_frac_error_lt_minus_5',
'ndsm_p95_abs_error', 'ndsm_frac_error_gt_5', 'ndsm_mae', ...
```

Both SMRF-Potsdam-group and SBM-Potsdam-group hit this after finishing every scene's
filtering, prediction rasters, and per-scene/height-bin CSVs — only the final aggregate
summary was lost. Fixed by building `keys` as the union of every row's keys (first row's
order, then any new keys appended) and passing `restval=""` to `DictWriter` so rows missing
a key don't error either. Change is in the same (already uncommitted) working-tree copy of
the file; see §4 for the fuller uncommitted diff this session adds to.

### 3.2 SBM cannot process the Des Moines raster (open)

`sbm_dtm()` → `_sbm_block_ground()` downsamples the DSM to a working grid
(`working_cell_m=0.5`) and, per block-offset (4 offsets for the default
`block_overlap_frac=0.5`), reshapes the whole scene into a 2D array to `np.argsort`/
`np.take_along_axis` along one axis for the per-block skewness balancing — i.e. its
working-set size scales with the full scene, not with a fixed block. On Potsdam tiles and
Kho Xang (≤ 6 M valid px) this is fine; on Des Moines (900 MB GeoTIFF, 1 m/px, working grid
≈ 35250 × 6400 after the 0.5 m/px downsample) a single one of these intermediate arrays is
1.68 GiB, and several are alive per offset. The first attempt was silently OOM-killed (the
process just vanished, no traceback, nothing in the tee'd log — Python's stdout is
block-buffered when piped, so the printed progress lines from earlier scenes were lost
too). Re-running the same command under `bash -c 'ulimit -v 20971520; python ...'` (20 GB
virtual-memory cap) turned the silent kill into:

```
File ".../run_morphological_baseline.py", line 398, in _sbm_block_ground
    z_sorted = np.take_along_axis(residual, order, axis=1)
numpy._core._exceptions._ArrayMemoryError: Unable to allocate 1.68 GiB for an array
with shape (35250, 6400) and data type float64
```

confirming the hypothesis. **Not fixed** — the correct fix is a tiled/streaming rewrite of
`_sbm_block_ground` so its memory use is bounded by `block_size_m`, independent of scene
size; that's a real algorithm change, not attempted in this session. Workaround used
instead: `sbm_potsdam/`'s aggregate covers Potsdam Test + Kho Xang only, written by
re-running `evaluate_scene` directly for those two groups (bypassing the crashed
whole-batch run) with the same tuned `best_parameters.json`; `sbm_potsdam/
morph_test_metrics_aggregate.json` carries a `"note"` field recording the Des Moines
omission and its cause.

## 4. Code changes made to get here (all uncommitted, on top of §4 of the prior report)

- `results/baselines/run_morphological_baseline.py`: aggregate-CSV fieldname union fix
  (§3.1). No other logic changed.
- No `src/` or `tools/` changes this session.

## 5. Open items

1. **PMF-in-DTM-space × 3 still not run** (DALES, NB, Potsdam-group) — carried over from
   the prior report's open item 1; the existing `morph_dales/` and `morph_nb/` PMF
   directories are nDSM-tuned, not DTM-tuned, so they are not directly comparable to the
   SMRF/SBM numbers in §2.
2. **Fix `_sbm_block_ground` for large rasters** (§3.2) if an SBM · Des Moines number is
   wanted; requires bounding its per-offset working set to the block grid instead of the
   full scene.
3. Update the master table in the 09-09 report now that the SMRF/SBM batch is complete
   (bar Des Moines · SBM and PMF-in-DTM-space).
4. Commit the working-tree changes (this session's §4, plus the prior report's §4).

## Sources

- `results/baselines/smrf_dtm_nb/{best_parameters.json,morph_test_metrics_aggregate.json,morph_validation_grid_search.csv,logs}`
- `results/baselines/sbm_dtm_dales/{best_parameters.json,morph_test_metrics_aggregate.json}`
- `results/baselines/sbm_dtm_nb/{best_parameters.json,morph_test_metrics_aggregate.json}`
- `results/baselines/smrf_potsdam/{best_parameters.json,morph_test_metrics_aggregate.csv,morph_test_metrics_per_scene.csv}`
- `results/baselines/sbm_potsdam/{best_parameters.json,morph_test_metrics_aggregate.json,morph_test_metrics_per_scene.csv}`
- `results/baselines/logs/{smrf_nb_rerun,sbm_dales,sbm_nb,smrf_potsdam,sbm_potsdam,smrf_potsdam_rerun,sbm_potsdam_rerun}.log`
- `results/baselines/morph_dales/`, `results/baselines/morph_nb/` (nDSM-tuned PMF, referenced for context only)
