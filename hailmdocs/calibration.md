# DSM-Only Bound Calibration

How a percentile-normalized absolute-DTM model is made deployable when no ground-truth
DTM exists at inference time.

Source of truth: [`src/calibration/`](../src/calibration/),
[`configs/features/mlp_bound_calibration.yaml`](../configs/features/mlp_bound_calibration.yaml),
[`src/models/pipeline.py`](../src/models/pipeline.py).

---

## The problem

`PercentileNorm` maps a target tile to `[-1, 1]` using that tile's own P1/P99:

```
y = 2 * (x - P1) / (P99 - P1) - 1        # normalize
x = (y + 1) / 2 * (P99 - P1) + P1        # denormalize
```

For **nDSM** targets this is fine — heights are already ground-relative and
`log_global` bounds work. For **absolute DTM** targets, percentile normalization is what
makes training work at all (see the
[normalization analysis](reports/2026-07-10-normalization-log-global-vs-percentile.md)):
absolute Potsdam elevations are large while the terrain relief inside one patch is small,
so a global log transform crushes exactly the signal the model needs.

The catch appears at deployment. Denormalizing needs the target tile's `P1` and `P99` —
percentiles **of the DTM**, which is the thing being predicted. During training and
validation they come from ground truth. In production there is no DTM.

The original workaround, still in the code as `inference.dtm_relief_delta`, guessed them
from the DSM:

```python
dtm_min = percentile(dsm_tile_valid, 5)
dtm_max = dtm_min + dtm_relief_delta        # a flat 1.2 m for every tile
```

A constant 1.2 m relief for every tile in every landscape is a strong assumption. When it
is wrong, the whole tile is scaled and offset wrongly — the shape of the prediction can be
right while its absolute elevation is far off.

**MLP bound calibration** replaces that constant with a small network that predicts the
bounds from DSM-only features.

---

## What the calibrator predicts

`MLPBoundsNetwork` — frozen pilot architecture, `45 -> 64 -> 64 -> 2`, SiLU activations:

| | |
|---|---|
| **Input** | 45 DSM-only features, `FEATURE_VERSION = "nb_dsm45_v1"` |
| **Output 1** | `dtm_p1` — the tile's lower DTM bound, directly |
| **Output 2** | `log(dtm_p99 - dtm_p1)` — the log of the tile's DTM relief |

Predicting the *log* of the range keeps it positive; `predict_features` exponentiates it,
clips to the frozen `range_clip` interval, and reconstructs `high = low + relief`. Inputs
and targets are both standardized with train-split-only statistics (`Standardizer`), saved
inside the artifact.

### The 45 features

All derived from the DSM tile alone — `dsm_features()` in
[`src/calibration/mlp_bounds.py`](../src/calibration/mlp_bounds.py):

| Group | Count | What it captures |
|---|---|---|
| DSM percentiles at 0, 0.1, 0.5, 1, 2, 5, 10, 20, 25, 50, 75, 80, 90, 95, 98, 99, 99.5, 99.9, 100 | 19 | Overall elevation distribution |
| DSM mean, std | 2 | Level and spread |
| Block-minima percentiles (1, 10, 50, 90, 99) plus std, for block sizes 16, 32, 64 | 18 | Local ground level at three scales — minima approximate bare earth |
| Neighbour absolute-difference percentiles (50, 75, 90, 95, 99) plus mean | 6 | Surface roughness — separates buildings/trees from terrain |

The block-minima group is the important one: the minimum elevation in a local window is a
cheap proxy for the ground under the objects, which is exactly what `dtm_p1` is.

Percentiles are computed on a 2x-decimated copy for speed, roughness on a 4x-decimated
copy. The count is asserted at import time — `len(FEATURE_NAMES) != 45` raises immediately,
so the schema cannot drift silently.

---

## Inference flow

With calibration enabled, `_predict_tiled` does this per tile
([`src/models/pipeline.py`](../src/models/pipeline.py)):

```python
calibration = self.calibrator.predict_tile(tile_data)          # DSM tile in, bounds out
tile_denorm = unit_pred * calibration["range"] + calibration["low"]

# the old heuristic is computed alongside, for comparison only
dsm_p5 = percentile(valid(tile_data), 5)
legacy_denorm = unit_pred * dtm_relief_delta + dsm_p5
```

Both results are stitched into full rasters. The calibrated one is the prediction; the
legacy one is written only when `calibration.save_legacy_baseline` is true, so the two can
be scored against each other on the same tiles without rerunning diffusion.

Per-tile diagnostics recorded in the manifest: `dtm_p1`, `dtm_p99`, `dtm_range`,
`unclipped_range`, `range_clipped`, `max_abs_feature_z`, `ood` and `legacy_dsm_p5`.
`max_abs_feature_z` is the largest standardized feature magnitude — an
out-of-distribution signal. Tiles above `calibration.ood_z_threshold` (default 8.0) are
flagged `ood: true`. They are **not** rejected; flagging is advisory, so check the manifest
before trusting a run on unfamiliar terrain.

---

## Compatibility gates

Calibration bounds an artifact tightly to the exact setup it was trained for.
`load_calibrator()` in [`src/calibration/runtime.py`](../src/calibration/runtime.py)
refuses to run otherwise. Every one of these raises:

| Requirement | Why |
|---|---|
| `data.normalization == "percentile"` | The bounds only mean anything for percentile denormalization |
| `percentile_low == 1.0` and `percentile_high == 99.0` | The MLP was trained to predict P1/P99 specifically |
| `data.dtm_dir` basename is `dtm` | Absolute-DTM targets only; nDSM does not need this |
| `inference.fusion_mode == "none"` | Shifted fusion is not supported by the calibrated path |
| `inference.blend_method == "linear"` | The benchmark that validated the artifact used linear |
| `inference.tile_size == calibration.expected_tile_size` | Features are scale-dependent |
| `calibration.artifact_path` set | No default artifact |
| ControlNet weights SHA-256 matches `metadata.controlnet_sha256` | Bounds are fitted against one checkpoint's error distribution |
| `data.split_json` SHA-256 matches `metadata.full_test_split_sha256` | The inference split must be the audited one |
| Artifact `expected_tile_size` and `expected_resolution_m` match config | Resolution changes what a "block of 32" means |

Plus, when `calibration.require_validation_gate` is true (the default), a
`deployment_gate.json` must sit next to the artifact with `status == "passed"` and
`end_to_end_gate_passed` true, and its `artifact_manifest_sha256` must match the artifact's
actual manifest hash, and its `split_sha256` must match the artifact's
`patch_split_sha256`.

The gate exists to stop a calibrator being paired with a different ControlNet, a different
split, or a re-trained artifact whose validation was never re-run. It is strict on purpose:
a silently mismatched calibrator produces plausible-looking rasters at the wrong absolute
elevation.

---

## Artifact layout

```
<artifact_dir>/
├── model.safetensors           # MLPBoundsNetwork state dict
├── preprocess.npz              # input_mean/scale, target_mean/scale, range_clip
├── artifact_manifest.json      # schema, hashes, provenance metadata
└── deployment_gate.json        # written by tools/validate_bound_calibrator.py
```

`artifact_manifest.json` records `artifact_version` (currently 1), `feature_version`, the
full `feature_names` list, the architecture, the target definition
`["dtm_p1", "log_dtm_p99_minus_p1"]`, and SHA-256 of both weight files. `load()` verifies
`status == "complete"` and the version before trusting anything, and `save()` uses
`mkdir(exist_ok=False)` plus an atomic JSON write, so a half-written artifact cannot be
loaded.

---

## Workflow

```bash
EXP=experiments/nb_dtm_pixel_loss_20k_vae_nb_p1p99

# 1. Fit the calibrator on train-split DSM features + train-split DTM bounds.
python tools/train_bound_calibrator.py --from-experiment $EXP \
                                       --artifact-name nb_p1p99_v1 \
                                       --dataset-name nb

# 2. Run the frozen artifact through ControlNet on parent-disjoint validation
#    patches. Writes deployment_gate.json. Nothing deploys until this passes.
python tools/validate_bound_calibrator.py --from-experiment $EXP \
                                          --artifact-dir $EXP/calibration/nb_p1p99_v1

# 3. Inference with calibration enabled.
python tools/infer.py --from_experiment $EXP --split test --tiling \
                      --overlay configs/features/mlp_bound_calibration.yaml \
                      --set calibration.artifact_path=$EXP/calibration/nb_p1p99_v1

# 4. Diagnostics from the tile manifests — reads no test DTM pixels.
python tools/summarize_calibration_manifests.py --inference-dir $EXP/inference \
                                                --output-dir $EXP/calibration_report

# 5. Score calibrated against the legacy heuristic on identical tiles.
python tools/compare_evaluations.py --calibrated $EXP/evaluation_calibrated \
                                    --legacy $EXP/evaluation_legacy \
                                    --output-dir $EXP/calibration_comparison
```

`--artifact-path` must be supplied explicitly; the overlay ships
`artifact_path: null` precisely so an artifact from one experiment cannot be picked up by
another by accident.

### Leakage-free splits

Patches are overlapping crops of larger parent rasters, so a random patch split leaks:
the same parent appears in train and validation, and the calibrator can memorize its
bounds. [`tools/create_dales_leakage_free_split.py`](../tools/create_dales_leakage_free_split.py)
builds deterministic **parent-disjoint** manifests by parsing `<parent>_r<row>_c<col>.tif`
and splitting on parent, and `validate_bound_calibrator.py` takes
`--expected-val-parents` to assert the split it was handed is the one intended.

---

## Configuration

[`configs/features/mlp_bound_calibration.yaml`](../configs/features/mlp_bound_calibration.yaml):

```yaml
calibration:
  enabled: true
  method: mlp_p1p99            # the only supported method
  artifact_path: null          # REQUIRED — set with --set
  expected_resolution_m: 0.1
  expected_tile_size: 512
  ood_z_threshold: 8.0         # flag tiles whose max |feature z| exceeds this
  save_tile_manifest: true
  save_legacy_baseline: true   # also write the dtm_relief_delta prediction
  strict_geotiff: true         # assert output grid matches the reference exactly
  require_validation_gate: true

inference:                     # the gates above require these exact values
  tile_size: 512
  tile_overlap: 128
  blend_method: linear
  fusion_mode: none
  save_tiles: false
  skip_existing: true
```

`CalibrationConfig` lives in [`src/utils/config.py`](../src/utils/config.py) and defaults to
`enabled: false`, so calibration is entirely opt-in.

---

## Scope and limitations

- **NB-derived feature schema.** `FEATURE_VERSION = "nb_dsm45_v1"` was developed on NB
  data at 0.1 m. Other datasets need their own artifact, and the resolution gate enforces
  that.
- **Absolute DTM only.** nDSM targets are already ground-relative; use `log_global`.
- **No fusion.** `shifted_*` fusion modes are rejected. Seam suppression and calibration
  cannot currently be combined.
- **Per-tile bounds, not per-raster.** Adjacent tiles get independently predicted bounds,
  so bound error can show up as a low-frequency step across tile boundaries. Linear
  blending softens it; it does not remove it.
- **OOD flags are advisory.** Nothing halts on `ood: true`.
- **Not a substitute for fixing the representation.** The
  [pipeline v2 plan](reports/2026-08-09-pipeline-v2-fix-plan.md) argues the real fix is
  training on removal height `H = DSM - DTM` with a frozen invertible `asinh` profile, so
  no target bounds are needed at inference at all. That plan is **not implemented**;
  calibration is what makes the current percentile DTM models deployable in the meantime.

---

## Reference

| Path | Role |
|---|---|
| [`src/calibration/mlp_bounds.py`](../src/calibration/mlp_bounds.py) | Features, network, `MLPBoundCalibrator`, artifact save/load |
| [`src/calibration/runtime.py`](../src/calibration/runtime.py) | `load_calibrator()` and every compatibility gate |
| [`src/calibration/training.py`](../src/calibration/training.py) | Fitting, split handling, gate computation |
| [`tools/train_bound_calibrator.py`](../tools/train_bound_calibrator.py) | Fit and freeze an artifact |
| [`tools/validate_bound_calibrator.py`](../tools/validate_bound_calibrator.py) | End-to-end validation, writes the deployment gate |
| [`tools/summarize_calibration_manifests.py`](../tools/summarize_calibration_manifests.py) | Diagnostics without touching test DTM |
| [`tools/compare_evaluations.py`](../tools/compare_evaluations.py) | Paired calibrated-vs-legacy metric comparison |
| [`tools/create_dales_leakage_free_split.py`](../tools/create_dales_leakage_free_split.py) | Parent-disjoint split manifests |
| [`tools/analyze_nb_bound_calibration.py`](../tools/analyze_nb_bound_calibration.py) | Offline study on cached tiles, no diffusion rerun |
| [`tests/test_mlp_bound_calibration.py`](../tests/test_mlp_bound_calibration.py) | Unit tests |
