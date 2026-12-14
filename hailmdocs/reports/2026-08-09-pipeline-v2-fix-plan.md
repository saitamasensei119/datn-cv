> **Frozen record — not maintained.**  
> Recorded 2026-08-09. This file documents the state of the project on that date. Commands, paths and metrics in it have *not* been re-verified against later code, so treat them as history rather than instructions.  
> For current usage see [README.md](../../README.md) and [AGENTS.md](../../AGENTS.md).

---

# DSM2DTM Pipeline v2 — Verified Fix Plan

**Status:** Approved design plan; implementation has not started  
**Plan date:** 2026-08-09  
**Repository:** `/home/work2/hailm/dsm2dtm`  
**Scope:** VAE preparation/training, data preparation, normalization, ControlNet training, validation, inference, tiling/fusion, testing, evaluation, configuration, checkpointing, and documentation.

This document freezes the shared design decisions reached after a read-only audit and adversarial verification. It is an implementation plan, not evidence that the fixes already exist. No current experiment, legacy checkpoint, or historical metric is to be overwritten.

## 1. Outcome and non-goals

Pipeline v2 will train **one removal-height ControlNet per dataset**:

```text
Potsdam DSM ──> Potsdam H model ──> pred_ndsm
                                    pred_dtm = DSM - pred_ndsm

DALES DSM   ──> DALES H model   ──> pred_ndsm
                                    pred_dtm = DSM - pred_ndsm

NB DSM      ──> NB H model      ──> pred_ndsm
                                    pred_dtm = DSM - pred_ndsm

H = DSM - DTM = nDSM/removal height
```

There will be three independently trained ControlNets. Datasets are not mixed in one ControlNet training run. A VAE may be shared only after it passes the v2 calibration gate on every dataset; otherwise the failing dataset gets its own VAE.

The current task stops after this plan. A later, explicit approval is required before code, config, tests, documents, data splits, checkpoints, or experiment artifacts are changed.

## 2. Fixed design decisions

### 2.1 Version and compatibility boundary

- New configs require `pipeline_version: 2`.
- The v2 pipeline rejects v1/legacy configs and checkpoints unless invoked through a dedicated legacy inference path.
- Legacy inference is isolated, clearly labeled `legacy/non-comparable`, and exists only to reproduce necessary old artifacts. It cannot select a new best model or produce an official v2 benchmark.
- Existing artifacts remain untouched. A v2 run refuses a non-empty output directory rather than overwriting it.
- `--from_experiment` and `--skip_train` load the frozen experiment config. Only runtime-safe fields may be overridden, such as input/output paths, runtime batch/tile limits, and inference steps. Model, VAE, representation, normalization, unit/datum, and profile changes are rejected.

### 2.2 Target representation and products

- Model representation is always `removal_height`:

  ```text
  H = DSM - DTM
  ```

- The v2 schema uses:

  ```yaml
  target_representation: removal_height
  output_products: [ndsm, dtm]
  ```

- `nDSM` is the canonical ground truth when provided. `target_source` is explicit; a supported alternative is `dsm_minus_dtm`.
- If DSM, DTM, and nDSM all exist, preprocessing verifies:

  ```text
  max_abs(nDSM - (DSM - DTM)) <= 1e-4 m
  ```

  after conversion to metres. The report also records MAE, RMSE, maximum error, and valid-pixel count.
- Inference runs diffusion once, then always writes:

  ```text
  pred_ndsm.tif
  pred_dtm.tif       # original/fill-aware DSM - pred_ndsm
  coverage_mask.tif  # uint8 source-valid coverage
  ```

- Removal height is allowed to be negative. V2 does not silently clamp negative nDSM/H to zero.

### 2.3 Normalization

- V2 defaults to fixed, invertible `asinh` normalization for both DSM input and H target.
- Profiles are separate by dataset, data role, unit, datum, and target representation.
- Profiles are fit using valid pixels from the **train split only**, on parent rasters before overlapping crops are created.
- DSM per-image percentile remains available only as a clearly marked ablation. It is never the v2 production default.
- Per-target-image percentile normalization is not permitted in v2 because target bounds do not exist at inference.
- There is no mutable `_last_min/_last_max` inverse state, no target-GT bounds during validation, no test-time refit, and no fallback scan of val/test directories.

For a frozen profile `(c, s, L, U)`, where `s > 0` and `L < U`:

```text
u  = asinh((x - c) / s)
uL = asinh((L - c) / s)
uU = asinh((U - c) / s)

y = 2 * (clip(u, uL, uU) - uL) / (uU - uL) - 1

u = uL + (y + 1) / 2 * (uU - uL)
x = c + s * sinh(u)
```

Default fit policies:

- DSM: `c = train median`; `s = 1.4826 * MAD`, falling back to `IQR / 1.349`, then a unit-aware positive floor.
- H/nDSM: `c = 0`; scale comes from the median positive/non-zero magnitude with a unit-aware floor, because zero inflation can make MAD zero.
- Initial physical bounds: train-only Q0.1 and Q99.9. They are configurable and frozen.
- Quantiles are estimated through deterministic streaming/sketch or bounded-histogram processing over full train parents. The algorithm, seed, sample/pixel count, and measured estimator error are recorded.
- Train, val, test, and inference reports always include lower/upper saturation rates.
- Default saturation policy: warn above `0.5%`; fail val/test above `2%`, with dataset-specific overrides allowed in frozen config.
- All-invalid profile fitting fails closed. All-invalid inference input produces nodata/coverage zero, not a constant prediction.
- Constant, non-empty training data is represented explicitly and surfaced as a data-quality condition; it must never reuse the old per-image `min == max` behavior that makes arbitrary predictions score as perfect.

The profile artifact contains at least:

```text
profile version
dataset ID
data role (DSM or H)
target representation
unit and vertical datum/reference
train split/file-list fingerprint
parent file count and valid-pixel count
quantile algorithm, error bound, and seed
c, s, L, U and fallback path used
train saturation statistics
source code/config fingerprint
SHA256
```

The fitted profile is frozen into the experiment. Missing or mismatched profile fingerprints are fatal at inference and resume.

### 2.4 Geospatial and nodata policy

- All internal elevation values use metres.
- Dataset configs must declare source unit, conversion to metres, CRS expectations, and vertical datum/reference. Missing required metadata fails validation; it is not guessed from directory names.
- DSM and target must have equivalent CRS, equal shape/resolution, and affine origin/transform differences no larger than `1e-4` pixel.
- Alignment/resampling is never implicit in the Dataset loader. An explicit preprocessing stage may align data and must write a manifest containing source/destination CRS, transform, resolution, resampling method, and mask handling.
- Continuous elevation uses an explicitly selected continuous resampler; categorical/valid masks use nearest-neighbour.
- Invalid source pixels may be nearest-filled for model input. The original validity mask is retained.
- Predictions at filled source pixels are kept as inpainted values, but `coverage_mask=0`. Primary metrics use only `source_valid & gt_valid`.
- An invalid training sample is skipped and listed. The training split may contain at most `0.1%` skipped samples; val/test permit none. Exceeding the threshold fails the phase.
- Broad rasterio exception handling must not silently fall back to PIL for a malformed GeoTIFF. Raster read failures preserve their causal error.

### 2.5 Data split policy

- Splits operate on parent/source tiles before crop generation. A parent cannot occur in more than one split.
- A supplied parent split is preferred. Otherwise a dedicated preparation command generates a deterministic split from explicit seed and ratios.
- Trainer v2 never auto-scans or auto-generates a missing split.
- Pairing uses canonical modality-aware stems or a dataset-specific matcher, is case-insensitive for TIFF extensions, rejects duplicate keys, and reports unmatched files.
- Crop output names include parent ID, modality, window, and split. DSM/target basenames cannot overwrite each other.
- Duplicate crop hashes across train/val/test are fatal.
- Potsdam and NB retain their clean v2 parent splits.
- DALES keeps its current split only for legacy comparison. `split_dataset_v2.json` preserves the existing test parents, selects ten new validation parents deterministically from non-test data with seed 42, and places the remainder in train. Train/val/test must then be pairwise disjoint.
- DALES/NB schema declares phase-specific roots and split manifests, so training uses patch data while full test uses the full-raster root. An empty patch `test` list can no longer silently cause `run_experiment` to skip inference/evaluation.
- Test is embargoed until checkpoint and config are frozen. It is not used to fit profiles, calibrate the VAE, select the denoising scheduler, tune fusion, or choose a checkpoint.

### 2.6 VAE policy

- The existing default, Potsdam, NB, and base-modified VAE candidates are evaluated under the same v2 `asinh` validation matrix.
- Evaluation is per dataset and macro/worst-domain based; NB pixel count cannot dominate a pooled selection.
- Stage-one gate:
  - normalized RMSE must be at most `0.05`;
  - real-unit MAE, RMSE, p99 absolute error, bias, saturation, mask preservation, finite values, shape, and channel checks are reported;
  - physical thresholds are approved per dataset after the validation calibration report, then frozen in YAML;
  - raw-target and clipped-support metrics are both retained so normalization clipping is not attributed to VAE reconstruction.
- A VAE without a completed v2 calibration is not production-approved.
- If a shared candidate fails a dataset, train a dataset-specific VAE using exactly the H target normalization/distribution used downstream. Once a specialist exists, shared VAE quality may be no more than `5%` worse than the specialist on the configured gate.
- No mixed-dataset VAE training is planned. Cross-domain evaluation of an unchanged candidate is allowed.
- VAE validation uses posterior mode and fixed samples/seeds; valid masks participate in the loss and metric.
- An explicitly configured missing/broken `vae_path` is fatal. Only `vae_path: null` permits the known base VAE path.
- Experiments copy the exact adapter/config into the experiment or a content-addressed model store and record SHA256. The base model is pinned by ID, revision, and hash. Single-channel projections or other required non-LoRA weights are saved or reproducibly pinned.
- The VAE preparation path is canonicalized: correct API, modality-safe layout, case-insensitive TIFF discovery, parent-level split before crop, duplicate-hash detection, exact normalizer reuse, and nodata masks.

### 2.7 ControlNet training and checkpoints

- Only ControlNet is optimized; VAE, UNet, and text encoder remain frozen unless a separately approved VAE-training phase is running.
- Gradient accumulation updates on groups such as `2, 2, 1`, not `2, 2` followed by a cross-epoch group of three. The final remainder is flushed and normalized by actual contributing samples/microbatches.
- `global_step` means optimizer-update count. Step budgets, warmup, validation, saving, and logs all use that definition.
- Warm-start and resume are separate:
  - `init_controlnet_path`: weights-only initialization, step zero;
  - `resume_from_checkpoint`: exact continuation.
- A resumable checkpoint contains ControlNet, optimizer, LR scheduler, scaler, optimizer/global/epoch/microstep state, CPU/CUDA RNG, sampler state, metric history, best metric, config/profile fingerprints, and provenance.
- Default optimizer LR behavior is `constant_with_warmup`, preserving the historical constant LR after the configured warmup. Base default remains 500 optimizer updates unless a v2 experiment overrides it.
- Diffusion noise scheduler configuration and optimizer LR scheduler configuration are separate schemas.
- Shipped config keys must be executed or removed. Unknown keys and unused overrides are not silently accepted.
- Loss type, loss parameters, and `prediction_type` are validated at config load. Invalid combinations fail before model/dataset allocation.
- Dead overlays `directional_gradient`, `focal`, `composite_basic`, and `composite_curriculum` are removed from supported v2 configs and documentation rather than implemented in Phase 1.
- A final deployable validation is mandatory. If no full validation succeeds or the selection metric is non-finite, training fails the best-model gate. `final_model` may be retained for diagnosis but is not renamed to `best_model`.

### 2.8 Validation and model selection

- Deterministic one-step denoising remains a diagnostic proxy only.
- Full iterative validation runs over the entire validation set every 1,000 optimizer updates and at training end.
- Validation and production default to five denoising steps.
- Each sample gets a stable seed derived from sample ID plus the frozen validation seed; the same sample receives the same starting noise across checkpoints.
- Full validation follows the exact deployable path: fixed input-only profiles, selected inference scheduler, physical-unit inverse, H output, and valid masks.
- Best checkpoint is selected by mean-per-raster H/nDSM RMSE. H MAE and bias and derived DTM RMSE/MAE/bias are always reported.
- Because `DTM = DSM - H`, H and DTM errors should have equal magnitudes on consistent valid pixels. A divergence is an integrity failure.
- The five-step scheduler is selected on validation by comparing DDPM, deterministic DDIM, and an available compatible solver. DDIM is the initial candidate; the winning scheduler and exact parameters are frozen. Test is not involved.
- Full-raster linear-seam validation runs at least once per trained model:
  - Potsdam: `dsm_potsdam_02_12.tif` / matching nDSM;
  - NB: geospatial mosaic of validation parent `nb_2018_2531000_7365500`, built from transforms rather than naive 5120x5120 concatenation;
  - DALES: deterministic first full validation parent after the v2 resplit.
- Seam reports include global RMSE/MAE, overlap-band error, discontinuity across internal tile boundaries, saturation, and coverage.

### 2.9 Inference, tiling, fusion, and multiresolution

- Images larger than `tile_size` automatically use tiling. An explicit `--no-tiling` is available for controlled diagnostics.
- Production and benchmark default to:

  ```yaml
  inference:
    num_steps: 5
    fusion_mode: none
    blend_method: linear
  ```

- `linear` means separable linear feather weights within overlap followed by weighted sum/weight-sum. It is not `shifted_mean` or multiresolution `weighted` fusion.
- Each tile prediction is inverted to physical H metres before stitching. Linear blending therefore has a physical-unit meaning.
- The full source DSM is retained. After H is stitched, derived DTM is computed once as `DSM - H`.
- Automatic center padding must crop symmetrically using the recorded padding offsets; top-left cropping after center padding is prohibited.
- Tile seed assignment is deterministic and stable across equivalent full/tiled runs.
- Shifted fusion remains optional, not default. Its internal blend method must be passed explicitly rather than silently falling back to linear.
- Multiresolution paths reuse the same core predictor and profile exactly once. No branch may pre-normalize and then call a function that normalizes again, or inverse-transform more than once.
- Multiresolution scale 1.0 must be numerically equivalent to standard inference for a deterministic fake model. Weighted/detail strategies combine physical H outputs and then derive DTM.
- Tile intermediates are opt-in and do not cause thousands of implicit GeoTIFF writes during validation.

### 2.10 Evaluation and artifacts

- Primary metrics use `source_valid & gt_valid` only.
- Inpainted/source-void values remain in output products with `coverage_mask=0`; they are not included in the primary metric.
- Evaluation reports per-raster and aggregate RMSE, MAE, bias, valid pixel count, saturation, and coverage. Units are always explicit and correct.
- Prediction/GT discovery requires explicit representation/product metadata; it does not infer the target from the first matching directory or filename.
- Missing predictions or failed pairs are collected while remaining pairs are processed, but the command exits non-zero and emits a machine-readable failure manifest. An explicit diagnostic-only partial flag may relax this behavior.
- Empty prediction sets are failures, not successful empty reports.
- V2 evaluation never uses oracle target bounds and always compares physical predictions against raw, valid GT.
- GeoTIFF CRS, transform, resolution, nodata/mask semantics, unit, vertical reference, pipeline version, model/profile hashes, seed, step count, scheduler, tiling, and blend method are preserved in metadata or sidecar manifest.

## 3. Verified defects and dispositions

| ID | Severity | Verified defect | Evidence / reproduction | V2 disposition |
|---|---|---|---|---|
| N1 | Critical | DSM and target are normalized independently per image, but target bounds are unavailable at inference. | `src/data/dataset.py`; validation uses GT target bounds while single inference uses DSM mutable bounds and tiled inference uses DSM P5 plus 1.2 m. Synthetic DSM 100–130/DTM 95–98 reproduced three incompatible physical outputs. | Replace production target percentile with frozen asinh H profile; raw-unit validation without GT inverse bounds. |
| N2 | Critical | Percentile validation is an oracle metric and constant targets can score artificial zero error. | `src/training/validation.py`, `src/data/normalization.py`; arbitrary normalized predictions inverse to the GT constant when `min == max`. | Remove per-sample target inverse; global profile and raw GT only. |
| N3 | High | Multiresolution percentile normalizes/inverts twice. | `tools/infer_eval_multires.py`; deterministic mock differed from direct tiled inference by up to about 8.22 solely from normalization path. | One shared v2 physical-H inference core; equivalence tests. |
| C1 | High | Old experiment config can lose historical `model.prediction_type` and load a different current default. | Legacy Potsdam noise config versus current parser/loss schema. | Strict v2 schema; isolated version-aware legacy loader. |
| G1 | Critical | Geotransform comparison uses permissive relative `allclose` and the fast path omits a CRS check. | A 2 m origin shift at large coordinates can compare equal. | CRS/grid validator with `1e-4` pixel tolerance and explicit alignment stage. |
| G2 | High | Center padding is followed by top-left crop. | Identity mock produced spatial displacement/max difference 17. | Record symmetric pad offsets and crop exactly. |
| T1 | High/conditional | Gradient accumulation does not scale/flush remainders correctly. | Five batches with accumulation 2 contribute `2,2`, then a cross-epoch group of 3; loader shorter than accumulation never advances. | Remainder-aware normalized optimizer updates. |
| T2 | High | Resume restores weights and inferred step only. | Optimizer, scaler, RNG, scheduler, history, and best metric are absent from checkpoints. | Separate warm-start/full resume and save complete state. |
| T3 | Medium/High | Warmup and scheduler overrides are advertised but unused. | Trainer creates fixed AdamW; `warmup_steps` and `cfg.scheduler` do not control an LR scheduler. | Separate LR and diffusion scheduler schemas; constant-with-warmup default. |
| V1 | High | Validation is stochastic and one-step teacher-forced while deployment is iterative. | Posterior sampling, random noise/timestep; repeated dummy run changed RMSE from about 0.61 to 1.62. | Fixed proxy for diagnostics plus full deterministic five-step validation for selection. |
| V2 | Medium/High | No validation event can leave no `best_model`. | A one-step run with `val_every=2` saves only final; empty/NaN validation also leaves no best. | Mandatory final full validation; fail selection if invalid. |
| D1 | Critical | Generic VAE data-preparation CLI has incompatible function arguments/layout/case and modality overwrite/leakage. | `tools/prepare_data.py`, `src/data/crop.py`, `tools/train_vae.py`; reproduced TypeError, missing-file layout, identical corner crops across splits, and DSM/target overwrite. | Canonical parent-first, modality-safe preparation and hash checks. |
| D2 | High/conditional | First-number pairing collapses NB/Potsdam identities; lowercase TIFF fallback can find nothing. | NB filenames all map to 2018; Potsdam collapses to a few keys. | V2 trainer fails on missing manifest; canonical matcher in preparation only. |
| D3 | Critical | DALES validation parents overlap test parents. | All 10 current DALES val parents also occur in test. | Preserve split as legacy; produce disjoint `split_dataset_v2.json`. |
| D4 | High | DALES/NB patch configs have empty test lists while full test uses a different root/manifest. | Patch `test=[]`; DALES full test has 11 and NB has 42. `run_experiment` skips phases. | Phase-specific data roots/manifests and non-empty phase validation. |
| M1 | High | Source nodata is filled for prediction but output does not preserve coverage semantics. | Finite predictions are written over void while nodata metadata may still describe `-9999`. | Separate uint8 coverage mask; primary valid-intersection metrics. |
| M2 | Medium/conditional | Raster reading catches broad exceptions and can return raw nodata through PIL fallback. | All-nodata GeoTIFF reproduced raw `-9999`; percentile can turn sentinel into valid `-1`. | Fail causal read errors; explicit masks through train/infer/eval. |
| K1 | Medium | Unknown config keys and loss params can be silently dropped. | `training.learnng_rate` retained default; invalid percentile 99/1 returns all zero. | Strict schema and cross-field validation. |
| K2 | Medium | Four shipped loss overlays reference unregistered implementations. | Each fails fast with `ValueError`. | Remove overlays and support claims in v2. |
| I1 | High | Tiling is documented as automatic but CLI requires `--tiling`. | `tools/infer.py` and `src/models/pipeline.py`. | Make automatic behavior real; add `--no-tiling`. |
| I2 | Medium/High | Default linear tile blending currently may occur before a nonlinear inverse. | For log/asinh, normalized-space average is not arithmetic average in metres. | Invert H per tile, then blend physical values. |
| E1 | High | Evaluation can exit zero with zero/partial predictions. | Empty predictions reproduced successful exit. | Failure manifest plus non-zero exit. |
| E2 | High | Dynamic target detection may select the opposite product. | Target/output derived from directory naming/fallback. | Explicit `target_representation` and `output_products`. |
| A1 | High/conditional | Explicit missing VAE adapter falls back to base VAE. | Loader warns and continues with a different latent space. | Non-null invalid path fails. |
| A2 | Medium | Existing VAE artifacts lack sufficient provenance and use training distributions different from v2. | Default adapter has no dataset/history/base revision; current evaluations are z-score/percentile, not v2 asinh H. | Validation calibration and immutable hashes before use. |
| Q1 | CI blocker | Full pytest collection imports missing `tools.visualize_normalization`. | `tests/test_normalization_visualization.py` raises `ModuleNotFoundError`; excluding it yielded 133 passing tests during audit. | Per approved decision, remove the orphan test and do not restore the visualizer. Replace coverage with v2 normalizer/profile tests. |

No defect in the table was classified false after adversarial verification. Some original severity wording was reduced: stochastic validation alone is not critical; missing loss overlays fail fast; VAE distribution mismatch is a benchmark risk rather than proof of failure; generic pairing affects fallback paths rather than current runs with valid manifests.

## 4. Phase 1 implementation work packages

### WP1 — Freeze v1 and introduce strict v2 configuration

Likely files:

- `src/utils/config.py`
- `src/utils/experiment.py`
- `src/utils/target.py`
- `tools/train.py`
- `tools/infer.py`
- `tools/run_experiment.py`
- new legacy inference entry point/module
- `configs/base_train.yaml`
- new v2 norm/dataset/tool overlays

Tasks:

1. Add mandatory pipeline/config schema version.
2. Reject unknown keys and validate units, datum, profile, target representation, loss/prediction compatibility, scheduler ranges, percentile order, non-empty splits, tile/overlap constraints, and path existence.
3. Define immutable experiment config versus runtime-safe overrides.
4. Separate `init_controlnet_path` from `resume_from_checkpoint`.
5. Add explicit phase-specific data roots/manifests.
6. Isolate legacy inference and mark every result non-comparable.
7. Refuse non-empty v2 output directories.

Acceptance:

- Every typo/unknown key in each config section fails at load with its full key path.
- V1 config fails in v2 and runs only through the legacy entry point.
- Frozen normalization/model fields cannot be overridden from an experiment.
- All shipped v2 overlay combinations parse in a config-matrix test.

### WP2 — Canonical data preparation, splits, alignment, and masks

Likely files:

- `src/data/crop.py`
- `src/data/split.py`
- `src/data/preprocessing.py`
- `src/data/nodata.py`
- `src/data/dales_nb_training.py`
- `src/data/potsdam.py`
- `src/data/dataset.py`
- `src/utils/geo.py`
- `tools/prepare_data.py`
- `tools/prepare_dales_nb_training_data.py`
- `tools/prepare_potsdam_dtm.py`
- new alignment/manifest utilities as needed

Tasks:

1. Establish a modality-safe canonical parent/crop manifest.
2. Split parents before crop; hash-check cross-split duplicates.
3. Generate the disjoint DALES v2 split without modifying legacy JSON.
4. Pair exact canonical identities and reject collisions/unmatched files.
5. Validate CRS/grid/unit/datum before subtraction or training.
6. Add explicit alignment preprocessing with auditable resampling.
7. Preserve valid masks through crop, dataset, augmentation, loss, validation, inference, and save.
8. Require explicit split/manifest in trainer; remove v2 fallback scanning.

Acceptance:

- Train/val/test parent intersections are empty for all v2 datasets.
- DSM/nDSM/DTM identities are one-to-one; duplicate keys fail.
- `nDSM == DSM-DTM` passes within `1e-4 m` on valid aligned triples.
- A two-metre origin shift fails; known float roundoff under `1e-4` pixel passes.
- All-nodata data fails or is skipped according to phase policy without becoming valid zero data.
- Same-basename modalities cannot overwrite each other.
- Crop hashes cannot cross splits.

### WP3 — Fit, freeze, and apply v2 asinh profiles

Likely files:

- `src/data/normalization.py`
- optional new profile/fitter module under `src/data/`
- `src/data/dataset.py`
- `src/utils/config.py`
- new profile-fitting/preparation entry point if not integrated into preparation
- new `configs/norm/asinh_v2.yaml`

Tasks:

1. Implement the verified forward/inverse formula and typed frozen profile.
2. Implement deterministic streaming quantiles over train parent rasters.
3. Compute DSM and H profiles with their approved center/scale policies.
4. Add mask-aware fitting, normalization, inverse, and saturation counters.
5. Store profile and fingerprint in config/checkpoint/manifest.
6. Remove v2 dependence on per-sample target min/max and mutable inverse state.

Acceptance:

- Forward/inverse round-trip within numeric tolerance for positive, negative, boundary, and representative elevation values.
- Fixed output maps to the same physical H in train, validation, single inference, tiled inference, and multiresolution inference.
- Changing GT values cannot change prediction inverse parameters.
- Missing/mismatched profile fails inference.
- Constant/all-invalid/partially invalid/domain-shift fixtures have explicit expected outcomes.
- Saturation warning/failure thresholds are tested.

### WP4 — VAE calibration and reproducibility

Likely files:

- `tools/train_vae.py`
- `src/models/vae_modifier.py`
- `src/vae_training/`
- VAE evaluation tooling under `tools/` and reusable code under `src/`
- experiment manifest/config schema

Tasks:

1. Make VAE train/eval consume the exact frozen H `asinh` profile and valid mask.
2. Use deterministic posterior mode for validation.
3. Cross-evaluate all existing VAE candidates on v2 validation domains.
4. Emit raw-target and clipped-support normalized/physical metrics.
5. Require threshold approval and freeze it in dataset config.
6. Train a specialist only for a failing dataset.
7. Save/pin channel projections and all model/config/environment hashes.

Acceptance:

- No VAE is selected from test metrics.
- A candidate must pass every configured domain gate to be shared.
- Missing provenance or changed SHA invalidates inference/resume.
- Reconstruction respects masks, shape, finite values, and physical-unit thresholds.

### WP5 — Training correctness and resumable state

Likely files:

- `src/training/trainer.py`
- `src/training/validation.py`
- checkpoint/experiment utilities
- `src/losses/registry.py`
- loss overlays and documentation references

Tasks:

1. Repair remainder-aware accumulation and loss normalization.
2. Implement optimizer LR scheduler with 500-update warmup default.
3. Apply validated diffusion scheduler settings separately.
4. Save and restore complete training/sampler/RNG state.
5. Make validation seeds sample-stable.
6. Enforce final full validation and explicit best/final semantics.
7. Remove dead loss overlays and validate supported loss parameter schemas.

Acceptance:

- Accumulation fixture of five microbatches at factor two updates `2,2,1` exactly.
- Loader shorter than accumulation still advances and terminates.
- Interrupted/resumed deterministic fixture matches uninterrupted weights, LR, step, sampler order, and metric history within numeric tolerance.
- Warmup affects LR for exactly configured optimizer updates.
- No valid full evaluation means no best checkpoint.

### WP6 — Deployable validation, inference, tiling, and multiresolution

Likely files:

- `src/training/validation.py`
- `src/models/pipeline.py`
- `src/inference/tiling.py`
- `src/inference/fusion.py`
- `src/inference/multires.py`
- `tools/infer.py`
- `tools/infer_eval.py`
- `tools/infer_eval_multires.py`
- `tools/infer_img2img_multires.py`
- `tools/run_blending_experiment.py`

Tasks:

1. Build one shared deployable H prediction path.
2. Default to five steps and validation-selected frozen scheduler.
3. Auto-tile large images and support explicit opt-out.
4. Inverse tiles to metres before linear blend.
5. Fix symmetric padding/cropping and deterministic tile seeds.
6. Generate nDSM, DTM, and coverage products from one H result.
7. Remove double-normalization/inverse from multiresolution and img2img paths.
8. Add full-parent seam benchmark path without implicit tile-file writes.

Acceptance:

- Single versus tiled identity fake-model outputs agree away from an explicitly tested numeric tolerance.
- Scale-1 multiresolution equals direct inference.
- Physical linear stitching is order-independent and has no zero-weight pixels.
- `stitch(DSM-H) == DSM-stitch(H)` on valid aligned inputs.
- Center-padding identity returns the original spatial array.
- Auto-tiling is demonstrably entered above tile size.
- Void values remain predictions with coverage zero and are excluded from the primary metric.

### WP7 — Evaluation, orchestration, and artifact contracts

Likely files:

- `src/evaluation/metrics.py`
- `src/evaluation/report.py`
- `src/evaluation/visualization.py`
- `tools/evaluate.py`
- `tools/eval_single_raster.py`
- `tools/run_all_evals.py`
- `tools/run_experiment.py`
- product-generation utility replacing/inverting the current DTM-to-nDSM-only flow

Tasks:

1. Discover pairs through explicit product manifests.
2. Use common mask/alignment/unit logic in every evaluator.
3. Write exact aggregate/per-raster metrics and seam/coverage/saturation metrics.
4. Return non-zero on empty/partial failure with a failure manifest.
5. Enforce phase roots and test embargo.
6. Generate both products and complete geospatial sidecars.

Acceptance:

- Empty predictions fail.
- One failed pair plus successful pairs yields outputs for successes and a non-zero command exit.
- Standalone and unified evaluators return the same metrics for the same pair/mask.
- Derived DTM and H errors have equal magnitudes where the ground-truth identity holds.
- Output metadata round-trips CRS, transform, masks, metres, datum/reference, and provenance.

### WP8 — Tests, documentation, and migration

Likely files:

- `tests/` additions for each gate
- removal of `tests/test_normalization_visualization.py`
- `README.md`
- `AGENTS.md`
- `CLAUDE.md`
- `docs/tiled_inference.md`
- relevant Potsdam/VAE/result documentation
- config comments and command examples
- new v1-to-v2 migration guide

Tasks:

1. Remove the orphan normalization visualizer test; do not restore the visualizer.
2. Add property, mask, config, resume, accumulation, profile, split, geo, tiled, multiresolution, and end-to-end tests.
3. Correct documentation claims about percentile deployability, config enforcement, automatic tiling, fusion modes, warmup, loss availability, units, and stale config paths.
4. Replace direct-DTM percentile recipes with the v2 H/asinh workflow.
5. Document legacy limitations and non-comparability.

Acceptance:

- Full `pytest` collects and passes without excluding a file.
- CPU-safe tests cover every critical invariant.
- Commands shown in README/AGENTS/CLAUDE parse under strict v2 config.
- No document calls per-image target percentile deployable or claims legacy/v2 metrics are comparable.

## 5. Verification matrix

### 5.1 Required CPU/unit tests

| Area | Required cases |
|---|---|
| Asinh | Negative/zero/positive, Q bounds, out-of-range clipping, inverse round-trip, constant/all-invalid, mask, saturation |
| Profiles | Train-only inputs, deterministic output, fingerprint mismatch, unit/datum mismatch, missing profile |
| Config | Unknown keys, loss params, prediction type, step ranges, target representation, units, profile version, safe overrides |
| Pair/split | Upper/lower TIFF, NB/Potsdam stems, duplicate keys, unmatched modalities, parent overlap, duplicate hashes |
| Geo | Exact grid, accepted float roundoff, 2 m offset rejection, CRS mismatch, shape mismatch, mask resampling |
| Accumulation | Divisible, remainder, loader smaller than factor, variable final batch, resume mid-epoch |
| Resume | Full state and RNG/sampler equivalence to uninterrupted run |
| Validation | Stable per-sample seed, no GT inverse bounds, full five-step path, NaN/no-best failure |
| Tiling | Auto trigger, physical linear blend, symmetric pad/crop, coverage, deterministic seeds, no seam on identity |
| Multires | No double normalization, scale-1 equivalence, physical H combination |
| Evaluation | Valid intersection, empty/partial failure exit, evaluator parity, H/DTM error identity |
| VAE | Posterior mode, mask, normalized/raw/clipped-support metrics, hash/provenance gate |

Audit baseline before implementation: the full test command currently fails collection on the missing visualizer module; excluding that file produced 133 passing tests. That number is context, not the v2 acceptance target.

### 5.2 Approved smoke tests

Only two short training/inference smoke runs are required:

1. **DALES DTM product smoke**
   - Train the DALES H model for five optimizer updates.
   - Infer one validation sample with five denoising steps.
   - Produce H/nDSM, derived DTM, and coverage.

2. **Potsdam nDSM product smoke**
   - Train the Potsdam H model for five optimizer updates.
   - Infer one validation sample with five denoising steps.
   - Produce H/nDSM, derived DTM, and coverage.

These are logic gates, not quality claims. They pass when configs, profiles, losses, steps, outputs, masks, metadata, and evaluations are internally consistent and no GT target bounds are used. They do not need to outperform historical RMSE in five updates.

NB must still pass config/data/profile/unit tests and later full training validation, but no separate five-update smoke was selected.

### 5.3 Full-run acceptance

For each of the three dataset models:

1. Data/split/profile/VAE gates pass before ControlNet allocation.
2. Full iterative validation runs every 1,000 optimizer updates with five steps.
3. Best model is chosen by deterministic H RMSE.
4. A validation-only full raster/mosaic passes global and seam-band evaluation.
5. After checkpoint/config freeze, test runs once and produces both products plus coverage and a complete manifest.

## 6. Migration plan

1. Freeze hashes/configs/results for all existing experiments; do not mutate them.
2. Mark current percentile direct-DTM/noise experiments as v1 legacy/non-comparable.
3. Introduce strict v2 config and artifact schema before changing numerical code.
4. Produce clean parent manifests, DALES v2 split, unit/datum declarations, and profiles.
5. Calibrate existing VAEs under v2; select shared candidate or train specialists.
6. Train new H models from step zero. Old direct-DTM checkpoints cannot be made exactly deployable by an inference-only normalization patch.
7. Run the approved two-smoke gate, then full runs when separately authorized.
8. Publish v2 metrics separately. If legacy metrics are shown, label their oracle/heuristic normalization and split limitations.

Legacy inference must never silently migrate a checkpoint. Any approximate calibration experiment is a separate research artifact, not a corrected production model.

## 7. Phase 2 backlog

These verified or conditional issues remain visible but are not allowed to expand Phase 1:

- Benchmark whether single-channel VAE input projection should preserve RGB-repeat response by summing rather than averaging, and whether entry/exit projections should be trained/saved as modules.
- Reduce peak VRAM by avoiding duplicate UNet loading during ControlNet initialization.
- Decide whether legacy `log_global` should use shifted-log for negative elevations; keep legacy behavior frozen until then.
- Reassess zero-border artifact detection using dataset evidence; current Potsdam samples did not demonstrate false positives under the safety threshold.
- Harden or delete every remaining legacy auto-pair/auto-scan fallback.
- Validate Potsdam DTM preparation masks/alignment even though sampled current files were aligned and lacked nodata metadata.
- Add three-way common alignment for bin raster evaluation.
- Forward configured tile blend mode through optional shifted fusion; document experimental reducers.
- Optimize full-raster tiled validation through tile batching/caching and avoid duplicate evaluation reads/renders.
- Revisit `n_worst` behavior and visualization-all-pairs cost.
- Benchmark VAE domain specialization more broadly; existing Potsdam/DALES/NB results use incompatible old normalizations and are regression fixtures only.
- Evaluate optional DSM per-image percentile ablation against fixed DSM asinh without changing the target inverse contract.
- Benchmark more than five denoising steps as a quality/performance experiment; production remains five until a separately approved config change.

## 8. Ordered delivery and approval gates

```text
Gate 0: Freeze legacy artifacts and land strict v2 schema
   ↓
Gate 1: Clean splits, canonical manifests, unit/datum/grid/mask validation
   ↓
Gate 2: Frozen train-only asinh profiles and normalization property tests
   ↓
Gate 3: VAE calibration/provenance approval
   ↓
Gate 4: Accumulation, scheduler, full resume, deterministic validation
   ↓
Gate 5: Physical-H inference, auto-tiling, products, evaluation contracts
   ↓
Gate 6: Full CPU suite and two approved five-update/five-step smoke runs
   ↓
Gate 7: Separately authorized full training, validation, seam benchmark, test
   ↓
Gate 8: Documentation/migration publication and v2 handoff
```

A gate cannot be bypassed by warning or fallback. Every failure must name the violated invariant and the responsible file/sample/config key.

## 9. Completion definition

The future implementation is complete only when:

- the same fixed transform and H representation are used in VAE calibration, ControlNet training, validation, single/tiled/multiresolution inference, and evaluation;
- no target-derived bound or statistic enters deployment or best-model selection;
- parent splits and test embargo are demonstrably clean;
- units, datum/reference, CRS, grid, masks, profiles, models, scheduler, seeds, and code are frozen and traceable;
- resume is an actual continuation;
- both products are derived from one physical-H prediction with correct coverage;
- validation and production use the same five-step inference semantics;
- legacy results remain reproducible but isolated and explicitly non-comparable;
- all acceptance tests and required smoke runs pass; and
- no existing artifact has been overwritten.

