# Datasets

Four dataset families are wired into the config system. Each needs a different
preparation path because the raw data arrives in a different form.

| Family | Raw form | Target | Unit | `crop_size` | Dataset overlays |
|---|---|---|---|---|---|
| **US** (`new_data`) | GeoTIFF DSM/nDSM pairs | nDSM | `ft` | 704 | `us_new_data.yaml` |
| **Potsdam** (ISPRS) | `.copc.laz` point clouds | DTM or nDSM | `m` | 512 | `potsdam_dtm.yaml`, `potsdam_ndsm.yaml` |
| **DALES** | MATLAB `.mat` rasters | DTM or nDSM | `m` | 512 | `dales_01m_dtm.yaml`, `dales_01m_ndsm.yaml` |
| **NB** | MATLAB `.mat` rasters | DTM or nDSM | `m` | 512 | `nb_01m_dtm.yaml`, `nb_01m_ndsm.yaml` |

Raw data under `datasets/` is git-ignored; the small overlay files under
`configs/datasets/` are tracked source, since the documented quick start depends on them.
The recorded Potsdam patch set was built with **stride 512** (5472 patches, 12x12 per
tile), matching the code's `stride=512` default — see the note under Potsdam below.

---

## What the model actually consumes

Regardless of family, training reads a directory of same-sized patch pairs plus a split
manifest:

```
<data_root>/
├── train/  <dsm_dir>/*.tif   <dtm_dir>/*.tif
├── val/    <dsm_dir>/*.tif   <dtm_dir>/*.tif
└── test/   <dsm_dir>/*.tif   <dtm_dir>/*.tif
```

`split_json` lists the DSM/target filename pairs per split. `dsm_dir` is always `dsm`;
`dtm_dir` selects the target and — via [`src/utils/target.py`](../src/utils/target.py) —
also decides whether outputs are named `pred_dtm.tif` or `pred_ndsm.tif`:

| `data.dtm_dir` | Target | Report label | Output file |
|---|---|---|---|
| `dtm` | absolute bare-earth elevation | `DTM` | `pred_dtm.tif` |
| `ndsm` | height above ground | `nDSM` | `pred_ndsm.tif` |

The three products are related by `nDSM = DSM - DTM`, so any two give the third. That is
why a DTM model can be evaluated as an nDSM model via
[`tools/compute_ndsm_from_dtm.py`](../tools/compute_ndsm_from_dtm.py) without retraining.

---

## Choosing normalization

This is the single most consequential dataset decision. Full reasoning in the
[normalization analysis](reports/2026-07-10-normalization-log-global-vs-percentile.md).

| Target | Normalization | Why |
|---|---|---|
| **nDSM** | `log_global` | Heights are already ground-relative and start near 0. Fixed global bounds are invertible at inference with no extra information. |
| **absolute DTM** | `percentile` | Absolute elevations are large while relief inside one patch is small; a global log transform crushes the terrain detail the model must learn. |

`percentile` normalizes each tile by its own P1/P99, which trains well but is **not
directly deployable** for DTM: denormalizing needs the target's percentiles, which do not
exist at inference. See [calibration.md](calibration.md) for the fix and its constraints.

> [!IMPORTANT]
> Normalization must be identical between training and inference. Always drive inference
> from `--from_experiment`, which loads the experiment's frozen `config.yaml`, rather than
> re-assembling overlays by hand.

---

## US (`new_data`)

The original dataset: DSM/nDSM GeoTIFF pairs in feet. Global log bounds are baked into the
overlay.

```yaml
# configs/datasets/us_new_data.yaml
data:
  data_root: "datasets/new_data/"
  split_json: "datasets/new_data/split_dataset.json"
  dsm_dir: "dsm"
  dtm_dir: "ndsm"
  crop_size: 704
  dsm_global_min: 760.0
  dsm_global_max: 1450.0
  dtm_global_min: 0.0
  dtm_global_max: 650.0
output:
  unit: "ft"
```

Preparation — [`tools/prepare_data.py`](../tools/prepare_data.py) has subcommands for
splitting, cropping and computing global stats:

```bash
python tools/prepare_data.py split --data_root datasets/new_data --output datasets/new_data/split_dataset.json
python tools/prepare_data.py stats --data_root datasets/new_data
```

When `dsm_global_min`/`max` are left null, `ControlNetTrainer._auto_scan_split()` computes
them from the training data at startup.

---

## Potsdam (ISPRS)

Sub-metre urban benchmark. The published 8-bit nDSM is too quantized for regression, so
DSM and nDSM are regenerated from the `.copc.laz` point clouds. Concepts and rationale:
[potsdam_ndsm_pipeline.md](potsdam_ndsm_pipeline.md).

```bash
# 1. Point clouds -> DSM/nDSM rasters -> 512x512 patches -> split.
#    Ground is extracted with a Cloth Simulation Filter, then interpolated to a grid.
python tools/process_potsdam.py run --raw_dir datasets/potsdam_dataset/potsdam/raw \
                                    --output_dir datasets/potsdam_dataset/potsdam

# 2. Split manifest over the patch directories.
python tools/split_potsdam_benchmark.py --data_dir datasets/potsdam_dataset/potsdam

# 3. Absolute-DTM targets, DTM = DSM - nDSM. No flags.
python tools/prepare_potsdam_dtm.py
```

`process_potsdam.py run` chains the whole thing; the stages are also available
individually as `discover`, `generate_dtm`, `verify`, `crop`, `stats` and `split`. The CSF
ground-filter parameters — `--cloth_resolution`, `--rigidness`, `--class_threshold`,
`--csf_iterations`, `--slope_smooth`, `--smooth_sigma` — are flags on `generate_dtm` and
`run`.

> [!NOTE]
> **Stride.** `src/data/potsdam.py:56`, `:549` and `tools/process_potsdam.py` default to
> `stride=512`, matching the patch set actually in `datasets/`: `patch_infos.json` has
> 5472 patches whose `x_start`/`y_start` step by exactly 512, with `row_idx`/`col_idx`
> spanning 0-11 (12x12 = 144 per tile; train 2592 / val 864 / test 2016). Re-running
> `crop` with the defaults reproduces the released dataset.

Splits are geographic, not random: validation is the `_12` column, and the ISPRS test
tiles are held out entirely. This isolation is what the VAE fine-tune depends on
([vae_adaptation.md](vae_adaptation.md)).

Implementation: [`src/data/potsdam.py`](../src/data/potsdam.py).

---

## DALES and NB

Both arrive as MATLAB `.mat` rasters with **no embedded georeferencing** — it has to be
reconstructed from coordinates encoded in the filenames, per dataset
([`src/data/mat_geotiff.py`](../src/data/mat_geotiff.py)).

```bash
# 1. .mat -> georeferenced 0.1 m GeoTIFF DSM/DTM pairs.
python tools/prepare_dales_nb.py --dataset all
python tools/prepare_dales_nb.py --dataset NB --dry_run     # inspect first

# 2. Crop train/val into 512x512 patches (256 px overlap); keep test as full rasters.
python tools/prepare_dales_nb_training_data.py --dataset all
```

Keeping test as full rasters is deliberate — it forces the tiled-inference path
([tiled_inference.md](tiled_inference.md)) to be exercised at evaluation time, the same way
it would be in production.

`prepare_dales_nb.py` takes per-dataset EPSG codes, native resolutions and coordinate
scales (`--dales_epsg`, `--nb_epsg`, `--dales_native_resolution`, …) because the two
datasets encode geometry differently.

The two families differ mainly in elevation range, which shows up in their evaluation bins:

```yaml
# dales_01m_dtm.yaml
evaluation:
  elevation_bins: [-50, 0, 10, 20, 30, 40, 50, 75, 100, 125, 150]

# nb_01m_dtm.yaml
evaluation:
  elevation_bins: [-50, 0, 25, 50, 75, 100, 150, 200, 250, 300, 350, 400]
```

Both use `crop_size: 512`, `tile_overlap: 256`, `unit: m`, `fusion_mode: none`.

### Parent-disjoint splits

Patches are overlapping crops, so a random patch split puts crops of the *same* parent
raster in both train and validation — the model, or a calibrator, can then memorize parent
statistics and validation becomes meaningless.

[`tools/create_dales_leakage_free_split.py`](../tools/create_dales_leakage_free_split.py)
builds deterministic **parent-disjoint** manifests by parsing `<parent>_r<row>_c<col>.tif`
and splitting on parent name. Experiments trained this way carry `leakfree` in their
directory name.

---

## Adding a dataset

1. Prepare patch pairs plus a `split_dataset.json` under `datasets/<name>/`.
2. Write `configs/datasets/<name>.yaml` with `data_root`, `split_json`, `dsm_dir`,
   `dtm_dir`, `crop_size`, `output.unit` and `evaluation.elevation_bins`.
3. Pick a normalization overlay from the table above.
4. Set `inference.tile_size` to `crop_size` (the loader does this automatically when
   `tile_size` is not set explicitly, and warns when it is set and disagrees).
5. If elevations are large and the target is absolute DTM, plan for
   [calibration](calibration.md) before deployment.

```bash
python tools/train.py --config configs/base_train.yaml \
                      --overlay configs/datasets/<name>.yaml \
                                configs/norm/percentile.yaml \
                                configs/losses/pixel.yaml \
                      --output_dir experiments/<name>_pixel
```
