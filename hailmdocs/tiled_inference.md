# Tiled Inference and Prediction Fusion

How DSM2DTM turns a large DSM raster into a seamless full-resolution prediction.

Source of truth: [`src/inference/tiling.py`](../src/inference/tiling.py),
[`src/inference/fusion.py`](../src/inference/fusion.py),
[`src/inference/multires.py`](../src/inference/multires.py),
[`src/models/pipeline.py`](../src/models/pipeline.py).

---

## Problem

The ControlNet is trained on fixed-size square patches — `data.crop_size`, typically
**512** (Potsdam / DALES / NB) or **704** (the older US dataset). Real DSM rasters are
often several thousand pixels on a side and non-square. Feeding one whole raster to the
model would either run out of VRAM or push the input far outside the training
distribution.

The pipeline therefore predicts on overlapping tiles and recombines them. Three
mechanisms stack on top of each other:

| Layer | Purpose | Config |
|---|---|---|
| **1. Tile blending** | Recombine one grid of overlapping tiles | `inference.blend_method` |
| **2. Shifted-grid fusion** | Run several offset grids and reduce them per pixel, to kill seams | `inference.fusion_mode` |
| **3. Multi-resolution fusion** | Combine a coarse structural pass with a detailed pass | `tools/infer_eval_multires.py` |

Layer 1 always runs. Layer 2 is optional (`fusion_mode: none` by default). Layer 3 is a
separate tool, not part of the default inference path.

---

## Layer 0: end-to-end flow

```
DSM .tif (H x W, single-band float32)
  |
  v
pad to (padded_h, padded_w)           # np.pad(mode="edge")
  |
  v
split into tile_size x tile_size tiles, stride = tile_size - tile_overlap
  |
  +--> for each tile:
  |      normalize to [-1, 1]           # WHERE this happens depends on the normalizer
  |      broadcast to 3 channels        # ControlNet conditioning (4 with roughness)
  |      sample latent noise            # (1, 4, tile/8, tile/8)
  |      DDPM denoise, inference.num_steps
  |      VAE decode -> pixel space, clamp to [-1, 1]
  |      denormalize to metres / feet   # per-tile for PercentileNorm only
  |
  v
stitch_tiles(...)                     # blend_method
  |
  v
crop to (H, W)                        # discard padding
  |
  v
save_tif_with_metadata()              # CRS + affine transform preserved from input
```

Single-image shortcut: when the raster is no larger than `tile_size` in both dimensions,
`DSM2DTMPipeline._predict_single()` runs one pass and no tiling logic is involved.

### Where normalization happens — two different answers

This is the most easily misread part of the pipeline. `_predict_tiled` branches on the
normalizer class (`src/models/pipeline.py:712`,
`is_percentile = self.normalizer.__class__.__name__ == "PercentileNorm"`):

**(a) Global normalizers (`LogGlobalNorm`) — whole raster.**

```python
dsm_norm   = normalizer.normalize(dsm_raw, "dsm")   # once, full image
dsm_input  = dsm_norm                               # normalized data is tiled
...
target_real = normalizer.denormalize(result_norm, "dtm")   # once, full image
```

Bounds are fixed constants, so every tile shares one mapping and tiles cannot disagree
about absolute elevation.

**(b) `PercentileNorm` — per tile.**

```python
dsm_input = dsm_raw          # RAW elevations are tiled, not normalized ones

# inside the per-tile loop (src/models/pipeline.py:301-321):
p_lo, p_hi         = percentile_valid(tile_data, (p_low, p_high))
tile_clipped       = np.clip(tile_data, p_lo, p_hi)
dsm_min, dsm_max   = tile_clipped[valid].min(), tile_clipped[valid].max()
tile_data_norm     = (tile_clipped - dsm_min) / (dsm_max - dsm_min) * 2 - 1

# ... and denormalized per tile too (src/models/pipeline.py:371-380):
dtm_min = percentile(valid_tile_data, 5)
dtm_max = dtm_min + dtm_relief_delta            # or the MLP calibrator's bounds
tile_denorm = (pred + 1) / 2 * (dtm_max - dtm_min) + dtm_min

# the whole-image denormalize is then SKIPPED (src/models/pipeline.py:761-763):
if is_percentile and use_tiling:
    target_real = result_norm                   # already in physical units
```

Each tile therefore gets **its own** bounds, both in and out. That is not an oversight —
percentile normalization has no fixed bounds to share, and the target's percentiles do not
exist at inference time. It is precisely why [calibration.md](calibration.md) exists: the
per-tile output bounds have to be predicted from the DSM, either by the constant
`inference.dtm_relief_delta` heuristic or by the MLP calibrator.

> [!WARNING]
> Because bounds are per-tile under `PercentileNorm`, bound error can appear as a
> low-frequency step across tile boundaries. Blending softens it but cannot remove it.
> Do not assume a tiled percentile prediction is globally consistent in absolute
> elevation.

---

## Layer 1: the tile grid

### Positions

`compute_tile_positions(image_h, image_w, tile_size, overlap)` returns
`(tiles, padded_h, padded_w, n_rows, n_cols)`.

```python
stride = tile_size - overlap

n_rows = 1 if image_h <= tile_size else ceil((image_h - overlap) / stride)
n_cols = 1 if image_w <= tile_size else ceil((image_w - overlap) / stride)

padded_h = n_rows * stride + overlap  if n_rows > 1  else tile_size
padded_w = n_cols * stride + overlap  if n_cols > 1  else tile_size
```

The `n == 1` branch matters: a dimension that already fits inside one tile is padded to
exactly `tile_size`, not to `stride + overlap`.

**Example — a 2000x3000 raster, `tile_size=512`, `overlap=128`:**

```
stride = 512 - 128 = 384

n_rows = ceil((2000 - 128) / 384) = 5    padded_h = 5 * 384 + 128 = 2048
n_cols = ceil((3000 - 128) / 384) = 8    padded_w = 8 * 384 + 128 = 3200

40 tiles of 512x512, top-left corners at multiples of 384.
```

### Asserted constraints

`compute_tile_positions` asserts all three:

- `tile_size % 8 == 0` — the VAE downsamples by 8
- `overlap % 8 == 0`
- `overlap < tile_size`

`src/utils/config.py::_validate_config` additionally forces
`inference.tile_size = data.crop_size` unless `tile_size` was set explicitly, in which
case it only warns. Predicting with a tile size the model was not trained on degrades
quality; the warning is the only guard.

### Padding

Edge-padding (`mode="edge"`) rather than zeros, so boundary tiles see a plausible
elevation continuation instead of a cliff down to 0. The padded margin is cropped away
after stitching — it exists purely as context.

### Blend methods

`inference.blend_method`, validated by `normalize_blend_method()`. Five are supported:

| Method | How overlapping pixels combine |
|---|---|
| **`linear`** (default) | Weighted average using a linear ramp across the overlap |
| `mean` | Unweighted mean of every tile covering the pixel |
| `median` | Per-pixel median — rejects single-tile outliers |
| `min` | Per-pixel minimum — biases toward ground, useful for DTM |
| `max` | Per-pixel maximum |

**`linear`** accumulates `sum(pred * weight) / sum(weight)` in float64. Weights come from
`create_blend_weight()`: a 1-D ramp `linspace(0, 1, overlap)` rising into the overlap on
each interior side, `1.0` on any side lying on the image boundary, and the 2-D mask is the
outer product `v_ramp[:, None] * h_ramp[None, :]`.

```
Two adjacent tiles, tile_size=512, overlap=128, stride=384:

Tile A covers      [0 ................................ 511]
Tile B covers                        [384 ................................ 895]
                                     |<--- overlap 128 --->|

weight A over the overlap:  1.0 -> 0.0   (linear)
weight B over the overlap:  0.0 -> 1.0   (linear)
midpoint (pixel 448):       A = B = 0.5
```

**`mean` / `median` / `min` / `max`** cannot use an accumulator, because they need every
covering value at once. `stitch_tiles` builds a stack of collision-free layers: each tile
is placed into the first layer whose target window is still all-NaN, otherwise a new layer
is allocated. The reducer is then a `nan*` op along the stack axis. For a standard grid
this needs 4 layers, so peak memory is roughly `4 * padded_h * padded_w * 4` bytes.

### Determinism

```python
master_rng  = torch.Generator("cpu").manual_seed(cfg.inference.seed)
tile_seed   = torch.randint(0, 2**31, (1,), generator=master_rng)   # per tile
tile_gen    = torch.Generator(device).manual_seed(tile_seed)
latents     = torch.randn(..., generator=tile_gen)
```

Every tile gets independent noise, drawn from one master RNG. Same seed and same tile
order reproduce the run exactly; changing `tile_size` or `tile_overlap` changes the tile
order and therefore the noise, so predictions shift.

Tiles are processed one at a time with `torch.cuda.empty_cache()` between them, so peak
VRAM is one tile regardless of raster size.

---

## Layer 2: shifted same-scale grid fusion

A single tile grid puts its seams in exactly the same places every time. Shifted fusion
runs the whole tiled prediction several times over translated grids and reduces the
results per pixel, so no output pixel depends on one particular seam position.

1. For each offset `(y, x)`, edge-pad the top and left of the input by that amount
   (`shift_with_edge_padding`), moving the entire grid.
2. Run the normal tiled prediction on the shifted image.
3. Crop back to the original extent (`crop_shifted_prediction`).
4. Stack the aligned predictions and reduce them **in target units, after denormalization**
   (`fuse_prediction_stack`).

Default offsets — `compute_shift_offsets()` when `fusion_offsets` is null/`auto`:

```python
half = (tile_size - overlap) // 2
[(0, 0), (half, 0), (0, half), (half, half)]     # 4 grids
```

Cost scales linearly: 4 offsets means 4x the diffusion work.

### Modes

`fusion_mode` is validated by `normalize_fusion_mode()`. Six values are accepted:

| Mode | Reducer over the stack |
|---|---|
| `none` (default) | Fusion disabled — single grid |
| `shifted_median` | `np.median` — robust to one bad grid |
| `shifted_trimmed_mean` | Drop `floor(N * fusion_trim_fraction)` from each end, mean the rest |
| `shifted_mean` | `np.mean` |
| `shifted_min` | `np.min` |
| `shifted_max` | `np.max` |

`shifted_trimmed_mean` requires `0 <= fusion_trim_fraction < 0.5` and raises if the trim
would discard every member. With the default 4 offsets and `fusion_trim_fraction: 0.25`,
`trim_count = 1`, so it averages the middle two of four.

### Configuration

```yaml
inference:
  fusion_mode: "shifted_median"    # none | shifted_median | shifted_trimmed_mean
                                   #      | shifted_mean | shifted_min | shifted_max
  fusion_offsets: null             # null/auto -> 4 half-stride grids;
                                   # or "0,0;192,0;0,192;192,192"
  fusion_trim_fraction: 0.25       # shifted_trimmed_mean only
  save_fusion_members: false       # true -> also write each grid's own prediction
```

```bash
python tools/infer.py --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
                      --split test --tiling \
                      --set inference.fusion_mode=shifted_median
```

`fusion_offsets` parsing accepts semicolon-separated `y,x` pairs; `x` is also tolerated as
a separator (`192x192`). Offsets must be non-negative and at least one is required.

> [!NOTE]
> Shifted fusion is incompatible with MLP bound calibration, which asserts
> `fusion_mode == "none"`. See [calibration.md](calibration.md).

---

## Layer 3: multi-resolution fusion

Run separately via [`tools/infer_eval_multires.py`](../tools/infer_eval_multires.py). It
does *not* read shifted-fusion output; it predicts twice from the raw DSM — once at full
resolution, once downsampled by `--scale` — and fuses them in target units.

| Strategy | Formula |
|---|---|
| `weighted` | `high_weight * high + (1 - high_weight) * upsample(low)` |
| `detail` | `upsample(low) + detail_alpha * (high - gaussian_filter(high, blur_sigma))` |

`detail` keeps the coarse pass's global terrain shape — which is more reliable, since the
low-resolution pass sees more context per tile — and injects only the high-frequency
residual from the full-resolution pass.

Resampling uses OpenCV: `INTER_AREA` down, `INTER_LINEAR` up. `--scale` must be in
`(0, 1)`.

```bash
python tools/infer_eval_multires.py --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
                                    --split test --scale 0.5 --strategy detail \
                                    --output_dir experiments/potsdam_dtm_pixel_loss_20k/multires_detail
```

---

## Output contract

| | Description | Format |
|---|---|---|
| **Input** | DSM — terrain plus buildings and vegetation | GeoTIFF, 1 band, float32 |
| **Output** | DTM (bare earth) *or* nDSM (height above ground) | GeoTIFF, 1 band, float32 |

Which one you get depends on `data.dtm_dir`, resolved by
[`src/utils/target.py`](../src/utils/target.py): a directory named `ndsm` yields
`pred_ndsm.tif`, anything else yields `pred_dtm.tif`. Units follow `output.unit`
(`m` for Potsdam / DALES / NB, `ft` for the older US data).

CRS and affine transform are copied from the input by `save_tif_with_metadata()`.
`validate_geotiff_like()` can assert the output grid matches a reference exactly — the
calibration path enables this via `calibration.strict_geotiff`.

---

## Reference

| File | Role |
|---|---|
| [`src/inference/tiling.py`](../src/inference/tiling.py) | Pure numpy: positions, blend weights, padding, stitching |
| [`src/inference/fusion.py`](../src/inference/fusion.py) | Pure numpy: shift offsets, shift/crop, stack reducers |
| [`src/inference/multires.py`](../src/inference/multires.py) | Resampling and multi-resolution fusion |
| [`src/models/pipeline.py`](../src/models/pipeline.py) | `DSM2DTMPipeline` — orchestrates the whole flow |
| [`src/utils/config.py`](../src/utils/config.py) | `InferenceConfig` fields and `tile_size`/`crop_size` coupling |
| [`tools/infer.py`](../tools/infer.py) | CLI entry point |
| [`configs/tools/infer_default.yaml`](../configs/tools/infer_default.yaml) | Standalone inference defaults |

Key functions in `src/inference/tiling.py`:

- `compute_tile_positions(H, W, tile_size, overlap)` -> tile grid and padded size
- `create_blend_weight(tile_size, overlap, is_top, is_bottom, is_left, is_right)` -> 2-D mask
- `pad_image_for_tiling(image, padded_h, padded_w)` -> edge-padded image
- `extract_tile(padded_image, tile_spec)` -> one tile
- `stitch_tiles(preds, weights, padded_h, padded_w, orig_h, orig_w, method)` -> full output
- `normalize_blend_method(method)` -> validated method name

Key functions in `src/inference/fusion.py`:

- `compute_shift_offsets(tile_size, overlap, offsets)` -> offsets, defaulting to 4 half-stride
- `shift_with_edge_padding(image, y, x)` / `crop_shifted_prediction(pred, H, W, y, x)`
- `fuse_prediction_stack(predictions, mode, trim_fraction)` -> fused prediction
- `normalize_fusion_mode(mode)` / `is_shifted_fusion_mode(mode)`

Unit tests: [`tests/test_tiling_blending.py`](../tests/test_tiling_blending.py),
[`tests/test_shifted_fusion.py`](../tests/test_shifted_fusion.py),
[`tests/test_multires_fusion.py`](../tests/test_multires_fusion.py) (needs `opencv-python`).

---

## Tuning notes

- **Seams still visible** — raise `tile_overlap` (128 -> 192 or 256), or enable
  `fusion_mode: shifted_median`. Overlap is the cheaper fix; fusion is the stronger one.
- **Isolated blown-out tiles** — `shifted_median` or `blend_method: median`.
- **Prediction sits too high over buildings** — `blend_method: min` biases toward ground,
  but it also biases genuine terrain downward. Prefer fixing the target representation.
- **Slow** — `inference.num_steps` dominates. The DALES benchmark
  ([2026-07-06 report](reports/2026-07-06-dales-inference-steps-benchmark.md)) found
  accuracy essentially flat from 5 to 70 steps while time grew linearly, so low step
  counts are worth testing on your own data.
