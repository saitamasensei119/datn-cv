# DSM2DTM — Technical Design

**Date:** 2026-09-12 · **Scope:** the full technical design of the DSM → DTM / nDSM system:
model architecture, what is trained, and every technique in the data, training, inference
and calibration path.

Companion document: [Experiments, Results and Baselines](reports/2026-09-12-experiments-and-baselines.md).

---

## Technical Design: DSM → DTM / nDSM via ControlNet-Conditioned Latent Diffusion

Every statement below was verified by reading the source in `src/`, `configs/` and `tools/`
at the commit under review. File:line references point at the authoritative code.

### Layout / where the code lives

| Concern | Module |
|---|---|
| Config dataclasses, merge, CLI overrides | `src/utils/config.py` |
| Target (DTM vs nDSM) resolution | `src/utils/target.py` |
| Text prompt encoding | `src/utils/prompt.py` |
| GeoTIFF I/O, CRS/transform preservation | `src/utils/geo.py` |
| Frozen-experiment resolution | `src/utils/experiment.py` |
| Normalization strategies | `src/data/normalization.py` |
| Datasets, collate | `src/data/dataset.py` |
| Load / pad / crop | `src/data/preprocessing.py` |
| NoData masking, percentiles, QA | `src/data/nodata.py` |
| Roughness conditioning channel | `src/data/roughness.py` |
| VAE surgery + LoRA merge | `src/models/vae_modifier.py` |
| ControlNet conditioning-channel expansion | `src/models/controlnet_modifier.py` |
| Model loading / ControlNet init | `src/models/controlnet_loader.py` |
| Inference pipeline | `src/models/pipeline.py` |
| Loss registry + 7 losses | `src/losses/` |
| Trainer / validation | `src/training/trainer.py`, `src/training/validation.py` |
| Tiling + blending | `src/inference/tiling.py` |
| Shifted-grid fusion | `src/inference/fusion.py` |
| Multi-resolution fusion helpers | `src/inference/multires.py` |
| MLP bound calibration | `src/calibration/` |
| VAE LoRA fine-tuning entry point | `tools/train_vae.py` |

---

### 1. Problem formulation

A **DSM** (Digital Surface Model) is a raster of top-of-surface elevation: bare ground plus
buildings, vegetation and other above-ground objects. A **DTM** (Digital Terrain Model) is
the bare-earth elevation of the same extent. The **nDSM** (normalized DSM) is height above
ground. The three are tied by the pointwise identity

```
nDSM = DSM - DTM      ⇔      DTM = DSM - nDSM
```

so a model that predicts either product determines the other given the input DSM. The repo
exposes both as first-class targets and never hardcodes which one is in play.

**Target resolution logic** (`src/utils/target.py`). The target is inferred purely from the
basename of `data.dtm_dir`:

```python
target_slug: "ndsm" if basename(data.dtm_dir).lower() == "ndsm" else "dtm"
```

| Function | Behaviour |
|---|---|
| `target_slug(cfg)` | `"ndsm"` when `basename(data.dtm_dir).lower() == "ndsm"`, else `"dtm"` |
| `target_label(cfg)` | `"nDSM"` / `"DTM"` — used in plots and reports |
| `prediction_filename(cfg)` | `pred_ndsm.tif` / `pred_dtm.tif` |
| `prediction_candidates(cfg)` | canonical name first, then the legacy fallbacks `pred_dtm.tif`, `pred_ndsm.tif`, `pred_denorm.tif`, `prediction.tif` |
| `target_info(cfg)` | `{target, target_slug, prediction_filename}` for JSON/text reports |

The helpers accept either the whole `Config` or just its `data` section
(`_data_config()` does `getattr(x, "data", x)`). Consequence: switching from
`configs/datasets/potsdam_ndsm.yaml` (`dtm_dir: ndsm`) to
`configs/datasets/potsdam_dtm.yaml` (`dtm_dir: dtm`) flips filenames and labels everywhere
with no other change. Note the *variable* naming inside the library stays `dtm`/`dtm_target`
for both products — `PercentileNorm.denormalize(..., data_type="dtm")` is called even for an
nDSM model (`src/models/pipeline.py`, `predict()`), which is intentional and documented in a
code comment there.

The learning problem is therefore: given a single-channel DSM raster, produce a
single-channel raster of the configured target, at the same grid, with the same CRS and
affine transform.

---

### 2. Architecture

#### 2.1 Overview

The generator is Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`, the
`model.base_model` default in `src/utils/config.py:23`) used as a *conditional latent
regressor*, not as a text-to-image sampler:

```
DSM raster ──normalize──> [B, 3(or 4), H, W] conditioning
                                  │
                                  ▼
        ControlNet (TRAINED) ──residuals──▶ UNet (FROZEN) ──▶ model_output
                                  ▲                                │
   CLIP text encoder (FROZEN) ────┘                                ▼
                                            1-channel VAE decoder (FROZEN, LoRA-merged)
                                                                   │
                                                                   ▼
                                                    [B, 1, H, W] target in [-1, 1]
```

| Component | State | Where |
|---|---|---|
| VAE (1-channel, LoRA merged) | **frozen**, `eval()` | `src/training/trainer.py:134-136` |
| UNet2DConditionModel | **frozen**, `eval()` | `src/training/trainer.py:139-144` |
| CLIPTextModel | **frozen**, `eval()` | `src/training/trainer.py:146-150` |
| CLIPTokenizer | n/a | `src/training/trainer.py:152` |
| ControlNet | **trained** (`.train()`, the only thing in the optimizer) | `src/training/trainer.py:184`, `:193-197` |

The optimizer is constructed over `self.controlnet.parameters()` only
(`src/training/trainer.py:193`). Nothing else receives gradients during ControlNet training.
The one exception to "no gradients elsewhere" is that the *decoded* losses backpropagate
**through** the frozen VAE decoder to reach the ControlNet — the VAE weights still do not
update (see §5.4).

#### 2.2 Single-channel VAE surgery

SD 1.5's `AutoencoderKL` is RGB. `modify_vae_for_single_channel()`
(`src/models/vae_modifier.py:21-77`) rewires the two channel-facing convolutions:

| Layer | Change | Weight init | Bias init |
|---|---|---|---|
| `vae.encoder.conv_in` | 3 → 1 input channels | `old_weight.mean(dim=1, keepdim=True)` (average over RGB) | copied unchanged |
| `vae.decoder.conv_out` | 3 → 1 output channels | `old_weight.mean(dim=0, keepdim=True)` | scalar `old_bias.mean()` |

Both are replaced by freshly constructed `nn.Conv2d` layers preserving `kernel_size`,
`stride` and `padding`; then `vae.config.in_channels = 1` and `vae.config.out_channels = 1`
(`vae_modifier.py:74-75`) so `save_pretrained()` round-trips. The whole function runs under
`torch.no_grad()` and is idempotent — it checks `in_channels != 1` / `out_channels != 1`
first, so re-loading an already-adapted VAE is a no-op.

#### 2.3 VAE LoRA fine-tuning

`load_vae_with_lora(base_model_id, vae_lora_path, device)`
(`src/models/vae_modifier.py:80-119`) is the single entry point used by both trainer and
inference:

1. `AutoencoderKL.from_pretrained(base_model_id, subfolder="vae")`.
2. `modify_vae_for_single_channel()`.
3. If `vae_lora_path/adapter_model.safetensors` exists: `PeftModel.from_pretrained()` then
   **`merge_and_unload()`** — the adapter is baked into the weights, so downstream code sees
   a plain `AutoencoderKL`, and there is no runtime LoRA overhead. `peft` is required only on
   this path (`HAS_PEFT` guard, `vae_modifier.py:108-109`).
4. If the adapter file is missing, it warns and continues with the un-fine-tuned
   1-channel VAE — a silent-quality-loss path worth checking in logs.

The adapter itself is produced by `tools/train_vae.py`, verified against the code:

| Setting | Value | Source |
|---|---|---|
| LoRA target modules | `["to_q", "to_k", "to_v", "to_out.0", "conv1", "conv2"]` | `tools/train_vae.py:83` |
| `r` (rank) | 4 (CLI default `--lora_rank`) | `tools/train_vae.py:63, 81` |
| `lora_alpha` | 4 (CLI default `--lora_alpha`) | `tools/train_vae.py:64, 82` |
| `lora_dropout` | 0.0 | `tools/train_vae.py:84` |
| Optimizer | `AdamW` over `filter(p.requires_grad, vae.parameters())` | `tools/train_vae.py:103-104` |
| Learning rate / batch size / epochs (defaults) | `1e-4` / `8` / `50` | `tools/train_vae.py:65-67` |
| Reconstruction loss | `F.mse_loss(recon, batch)` (train and val) | `tools/train_vae.py:122, 142` |
| Input normalization | per-patch z-score then `clip(-3, 3) / 3` | `tools/train_vae.py:52-54` |

Two accuracy notes where `docs/vae_adaptation.md` (Vietnamese) and the code differ in
emphasis:

- The doc says the trainable set is "conv_in/conv_out + LoRA adapters". The script does not
  explicitly unfreeze `conv_in`/`conv_out`; it relies on `get_peft_model()`'s
  freeze-everything-but-adapters behaviour plus the `requires_grad` filter at
  `tools/train_vae.py:104`. Whether the surgical convs train depends entirely on PEFT's
  default handling of non-target modules — do not assert they are trained without checking
  `print_trainable_parameters()` output for a given run.
- The doc's per-patch preprocessing description ("remove outliers, local min-max to
  [-1,1]") corresponds in code to the z-score + clip + /3 at `tools/train_vae.py:52-54`,
  which is not a min-max.

The doc's default `--epochs` note is correct: the CLI default is 50 while the reported
Potsdam result is from epoch 20.

#### 2.4 ControlNet

For training from scratch, `init_controlnet_from_unet()`
(`src/models/controlnet_loader.py:277-305`) loads the SD 1.5 UNet and calls
`ControlNetModel.from_unet(unet)` — the ControlNet's encoder half is initialized from the
frozen UNet's weights, with zero-convolutions per the ControlNet design. For resuming or
inference, `ControlNetModel.from_pretrained(controlnet_path)` is used
(`controlnet_loader.py:250-265`, and `src/training/trainer.py:158-177`).

`model.controlnet_path` is the switch: `None` → init from UNet (training),
a path → load (`src/utils/config.py:25`). At inference `load_all_models()` raises if it is
missing (`controlnet_loader.py:266-267`).

#### 2.5 Conditioning channels

The DSM is a single channel; ControlNet's conditioning embedding expects 3. The DSM is
**broadcast** (not colour-mapped) to 3 identical channels:

- Training: `torch.from_numpy(dsm_n).unsqueeze(0).repeat(3, 1, 1)`
  (`src/data/dataset.py:93` for `DSMPairDataset`, `:182` for `PairedDSMDataset`).
- Inference: `.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)` (`src/models/pipeline.py`,
  `_predict_single` and `_predict_tiled`).

With `data.use_roughness: true` a 4th channel is concatenated
(`src/data/dataset.py:95-99`, `:184-188`), giving `[DSM, DSM, DSM, roughness]`, and
`model.conditioning_channels` must be 4 (`configs/features/roughness.yaml` sets both).
`expand_conditioning_channels()` (`src/models/controlnet_modifier.py:132-196`) grows
`controlnet.controlnet_cond_embedding.conv_in` from 3 to 4 input channels using
**split-weight initialization**: pretrained weights for channels 0–2 are copied verbatim,
the new channel's weights are **zero-initialized**, bias is copied. The model therefore
starts numerically identical to the 3-channel version and learns the new channel from zero.
`controlnet.config.conditioning_channels` is updated so `save_pretrained()` writes the right
value (`controlnet_modifier.py:192-193`). Loading is tolerant: a 4-channel load is attempted
first, and on `ValueError`/`RuntimeError` the 3-channel checkpoint is loaded and then
expanded (`controlnet_loader.py:252-262`, `trainer.py:160-173`).

The **target** stays single-channel throughout: `dtm_t = torch.from_numpy(dtm_n).unsqueeze(0)`
→ `[1, H, W]`, stacked to `[B, 1, H, W]` (`src/data/dataset.py:101`, `:190`, `collate_fn` at
`:203-214`).

#### 2.6 Text prompt handling

Text conditioning is vestigial but structurally required by the SD UNet.
`encode_prompt()` (`src/utils/prompt.py`) tokenizes with
`padding="max_length", max_length=tokenizer.model_max_length, truncation=True`, runs
`CLIPTextModel`, takes output `[0]`, and `repeat(batch_size, 1, 1)` — so a **single** prompt
string is broadcast across the batch, giving `[B, 77, 768]` for SD 1.5. The whole function is
`@torch.no_grad()`.

`inference.prompt` defaults to `""` (`src/utils/config.py:97`, and
`configs/base_train.yaml`). During training a **prompt dropout** is applied: with probability
`prompt_dropout_prob` (default `0.2`, `src/utils/config.py:192`) the prompt is replaced by
`""` (`src/training/trainer.py:257-260`). The dropout draw is one Bernoulli per **batch**, not
per sample. Since the configured prompt is empty by default, this dropout is usually a no-op.
`inference.negative_prompt` is **inert** — nothing reads it, and `guidance_scale` is used as
the ControlNet `conditioning_scale`, not as a CFG scale, so there is no unconditional branch
to negate.

#### 2.7 Latent shapes and scale factor

| Quantity | Value |
|---|---|
| VAE spatial downsample | 8× |
| Latent channels | `unet.config.in_channels` (4 for SD 1.5) |
| Latent shape for a `S × S` tile | `[B, 4, S/8, S/8]` — e.g. 512 → 64×64, 704 → 88×88 |
| Latent scale factor | `vae_scale_factor = 0.18215` (`src/utils/config.py:191`) |

Encode: `latents = vae.encode(dtm_target).latent_dist.sample() * vae_scale_factor`
(`src/training/trainer.py:246-247`). Decode: `vae.decode(latents / vae_scale_factor).sample`
(`src/training/validation.py:133`, `src/models/pipeline.py` `_denoise_tile`, and both decoded
losses). Because of the 8× factor, every tile size and overlap must be divisible by 8 —
asserted in `compute_tile_positions()` (`src/inference/tiling.py:58-59`) and enforced for
free-form inputs by `pad_image()` rounding up to the next multiple of 8
(`src/data/preprocessing.py:117-122`).

---

### 3. Data pipeline

#### 3.1 Datasets

Two `Dataset` classes in `src/data/dataset.py`, sharing identical bodies apart from name
resolution:

| Class | Item source | Used by |
|---|---|---|
| `DSMPairDataset` | a flat `file_list`; the same filename is looked up under `dsm_dir` and `dtm_dir` | ad hoc / same-name datasets |
| `PairedDSMDataset` | `(dsm_name, dtm_name)` tuples, so DSM and target may use different naming | the trainer (`src/training/trainer.py:106-119`) |

Per item (`src/data/dataset.py:145-200` for the paired variant):

1. `load_image()` both rasters (`src/data/preprocessing.py:23-56`).
2. `pad_or_crop(arr, crop_size)` — edge-pad if smaller, then **center**-crop to
   `crop_size × crop_size` (`src/data/preprocessing.py:59-89`).
3. Optional augmentation (train split only; `augment=False` for val, `trainer.py:118`):
   independent horizontal and vertical flips at p=0.5 each, then a rotation of
   `choice([0, 90, 180, 270]) + U(-5, 5)` degrees via `scipy.ndimage.rotate(..., order=1,
   mode="nearest", reshape=False)` (`dataset.py:157-173`). DSM and target receive the same
   transform. `data.augment` defaults to `True` (`src/utils/config.py:58`).
4. `normalizer.get_bounds()` for both rasters — recorded **statelessly** per item so the
   validation loop can denormalize correctly even under `PercentileNorm`'s stateful design.
5. `normalizer.normalize()` for both.
6. Channel assembly (§2.5).

Returned dict: `{dsm, dtm, fname, dsm_min, dsm_max, dtm_min, dtm_max}`. For the paired
dataset `fname` is `f"{dsm_name}|{dtm_name}"`.

`collate_fn()` (`dataset.py:203-214`) stacks `dsm`/`dtm`, keeps `fnames` as a list, and turns
the four bound scalars into float32 tensors of shape `[B]` — which is exactly the shape
`PercentileNorm.denormalize_tensor()` expects before its `view(-1, 1, 1, 1)` broadcast
(`src/data/normalization.py:194-195`).

#### 3.2 Splits

`load_split()` (`src/data/split.py:93-96`) is a thin JSON reader. The trainer reads
`split_data["train"]` and `["val"]` (`trainer.py:96-99`); entries are `[dsm_name, dtm_name]`
pairs. If `data.split_json` does not exist, `_auto_scan_split()` (`trainer.py:212-230`) globs
`*.TIF` under both dirs, pairs them by `extract_index()`, and takes a deterministic 80/10/10
slice — a fallback, not the intended path. Dataset-specific split builders live in
`tools/` (e.g. `tools/create_dales_leakage_free_split.py`,
`tools/split_potsdam_benchmark.py`). See `docs/datasets.md`.

#### 3.3 NoData handling

`src/data/nodata.py` centralizes this:

| Helper | Behaviour |
|---|---|
| `valid_mask(arr, nodata=None)` | `isfinite(arr) & (arr > -9000.0)`, additionally excluding an explicit `nodata` value |
| `invalid_mask` | logical complement |
| `fill_invalid_nearest` | nearest-valid fill via `scipy.ndimage.distance_transform_edt(..., return_indices=True)`; raises if nothing is valid |
| `zero_border_artifact_mask` | flags fully-zero outer rows/columns as void artifacts, but only when the 1st percentile of non-zero finite values exceeds `min_nonzero_p1` (default 1.0), so genuinely near-zero rasters are untouched |
| `percentile_valid` | percentiles over valid pixels only |
| `qa_stats` | valid/nodata/zero/negative fractions, p1/p5/median, and per-edge zero/nodata percentages |

Constants: `DEFAULT_NODATA = -9999.0`, `NODATA_SENTINEL_THRESHOLD = -9000.0`
(`nodata.py:224-225`).

Two enforcement points:

- **Load time** — `load_image()` (`src/data/preprocessing.py:34-47`) reads with rasterio
  masked, unions the rasterio mask with `invalid_mask` and `zero_border_artifact_mask`, and
  runs `fill_invalid_nearest` if anything is masked. Falls back to PIL for non-rasterio files.
- **Inference time** — `predict_and_save()` recomputes
  `invalid_mask(dsm_raw, nodata=profile["nodata"]) | zero_border_artifact_mask(dsm_raw)` and
  fills before normalizing (`src/models/pipeline.py`, step 1 of `predict_and_save`).

Normalization also respects validity: `PercentileNorm` computes percentiles over
`arr[valid_mask(arr)]` (`normalization.py:151-156`), and `compute_global_stats()` filters
with `valid_mask` per file (`normalization.py:265`).

#### 3.4 Roughness feature

`compute_roughness(dsm, kernel_size)` (`src/data/roughness.py:361-405`), computed on the
**raw** (un-normalized) DSM:

```
mean   = boxblur_k(DSM)
mean2  = boxblur_k(DSM²)
rough  = sqrt(max(mean2 - mean², 0))          # local std dev
rough  = clip(rough, 0, percentile(rough, 99))
rough  = 2·(rough - min) / (max - min) - 1     # → [-1, 1]; all -1 if flat
```

`cv2.blur` is used, so `opencv-python` is a hard requirement on this path
(`roughness.py:378-382`). `roughness_kernel_size` defaults to 5 (`src/utils/config.py:55`).
In the pipeline, roughness is computed once on the full raw raster **before** normalization
and tiling, then padded/tiled/shifted in lockstep with the DSM
(`src/models/pipeline.py` — `rough_padded = pad_image_for_tiling(...)` in `_predict_tiled`,
`shift_with_edge_padding` in `_predict_shifted_fusion`).

#### 3.5 Batch construction

`DataLoader(train_ds, batch_size=training.batch_size, shuffle=True,
num_workers=training.num_workers, collate_fn=collate_fn)`; the val loader is identical with
`shuffle=False` (`src/training/trainer.py:121-128`). Batch tensors reaching `train_step()`:

| Key | Shape | dtype |
|---|---|---|
| `dsm` | `[B, 3or4, S, S]` | cast to float32 on device |
| `dtm` | `[B, 1, S, S]` | cast to float32 on device |
| `dsm_min/max`, `dtm_min/max` | `[B]` | float32 |

---

### 4. Normalization

Everything lives in `src/data/normalization.py`. Two strategies are implemented — there is no
third. `get_normalizer(config)` (`normalization.py:282-381`) is the factory; it accepts a
full `Config`, a `DataConfig`, or a dict, and raises `ValueError` for anything other than
`"log_global"` or `"percentile"`.

#### 4.1 `LogGlobalNorm` (`normalization.py:50-120`)

Fixed global bounds per data type (`dsm_*` vs everything else, which covers both DTM and
nDSM). Precomputed constants `ln_min = log(min + 1)`, `ln_max = log(max + 1)`.

```
normalize(v)   : v ← clip(v, g_min, g_max)
                 v_log = ln(v + 1)
                 out   = 2·(v_log - ln_min)/(ln_max - ln_min) - 1
                 (returns zeros if ln_max - ln_min < 1e-6)

denormalize(a) : v01   = (a + 1)/2
                 v_log = v01·(ln_max - ln_min) + ln_min
                 out   = exp(v_log) - 1
```

`denormalize_tensor()` is the same formula with `torch.exp`. Both ignore the `mn`/`mx`
arguments — the bounds are global and fixed. Dataclass defaults are
`dsm ∈ [760, 1450]`, `dtm ∈ [0, 650]` (`normalization.py:58-63`), but in practice the bounds
come from config, or are auto-computed.

**Auto-computation of global stats.** When any of `data.dsm_global_{min,max}` /
`data.dtm_global_{min,max}` is `None`, `get_normalizer()` calls `compute_global_stats()`
over the data directories (`normalization.py:316-357`). Crucially it first tries to read
`data.split_json` and restrict the scan to the **train** entries, to avoid leaking val/test
statistics (`normalization.py:322-350`); it falls back to a whole-directory glob with a
warning on any failure. Results are floored/ceiled and the minimum is clamped to `≥ 0`
because `log(x+1)` requires `x ≥ 0` (`normalization.py:274-277`). The computed values are
written back onto the config object (`normalization.py:362-367`) — and the trainer
constructs the normalizer **before** dumping `config.yaml`
(`src/training/trainer.py:69` then `:73-75`), so the frozen experiment config captures the
exact bounds. This is a core reason `--from_experiment` is mandatory.

#### 4.2 `PercentileNorm` (`normalization.py:123-203`)

Per-image clip to `[P_low, P_high]` then min–max to `[-1, 1]`. Defaults `p_low = 1.0`,
`p_high = 99.0` (`src/utils/config.py:50-51`, `configs/norm/percentile.yaml`).

```
normalize(v)   : p_lo, p_hi = percentile(v[valid], (p_low, p_high))
                 v ← clip(v, p_lo, p_hi)
                 mn, mx = min/max of v over valid-after-clip
                 store self._last_min, self._last_max
                 out = 2·(v - mn)/(mx - mn) - 1        (zeros if mx - mn < 1e-6)

denormalize(a) : if mn,mx supplied →  (a+1)/2 · (mx - mn) + mn
                 elif _last_* set   →  (a+1)/2 · (_last_max - _last_min) + _last_min
                 else               →  (a+1)/2          ← degenerate fallback
```

`get_bounds()` (`normalization.py:142-148`) returns the same `(min, max)` **without**
mutating `_last_*`, which is what makes the dataset's per-item bound capture stateless and
DataLoader-worker-safe.

The transform is **not invertible from the normalized array alone** — you need that image's
`(mn, mx)`. `denormalize_tensor()` accepts per-sample `[B]` tensors and reshapes to
`[B,1,1,1]` (`normalization.py:193-197`).

#### 4.3 Normalization **scope** — whole-raster vs per-tile

This is the single most misdocumented aspect of the system. **Scope depends on the
normalizer.**

| Normalizer | Normalization scope | Denormalization scope |
|---|---|---|
| `LogGlobalNorm` | whole raster, once, before tiling | whole raster, once, after stitching |
| `PercentileNorm` | **per tile**, on raw DSM inside the tile loop | **per tile**, before stitching |

The mechanism, with exact references in `src/models/pipeline.py`:

- `predict_and_save()` normalizes the full raster once
  (`dsm_norm = self.normalizer.normalize(dsm_raw, data_type="dsm")`), but then at
  **`:723-724`** it chooses what actually enters the tiler:
  ```python
  is_percentile = (self.normalizer.__class__.__name__ == "PercentileNorm")
  dsm_input = dsm_raw if is_percentile else dsm_norm
  ```
  Under `PercentileNorm` the whole-raster normalization result is discarded for the tiled
  path; **raw** elevations are tiled.
- Inside `_predict_tiled()`, `is_percentile` is recomputed at **`:293`** and each tile is
  normalized locally at **`:301-321`**: valid mask → `percentile_valid(tile, (p_low, p_high))`
  → clip → per-tile `min`/`max` → `(tile_clipped - dsm_min)/(dsm_max - dsm_min)·2 - 1`.
  Note this is hand-inlined rather than a call to `normalizer.normalize()`, precisely so the
  per-tile bounds stay local and no shared state is touched.
- Each tile is denormalized **before** stitching. Without a calibrator, at **`:371-380`**:
  `dtm_min = percentile(valid_tile_data, 5)`, `dtm_max = dtm_min + dtm_relief_delta`
  (default 1.2, `src/utils/config.py:119`), then `(pred+1)/2·(dtm_max-dtm_min)+dtm_min` —
  i.e. a crude DSM-P5 + fixed-relief heuristic. With a calibrator, at `:348-370`, the MLP
  supplies the bounds (§7). Denormalized tiles are what get appended to
  `tile_predictions` (`:405-410`), so `stitch_tiles()` blends in **physical units**.
- The whole-image denormalize is then skipped: at **`:761-763`** (inside
  `predict_and_save`, `fusion_mode == "none"` branch)
  ```python
  if is_percentile and use_tiling:
      target_real = result_norm          # already in real units
  else:
      target_real = self.normalizer.denormalize(result_norm, data_type="dtm")
  ```

Under `LogGlobalNorm` none of that applies: normalized data is tiled, `tile_denorm =
normalizer.denormalize(pred_np, data_type="dtm")` is only used for the optional per-tile
GeoTIFF dumps, normalized predictions are stitched, and the single whole-image denormalize
at the end recovers elevations. The result is globally consistent by construction.

**Consequence.** Tiled `PercentileNorm` predictions are *not* globally consistent in absolute
elevation: every tile has its own datum derived from its own local statistics. For an nDSM
target this matters less (heights above ground are locally referenced anyway), but for an
absolute DTM it is fatal without correction.

#### 4.4 Why percentile + absolute DTM needs calibration

At training time, `PercentileNorm.normalize()` is applied to the **target** DTM patch, so the
network learns to reproduce the *shape* of the terrain rescaled into `[-1, 1]` by that
patch's own `P1`/`P99`. Recovering metres requires the target's `(mn, mx)` — and at inference
the target does not exist. The three available responses:

1. **Don't** — use `log_global` (fixed, target-independent bounds). This is why the repo
   pairs nDSM with `log_global`.
2. **Guess** — the `DSM P5 + dtm_relief_delta` heuristic at `pipeline.py:371-380`. Cheap,
   deployable, but the relief is a constant.
3. **Predict the bounds** — the `src/calibration/` MLP that regresses `(P1, log(P99-P1))` of
   the *target* from DSM-only features (§7).

Hence the standing rule:

| Target | Normalization | Deployable as-is? |
|---|---|---|
| nDSM (height above ground) | `log_global` | yes |
| DTM (absolute elevation) | `percentile` | **only with calibration** — see `docs/calibration.md` |

---

### 5. Training

Entry point `tools/train.py` → `ControlNetTrainer` (`src/training/trainer.py`).

#### 5.1 Setup order (`trainer.py:53-210`)

1. `output.dir/` and `output.dir/training/` created; logger attached.
2. `torch.manual_seed(seed)`, `np.random.seed(seed)`.
3. **Normalizer built first** (`:69`) so auto-computed stats exist, then
   `config.yaml` is dumped (`:73-75`). This ordering is load-bearing.
4. `global_step` is resumed from a `checkpoint-(\d+)` substring in
   `model.controlnet_path` if present (`:84-88`).
5. Datasets/loaders, then models, then scheduler, optimizer, loss, and a
   `torch.amp.GradScaler`.

#### 5.2 Diffusion noise scheduling

`DDPMScheduler.from_pretrained(base_model, subfolder="scheduler",
prediction_type=cfg.loss.prediction_type)` (`trainer.py:187-190`; mirrored in
`src/models/controlnet_loader.py:270-272`). The betas and `num_train_timesteps` therefore
come from the **pretrained SD 1.5 scheduler config**, which is exactly why the whole
`scheduler:` config block is inert (`src/utils/config.py:143-157`). The only reads of
`num_train_timesteps` in `src/` are off the live scheduler object
(`trainer.py:252`, `validation.py:96`), never off `SchedulerConfig`.

Per step (`trainer.py:232-310`):

```
latents        = vae.encode(dtm_target).latent_dist.sample() · 0.18215     (no_grad)
noise          ~ N(0, I),  shape of latents
t              ~ Uniform{0, …, num_train_timesteps-1},  one per sample     ([B] long)
noisy_latents  = scheduler.add_noise(latents, noise, t)
prompt         = "" with prob prompt_dropout_prob else inference.prompt    (one draw / batch)
enc            = encode_prompt(...)                                        → [B, 77, 768]

with autocast(enabled=fp16):
    down_res, mid_res = controlnet(sample=noisy_latents, timestep=t,
                                   encoder_hidden_states=enc,
                                   controlnet_cond=dsm_cond,
                                   conditioning_scale=1.0)
    model_output      = unet(noisy_latents, t, encoder_hidden_states=enc,
                             down_block_additional_residuals=down_res,
                             mid_block_additional_residual=mid_res).sample
```

Note `conditioning_scale=1.0` is hardcoded during training (`trainer.py:273`); only
inference exposes it via `guidance_scale`.

#### 5.3 `prediction_type` — `sample` vs `epsilon`

The field is **`loss.prediction_type`** (`src/utils/config.py:84`). `ModelConfig` has no such
field, so a `model.prediction_type:` key would be dropped with only a warning by
`_build_section()` (`config.py:237-247`). The value feeds two places: the scheduler
construction (`trainer.py:189`) and the loss dispatch (`trainer.py:295-308`):

| `loss.prediction_type` | `model_output` means | Loss call |
|---|---|---|
| `"sample"` | predicted clean latents `x₀` | `loss_fn(pred_latents=model_output, target_latents=latents, **kw)` |
| anything else (i.e. `"epsilon"`) | predicted noise `ε` | `loss_fn(noise_pred=model_output, noise=noise, **kw)` |

The dispatch is an `if/else` on the literal string `"sample"` — there is no validation that
the value pairs sensibly with `loss.type`. A mismatch (e.g. `noise` loss with
`prediction_type: sample`) raises inside `NoiseLoss` because `noise_pred` is `None`; the
reverse (a pixel loss with `epsilon`) silently trains on the wrong quantity. Correct pairings
are fixed by the shipped configs: `sample` for `pixel*`, `bmse*`, `msdag*`; `epsilon` for
`noise`.

Extra kwargs passed to every loss (`trainer.py:288-292`): `dtm_target` (the
`[B,1,H,W]` normalized target), `timestep` (`t`), `global_step`. Every loss accepts
`**kwargs` and ignores what it doesn't need.

#### 5.4 The 7 registered losses

`grep -rn "@register_loss" src/losses/` yields exactly 7 registrations (the 8th hit is a
docstring example in `registry.py:20`). All 7 are imported in `src/losses/__init__.py` — a
loss file that is not imported there never registers.

| Name | Class / file | `prediction_type` | Space |
|---|---|---|---|
| `pixel` | `PixelLoss`, `pixel_loss.py:16` | sample | latent |
| `pixel_decoded` | `PixelDecodedLoss`, `pixel_decoded_loss.py:21` | sample | decoded pixel |
| `bmse` | `BalancedMSELoss`, `bmse_loss.py:14` | sample | latent |
| `bmse_decoded` | `BMSEDecodedLoss`, `bmse_decoded_loss.py:22` | sample | decoded pixel |
| `msdag` | `MSDAGLoss`, `msdag_loss.py:31` | sample | latent |
| `msdag_decoded` | `MSDAGDecodedLoss`, `msdag_decoded_loss.py:19` | sample | decoded pixel |
| `noise` | `NoiseLoss`, `noise_loss.py:15` | epsilon | latent |

**Shared gradient operators** (`src/losses/gradient_utils.py`): `sobel_gradients(x)` applies
3×3 Sobel `fx`/`fy` depthwise (`groups=C`) with `reflect` padding;
`gradient_loss(pred, target, border_margin=0)` returns
`L1(∂ₓpred, ∂ₓtarget) + L1(∂ᵧpred, ∂ᵧtarget)`, optionally cropping `border_margin` pixels
first. A `laplacian()` helper exists and is currently unused by the registered losses.

**`pixel`** — `pixel_loss.py:96-143`

```
L = mae_weight·L1(pred, target) + mse_weight·MSE(pred, target) + grad_weight·gradient_loss(pred, target)
```
Params: `mae_weight=1.0`, `mse_weight=0.0`, `grad_weight=0.5`. Returns
`{loss, loss_mae, loss_mse, loss_grad}`. Note `LossConfig` declares `mae_weight` and
`grad_weight` as first-class fields but **not** `mse_weight` — so `mse_weight` arrives via
`LossConfig.params` (§8). Both `configs/losses/pixel_l1_l2.yaml` and
`pixel_l1_l2_grad.yaml` are `type: pixel` with different weights — reweightings, not distinct
losses.

**`pixel_decoded`** — `pixel_decoded_loss.py:21-128`. Same MAE + Sobel form, but computed on
VAE-decoded rasters:
```
pred_dec   = vae.decode(pred_latents / s).sample                 ← gradients flow
target_dec = vae.decode(target_latents / s).sample               ← under no_grad
both clamped to [-1, 1]
L = mae_weight·L1(pred_dec, target_dec) + grad_weight·gradient_loss(pred_dec, target_dec)
```
`set_vae(vae, scale_factor)` (`:46-68`) stores the VAE and enables
`enable_gradient_checkpointing()` + `enable_slicing()` so the differentiable decode fits in
24 GB. The trainer calls it through a `hasattr(self.loss_fn, 'set_vae')` check
(`trainer.py:201-202`) — a decoded loss missing that method fails **silently** (raising
later from `forward()`'s `if self._vae is None` guard). The VAE stays frozen; only the
gradient path passes through it.

**`bmse`** — `bmse_loss.py:14-256`. Inverse-frequency weighted MSE in latent space:

1. Bin `dtm_target` (normalized `[-1,1]`, cast to float32 for fp16 safety) into `num_bins`
   equal bins via `torch.bucketize` on `linspace(-1, 1, num_bins+1)[1:-1]`.
2. `w_b = 1 / (count_b + bmse_margin)`.
3. Normalize by the **pixel-weighted** mean `Σ(w_b·count_b)/Σcount_b` (not the bin-mean,
   so empty bins don't skew it), then `clamp(0.1, 10.0)`.
4. Scatter weights back to pixels, `F.adaptive_avg_pool2d` down to latent H/8×W/8, expand
   across the 4 latent channels.
5. `L = mean(w ⊙ (pred - target)²)`.

Params `num_bins=64`, `bmse_margin=1.0`, `sigma=1.0` (`sigma` is **stored but never used**).
Raises if `dtm_target` is absent. Returns `{loss, loss_bmse}`.

**`bmse_decoded`** — `bmse_decoded_loss.py:22-279`. Identical weighting algorithm, but the
weight map is applied at **full pixel resolution** to the decoded rasters, so no downsampling
step is needed. Same `set_vae` contract. Returns `{loss, loss_bmse_decoded}`.

**`msdag`** — `msdag_loss.py:31-454`. Multi-Scale Direction-Aware Gradient
(adapted from arXiv:2510.13067):

```
L = mae_weight·L1(pred, target)
  + grad_weight · ( Σₛ wₛ·G(pred↓ₛ, target↓ₛ) ) / Σₛ wₛ
```
where `↓ₛ` is bilinear resize to `(⌊H·s⌋, ⌊W·s⌋)` and `G` is axis-wise Sobel L1. Scales where
either dimension drops below 3 are skipped (Sobel needs 3×3), and their weights are excluded
from the denominator. If `scale_weights` length ≠ `scales` length, equal weights are used.

| Param | Default | Effect |
|---|---|---|
| `mae_weight` | 1.0 | |
| `grad_weight` | 0.5 | |
| `scales` | `"1.0,0.5,0.25"` | comma string or list, via `_parse_float_list` |
| `scale_weights` | `""` | empty ⇒ equal weights |
| `grad_threshold` | 0.0 | >0 masks the loss to pixels where `‖∇target‖ > threshold`; returns 0 if the mask is empty |
| `border_margin` | 0 | >0 crops that many pixels off each gradient edge |
| `use_charbonnier` | False | replaces `|d|` with `sqrt(d² + ε²) - ε` |
| `charbonnier_eps` | 1e-3 | |

When `grad_threshold ≤ 0`, `use_charbonnier` is False and `border_margin ≤ 0`, it takes a
fast path that delegates to the shared `gradient_loss()`. Returns
`{loss, loss_mae, loss_msgrad}`.

**`msdag_decoded`** — `msdag_decoded_loss.py:19+`, a subclass of `MSDAGLoss` that decodes
both latent tensors through the frozen VAE first (same `set_vae` memory contract) and then
runs the inherited multi-scale gradient logic in pixel space.

**`noise`** — `noise_loss.py:15-511`. The standard diffusion objective
`L = MSE(noise_pred, noise)`. Takes no params; raises if either argument is `None`. Returns
`{loss, loss_mse}`.

**Config files vs the registry.** All nine files under `configs/losses/` map to real
registered types:

| File | `loss.type` | Real? |
|---|---|---|
| `pixel.yaml`, `pixel_l1_l2.yaml`, `pixel_l1_l2_grad.yaml` | `pixel` | yes (same loss, 3 weightings) |
| `pixel_decoded.yaml` | `pixel_decoded` | yes |
| `bmse.yaml`, `bmse_decoded.yaml` | `bmse`, `bmse_decoded` | yes |
| `msdag.yaml`, `msdag_decoded.yaml` | `msdag`, `msdag_decoded` | yes |
| `noise.yaml` | `noise` | yes |

No dead loss configs remain in the tree at this commit. This has not always been true —
cross-check `type:` against `grep -rn "@register_loss" src/losses/` before trusting any
future addition.

#### 5.5 Optimizer, LR, batching, gradient accumulation

Defaults from `TrainingConfig` (`src/utils/config.py:61-75`), matched by
`configs/base_train.yaml` except `save_every`:

| Field | Dataclass default | `base_train.yaml` |
|---|---|---|
| `batch_size` | 4 | 4 |
| `gradient_accumulation_steps` | 2 | 2 |
| `learning_rate` | 2e-5 | 2.0e-5 |
| `weight_decay` | 0.0 | 0.0 |
| `total_steps` | 10000 | 10000 |
| `warmup_steps` | 500 | 500 — **INERT** |
| `save_every` | 2000 | **1000** |
| `val_every` | 1000 | 1000 |
| `log_every` | 100 | 100 |
| `num_workers` | 2 | 2 |

Optimizer: plain `AdamW(controlnet.parameters(), lr=learning_rate,
weight_decay=weight_decay)` (`trainer.py:193-197`). **There is no LR scheduler** — the
learning rate is constant for the whole run, which is why `warmup_steps` is inert (a comment
at `config.py:69-71` says so explicitly). The logged `current_lr` is read back off
`optimizer.param_groups[0]["lr"]` and never changes.

Mixed precision: `torch.amp.GradScaler` (`trainer.py:206-208`), forward under
`torch.autocast(enabled=cfg.fp16)`; `fp16` defaults to `True` (`config.py:189`).

The accumulation loop (`trainer.py:328-433`):

```
for batch in train_loader:
    loss = train_step(batch)["loss"]
    scaler.scale(loss).backward()
    if (step + 1) % gradient_accumulation_steps == 0:
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
        global_step += 1
```

Two behaviours worth knowing: the accumulated losses are **summed, not averaged** (no `/ N`
before `backward()`), so the effective LR scales with `gradient_accumulation_steps`; and
`global_step` counts optimizer updates, so `total_steps` means updates, not batches.
Epoch count is derived as
`ceil(total_steps / ceil(len(train_loader)/grad_accum))` (`trainer.py:318-321`).

#### 5.6 Checkpointing, previews, validation

| Trigger | Action |
|---|---|
| `global_step % log_every == 0` | log total loss, LR, and every non-`loss` key of the loss dict |
| `global_step % save_every == 0` | `controlnet.save_pretrained(training/checkpoint-<step>)` |
| `inference.infer_every > 0 and step % infer_every == 0` | `run_inference_preview()` on a fixed val item repeated `num_samples` times |
| `global_step % val_every == 0` | `run_validation()`; if RMSE improves, `save_pretrained(training/best_model)` |
| end of training | `save_pretrained(training/final_model)` + `training_history.png` |

**`run_validation()`** (`src/training/validation.py:56-156`) is *not* a full sampling loop —
it is a one-shot, single-random-timestep estimate:

1. Encode the ground-truth target to latents, add noise at a random `t` per sample.
2. One ControlNet + UNet forward.
3. Recover `x̂₀`: for `sample`, `x̂₀ = model_output`; for `epsilon`,
   `x̂₀ = (xₜ - sqrt(1-ᾱₜ)·ε̂) / sqrt(ᾱₜ)` using `noise_scheduler.alphas_cumprod`
   (`validation.py:129-131`).
4. Decode, clamp to `[-1, 1]`.
5. Denormalize **both** prediction and target with the batch's per-item `dtm_min`/`dtm_max`
   (`validation.py:137-144`) — the stateless bounds from §3.1.
6. Accumulate pixel-global SSE/SAE over pixels that are finite and within `(-10000, 10000)`
   (`validation.py:27-42`), then report `RMSE = sqrt(SSE/N)` and `MAE = SAE/N`. Because the
   accumulator is pixel-global rather than per-image-averaged, image size does not bias the
   metric. Only `rmse` is returned and used for best-model selection.

**`run_inference_preview()`** (`validation.py:159-288`) does run the real DDPM loop
(`num_steps` steps from a fresh `DDPMScheduler.from_config`), decodes, and writes 16-bit PNG
previews plus a jet-colormapped absolute-error map into
`output.dir/training/inference/`.

---

### 6. Inference

Entry points `tools/infer.py`, `tools/infer_eval.py`, `tools/run_experiment.py`; the engine is
`DSM2DTMPipeline` (`src/models/pipeline.py`).

#### 6.1 Construction

`DSM2DTMPipeline(vae, unet, controlnet, tokenizer, text_encoder, noise_scheduler, normalizer,
device, vae_scale_factor=0.18215, fp16=True, use_roughness=False, roughness_kernel_size=5,
calibrator=None, calibration_config=None)`, plus the convenience constructor
`from_models_tuple()` which unpacks `load_all_models()`'s
`(vae, unet, text_encoder, tokenizer, controlnet, noise_scheduler)` ordering.

`tools/infer.py` with `--from_experiment DIR`:
`load_experiment_config(DIR)` → `resolve_best_model(DIR)` (accepts `training/best_model/` or
legacy `best_model/`, `src/utils/experiment.py:15-43`) → output defaults to `DIR/inference`;
overlays merge on top of the frozen config and `--set` wins over both. Its own flags are
`--input`, `--input_dir`, `--split {train,val,test}`, `--from_experiment/--from-experiment`,
`--tiling`, `--require_count/--require-count`, `--shard_count`, `--shard_index`, plus the
shared `add_config_args()` set.

#### 6.2 The denoising loop

`_denoise_tile()` (`src/models/pipeline.py`, `@torch.no_grad()`):

```
enc      = encode_prompt(...)                                       [B, 77, 768]
latents  ~ N(0, I),  shape [B, unet.config.in_channels, H/8, W/8],  seeded generator
sched    = DDPMScheduler.from_config(noise_scheduler.config)
sched.set_timesteps(num_steps)
latents *= sched.init_noise_sigma

for t in sched.timesteps:
    with autocast(enabled=fp16):
        down, mid = controlnet(sample=latents, timestep=t,
                               encoder_hidden_states=enc,
                               controlnet_cond=dsm_condition,
                               conditioning_scale=guidance_scale)
        noise_pred = unet(latents, t, encoder_hidden_states=enc,
                          down_block_additional_residuals=down,
                          mid_block_additional_residual=mid).sample
    latents = sched.step(noise_pred, t, latents).prev_sample

return vae.decode(latents / vae_scale_factor).sample.clamp(-1, 1)
```

Defaults: `num_steps=50`, `guidance_scale=1.0`, `seed=42`, `num_samples=2`
(`src/utils/config.py:94-100`). `guidance_scale` is fed to ControlNet as
`conditioning_scale`; there is **no classifier-free guidance branch** anywhere, which is why
`negative_prompt` is inert. `DDPMScheduler.from_config` is used so the inference scheduler
inherits the training scheduler's `prediction_type`.

`_predict_single()` pads the (already normalized) DSM with `pad_image(dsm_norm, tile_size)`,
broadcasts to 3 (or 4) channels, denoises once, and the caller crops back to
`[:original_h, :original_w]`.

#### 6.3 Tiling (`src/inference/tiling.py`)

```python
SUPPORTED_BLEND_METHODS = ("linear", "mean", "median", "min", "max")   # tiling.py:16 — 5
```

`compute_tile_positions(H, W, tile_size, overlap)` (`:40-91`) asserts `tile_size % 8 == 0`,
`overlap % 8 == 0`, `overlap < tile_size`; sets `stride = tile_size - overlap`;
`n_rows = 1` if `H ≤ tile_size` else `ceil((H - overlap)/stride)` (same for columns); and
returns `TileSpec(row, col, y_start, x_start, tile_size)` with
`y_start = r·stride`. Padded extent is `n·stride + overlap` (or exactly `tile_size` when
n == 1). `pad_image_for_tiling()` pads bottom/right with `mode="edge"`.

`create_blend_weight(tile_size, overlap, is_top, is_bottom, is_left, is_right)` (`:94-137`)
builds a separable weight: a vertical ramp that goes `linspace(0,1,overlap,endpoint=False)`
at the top unless the tile is in the first row, and `linspace(1,0,...)` at the bottom unless
it is in the last row; likewise horizontally; the 2-D weight is the outer product. Image-edge
sides stay at 1.0 since there is no neighbour to blend with.

`stitch_tiles(...)` (`:178-257`):

| Method | Algorithm |
|---|---|
| `linear` | float64 accumulators: `Σ(pred·w) / max(Σw, 1e-8)` |
| `mean` / `median` / `min` / `max` | tiles are packed into the fewest possible NaN-initialized full-size **layers** (a tile joins the first layer whose footprint is still all-NaN), stacked, then reduced with `np.nanmean` / `nanmedian` / `nanmin` / `nanmax` |

Both paths crop back to `[:original_h, :original_w]`. `normalize_blend_method()` lowercases,
strips, defaults `None → "linear"` and raises on anything unsupported.

Tile-level GeoTIFF dumps (when `inference.save_tiles`, default `True`) get a per-tile affine
`base_transform * Affine.translation(x_start, y_start)`.

#### 6.4 Shifted-grid fusion (`src/inference/fusion.py`)

```python
SHIFTED_FUSION_MODES  = {shifted_median, shifted_trimmed_mean, shifted_min, shifted_max, shifted_mean}
SUPPORTED_FUSION_MODES = {"none", *SHIFTED_FUSION_MODES}          # fusion.py:15-22 — 6 incl. none
```

Rationale: a single tile grid leaves seam-aligned artifacts. Running the same model over
several *shifted* tile grids and reducing robustly across passes suppresses them.

- `compute_shift_offsets(tile_size, overlap, offsets)` (`:86-101`) — explicit offsets if
  given, else the four half-stride offsets `[(0,0), (h,0), (0,h), (h,h)]` with
  `h = (tile_size - overlap)//2`.
- `parse_fusion_offsets()` (`:54-83`) accepts `"0,0;192,0;0,192;192,192"` (also `x` as a
  separator); `""`/`auto`/`none`/`null` → `None` (use defaults). All offsets must be
  non-negative and there must be at least one.
- `shift_with_edge_padding(img, dy, dx)` pads top/left with edge values;
  `crop_shifted_prediction()` crops back to the original extent and validates the shape.
- `fuse_prediction_stack(preds, mode, trim_fraction=0.25)` (`:130-165`) requires an
  `(N,H,W)` stack and reduces with `median` / `min` / `max` / `mean`, or for
  `shifted_trimmed_mean` sorts along axis 0, drops `floor(N·trim_fraction)` from each end
  (requires `0 ≤ trim_fraction < 0.5` and that something survives), and means the rest.

`_predict_shifted_fusion()` in `pipeline.py` runs one full `_predict_tiled()` per offset and
**fuses in real units**: under `PercentileNorm` the tiled result is already denormalized, so
it is used as-is; otherwise `normalizer.denormalize(...)` is applied per member. It writes
`fusion_manifest.json` (mode, tile size/overlap, seed, trim fraction, per-offset entries,
`units: "target_real"`) and optionally each member raster when `save_fusion_members`.
Config: `inference.fusion_mode` (default `"none"`), `fusion_offsets` (default `None` = auto),
`fusion_trim_fraction` (0.25), `save_fusion_members` (False) — `src/utils/config.py:110-117`.

#### 6.5 Multi-resolution fusion (`src/inference/multires.py`)

A separate, tool-driven mechanism (`tools/infer_eval_multires.py`,
`tools/infer_img2img_multires.py`) — it is **not** part of `InferenceConfig` and is not one
of the six `SUPPORTED_FUSION_MODES`. Helpers:

| Function | Behaviour |
|---|---|
| `validate_scale(s)` | requires `0 < s < 1` |
| `downsample_array(img, s)` | `cv2.INTER_AREA` to `max(8, round(dim·s))` |
| `upsample_array(img, shape)` | `cv2.INTER_LINEAR` |
| `weighted_fusion(high, low_up, w)` | `w·high + (1-w)·low_up`, `w ∈ [0,1]` |
| `detail_injection_fusion(high, low_up, α, σ)` | `low_up + α·(high - gaussian_filter(high, σ))` — low-res global structure, high-res detail |
| `fuse_multires_predictions(..., strategy)` | dispatches `"weighted"` / `"detail"`; anything else raises |
| `build_multires_manifest` / `save_manifest` | provenance, tagged `fusion_mode: "multires_isolated"` |

Fusion happens in target units. `cv2` is required (`_require_cv2()`), and `scipy`'s
`gaussian_filter` for the detail path.

#### 6.6 `predict_and_save()` — end to end

1. `normalize_fusion_mode` + `normalize_blend_method`; raise if a calibrator is active with
   any fusion mode other than `none`.
2. `load_tif_with_metadata(image_path)` → `(float32 array, rasterio profile)`.
3. If a calibrator is active: require a transform, and require the pixel size to match
   `calibration.expected_resolution_m` (or `resolution_override_m`, which logs a loud
   out-of-domain warning) within `atol=1e-6`.
4. NoData fill (§3.3).
5. Roughness from the raw DSM if enabled.
6. `dsm_norm = normalizer.normalize(dsm_raw, "dsm")`; then pick `dsm_input` per §4.3.
7. Route: shifted fusion → tiled (`tiling and (H > tile_size or W > tile_size)`) →
   single-pass.
8. Denormalize unless the tiled-percentile path already did it (`pipeline.py:761-763`).
9. Optional calibrated / legacy outputs and `calibration_manifest.json` (§7).
10. Save the GeoTIFF.

#### 6.7 GeoTIFF CRS / transform preservation

`save_tif_with_metadata(data, out, ref_image_path, nodata=None, transform=None,
strict=False)` (`src/utils/geo.py:22-75`) copies the **reference profile wholesale** — CRS,
transform and all — then updates only `dtype=float32`, `count=1`, `compress="lzw"`, and the
height/width, optionally overriding `nodata` and `transform`. If rasterio is unavailable or
the reference is unreadable it falls back to a PIL float32 TIFF (losing georeferencing)
*unless* `strict=True`, in which case it raises.

`validate_geotiff_like(output_path, reference_path)` (`geo.py:78-97`) asserts equal CRS,
equal transform, equal shape, `count == 1`, `dtype == float32`, and that all values are
finite. With `calibration.strict_geotiff` (default `True`,
`src/utils/config.py:139`) the pipeline writes to `<out>.tmp.tif`, validates, and only then
`os.replace()`s into place — an atomic, verified publish.

---

### 7. Calibration — DSM-only MLP bound calibrator

Purpose (§4.4): for a percentile-normalized absolute-DTM model, predict the target's
`P1` and `P99` from the **DSM alone**, so `[-1,1]` output can be mapped to metres at
inference where no ground truth exists.

#### 7.1 Inputs — the frozen 45-feature schema

`dsm_features(arr)` (`src/calibration/mlp_bounds.py:108-149`), version tag
`FEATURE_VERSION = "nb_dsm45_v1"`. Exactly 45 features, asserted at import
(`mlp_bounds.py:63-64`):

| Group | Count | Definition |
|---|---|---|
| DSM percentiles | 19 | over `arr[::2, ::2]` valid values, at `{0, 0.1, 0.5, 1, 2, 5, 10, 20, 25, 50, 75, 80, 90, 95, 98, 99, 99.5, 99.9, 100}`, `method="linear"` |
| DSM mean, std | 2 | over the same subsampled valid values |
| Block-minima stats | 18 | for block sizes `(16, 32, 64)`: percentiles `{1, 10, 50, 90, 99}` of per-block NaN-aware minima, plus their std (6 per block). If no block survives, all 6 fall back to `quantiles[0]` |
| Neighbour abs-diff | 6 | on `arr[::4, ::4]`: `|diff|` along both axes, filtered finite and `< 9000`; percentiles `{50, 75, 90, 95, 99}` plus the mean. All zeros if empty |

The result must be shape `(45,)` and fully finite or it raises.

**Targets**: `target_bounds(dtm, 1.0, 99.0)` gives `(low, high)`, and the regression target
is the pair `(low, log(max(high - low, 1e-3)))` (`src/calibration/training.py:170`) — the
floor keeps flat DTM patches usable.

#### 7.2 Architecture

`MLPBoundsNetwork` (`mlp_bounds.py:182-198`) — "frozen pilot architecture":

```
Linear(45 → 64) → SiLU → Linear(64 → 64) → SiLU → Linear(64 → 2)
```

Both inputs and targets are standardized by a `Standardizer` (`mlp_bounds.py:162-179`;
per-feature mean/std, std floored to 1.0 below 1e-8) fitted on the **training split only**.

#### 7.3 Training (`src/calibration/training.py`)

| Setting | Value | Reference |
|---|---|---|
| Optimizer | `AdamW`, `lr=2e-3`, `weight_decay=1e-3` | `training.py:274-300` |
| Loss | `smooth_l1_loss` in standardized target space | `:313`, `:320` |
| Batching | **full-batch** — one forward/backward per epoch | `:308-316` |
| `max_epochs` | 1500 | `:281` |
| Eval / early stop | every 10 epochs; patience 30 checks; best-val state restored | `:282-283`, `:317-334`, `:345` |
| Seed | 7 (`torch.manual_seed` + `np.random.seed`) | `:280`, `:292-293` |
| `range_clip` | `percentile(exp(y_train[:,1]), (0.1, 99.9))` | `:346-350` |

Preconditions enforced before training: `audit_splits()` (`:65-145`) rejects duplicate pairs
and any **parent-level** overlap between train/val/test (patches are parsed by
`^(?P<source>.+)_r(\d+)_c(\d+)\.tif$`), and verifies files exist. Test target pixels are never
read. `_extract_split()` (`:146-188`) additionally requires every patch to be exactly
512×512 and every DSM's pixel size to equal `resolution_m` (`DEFAULT_RESOLUTION_M = 0.1`;
Potsdam runs pass 0.05).

**Deployment gate.** `_bound_metrics()` reports `p1_{mae,rmse,bias}_m`,
`range_{mae,rmse,bias}_m`, `p99_mae_m`. The gate metric is
`p1_rmse_m + range_rmse_m`, compared against a **legacy baseline** of
`(DSM P5, log(1.2))` — i.e. the `dtm_relief_delta` heuristic — using validation feature
column 5, which is `dsm_p5`. `bound_gate_passed` is true only if the MLP score is finite and
strictly better (`training.py:370-390`).

Artifacts (`MLPBoundCalibrator.save`, `mlp_bounds.py:254-289`) are a directory containing
`model.safetensors`, `preprocess.npz` (input/target scaler state + `range_clip`) and
`artifact_manifest.json` recording `artifact_version`, `feature_version`, the full
`feature_names` list, the architecture, the target names
`["dtm_p1", "log_dtm_p99_minus_p1"]`, SHA-256 of each file, and metadata. `load()` re-checks
every one of those, including per-file checksums, and refuses mismatches.

#### 7.4 Runtime gating (`src/calibration/runtime.py`)

`load_calibrator(config)` returns `None` unless `calibration.enabled`, and otherwise raises
unless **all** of: `method == "mlp_p1p99"`; `data.normalization == "percentile"`;
percentiles are exactly `[1, 99]`; `basename(data.dtm_dir).lower() == "dtm"` (absolute DTM
only); `inference.fusion_mode == "none"`; `inference.blend_method == "linear"`;
`inference.tile_size == calibration.expected_tile_size`; `artifact_path` is set. With
`require_validation_gate` (default `True`) it also loads `deployment_gate.json` from the
artifact's parent, requires `status == "passed"` and `end_to_end_gate_passed`, and checks the
gate's `artifact_manifest_sha256` and `split_sha256` match the artifact actually being
loaded. Artifact metadata `expected_tile_size` and `expected_resolution_m` are cross-checked
too.

#### 7.5 How bounds are used at denormalization

`predict_tile(dsm_tile)` → `predict_features()` (`mlp_bounds.py:220-252`):

```
z        = input_scaler.transform(features)
raw      = target_scaler.inverse(network(z))
low      = raw[:, 0]
unclipped_range = exp(raw[:, 1])
range    = clip(unclipped_range, *range_clip)
high     = low + range
max_abs_feature_z = max(|z|)        ← OOD indicator
```

In the tiled path (`src/models/pipeline.py:348-370`) each tile then becomes

```
unit_pred  = (pred + 1) / 2
tile_denorm = unit_pred · calibration["range"] + calibration["low"]
```

replacing the DSM-P5 heuristic at `:371-380`. The heuristic is still computed in parallel as
`legacy_denorm = unit_pred · dtm_relief_delta + percentile(valid_tile, 5)`, stitched with the
same weights, and written to `pred_dtm_legacy.tif` when
`calibration.save_legacy_baseline` is on — giving a paired A/B on identical latents. The
non-tiled path does the same on the whole padded raster.

Every tile appends a record to `calibration_manifest.json`: `row`, `col`, `dtm_p1`,
`dtm_p99`, `dtm_range`, `unclipped_range`, `range_clipped`, `max_abs_feature_z`,
`ood` (`max_abs_feature_z > calibration.ood_z_threshold`, default 8.0), and
`legacy_dsm_p5`. The manifest header carries the artifact resolution, any override,
`inference_signature`, image path/size, tiling parameters, seed, output filenames, and
aggregate `ood_tile_count` / `range_clipped_tile_count`. It is written atomically via a
`.tmp` file plus `os.replace`.

---

### 8. Configuration system

#### 8.1 Merge order

```
configs/base_train.yaml
  + configs/datasets/<d>.yaml      # data_root, split_json, dsm_dir, dtm_dir, crop_size, unit, bins
  + configs/norm/<n>.yaml          # log_global | percentile
  + configs/losses/<l>.yaml        # type, prediction_type, weights
  [+ configs/features/<f>.yaml]    # roughness | target_dtm | mlp_bound_calibration[_potsdam]
  + CLI overrides
```

`load_config()` (`src/utils/config.py:302-357`) reads the base, applies each overlay in order
via `_deep_update()` (recursive dict merge — later wins, `:211-218`), then applies
dot-notation CLI overrides, then builds and validates. `--overlay` takes `nargs="*"`;
`--set KEY=VALUE` is repeatable (`action="extend"`) and auto-coerces int → float → bool →
str (`:499-515`). Flat convenience flags map onto dotted keys via `_FLAT_MAP`
(`:475-492`): `--lr`, `--batch_size`, `--total_steps`, `--loss_type`, `--prediction_type`,
`--output_dir`, `--controlnet_path`, `--vae_path`, `--steps`, `--guidance_scale`, `--seed`,
`--normalization`, `--split_json`, `--tile_size`, `--tile_overlap`, `--blend_method`.

`apply_dotted_overrides()` (`:360-394`) is the equivalent for tools that load a frozen
config instead of going through `load_config`; it coerces using the *declared* dataclass
field type (`_coerce_override`, `:397-412`) so fields currently holding `None` — e.g.
`calibration.resolution_override_m` — still get the right type.

`_validate_config()` (`:284-299`) implements the one cross-field coupling: if
`inference.tile_size != data.crop_size`, it **auto-sets** `tile_size = crop_size` when the
key was not explicitly present in the raw YAML, and only **warns** when it was.

`config_to_dict()` (`:415-432`) is what gets frozen to `experiments/<name>/config.yaml`; it
flattens `LossConfig.params` back into the `loss:` dict so the YAML round-trips, and
serializes `_device` as `device`.

#### 8.2 Unknown-key behaviour and `LossConfig.params`

`_build_section()` (`:237-247`) drops unknown keys with a `logger.warning` naming them. But
`loss:` is routed to `_build_loss_config()` (`:250-263`) instead, which splits the raw dict:
keys matching `LossConfig` fields minus `params` become constructor kwargs; **everything
else is collected into `LossConfig.params`**. `get_loss()` (`src/losses/registry.py:30-67`)
then builds `kwargs` from the dataclass fields (excluding `type` and `params`) and
`kwargs.update(loss_config.params)` before calling the class.

This is deliberate — it is how `num_bins`, `bmse_margin`, `sigma`, `scales`,
`grad_threshold`, `border_margin`, `use_charbonnier`, `charbonnier_eps` and `mse_weight`
reach their constructors without cluttering `LossConfig`. The cost: **a typo under `loss:`
becomes a silently ignored constructor kwarg**, absorbed by each loss's `**kwargs`, rather
than an error or even a warning.

Note also that `get_loss()` passes *all* non-`params` `LossConfig` fields, including
`prediction_type`, `mae_weight` and `grad_weight`, to every loss — which is why e.g.
`NoiseLoss.__init__` and `BalancedMSELoss.__init__` must accept `**kwargs`.

#### 8.3 Sections and top-level scalars

Sections registered in `_SECTION_TYPES` (`:223-232`): `model`, `data`, `training`,
`inference`, `calibration`, `scheduler`, `output`, `evaluation` — plus `loss` handled
separately. Top-level scalars (`_TOP_LEVEL_SCALARS`, `:234`): `fp16` (True), `seed` (42),
`vae_scale_factor` (0.18215), `prompt_dropout_prob` (0.2), `_device`.

`Config.device` is a property: the explicit `_device` if set, else
`cuda` if available else `cpu` (`:197-208`).

#### 8.4 INERT keys — present in configs, read by nothing

| Key | Why it does nothing |
|---|---|
| `training.warmup_steps` | no LR scheduler exists; `trainer.py:193` builds a plain `AdamW` with a constant LR (`config.py:69-71`) |
| `scheduler.beta_start` | the DDPM scheduler comes from `from_pretrained(base_model, subfolder="scheduler")` (`controlnet_loader.py:270`, `trainer.py:187`) |
| `scheduler.beta_end` | same |
| `scheduler.num_train_timesteps` | same — the only reads in `src/` are off the live scheduler's own `.config` (`trainer.py:252`, `validation.py:96`) |
| `inference.negative_prompt` | never read; there is no CFG branch, `guidance_scale` is ControlNet `conditioning_scale` (`config.py:98`) |

Also stored-but-unused at the loss level: `BalancedMSELoss.sigma` / `BMSEDecodedLoss.sigma`
are assigned in `__init__` and never referenced in `forward()`.

Rule of thumb, and the reason this section exists: **grep `src/` before trusting any config
key.** A key existing in `configs/` proves only that someone once wrote it down.
