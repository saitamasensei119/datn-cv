# Code & experiment plan — SOICT revision (A1 + server checks)

**Status:** plan only. Nothing in this file has been implemented or run. Hải will run it on the GPU server.
**Companion:** [2026-10-25-revision-writing-plan.md](2026-10-25-revision-writing-plan.md) covers the text edits, which were made in `main.tex` on 2026-10-25.
**Source:** approved plan `C:\Users\Admin\.claude\plans\review-1-pure-fern.md`, §2–§3.

**Note abbreviations** (`D:/HUST/20252/results/`):
- `EXP` = `2026-09-12-experiments-and-baselines.md`
- `GAP` = `2026-09-17-paper-gap-collection-runtime-fusion-heightbins.md`
- `BND` = `2026-09-11-dales-nb-vae-and-denormalization-bounds.md`
- `CAL` = `2026-09-11-smrf-baseline-and-potsdam-mlp-calibration.md`

Code paths below are in `D:/HUST/20252/dsm2dtm`, a one-commit local checkout that may differ from the server copy.

## A1. Pretrained vs random-init backbone on NB (answers R1)

**Question.** In the paper's own regime (frozen backbone, ControlNet-only training), do the SD1.5 weights matter?

**Arms.** Everything is shared except the backbone weights:
- the NB LoRA VAE `vae_model_lora_nb_dtm_p1p99`;
- the MLP estimator `mlp_p1p99_v1`;
- data, pixel loss (L1 1.0 + Sobel 0.5), batch 10×2, fp16, seed 42, 10k updates;
- best checkpoint by validation RMSE every 1000 updates.

Reference run: `nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6` (`EXP:229`).

The random arm replaces the frozen UNet with a randomly initialised UNet of the SD1.5 config. Its ControlNet is copied from that random encoder with `ControlNetModel.from_unet`.

### Code change (small, behind a flag, default off)
- `src/utils/config.py:21-26` `ModelConfig`: add `unet_init: str = "pretrained"` and `unet_path: Optional[str] = None`.
- `src/training/trainer.py:139-143`: if `unet_init == "random"`:
  - build `UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(base_model, subfolder="unet"))`; the seed is already set at `trainer.py:65`;
  - freeze it as now;
  - `save_pretrained(<exp>/unet_random/)` before the first update.
- `src/training/trainer.py:178-183`: in random mode, use `ControlNetModel.from_unet(self.unet)`.
  - **Gotcha 1:** `init_controlnet_from_unet()` reloads the *pretrained* UNet (`src/models/controlnet_loader.py:101`). Using it would give a pretrained ControlNet on a random UNet, i.e. a hybrid model.
- `src/models/controlnet_loader.py:15-46` `load_all_models(..., unet_path=None)`: load `from_pretrained(unet_path)` when it is set. Thread `cfg.model.unet_path` through `tools/infer.py:161`.
  - **Gotcha 2:** without this, inference silently pairs the ControlNet with the pretrained UNet (`controlnet_loader.py:46`).
- New `tests/test_unet_init.py`, using a tiny UNet config on CPU. It checks that:
  - random weights ≠ pretrained;
  - the `save_pretrained`/`from_pretrained` round trip is bit-identical;
  - `controlnet.conv_in.weight` equals `unet.conv_in.weight` after `from_unet`.

### Run order (RTX 3090; batch-10 training does not fit the 16 GB card, `BND §3.2`)
1. **Dry run** (show the output before continuing): 50 updates plus inference on one NB test raster. Check that:
   - the ControlNet weights equal the random UNet encoder's;
   - the GradScaler is not skipping every step (scale > 0, loss finite);
   - the inference log shows `unet_random` was loaded (log a weight hash);
   - the validation RMSE is in a sane range.
2. **LR pilot:** 3 × 1k updates at lr ∈ {1e-6, 1e-5, 1e-4}.
   - Rank by the logged validation RMSE at step 1000 (one-step ẑ0 with reference bounds, `src/training/validation.py:93-144`).
   - **Never use test data to choose.** About 3 h.
3. **Full run:** 10k updates at the chosen lr. About 10.5 h (the NB 10k run took 37 723 s, `GAP:60-69`).
   - Run `scripts/monitor_gpu.py` alongside to record peak GPU memory (R4 asked; nothing is recorded yet).
4. **Test inference**, same as the headline:
   - 42 NB rasters, single grid, 10 DDPM steps, linear blend, MLP overlay;
   - one run writes `pred_dtm.tif` (learned datum) and `pred_dtm_legacy.tif` (fixed Δ = 1.2 m);
   - about 1.75 h on one GPU (≈3160 s on two, `GAP:73-90`);
   - monitor memory again.
5. **Score** with `tools/evaluate.py` (`run_evaluation`, `:227-420`): MAE, RMSE, ME, σ (`std_error`), and |e| > 5 m (= `frac_error_gt_5` + `frac_error_lt_minus_5`).
6. **Paired analysis (CPU)** against the existing pretrained run, using the per-image metrics in both `results.json` files:
   - wins out of 42 rasters;
   - bootstrap 95 % CI over rasters of the MAE difference;
   - best validation RMSE of each arm, from the training logs (a shape-only diagnostic, since it uses reference bounds).
7. **Logging:**
   - new output directories, with the config saved next to them;
   - git commit + dirty flag, exact commands, seeds;
   - then `/log-exp`.

**Total:** about 15–16 GPU-hours on the 3090.

### Filling the paper afterwards (`main.tex`, search for `A1-PENDING`)
- **Table `tab:prior`, panel (b):**
  - random-arm row: learned-datum MAE / RMSE / σ / |e|>5 m, fixed-datum MAE / RMSE, best validation RMSE;
  - text: chosen lr, raster wins out of 42 with the CI.
- **Wording rules** (decided in advance):
  - **Random arm clearly worse (CI excludes 0):** "under frozen-backbone ControlNet training, the pretrained SD1.5 weights are necessary". The abstract and conclusion may then add that sentence.
  - **CI spans 0:** state that pretraining was not shown to matter in this regime, and that the gains come from the formulation plus the datum.
  - **Random arm better:** report it and reframe.
  - **Always state:**
    - one seed per arm;
    - the lr pilot;
    - a frozen-backbone regime only: training all ~1.2 B UNet+ControlNet parameters from scratch was out of budget;
    - both arms share the pretrained, LoRA-adapted VAE.
- **Then** remove the `A1-PENDING` markers and the commented alternative wordings.

## Server checklist (read-only; text uses neutral wording until confirmed)
Every item is marked `% CHECK(Sn)` in `main.tex`.

| ID | Check | If it fails |
|---|---|---|
| S1 | SBM on Des Moines (Table 1: 1.1340/4.9058; Table 2 row). No local record; notes say SBM ran out of memory on Des Moines (`D:/HUST/20252/paper_submit/main.tex:645-648`, `results/2026-09-13-pmf-dtm-space-retune.md:145`). Find its `results.json`. | Replace the cells with "n/a" and a footnote (out of memory) |
| S2 | Des Moines filter pixel size. The local PMF harness falls back to the transform pixel size (`results/baselines/run_morphological_baseline.py:375-376`; no `pixel_size` passed at `:763-775`). The GeoTIFF is EPSG:3418 in US survey feet, so windows would be 3.28× too small. Check the SMRF and SBM harnesses too. | Footnote it (biases the comparison in our favour) or rerun SMRF on Des Moines on CPU with `pixel_size=0.3048` |
| S3 | Origin of the DALES/NB `.mat` rasters. The text now says "derived from ALS2DTM [Le2022ALS2DTM]"; the splits match (NB 42 test tiles, DALES 11). Also: how was the 1 m NB DSM produced? | Reword the data paragraph |
| S4 | ISUT reference = `D:/HUST/20252/final_project/dsm2dtm/gen_mask.py` (region growing from seed points in `point_mask.csv`, 0.3 m tolerance) + `gen_dtm.py` (cubic `griddata`)? The docs say DTM = DSM − `ndsm_output.tif`. | Reword the ISUT reference sentence |
| S5 | NB VAE adapter (`vae_model_lora_nb_dtm_p1p99`): training data, normalisation, epochs (not in the repo). Was augmentation on in the Potsdam and NB headline runs? | Reword the VAE paragraph |
| S6 | NB splits: train/val/test raster counts and disjointness (`split_dataset.json`); NB end-to-end calibration gate (`.../calibration/mlp_p1p99_v1/validation_metrics.json`) | Fill or correct the dataset table and the selection-rule sentence |
| S7 | DALES native grid 0.25 m (`tools/prepare_dales_nb.py:59-78` default; the ALS2DTM paper gives a 25 cm DTM). NB 1 m was verified locally (bilinear ×10 signature). | Fix the dataset table |
| S8 | Overlap-sweep step counts (`ABL:264-269` and `GAP:83-84` disagree). The sentence was removed from the paper. | Re-add it only if all rows share a step count |
