# DALES with the NB VAE, first clean-test numbers, and what the denormalization bound actually does

**Date:** 2026-09-11 (experiments run 2026-09-09 → 2026-09-11)
**Status:** frozen point-in-time record. Numbers are read from the experiment directories
named below; nothing here is kept in sync with later code or runs.

**Scope.** Four questions were open for DALES at the start of this work: (1) has any DALES
model been trained with a DALES-specific VAE, (2) is the MLP bound calibrator worse than
the `dsm_p5 + 1.2` heuristic on a clean test split or only on validation, (3) how bad is
the `dsm_p5 + 1.2` "magic number" really, and (4) would DSM p1/p99 be a defensible
replacement. All four are answered below; two side findings (a non-deterministic sampler
and a GPU-ordering trap) are recorded because they affect how every number in this repo
should be read.

All metrics in metres, pixel-global unless stated. `MAE (RMSE)` where both are given.

---

## 1. VAE fidelity: the DALES-specific VAE is not worth using

Three LoRA VAEs existed on disk. None of the four DALES ControlNet experiments ever used
the DALES one (`grep vae_path` over every `config.yaml`: all `models/vae_model_lora_potsdam`).

Encode→decode probe on 3 leak-free DALES **test** patches (center 512² of `5080_54470`,
`5140_54390`, `5135_54430`), p1/p99 normalisation, latent `mode()`, fp32. Both pairs are
reported: normalised space (range [−1, 1], width 2.0) and metres after denormalisation.

| VAE | DTM: norm MAE | norm bias | metres MAE | DSM: norm MAE | norm bias | metres MAE |
|---|---|---|---|---|---|---|
| SD1.5 base, no LoRA | 0.2876 | −0.116 | 0.513 | 0.3689 | +0.287 | 2.787 |
| `vae_model_lora_potsdam` (in use) | 0.0572 | −0.053 | 0.096 | 0.1624 | +0.161 | 1.215 |
| `vae_model_lora_dales_dsm` | 0.0624 | −0.059 | 0.102 | 0.1960 | +0.195 | 1.466 |
| **`vae_model_lora_nb_dtm_p1p99`** | **0.0043** | −0.001 | **0.014** | **0.0540** | +0.035 | **0.431** |

Findings:

- **`nb_dtm_p1p99` is 13× better than Potsdam in normalised space** (0.22 % vs 2.9 % of
  full range) and wins in *both* domains.
- **`dales_dsm` loses to Potsdam even on its own DSM domain**, despite an unfair advantage:
  its `vae_data/val` contained 5 of the 6 leak-free test parents
  (`5080_54470 5100_54490 5135_54430 5140_54390 5175_54395`), so it was early-stopped on
  these very tiles. It was also fine-tuned on **DSM** crops (`vae_data/train/*` is
  bit-identical to `patches/dsm/*`), while the trainer encodes the **DTM** target
  (`src/training/trainer.py:246`). Its low reported val loss (4.45e-4) is not comparable to
  anything: `tools/train_vae.py` z-scores each crop before the MSE, so DSM crops (span
  12–21 m) and DTM crops (span 1.6–4.4 m) live on different scales.
- Potsdam and `dales_dsm` errors are almost pure constant offsets (`|bias| ≈ MAE`); the NB
  VAE has no offset.

Decision: no DALES VAE was trained. The DALES ControlNet below uses `nb_dtm_p1p99`.
Probe script: session scratch (`vae_recon_probe2.py`), not committed.

---

## 2. DALES ControlNet retrained with the NB VAE

`experiments/dales_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6_leakfree_20260909/`
— identical to `..._vae_potsdam_p1p99_lr1e6_leakfree_20260815` except
`model.vae_path = models/vae_model_lora_nb_dtm_p1p99/best_model`. Pixel loss
(`prediction_type: sample`, mae 1.0, grad 0.5), percentile p1/p99, crop 512, batch 10 ×
accum 2, lr 1e-6, 10 000 steps, fp16, seed 42, split `split_dataset_leakage_free_v1.json`
(train 6859 patches / 19 parents, val 500 / 5 parents). RTX 3090, 8 h 39 m, 3.12 s/it.

### 2.1 Validation curve (5 leak-free val parents, **oracle bounds**)

In-training validation denormalises with the GT DTM's own p1/p99
(`src/training/validation.py:137-144`), so it measures `unit_pred` quality with perfect
bounds — a clean VAE comparison, but optimistic relative to any deployable bound.

| step | Potsdam VAE (2026-08-15) RMSE / MAE | NB VAE (2026-09-09) RMSE / MAE | ΔRMSE | ΔMAE |
|---|---|---|---|---|
| 1000 | 0.7145 / 0.4173 | 0.7116 / 0.4194 | −0.4 % | +0.5 % |
| 2000 | 0.6352 / 0.3729 | 0.6206 / 0.3660 | −2.3 % | −1.9 % |
| 3000 | 0.6003 / 0.3576 | 0.5616 / 0.3322 | −6.4 % | −7.1 % |
| 5000 | 0.5767 / 0.3362 | 0.5276 / 0.3033 | −8.5 % | −9.8 % |
| 7000 | 0.5404 / 0.3144 | 0.4652 / 0.2675 | −13.9 % | −14.9 % |
| **9000** | 0.5216 / 0.2973 | **0.4177 / 0.2429** | **−19.9 %** | **−18.3 %** |
| 10000 | 0.5047 / 0.2787 | 0.4209 / 0.2374 | −16.6 % | −14.8 % |

`best_model` = step 9000. The gap **widens with training** — consistent with the better
VAE giving a cleaner latent target to learn, not just a cleaner decode. This also explains
why swapping the VAE at *inference only* (report of 2026-08-09,
`experiments/vae_nb_p1p99_hardest_tiles/evaluation/comparison.md`) moved DALES RMSE by
only −0.34 %: the benefit is realised during training.

Caveat: the Potsdam-VAE 2026-08-15 model has **no test inference** (its post-train pipeline
aborted at the calibration gate), so the VAE effect on *test* is not yet measured. A
6-tile legacy inference of that model (~10 min) would close this.

### 2.2 The DALES test split, and why "6 tiles" and "11 tiles"

| file | train | val | test |
|---|---|---|---|
| `split_dataset.json` (original) | 6859 / 19 parents | 1000 / **10 parents** | — |
| `test_full_split_dataset.json` (original) | — | — | **11 tiles** |
| `split_dataset_leakage_free_v1.json` | 6859 / 19 parents | 500 / **5 parents** | — |
| `test_full_split_dataset_leakage_free_v1.json` | — | — | **6 tiles** |

The original val parents are 10 of the 11 test tiles (all but `5155_54335`): every
DALES result reported before this date — the ControlNet runs, and the tables in
`2026-09-09-all-datasets-results-summary.md` — selected `best_model` on tiles that were
then tested. The leak-free split keeps the same 19 train parents and divides the 11 tiles
into 5 val (`5080_54400 5100_54440 5120_54445 5135_54435 5150_54325`) + 6 test. **No DALES
evaluation on the clean 6 tiles existed before this report.**

### 2.3 Clean test: MLP calibrator vs `dsm_p5 + 1.2` (6 tiles, linear blend, 10 steps)

`evaluation_test6_mlp/`, `evaluation_test6_legacy/` (paired: same diffusion output,
two denormalisations via `calibration.save_legacy_baseline=true`).

| bound | MAE | RMSE | mean err | p95 | p99 |
|---|---|---|---|---|---|
| **legacy `dsm_p5 + 1.2`** | **0.6656** | **1.0004** | −0.208 | 2.045 | 3.535 |
| MLP `mlp_p1p99_v1` | 0.7432 | 1.1019 | +0.331 | 2.115 | 3.875 |

MLP is worse on **6/6 tiles** (+11.7 % MAE, +10.1 % RMSE) and flips the sign of the bias
(legacy −0.21 → MLP +0.33). Per tile (MAE / RMSE / bias):

| tile | legacy | MLP |
|---|---|---|
| 5080_54470 | 0.460 / 0.579 / +0.11 | 0.538 / 0.677 / +0.27 |
| 5100_54490 | 0.421 / 0.535 / +0.11 | 0.475 / 0.618 / +0.23 |
| 5135_54430 | 0.550 / 0.718 / −0.27 | 0.687 / 0.896 / +0.32 |
| 5140_54390 | 1.088 / 1.664 / −0.67 | 1.144 / 1.743 / +0.41 |
| 5155_54335 | 0.895 / 1.207 / −0.51 | 0.985 / 1.365 / +0.35 |
| 5175_54395 | 0.578 / 0.798 / −0.01 | 0.628 / 0.858 / +0.41 |

The MLP artifact itself (`calibration/mlp_p1p99_v1/`) is numerically identical to the
2026-08-15 one (bound-space p1 RMSE 0.672 vs legacy 1.328; range RMSE 1.285 vs 2.364; gate
score 1.957 vs 3.691): it only sees DSM features and seed 7, so it is independent of the
ControlNet. Its deployment gate failed again (5 val patches: MLP 0.882 vs legacy 0.656).
So on DALES the MLP predicts the bounds *more accurately* and still yields a *worse* DTM —
section 4 explains why.

Note the calibration runtime refuses to deploy the artifact on any split other than the
one it was audited against (`src/calibration/runtime.py`, `full_test_split_sha256`); that
guard is correct — the MLP was early-stopped on the 5 val parents — so "MLP on 11 tiles"
is not a meaningful number and was not produced.

### 2.4 Legacy bound on all 11 tiles, for comparability with older reports

`evaluation_test11_legacy/` (calibration disabled; the non-calibrated tiled path in
`src/models/pipeline.py:371-380` is the same `unit_pred × 1.2 + dsm_p5` formula).

| source | 11 tiles MAE (RMSE) | 6 clean tiles MAE (RMSE), pixel-global |
|---|---|---|
| **This run** (NB VAE, 10k steps, leak-free split, legacy) | 0.6569 (1.0474) | 0.6647 (0.9980) |
| `dales_dtm_pixel_loss_20k_resume12000_aug_20260702` (Potsdam VAE, 20k steps, original split), linear | 0.6092 (1.0433) | 0.6350 (1.0058) |
| ↑ same, shifted_median fusion | 0.5482 (0.8980) | 0.5689 (0.8512) |
| PMF-DTM morphological baseline (`results/baselines/morph_dales`) | 0.3160 (1.3329) | 0.2286 (1.1123) |
| Segmentation baseline, DTM (`segmentation/runs/dales_seg`) | 0.4004 (1.0121) | 0.3754 (0.9109) |

The "6 clean" column is sliced from each run's existing `individual_results`; nothing was
re-run. On the clean tiles the new 10k-step model matches the older 20k-step one on RMSE
and is slightly worse on MAE — but that older model was selected on 5 of these tiles'
siblings, so this is not a controlled comparison. **Both classical baselines still beat the
diffusion model on MAE by a wide margin** (0.23 / 0.38 vs 0.66); the diffusion model beats
PMF-DTM on RMSE only.

---

## 3. Two infrastructure findings that affect every number

### 3.1 Inference is not reproducible: `scheduler.step()` ignores the seeded generator

`src/models/pipeline.py:176` calls `infer_scheduler.step(noise_pred, t, latents)` with no
`generator`. `DDPMScheduler` is an ancestral sampler that injects fresh noise at each of
the 10 steps from torch's *global* RNG, which nothing in the inference path seeds. Only the
initial `randn` (line 144) honours the per-tile seed. Same seed, same GPU, same code →
different DTM.

Measured on `5140_54390`, three independent legacy runs: per-pixel difference std 0.19 m,
max 0.95 m, but tile-level MAE spread only **0.003 m (0.28 %)**:

| run | GPU | MAE | RMSE | bias |
|---|---|---|---|---|
| A | 5070 Ti | 1.0916 | 1.6851 | −0.6688 |
| B | 3090 | 1.0885 | 1.6811 | −0.6695 |
| repro | 5070 Ti | 1.0902 | 1.6843 | −0.6684 |
| mean of the three | | 1.0847 | 1.6799 | −0.6689 |

Consequence: aggregate metrics are stable to ~0.3 %; differences smaller than that between
*unpaired* runs are noise. Averaging samples is a free ~0.5 % gain. Proposed one-line fix
(not applied in this report): `infer_scheduler.step(noise_pred, t, latents,
generator=generator)`, plus a CPU unit test asserting two same-seed `_denoise_tile` calls
are identical.

### 3.2 CUDA device order is the reverse of `nvidia-smi` on this machine

PyTorch's default `CUDA_DEVICE_ORDER=FASTEST_FIRST` makes `cuda:0` the RTX 3090 and
`cuda:1` the RTX 5070 Ti; `nvidia-smi` lists them the other way. The first training launch
of this experiment OOMed in one second for this reason. Always pair
`CUDA_DEVICE_ORDER=PCI_BUS_ID` with `CUDA_VISIBLE_DEVICES=<nvidia-smi index>`. Older scripts
(e.g. the 2026-08-15 `run_post_train_pipeline.sh`) omit this, so their "GPU 0" was the 3090.

---

## 4. What the denormalization bound does, measured with an offline sweep

**Method.** One inference per model with `inference.save_tiles=true` (legacy bound). Each
saved tile is inverted exactly — `unit = (tile − dsm_p5_tile) / 1.2` — then re-denormalised
with an arbitrary `(low, range)` per tile and re-blended with the pipeline's own
`create_blend_weight` / `stitch_tiles` (linear). Every scheme therefore shares the same
`unit_pred`: comparisons are **paired, with zero sampler noise**. The legacy scheme
rebuilt this way matches the run's `pred_dtm.tif` to 0.00 on all 9 tiles (sanity check in
the logs). Script and results: `<experiment>/bound_sweep/`.

Recall the training-time normalisation (`src/data/dataset.py:86-90`,
`src/data/normalization.py:142-172`): each 512² crop is normalised **independently** with
its **own** p1/p99 — DSM with the DSM's, DTM with the DTM's. The model never sees absolute
metres; at inference the two numbers that place `unit_pred ∈ [0, 1]` in metres must come
from outside. `dsm_p5` and `1.2` appear nowhere in training.

### 4.1 DALES — 6 clean test tiles (`dales_..._20260909/bound_sweep/results_test6.json`)

| scheme (low .. low+range) | MAE | RMSE | bias |
|---|---|---|---|
| **legacy: `dsm_p5 + 1.2`** | **0.6634** | 0.9963 | −0.206 |
| `dsm_p5 + 1.0` | 0.6710 | 1.0258 | −0.331 |
| `dsm_p5 + 1.5` | 0.6846 | **0.9821** | −0.019 |
| **ORACLE: GT DTM p1 .. p99** | 0.6887 | 0.9649 | +0.352 |
| `dsm_p5 + 0.8` | 0.6979 | 1.0700 | −0.455 |
| `dsm_p5 + 0.6` | 0.7457 | 1.1271 | −0.580 |
| `dsm_p5 + 2.0` | 0.7915 | 1.0403 | +0.293 |
| `dsm_p1 + 2.0` | 0.8078 | 1.1361 | −0.113 |
| `blk16min_p1 + 2.0` | 0.8263 | 1.1790 | −0.281 |
| `dsm_p1 + 1.2` | 0.8477 | 1.2680 | −0.612 |
| `dsm_p5 + 2.35` (train-median DTM relief) | 0.9060 | 1.1345 | +0.511 |
| oracle low + 1.2 | 1.0087 | 1.4483 | −0.874 |
| `dsm_p5 + 2.64` (train-mean DTM relief) | 1.0188 | 1.2381 | +0.692 |
| `dsm_p5` + oracle range | 1.1092 | 1.4994 | +1.021 |
| `dsm_p5 + 3.0` | 1.1765 | 1.3908 | +0.917 |
| **`dsm_p1 .. dsm_p99`** | **8.7207** | 10.3467 | +8.709 |
| `dsm_min .. dsm_max` | 11.2180 | 12.8670 | +11.213 |

Per tile, MAE (bias): legacy vs oracle — `5080_54470` 0.466 (+0.11) vs 0.476 (+0.23);
`5100_54490` 0.419 vs 0.461; `5135_54430` 0.548 (−0.27) vs 0.665 (+0.36); `5140_54390`
1.082 (−0.66) vs 1.120 (+0.63); `5155_54335` 0.892 vs 0.889; `5175_54395` 0.572 vs 0.520.

### 4.2 NB — 3 test tiles incl. the hardest (`nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6/bound_sweep/results_test3.json`)

Tiles: `nb_2018_2612500_7400500` (worst tile of earlier reports), `nb_2018_2537000_7369000`,
`nb_2018_2613000_7402500`. Model: `nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6`.

| scheme | MAE | RMSE | bias |
|---|---|---|---|
| **ORACLE: GT DTM p1 .. p99** | **1.4429** | 2.3152 | +0.520 |
| oracle low + 1.2 | 2.5496 | 3.8694 | −2.472 |
| `blk16min_p1 + 1.2` | 4.7803 | 5.7572 | +3.126 |
| `dsm_p1 + 1.2` | 6.0996 | 7.1420 | +4.686 |
| `dsm_p5 + 0.6` | 7.3317 | 8.4925 | +6.243 |
| **legacy: `dsm_p5 + 1.2`** | 7.5653 | 8.7489 | +6.588 |
| `dsm_p5 + 2.35` | 8.0579 | 9.2591 | +7.248 |
| `dsm_p5` + oracle range | 9.6896 | 11.0427 | +9.580 |
| `dsm_min .. dsm_max` | 11.8698 | 12.8398 | +11.826 |
| **`dsm_p1 .. dsm_p99`** | **11.9943** | 12.9615 | +11.940 |

Per tile, MAE (bias), legacy → `blk16min_p1+1.2` → oracle low+1.2 → oracle:
`2537000_7369000` (low relief) 2.39 → 2.60 → 3.44 → 2.28;
`2612500_7400500` (forest) 11.29 → 6.85 → 2.52 → 1.10;
`2613000_7402500` (forest) 9.03 → 4.90 → 1.69 → 0.95.

### 4.3 Reading the sweep

1. **DSM p1/p99 (and min/max) as bounds is catastrophic on both datasets** (8.7 m and
   12.0 m MAE). DSM p99 sits on roofs and canopy; the resulting range is 5–6× the true DTM
   relief (DALES: DSM p99−p5 ≈ 16.3 m vs DTM p99−p1 ≈ 2.64 m), so every unit of model
   output is amplified accordingly and the whole tile is pushed up by +9 to +12 m. This
   option is closed.

2. **On DALES the bound is not the bottleneck — the model is.** Even perfect GT bounds give
   MAE 0.689, *worse* than `dsm_p5 + 1.2` (0.663). The constant-range sweep has its MAE
   minimum exactly at 1.2 (RMSE minimum at 1.5). The oracle result carries **bias
   +0.35 m**: the ControlNet's `unit_pred` is systematically too high inside the true
   [p1, p99] span — it does not remove objects fully — and a range of 1.2 (half the true
   relief) *compresses* that error along with everything else. This is why a bound that is
   wrong on both ends (low +0.62 m too high, range −1.44 m too short, both systematic)
   beats bounds that are right: the two errors cancel near the tile median, and the short
   range shrinks model noise. Any bound that restores the true range (`dsm_p5 + oracle
   range`: 1.109) exposes the model error. Improving calibration on DALES is pointless
   until the model's own bias is fixed; that +0.35 m is the concrete target.

3. **On NB the bound is everything.** Oracle is 5.2× better than legacy (1.44 vs 7.57).
   Legacy bias is +6.6 m because in forest, DSM p5 is on the canopy, not the ground. Most
   of the gain is in the **low** bound, not the range: correct low with the same 1.2 range
   already reaches 2.55. A single hand-crafted feature, `blk16min_p1 + 1.2`, cuts legacy MAE
   by 37 % with no training. The 42-tile MLP result from the 2026-09-09 summary (1.82)
   sits between this and the oracle (different tile set; not directly comparable).

4. **Terrain decides which regime you are in, with the same model and the same formula.**
   The low-relief NB tile behaves exactly like DALES (legacy 2.39 ≈ oracle 2.28); the two
   forest tiles differ from it by 10×. A bound predictor therefore has to answer "is DSM p5
   on the ground here?" — which is the ground/non-ground classification problem the
   segmentation baseline already solves, and the reason it beats the diffusion model on
   MAE.

5. **On the "magic number" 1.2.** On DALES it is defensible as the empirical MAE-optimum of
   a shrinkage hyperparameter — but only there, and it should be *chosen on the 5 val tiles
   and reported on the 6 test tiles*; the sweep above was run on test tiles to understand
   the mechanism, not to select a value. On NB it is simply wrong (+6.6 m), and no constant
   fixes it.

---

## 5. Open items

- Test inference of the Potsdam-VAE 2026-08-15 model on the 6 clean tiles, to measure the
  VAE effect on test rather than on oracle-bounded validation.
- Apply the `generator=` fix (§3.1) and add the determinism test; re-run nothing, but all
  later inference becomes reproducible.
- Re-run the DALES constant-range sweep on the 5 **val** tiles if 1.2 is to be quoted as a
  chosen hyperparameter.
- The DALES `unit_pred` bias (+0.35 m under oracle bounds) is the single most informative
  number here for model work: it is a training-side problem, not a calibration one.
- For NB, evaluate `blk16min_p1`-style ground-proxy lows against the MLP on the full 42-tile
  test set; the sweep suggests the low bound, not the range, is where the remaining gap to
  the oracle lives.

## 6. Artifacts

| path | contents |
|---|---|
| `experiments/dales_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6_leakfree_20260909/` | config, `training/` (best = step 9000), `calibration/mlp_p1p99_v1/`, `inference_test6_mlp_p1p99_linear/`, `inference_test11_legacy_linear/`, `inference_test6_legacy_tiles/` (per-tile GeoTIFFs), `evaluation_test6_{mlp,legacy}/`, `evaluation_test11_legacy/`, `comparison_test6_mlp_vs_legacy/`, `bound_sweep/`, `logs/` |
| `experiments/nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6/inference_test3_legacy_tiles/`, `.../bound_sweep/` | NB 3-tile per-tile inference and sweep |
| `experiments/dales_dtm_pixel_loss_10k_vae_potsdam_p1p99_lr1e6_leakfree_20260815/` | the Potsdam-VAE twin; training + calibration only, no test inference |
