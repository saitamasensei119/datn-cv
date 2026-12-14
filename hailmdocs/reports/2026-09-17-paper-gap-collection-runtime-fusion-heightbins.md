# Paper gap collection: runtimes, full fusion metrics, height bins, and what "leakfree" means

Date: 2026-09-17. Collected to close open gaps in the thesis/paper tables. Nothing here
required GPU work: every number is either read out of an existing run's artifacts or
recomputed on CPU from predictions that were already on disk.

Two of the four requested CPU items turned out to be already done (relief statistics) or
blocked on missing artifacts (the Δ sweep on the DALES *validation* parents). Section 6
states exactly what is blocked and why.

---

## 1. Hardware and sampling steps

The machine has two GPUs:

| nvidia-smi index (PCI order) | GPU | VRAM |
|---|---|---|
| 0 | NVIDIA GeForce RTX 5070 Ti | 16303 MiB |
| 1 | NVIDIA GeForce RTX 3090 | 24576 MiB |

Under CUDA's default `FASTEST_FIRST` ordering the 3090 is `cuda:0`; set
`CUDA_DEVICE_ORDER=PCI_BUS_ID` to make torch indices match the table above.

**No inference or training log records the GPU it ran on.** The one exception is
`logs/train_controlnet_nb_vae_nb_p1p99_gpu3090.log` (the NB 20k / NB-VAE training run),
which names the 3090 in its filename. Per-run GPU attribution beyond that is not
recoverable from the artifacts, so the paper should state the machine configuration rather
than per-row hardware.

### Sampling steps for the three `tab:bound` rows

Steps come from `inference.num_steps` in each experiment's frozen `config.yaml`. Neither
`tools/infer_eval.py` nor `tools/evaluate.py` exposes a `--num_steps` flag, and
`infer_eval.py`'s `--set` override honours only a whitelist (`data.split_json`,
`data.dtm_dir`, `evaluation.elevation_bins`, `inference.fusion_mode`,
`inference.skip_existing`) that does **not** include `inference.num_steps`. So the config
value is what ran.

| Row | Model / experiment | `inference.num_steps` | Tiling |
|---|---|---|---|
| NB | `nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6` | **10** | tile 512, overlap 128, blend `linear`, `fusion_mode: none` |
| Kho Xang / ISUT | `potsdam_dtm_pixel_loss_20k` (zero-shot) | **50** | tile 512, overlap 128, `shifted_median`, 4 offsets |
| Des Moines | `potsdam_dtm_pixel_loss_20k` (zero-shot) | **50** | tile 512, overlap 128, `shifted_median`, 4 offsets |

The two cross-dataset rows share the Potsdam model and therefore its 50 steps; the fusion
mode is confirmed by each run's log line `Fusion mode: shifted_median` and by the
`fusion_manifest.json` written next to the prediction (4 offsets, half-stride 192,
`trim_fraction 0.25`, `units: target_real`).

---

## 2. Measured wall clocks

All derived from first/last timestamps in each run's own log. "scenes" is the number of
full rasters processed.

### Training

| Run | Steps | Wall clock |
|---|---|---|
| `potsdam_dtm_pixel_loss_20k` | 20k | 37352 s (10.38 h) |
| `potsdam_pixel_loss_fixed_20k` | 20k | 36517 s (10.14 h) |
| `dales_dtm_pixel_loss_20k_resume12000_aug_20260702` | 20k (resumed at 12000) | 24868 s (6.91 h) |
| `dales_..._10k_vae_nb_p1p99_lr1e6_leakfree_20260909` | 10k | 31180 s (8.66 h) |
| `dales_..._10k_vae_potsdam_p1p99_lr1e6_leakfree_20260815` | 10k | 30270 s (8.41 h) |
| `nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6` | 10k | 37723 s (10.48 h) |
| `nb_dtm_pixel_loss_20k_vae_nb_p1p99` (3090) | 20k | 70170 s (19.49 h) |
| `nb_dtm_pixel_loss_20k_base_steps10` | 20k | 73949 s (20.54 h) |

### Inference

| Run | Scenes | Steps | Tiling | Wall clock |
|---|---|---|---|---|
| Potsdam full test, `shifted_median` | 14 | 50 | 4 offsets | 32419 s (9.01 h) |
| Potsdam full test, `shifted_median` | 14 | 10 | 4 offsets | 12201 s |
| Potsdam full test, `shifted_mean` | 14 | 10 | 4 offsets | 12162 s |
| Potsdam full test, `shifted_min` | 14 | 10 | 4 offsets | 12161 s |
| Potsdam full test, `shifted_max` | 14 | 10 | 4 offsets | 12156 s |
| Potsdam full test, `shifted_trimmed_mean` | 14 | 10 | 4 offsets | 12180 s |
| DALES full test, single grid, `linear` | 11 | 50 | overlap 128 | 4262 s |
| DALES full test, `shifted_trimmed_mean` | 11 | 10 | 4 offsets | 6837 s |
| DALES full test, single grid, overlap 64 | 11 | 50 | — | 1221 s |
| DALES full test, single grid, overlap 256 | 11 | 50 | — | 3421 s |
| DALES leak-free test6, `linear` | 6 | 10 | overlap 128 | 613 s |
| DALES leak-free test6, `linear`, `save_tiles` | 6 | 10 | overlap 128 | 1823 s |
| DALES leak-free test11, `linear` | 11 | 10 | overlap 128 | 1610 s |
| NB test, `linear` (sharded over both GPUs) | 42 | 10 | overlap 128 | ≈3160 s end-to-end (shards 2003 s + 2040 s, then 710 s) |
| Des Moines, `shifted_median` | 1 | 50 | 4 offsets | 13943 s (3.87 h) |
| Kho Xang / ISUT, `shifted_median` | 1 | 50 | 4 offsets | 612 s |

The four July DALES fusion modes (`shifted_min/max/mean/median`) kept only their
*evaluation* logs (≈120 s each); their inference wall clocks were never recorded and
cannot be recovered. `shifted_trimmed_mean` (6837 s, stage C1) is the one measured DALES
fusion inference, and it is consistent with the single-grid baseline: 4 offsets × 10 steps
≈ 40 step-passes vs 50 for the baseline's 4262 s.

Evaluation itself is cheap and CPU-bound: 107–121 s for 11 DALES rasters, ≈170 s for 14
Potsdam rasters, ≈330 s for 42 NB rasters.

---

## 3. Shifted-grid fusion, all nine metrics

Closes the `min`/`max`/`mean` gap. Pixel-global aggregation, tile 512, overlap 128, blend
`linear`, percentile normalization, 4 fusion offsets at the default half-stride.
Source: `evaluation_full_test{,_shifted_min,_shifted_max,_shifted_mean,_shifted_median,_shifted_trimmed_mean}/results.json`
under `experiments/dales_dtm_pixel_loss_20k_resume12000_aug_20260702_121826/dales_01m_dtm/`
and `experiments/potsdam_dtm_pixel_loss_20k/`.

MAE, RMSE, P95, P99 in m; bias = mean signed error (pred − gt); median = median signed
error; σ = std of the signed error.

### DALES, 11 rasters, 50 steps (`shifted_trimmed_mean`: 10 steps)

| Fusion mode | MAE | RMSE | bias | median | σ | P95 | P99 | %err >+2 m | %err <−2 m |
|---|---|---|---|---|---|---|---|---|---|
| none (single grid) | 0.6092 | 1.0433 | −0.2962 | −0.1150 | 1.0004 | 2.0750 | 4.0050 | 0.0089 | 0.0452 |
| `shifted_min` | 0.7832 | 1.2438 | −0.6464 | −0.3950 | 1.0626 | 2.5850 | 4.3950 | **0.0041** | 0.0870 |
| `shifted_max` | **0.4827** | 0.9544 | +0.1207 | +0.1350 | 0.9467 | **1.4550** | 3.7250 | 0.0191 | **0.0091** |
| `shifted_mean` | 0.5526 | 0.8984 | −0.2673 | −0.1350 | 0.8577 | 1.8250 | 3.5550 | 0.0102 | 0.0301 |
| `shifted_median` | 0.5482 | **0.8980** | −0.2717 | −0.1350 | **0.8559** | 1.8150 | **3.5450** | 0.0090 | 0.0310 |
| `shifted_trimmed_mean` | 0.5516 | 0.9024 | −0.2664 | −0.1250 | 0.8621 | 1.8250 | 3.5750 | 0.0090 | 0.0313 |

### Potsdam, 14 rasters, 10 steps

| Fusion mode | MAE | RMSE | bias | median | σ | P95 | P99 | %err >+2 m | %err <−2 m |
|---|---|---|---|---|---|---|---|---|---|
| `shifted_min` | **0.4482** | **0.9137** | +0.3783 | +0.2750 | **0.8318** | **1.3250** | **3.5950** | **0.0257** | 0.0003 |
| `shifted_max` | 0.8786 | 1.8984 | +0.8772 | +0.5550 | 1.6836 | 2.2450 | 8.0650 | 0.0590 | 0.0000 |
| `shifted_mean` | 0.6247 | 1.2458 | +0.6143 | +0.4150 | 1.0838 | 1.7750 | 5.0950 | 0.0421 | 0.0000 |
| `shifted_median` | 0.6113 | 1.2278 | +0.6007 | +0.4150 | 1.0709 | 1.6750 | 4.7450 | 0.0389 | 0.0000 |
| `shifted_trimmed_mean` | 0.6111 | 1.2281 | +0.6003 | +0.4150 | 1.0714 | 1.6750 | 4.7350 | 0.0392 | 0.0000 |

**There is no single-grid Potsdam baseline at matched settings.** No
`experiments/potsdam_dtm_pixel_loss_20k/evaluation_full_test/results.json` exists; the
`none` row in the 2026-09-13 ablation report is the stage-A1 `linear` blending run used as
a substitute (0.6407 / 1.4075 / +0.6146 / P99 5.245 / 0.0400), not a `fusion_mode: none`
run of this sweep. Any "fusion vs no fusion" claim on Potsdam must cite that substitution.

The extra columns reinforce the report's bias-cancellation reading rather than changing
it: the winning extremum is the one opposite in sign to the model's bias, and it wins by
moving the *signed* error distribution (median, `%err` tails), not by shrinking σ. On
DALES `shifted_max` cuts MAE 21 % but leaves σ almost untouched (1.0004 → 0.9467) while
flipping the bias sign; the averaging modes are the ones that actually reduce σ
(→ 0.856–0.862) and they win on RMSE.

---

## 4. What "leakfree" means, and whether the DALES row stands

`tools/create_dales_leakage_free_split.py` builds **parent-disjoint** manifests: patches
are overlapping crops named `<parent>_r<row>_c<col>.tif`, so splitting patches at random
puts crops of the same parent raster into more than one split.

The decisive fact is in the tool's own topology assertion: in the original DALES split,
**validation and test shared 10 of the 11 parent rasters** (`shared` must be exactly 10,
`test_only` exactly 1, or the tool raises). The leak-free split keeps the same 19 train
parents and divides those 11 tiles into 5 validation
(`5080_54400 5100_54440 5120_54445 5135_54435 5150_54325`) + 6 test
(`5080_54470 5100_54490 5135_54430 5140_54390 5155_54335 5175_54395`).

Consequence for the paper: **every DALES number published before 2026-09-11 — including
the fusion sweep in section 3 — selected `best_model` on tiles that were then used as
test.** That does not invalidate the fusion *comparison* (all six modes share the same
checkpoint and the same 11 tiles, so the ranking is internally valid), but it does mean the
absolute DALES MAE/RMSE in `tab:main` is optimistic and the 11-tile split cannot be
described as a held-out test set.

The clean-split numbers available today, all with the legacy `dsm_p5 + 1.2` bound:

| Source | 11 tiles MAE (RMSE) | 6 clean tiles MAE (RMSE) |
|---|---|---|
| `dales_..._10k_vae_nb_p1p99_leakfree_20260909`, linear, 10 steps | 0.6569 (1.0474) | 0.6634 (0.9963) |
| `dales_..._20k_resume12000_aug_20260702`, linear, 50 steps | 0.6092 (1.0433) | 0.6350 (1.0058) |
| ↑ same, `shifted_median`, 50 steps | 0.5482 (0.8980) | 0.5689 (0.8512) |

The 11-tile and 6-tile columns of the leak-free run were re-derived here and reproduce the
2026-09-11 report exactly (0.6569 / 1.0474 and 0.6634 / 0.9963 vs the paired
`bound_sweep` aggregate). Note the 2026-09-11 report's §2.3 quotes 0.6656 / 1.0004 for the
6-tile legacy bound: that is `evaluation_test6_legacy/`, a different (non-`save_tiles`)
inference of the same model; `inference_test6_legacy_tiles/` gives 0.6634 / 0.9963. The
0.002 m gap is sampler non-determinism between the two inferences, not a bound difference.

---

## 5. Error by object height (height bins)

New, computed on CPU from predictions already on disk. `tools/evaluate.py` already
supports this: `--bin_dir <reference nDSM>` cuts the bins on height above ground while the
error is still measured in DTM space, so no new tool was needed. Bins
`[0, 2, 5, 10, 15, 20, 30, 50, 75, 100, 200]` m match
`results/outputs/morphological_baseline/morph_height_bin_metrics.csv`, so these rows are
directly comparable to the classical baselines.

Commands (both `CUDA_VISIBLE_DEVICES=""`, `conda run -n dsm`):

```bash
python tools/evaluate.py --from_experiment experiments/dales_..._leakfree_20260909 \
  --predictions_dir experiments/dales_..._leakfree_20260909/inference_test6_legacy_tiles \
  --gt_dir  datasets/DALES/train_ready_01m/full/dtm \
  --bin_dir datasets/DALES/train_ready_01m/full/ndsm \
  --prediction_filename pred_dtm.tif --require_count 6 \
  --output_dir experiments/dales_..._leakfree_20260909/heightbins_test6_legacy \
  --set evaluation.elevation_bins="[0, 2, 5, 10, 15, 20, 30, 50, 75, 100, 200]"
```

Outputs: `heightbins_test6_legacy/`, `heightbins_test11_legacy/`, `heightbins_test6_mlp/`
under the DALES leak-free run; `heightbins_nb_test_legacy/`, `heightbins_nb_test_mlp/`
under `nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6`. Each holds
`elevation_analysis.csv` (the full 22-column table), `results.json` and a plot.

### DALES, 6 clean test tiles, 10 steps, linear blend

| nDSM bin | pixels | legacy MAE | legacy RMSE | legacy bias | MLP MAE | MLP RMSE | MLP bias |
|---|---|---|---|---|---|---|---|
| 0–2 m | 70 760 655 | 0.6201 | 0.9157 | −0.2093 | 0.6664 | 0.9596 | +0.2761 |
| 2–5 m | 16 629 383 | 0.6496 | 0.9518 | −0.1736 | 0.7349 | 1.0304 | +0.3525 |
| 5–10 m | 25 142 003 | 0.7489 | 1.1201 | −0.1113 | 0.9081 | 1.3801 | +0.4866 |
| 10–15 m | 5 966 194 | 0.8262 | 1.2278 | −0.1381 | 1.0062 | 1.4415 | +0.5058 |
| 15–20 m | 2 389 492 | 0.6864 | 0.9519 | +0.0456 | 1.0446 | 1.5554 | +0.7255 |
| 20–30 m | 2 238 966 | 0.8187 | 1.1401 | +0.0422 | 1.2380 | 1.7029 | +0.9116 |
| 30–50 m | 411 974 | 1.1122 | 1.4178 | −0.4064 | 2.3532 | 3.0355 | +1.8836 |
| 50–75 m | 2 | 2.8534 | 2.8536 | −2.8534 | 1.2182 | 1.2189 | +1.2182 |

DALES error grows with object height but **only mildly**: 0.62 m under open ground to
1.11 m under 30–50 m canopy, a 1.8× spread over a 25× height range. The 50–75 m bin has
two pixels and should not be reported.

### DALES, all 11 tiles (leaky split), legacy bound, 10 steps

| nDSM bin | pixels | MAE | RMSE | bias |
|---|---|---|---|---|
| 0–2 m | 133 357 593 | 0.5991 | 0.9149 | −0.1377 |
| 2–5 m | 31 294 390 | 0.6084 | 0.9114 | −0.0968 |
| 5–10 m | 48 677 858 | 0.6805 | 1.0405 | −0.0510 |
| 10–15 m | 12 272 423 | 0.9885 | 1.7747 | +0.2410 |
| 15–20 m | 5 585 821 | 0.9833 | 1.5841 | +0.1736 |
| 20–30 m | 5 058 790 | 1.2046 | 1.8469 | +0.3238 |
| 30–50 m | 808 210 | 1.1194 | 1.7398 | −0.2770 |
| 50–75 m | 2 009 | 0.5769 | 0.6018 | +0.5713 |

### NB, 42 test rasters, 10 steps, linear blend

| nDSM bin | pixels | legacy MAE | legacy RMSE | legacy bias | MLP MAE | MLP RMSE | MLP bias |
|---|---|---|---|---|---|---|---|
| 0–2 m | 265 154 571 | 1.0412 | 1.6980 | −0.4296 | 1.3947 | 2.0639 | +0.1352 |
| 2–5 m | 100 322 317 | 1.6073 | 2.3796 | +0.2983 | 1.7041 | 2.3754 | −0.0468 |
| 5–10 m | 214 375 135 | 3.6214 | 4.6358 | +2.7537 | 1.9265 | 2.5677 | −0.0763 |
| 10–15 m | 306 218 280 | 7.3367 | 8.0931 | +7.0237 | 1.9594 | 2.6338 | +0.8185 |
| 15–20 m | 127 780 837 | 9.3124 | 9.8464 | +9.1838 | 2.3179 | 3.0928 | +1.5926 |
| 20–30 m | 5 063 457 | 7.9078 | 9.0100 | +7.5495 | 3.3980 | 4.4566 | +2.8101 |
| 30–50 m | 83 501 | 1.8409 | 2.3585 | −1.4824 | 4.0968 | 5.2091 | +2.1904 |
| 50–75 m | 18 753 | 0.4228 | 0.7467 | +0.0600 | 8.6811 | 9.3263 | +8.5817 |
| 75–100 m | 164 | 0.6610 | 0.7249 | −0.6610 | 4.4897 | 4.5556 | −4.4897 |
| 100–200 m | 561 | 0.7106 | 0.7676 | −0.7106 | 4.6175 | 4.6724 | −4.6175 |

Two things the paper can use:

1. **The height-bin profile is the mechanism behind NB's bound failure.** The legacy
   `dsm_p5 + 1.2` bound is fine under open ground (1.04 m) and catastrophic under canopy
   (9.31 m at 15–20 m nDSM, bias +9.18) — i.e. the whole NB legacy aggregate (MAE 4.5139,
   bias +3.6962) is canopy pixels where the low bound is taken from a DSM percentile that
   sits in the trees, not on the ground. The MLP calibrator flattens exactly that: on the
   same predictions it holds 1.39–2.32 m across 0–20 m nDSM (aggregate MAE 1.8164 /
   RMSE 2.5208 / bias +0.4659, a 2.5× MAE improvement over legacy).
2. **The DALES/NB MLP verdict inverts, and the height bins say why.** On DALES the MLP is
   worse in every populated bin and worsens with height (+1.24 m at 30–50 m); on NB it is
   better by 5.4 m at 10–15 m. DALES relief is small (median 2.47 m,
   `results/tile_relief/`), so the legacy bound's compression error and datum error cancel
   and a *more accurate* bound predictor helps nothing; NB relief is 2× larger (median
   5.05 m) with real canopy, so the bound dominates. This is the same conclusion as
   2026-09-11 §4, now visible as a per-height-bin curve rather than an aggregate.

---

## 6. Two items not delivered, and why

**Relief statistics were already done** (2026-09-14), not re-run:
`results/tile_relief/all_datasets_summary.{md,csv}` plus per-dataset
`*_summary.json` / `*_tiles.csv`, produced by `tools/analyze_tile_relief.py` /
`src/evaluation/tile_relief.py`. It already carries the Δ=1.2 compression factor and the
compression/datum error decomposition per dataset (DALES relief median 2.47 m,
NB 5.05 m, Potsdam 1.11 m, Des Moines 5.78 m, ISUT 1.15 m).

**Legitimising Δ=1.2 on the DALES validation parents is blocked on GPU.** The offline
sweep recovers each tile's unit prediction as `unit = (tile_denorm − dsm_p5) / Δ`, which
requires the **per-tile** rasters saved by `inference.save_tiles=true`
(`experiments/.../bound_sweep/bound_sweep.py`). Those exist only for DALES test6 and NB
test3. `inference_test11_legacy_linear/` — the only run covering the 5 validation parents —
holds just the stitched `pred_dtm.tif`, and the stitch is a linear blend of tiles that each
used their *own* `dsm_p5`, so Δ cannot be inverted out of it. Producing the val-parent
sweep needs one re-inference of the 5 validation parents with `save_tiles=true`
(≈5 rasters, 10 steps, ≈600–1800 s by analogy with the test6 runs).

Until then, what exists is the Δ sweep on the **6 clean test tiles**, which is
tuning-on-test and must be labelled as such
(`.../bound_sweep/results_test6.json`, paired — all schemes share one set of unit
predictions, so there is no sampler noise between rows):

| Bound | DALES test6 MAE | RMSE | bias | NB test3 MAE | RMSE | bias |
|---|---|---|---|---|---|---|
| `dsm_p5 + 0.60` | 0.7457 | 1.1271 | −0.5799 | **7.3317** | **8.4925** | +6.2434 |
| `dsm_p5 + 0.80` | 0.6979 | 1.0700 | −0.4552 | 7.4065 | 8.5772 | +6.3582 |
| `dsm_p5 + 1.00` | 0.6710 | 1.0258 | −0.3305 | 7.4847 | 8.6626 | +6.4730 |
| **`dsm_p5 + 1.20`** | **0.6634** | 0.9963 | −0.2058 | 7.5653 | 8.7489 | +6.5878 |
| `dsm_p5 + 1.50` | 0.6846 | **0.9821** | −0.0187 | 7.6895 | 8.8797 | +6.7600 |
| `dsm_p5 + 2.00` | 0.7915 | 1.0403 | +0.2931 | 7.9035 | 9.1014 | +7.0469 |
| `dsm_p5 + 3.00` | 1.1765 | 1.3908 | +0.9166 | 8.3530 | 9.5574 | +7.6209 |

Δ=1.2 is the MAE optimum on DALES (RMSE would prefer 1.5, where the bias crosses zero) and
is **not** optimal on NB, where the sweep is monotone decreasing in Δ over the whole
range — another way of saying NB's problem is the low bound, not the range.

---

## 7. Qualitative NB figures (new)

`tools/render_scene_panel.py` (new; a thin CLI over the existing
`src/evaluation/visualization.py` primitives) renders the `results/thesis_images/ch5_*`
figure family for a scene: input DSM, reference and predicted DTM on a shared elevation
scale, reference and predicted nDSM on a shared height scale, plus the error heatmap /
scatter / histogram set. No DALES or NB qualitative panels existed before this.

Rendered into `results/thesis_images/`:

| Prefix | Scene | Bound | MAE | RMSE | bias |
|---|---|---|---|---|---|
| `ch5_nb_best_mlp_*` | `nb_2018_2537000_7367500` | MLP | 0.6430 | 0.9494 | +0.2222 |
| `ch5_nb_worst_mlp_*` | `nb_2018_2612500_7400500` | MLP | 1.8578 | 2.4759 | +1.0598 |
| `ch5_nb_worst_legacy_*` | `nb_2018_2612500_7400500` | legacy `dsm_p5 + 1.2` | 11.2709 | 11.4273 | +11.2705 |

The last two are the same diffusion output denormalised two ways, so the pair is a clean
6× visual demonstration of the bound argument in section 5.

One incidental finding worth a sentence in the paper: the NB predicted-DTM panels show
**visible tile-boundary blocking** at the 512-px grid. That is expected from
`PercentileNorm`, which normalises and denormalises per tile
(`src/models/pipeline.py:301-321`, `:371-380`, `:712`, `:761-763`), so each tile carries its
own bound; the `linear` blend softens but does not remove the discontinuity. It is the
qualitative counterpart of why shifted-grid fusion helps.

---

## 8. Missing artifacts

Cross-dataset prediction rasters were deleted on 2026-07-08. Both
`experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval/dtm/inference/Khoxang_H6_DSM_resample_03m/`
and the Des Moines equivalent retain only `fusion_manifest.json` — no `pred_dtm.tif`. The
`results/thesis_images/ch5_isut_*` and `ch5_des_moines_*` PNGs and the `*/evaluation/results.json`
metrics survive, so published numbers and figures are safe, but **any new pixel-level
analysis of those two scenes requires re-inference** (≈3.9 h for Des Moines, ≈10 min for
Kho Xang, at 50 steps with `shifted_median`). The 2026-09-14 relief statistics for those
scenes were computable only because they use reference DSM/DTM alone.
