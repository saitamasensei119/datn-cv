# Ablation: VAE Reconstruction Ceiling and Tiled Inference

**Date:** 2026-09-13 · **Scope:** two ablations — (1) the VAE reconstruction ceiling
(encode/decode of ground truth with no diffusion, i.e. the best accuracy any ControlNet
built on that VAE could reach), and (2) tiled inference: tile blending (layer 1),
shifted-grid fusion (layer 2) and tile overlap. ControlNet ablation, sample-vs-noise
prediction and a base-VAE ControlNet retrain were explicitly de-scoped.

This is a frozen report: it describes the state of the repository on the date above and
is not kept in sync with later code changes. For the method itself see
[Technical Design](../technical_design.md).

**One caveat applies to every DALES row below.** The 11-tile DALES test split used here
is the *original* split, which leaks: tiles share parent scenes with training. It is kept
because the checkpoint under ablation
(`dales_dtm_pixel_loss_20k_resume12000_aug_20260702_121826`) was evaluated on it in every
prior report, and changing splits would break comparability with the rows reproduced in
Tables 3–5. Absolute DALES MAEs are therefore optimistic — on the 6 clean tiles the same
model scores 0.6350 rather than 0.6092
(`2026-09-11-dales-nb-vae-and-denormalization-bounds.md`). The ablation conclusions are
all *relative* comparisons between tiling settings on a fixed split, which the leak does
not affect, but no DALES number here should be quoted as this model's accuracy.

All values are in **metres** unless stated. Sign convention: `error = pred − gt`, so
positive bias = prediction too high. Aggregation is `pixel_global` (pooled over all
pixels of all test rasters) unless noted. Quantiles are histogram-approximated with
0.01 m bins, so P95/P99 are quantized to 0.005 m.

---

## Status

| Stage | What it produces | Status |
|---|---|---|
| A2 | Tiling provenance audit of all existing runs (Table 8) | done |
| B2_potsdam | Potsdam VAE ceiling, base + LoRA (Tables 1, 2) | done |
| B2_dales | DALES VAE ceiling, base + LoRA (Tables 1, 2) | done |
| B2_nb | NB VAE ceiling, base + LoRA (Tables 1, 2) | done |
| C2probe | Potsdam fusion feasibility probe | done |
| C1 | DALES `shifted_trimmed_mean` fusion, 10 steps (Table 4) | done |
| C3 | DALES tile-overlap sweep, 64 / 256 px, 10 steps (Table 5) | done |
| A1 | Blending re-run at 10 steps with provenance (Table 3) | done |
| C2 | Potsdam shifted-grid fusion, 5 shifted modes (Table 4) | done |

All nine stages completed on 2026-09-14 15:22 with no failures (24 h 13 min total on one
RTX 3090). Stage C2 ran the five `shifted_*` modes only: it did **not** produce a
single-grid `none` baseline for Potsdam at 10 steps, so Table 4 uses the A1 `linear`
10-step row as that baseline and labels it as a substitute.

Tables 3–5 also contain rows from pre-existing 50-step runs; those are marked in each
table's `Steps` column and are already available.

---

## Table 1 — VAE reconstruction ceiling (metres)

Ground truth encoded and decoded through the VAE, **no diffusion, no ControlNet**.
Tile size 512, per-tile percentile 1–99 normalization then min-max to [-1, 1]; metrics
computed after per-tile denormalization, hence metres.

| Dataset | VAE | LoRA path | n files | n tiles (512) | tile coverage | MAE (m) | RMSE (m) | P95 (m) | P99 (m) | mosaic-vs-full MAE (m) | wall clock |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Potsdam | base | *(none)* | 2016 | 2016 | 1.000 | 0.2489 | 0.4187 | 0.765 | 1.415 | N/A | 468.7 s |
| Potsdam | potsdam | `models/vae_model_lora_potsdam/best_model` | 2016 | 2016 | 1.000 | 0.0803 | 0.1641 | 0.285 | 0.575 | N/A | 474.2 s |
| DALES | base | *(none)* | 11 | 891 | 0.854 | 0.4672 | 0.6752 | 1.365 | 2.225 | 0.0115 | 529.8 s |
| DALES | nb_p1p99 | `models/vae_model_lora_nb_dtm_p1p99/best_model` | 11 | 891 | 0.854 | 0.0091 | 0.0280 | 0.025 | 0.075 | 0.1071 | 531.1 s |
| NB | base | *(none)* | 42 | 3402 | 0.854 | 0.9510 | 1.3774 | 2.875 | 4.645 | 0.0305 | 2020.6 s |
| NB | nb_p1p99 | `models/vae_model_lora_nb_dtm_p1p99/best_model` | 42 | 3402 | 0.854 | 0.0128 | 0.0416 | 0.035 | 0.105 | 0.2344 | 2014.7 s |

Source: `experiments/vae_ceiling_potsdam/summary.json`, `experiments/vae_ceiling_dales/summary.json`,
`experiments/vae_ceiling_nb/summary.json`; produced by `tools/eval_vae_reconstruction_split.py`.

The LoRA VAE reduces single-channel reconstruction error by 3.1× on Potsdam, 51× on
DALES and 74× on NB. Partial edge tiles are skipped, which is why DALES and NB tile
coverage is 0.854.
`mosaic-vs-full` compares four 512 tiles mosaicked against one 1024 decode over the same
window (176 windows on DALES, 672 on NB); it is N/A on Potsdam because Potsdam patches
are 512 and the comparison needs a 1024 window.

`mosaic-vs-full` moves the **wrong** way when the VAE improves: DALES 0.0115 → 0.1071 and
NB 0.0305 → 0.2344 going from base to LoRA. This is not a regression. The base VAE
smooths the surface heavily, so a 512-tile mosaic and a 1024 decode of the same window
agree closely on a signal that has lost its detail; the LoRA VAE reconstructs sharp
detail, and the window-dependent part of that detail then shows up as disagreement.
The metric measures window sensitivity, not reconstruction quality — and it is still an
order of magnitude below the end-to-end error in Table 2. Do not read it as a ceiling.
DALES has no DTM-trained VAE LoRA of its own, so the NB p1p99 LoRA is used on DALES;
the Potsdam LoRA was trained on DSM, not DTM. The LoRA's job here is single-channel
reconstruction only.

---

## Table 2 — Ceiling vs end-to-end error

| Dataset | base VAE ceiling (m) | LoRA VAE ceiling (m) | end-to-end MAE (m) | base ceiling / e2e | LoRA ceiling / e2e | e2e source |
|---|---|---|---|---|---|---|
| Potsdam (14 scenes) | 0.2489 | 0.0803 | 0.6047 | 0.41 | 0.13 | `experiments/potsdam_dtm_pixel_loss_20k/potsdam_eval/dtm/evaluation/results.json` |
| DALES (11 scenes) | 0.4672 | 0.0091 | 0.6092 | 0.77 | 0.015 | `experiments/dales_dtm_pixel_loss_20k_resume12000_aug_20260702_121826/dales_01m_dtm/evaluation_full_test/results.json` |
| NB (42 scenes) | 0.9510 | 0.0128 | 1.8164 | 0.52 | 0.007 | `experiments/nb_dtm_pixel_loss_10k_vae_nb_p1p99_lr1e6/evaluation_nb_test_mlp_p1p99_linear/results.json` |

Source: Table 1 plus the three `results.json` files cited in the last column.

The three end-to-end figures are the published headline numbers for each model and are
restated here only as a denominator; they are not re-measured in this report. They also do
not share a tiling configuration: Potsdam's 0.6047 is a 50-step `shifted_median` run,
DALES's 0.6092 a 50-step single-grid run, NB's 1.8164 a 10-step MLP-calibrated run. That
does not affect the ceiling argument, whose margin is an order of magnitude, but it means
the three ratio columns are not strictly comparable with one another.

On all three datasets the base-VAE ceiling lies **below** the end-to-end error, so a
ControlNet on the base VAE is not mathematically impossible. The correct reading is that
the base VAE consumes 41 % (Potsdam), 52 % (NB) and 77 % (DALES) of the current error
budget — a severe constraint — while the LoRA VAE consumes only 0.7–13 %.
The ratio varies strongly by dataset; do not quote a single combined number.
The headline conclusion is that **the VAE is not the bottleneck**: with the LoRA VAE the
ceiling is 0.008–0.08 m against an end-to-end error of 0.60–1.82 m, an order of magnitude
apart, so the remaining error is attributable to the ControlNet and the diffusion
sampling, not to the autoencoder.
End-to-end runs use 50 steps (Potsdam, DALES) and 10 steps (NB); ceilings involve no
diffusion, so step count does not apply to them.
The base-VAE ceiling also tracks the height range each tile has to represent: 0.25 m on
Potsdam (512 px at 0.05 m, a small footprint and a narrow within-tile height spread)
against 0.95 m on NB (512 px at 0.1 m over varied terrain). Because the ceiling depends
on tile footprint and relief rather than on the VAE alone, a single cross-dataset ceiling
figure would be meaningless.

The two columns are measured over the same scenes but not over identical pixel sets.
Potsdam: the 2016 ceiling patches are exactly the 14 test scenes pre-cut on a 12x12
grid (2016 / 14 = 144), so coverage matches. DALES: the ceiling skips partial edge
tiles and therefore covers 85.4 % of each raster, whereas the end-to-end evaluation
covers 100 %. Treat the DALES ratio as accurate to within that coverage difference.

---

## Table 3 — Tile blending (tiling layer 1)

Overlapping 512 tiles, overlap 128 (stride 384), fusion mode `none`, percentile
normalization, single inference grid. Blend method varies.

| Dataset | Blend method | Steps | MAE (m) | RMSE (m) | Bias (m) | P99 (m) | %err >2 m | Provenance |
|---|---|---|---|---|---|---|---|---|
| Potsdam (14 rasters) | linear | 50 | 0.6338 | 1.4055 | +0.6070 | 5.225 | 0.0403 | unrecoverable (no run snapshot) |
| Potsdam (14 rasters) | mean | 50 | 0.6317 | 1.3679 | +0.6077 | 5.195 | 0.0410 | unrecoverable |
| Potsdam (14 rasters) | median | 50 | 0.6277 | 1.3580 | +0.6039 | 5.055 | 0.0402 | unrecoverable |
| Potsdam (14 rasters) | **min** | 50 | **0.5433** | **1.2105** | +0.4778 | **4.125** | **0.0313** | unrecoverable |
| Potsdam (14 rasters) | max | 50 | 0.7616 | 1.7768 | +0.7453 | 6.955 | 0.0485 | unrecoverable |
| DALES (11 rasters) | linear | 50 | 0.6092 | 1.0433 | −0.2962 | 4.005 | 0.0089 | unrecoverable |
| DALES (11 rasters) | mean | 50 | 0.6013 | 1.0175 | −0.2938 | 3.935 | 0.0090 | unrecoverable |
| DALES (11 rasters) | median | 50 | 0.5997 | **1.0167** | −0.2944 | 3.935 | **0.0086** | unrecoverable |
| DALES (11 rasters) | min | 50 | 0.7833 | 1.3037 | −0.5568 | 4.805 | 0.0061 | unrecoverable |
| DALES (11 rasters) | **max** | 50 | **0.5844** | 1.0474 | −0.0297 | 4.165 | 0.0166 | unrecoverable |
| Potsdam (14 rasters) | linear | 10 | 0.6407 | 1.4075 | +0.6146 | 5.245 | 0.0400 | `blending_run.yaml` (stage A1) |
| Potsdam (14 rasters) | mean | 10 | 0.6385 | 1.3698 | +0.6152 | 5.215 | 0.0407 | `blending_run.yaml` (stage A1) |
| Potsdam (14 rasters) | median | 10 | 0.6347 | 1.3601 | +0.6114 | 5.065 | 0.0400 | `blending_run.yaml` (stage A1) |
| Potsdam (14 rasters) | **min** | 10 | 0.5522 | 1.2134 | +0.4872 | 4.115 | 0.0310 | `blending_run.yaml` (stage A1) |
| Potsdam (14 rasters) | max | 10 | 0.7663 | 1.7785 | +0.7506 | 6.915 | 0.0486 | `blending_run.yaml` (stage A1) |
| DALES (11 rasters) | linear | 10 | 0.6178 | 1.0521 | −0.2912 | 4.025 | 0.0090 | `blending_run.yaml` (stage A1) |
| DALES (11 rasters) | mean | 10 | 0.6099 | 1.0259 | −0.2911 | 3.955 | 0.0091 | `blending_run.yaml` (stage A1) |
| DALES (11 rasters) | median | 10 | 0.6079 | 1.0249 | −0.2910 | 3.955 | 0.0088 | `blending_run.yaml` (stage A1) |
| DALES (11 rasters) | min | 10 | 0.8067 | 1.3297 | −0.5717 | 4.855 | 0.0061 | `blending_run.yaml` (stage A1) |
| DALES (11 rasters) | **max** | 10 | 0.5968 | 1.0558 | −0.0108 | 4.155 | 0.0173 | `blending_run.yaml` (stage A1) |

Source: `experiments/potsdam_dtm_pixel_loss_20k/potsdam_blending_experiment/<method>/evaluation_dtm/results.json`
and `experiments/dales_dtm_pixel_loss_20k_resume12000_aug_20260702_121826/dales_01m_dtm/blending_experiment/<method>/evaluation_dtm/results.json`;
10-step rows from stage A1 of `scripts/ablation_vae_fusion.sh`.

The winning method tracks the **sign of the model bias**: Potsdam's bias is positive
(+0.607) and `min` wins; DALES's bias is negative (−0.296) and `max` wins. Both winners
move |bias| toward zero, which is evidence the mechanism is bias cancellation, not noise
reduction.
The consequence differs by dataset. On Potsdam `min` is best on **every** column (MAE,
RMSE, P99, %>2 m), because the bias there is large relative to the noise. On DALES `max`
wins MAE only: its RMSE (1.0474) is worse than `median` (1.0167) and its %err >2 m nearly
doubles (0.0166 vs 0.0086). The "winner trades off outliers" claim holds for DALES only.
The 50-step rows have no run snapshot, so their exact config is unrecoverable.

The A1 re-run reproduces the 50-step ranking exactly. On both datasets every method's
10-step MAE is 0.007–0.024 m worse than its 50-step counterpart, the ordering of the five
methods is unchanged, and the winner is the same (`min` on Potsdam, `max` on DALES). So
the 10-step choice does not alter any conclusion drawn from these tables, and it
independently corroborates the 50-step rows whose config was lost.

The apparent disagreement between the blending `linear` rows (0.6338 at 50 steps, 0.6407
at 10) and the model's headline Potsdam evaluation (0.6047) is **not** a harness
inconsistency: the 0.6047 run uses `shifted_median` fusion, not a single grid. The
2026-09-11 SMRF/calibration report already established this, matching its own `fusion
none` + linear re-evaluation (0.6331) against the 0.6338 row here and concluding "the
difference is fusion mode, not drift"
(`2026-09-11-smrf-baseline-and-potsdam-mlp-calibration.md`, § 3.3).

This ablation closes the loop on that check from the other side. Stage C2 measured
`shifted_median` on Potsdam directly at 10 steps: 0.6113 (Table 4), against 0.6047 at 50
steps for the same mode — a 0.007 m step-count penalty, exactly the penalty every blending
method shows between its 50-step and 10-step rows (`linear` 0.6338 → 0.6407). Single-grid
linear and 4-grid `shifted_median` therefore differ by ~0.03 m at matched step count, and
all four numbers are mutually consistent. There is no unexplained offset.

---

## Table 4 — Shifted-grid fusion (tiling layer 2)

Tile 512, overlap 128, blend `linear`, percentile normalization, 4 fusion offsets
(default half-stride). `none` is the single-grid baseline.

| Dataset | Fusion mode | Steps | Offsets | MAE (m) | RMSE (m) | Bias (m) | P99 (m) | %err >2 m | wall clock |
|---|---|---|---|---|---|---|---|---|---|
| DALES (11 rasters) | none (baseline) | 50 | 1 | 0.6092 | 1.0433 | −0.2962 | 4.005 | 0.0089 | not recorded |
| DALES (11 rasters) | **shifted_max** | 50 | 4 | **0.4827** | 0.9544 | +0.1207 | 3.725 | 0.0191 | not recorded |
| DALES (11 rasters) | shifted_mean | 50 | 4 | 0.5526 | 0.8984 | −0.2673 | 3.555 | 0.0102 | not recorded |
| DALES (11 rasters) | shifted_median | 50 | 4 | 0.5482 | **0.8980** | −0.2717 | **3.545** | 0.0090 | not recorded |
| DALES (11 rasters) | shifted_min | 50 | 4 | 0.7832 | 1.2438 | −0.6464 | 4.395 | **0.0041** | not recorded |
| DALES (11 rasters) | shifted_trimmed_mean | 10 | 4 | 0.5516 | 0.9024 | −0.2664 | 3.575 | 0.0090 | 6950 s |
| Potsdam (14 rasters) | none (A1 `linear`, substitute baseline) | 10 | 1 | 0.6407 | 1.4075 | +0.6146 | 5.245 | 0.0400 | see Table 3 |
| Potsdam (14 rasters) | shifted_max | 10 | 4 | 0.8786 | 1.8984 | +0.8772 | 8.065 | 0.0590 | 12330 s |
| Potsdam (14 rasters) | shifted_mean | 10 | 4 | 0.6247 | 1.2458 | +0.6143 | 5.095 | 0.0421 | 12337 s |
| Potsdam (14 rasters) | shifted_median | 10 | 4 | 0.6113 | 1.2278 | +0.6007 | 4.745 | 0.0389 | 12376 s |
| Potsdam (14 rasters) | **shifted_min** | 10 | 4 | **0.4482** | **0.9137** | +0.3783 | **3.595** | **0.0257** | 12335 s |
| Potsdam (14 rasters) | shifted_trimmed_mean | 10 | 4 | 0.6111 | 1.2281 | +0.6003 | 4.735 | 0.0392 | 12354 s |

Source: `experiments/dales_dtm_pixel_loss_20k_resume12000_aug_20260702_121826/dales_01m_dtm/evaluation_full_test{,_shifted_max,_shifted_mean,_shifted_median,_shifted_min}/results.json`;
`.../dales_01m_dtm/evaluation_full_test_shifted_trimmed_mean/results.json` (stage C1);
`experiments/potsdam_dtm_pixel_loss_20k/evaluation_full_test_shifted_{median,trimmed_mean,mean,min,max}/results.json`
(stage C2); per-mode wall clocks from the stage-marker timestamps in
`logs/ablation/full_20260913_150956/C2.log`.

Same bias caveat as Table 3: `shifted_max` has the best DALES MAE (0.4827) but flips the
bias from −0.296 to +0.121, and its RMSE (0.9544) is worse than `shifted_median` (0.8980).
The 2026-09-09 summary report cites 0.4827 as the best DALES number; the caveat added
here is that it wins by bias flip, not by noise reduction.
Cost: N offsets means N× the diffusion work, so the 4-offset rows cost 4× the baseline.

The Potsdam sweep confirms the bias mechanism on the second dataset and confirms that it
**reverses direction**. Potsdam's bias is positive, so `shifted_min` wins there — and
unlike DALES it wins on every column (MAE 0.4482, RMSE 0.9137, P99 3.595, %>2 m 0.0257),
because Potsdam's bias is large relative to its noise. `shifted_max`, the DALES winner,
is the *worst* Potsdam mode (0.8786, nearly double). There is therefore no defensible
default fusion mode across datasets: the right choice is the extremum opposite in sign to
the model's bias, which has to be measured per model.

Excluding the sign-sensitive min/max, the three averaging modes fall within 0.014 m of one
another on Potsdam (median 0.6113, trimmed_mean 0.6111, mean 0.6247) and within 0.005 m on
DALES. `shifted_trimmed_mean` (stage C1, the last of the six supported modes to be run,
so all six are now measured) is statistically indistinguishable from `shifted_median` on
both datasets and does not justify its extra configuration surface.

Shifted-grid fusion beats single-grid blending on both datasets, comparing only rows with
matching step counts: on Potsdam, best fusion 0.4482 vs best blending 0.5522 (both 10
steps); on DALES, best fusion 0.4827 vs best blending 0.5844 (both 50 steps, Table 3).
It costs 4× the diffusion work for that gain.

The Potsdam `none` row is the A1 `linear` 10-step run, not a C2 output: stage C2 swept the
five `shifted_*` modes only. It matches the fusion rows' tiling (tile 512, overlap 128,
blend linear, single grid) but was produced by `tools/run_blending_experiment.py` rather
than `tools/infer.py`. Treat it as indicative rather than like-for-like, though the
agreement analysis under Table 3 suggests the two tools do not differ materially.

---

## Table 5 — Tile overlap (DALES)

DALES 11-raster test split, 4990 × 4990 px images at 0.1 m, tile 512, blend `linear`,
fusion `none`, percentile normalization.

| overlap (px) | stride (px) | tiles per 4990² image | Steps | MAE (m) | RMSE (m) | Bias (m) | P99 (m) | %err >2 m |
|---|---|---|---|---|---|---|---|---|
| 0 | 512 | 100 | 50 | 0.6675 | 1.1088 | −0.2841 | 4.205 | 0.0106 |
| 64 | 448 | 121 | 10 | 0.6594 | 1.1342 | −0.2682 | 4.565 | 0.0123 |
| 128 (baseline) | 384 | 169 | 50 | 0.6092 | 1.0433 | −0.2962 | 4.005 | 0.0089 |
| 256 | 256 | 361 | 10 | **0.5688** | **0.9320** | −0.2828 | **3.695** | **0.0087** |

Source: `.../dales_01m_dtm/evaluation_full_test_no_overlap/results.json` and
`.../dales_01m_dtm/evaluation_full_test/results.json` under
`experiments/dales_dtm_pixel_loss_20k_resume12000_aug_20260702_121826/`;
overlap 64 / 256 rows from stage C3 of `scripts/ablation_vae_fusion.sh`.

MAE decreases monotonically with overlap: 0.6675 (0 px) → 0.6594 (64) → 0.6092 (128) →
0.5688 (256), and RMSE, P99 and %>2 m all follow. More overlap is better, with no turning
point inside the range tested.

The gain is not worth its cost at the top end. Doubling overlap from 128 to 256 buys
0.040 m of MAE for 2.14× the tiles (169 → 361), whereas 0 → 128 bought 0.058 m for 1.69×.
Measured wall clock: 1334 s for the 11-raster split at overlap 64, 3535 s at overlap 256.
`configs/datasets/dales_01m_dtm.yaml` defaults to overlap 256 while the frozen experiment
config uses 128, so the existing baseline does not match the dataset default — the
dataset default is the more accurate of the two, and this sweep supports it.

Overlap and step count trade against each other unequally: overlap 256 at 10 steps
(0.5688) beats overlap 128 at 50 steps (0.6092), i.e. spending compute on overlap pays
where spending it on diffusion steps does not (Table 7).
Tile counts are for a 4990² raster; three of the eleven DALES rasters are 4993 px wide and
take 132 tiles at overlap 64 rather than 121.

---

## Table 6 — Cost

| Stage | What it produces | Wall clock | Status |
|---|---|---|---|
| A2 | Tiling provenance audit (Table 8) | 0 s | ok |
| B2_potsdam | Potsdam VAE ceiling, 2 VAEs × 2016 tiles (Table 1) | 947 s | ok |
| B2_dales | DALES VAE ceiling, 2 VAEs × 891 tiles (Table 1) | 1065 s | ok |
| B2_nb | NB VAE ceiling, 2 VAEs × 3402 tiles (Table 1) | 4040 s | ok |
| C2probe | Potsdam fusion feasibility probe, 1 raster | 881 s | ok |
| C1 | DALES `shifted_trimmed_mean`, 10 steps (Table 4) | 6950 s | ok |
| C3 | DALES overlap 64 / 256, 10 steps (Table 5) | 4869 s | ok |
| A1 | Blending re-run, 5 methods × 2 datasets, 10 steps (Table 3) | 6681 s | ok |
| C2 | Potsdam fusion, 5 shifted modes, 10 steps (Table 4) | 61732 s | ok |
| **Total** | 2026-09-13 15:09:56 → 2026-09-14 15:22:41 | **87 165 s (24 h 13 min)** | 9/9 ok |

Source: `logs/ablation/full_20260913_150956/summary.tsv`.

Wall clocks are per stage on one RTX 3090 (GPU 1, `CUDA_DEVICE_ORDER=PCI_BUS_ID`).
Shifted-grid fusion with 4 offsets costs 4× the diffusion work of a single-grid run, so
stage C2 alone is 71 % of the total: its five modes took 12330–12376 s each, i.e. ~3 h 26
min per mode for 14 rasters × 4 grids × 256 tiles. Within C3, overlap 64 cost 1334 s and
overlap 256 cost 3535 s for the same 11 rasters.
Stage A2 is 0 s because the audit only reads existing YAML/JSON on disk.
C2probe exists because Potsdam is a percentile-normalized model whose denormalization
bounds are per tile, so it was not obvious that reducing across shifted grids after
denormalization would work at all; it produced a valid 6000×6000 DTM on one raster and
cleared C2 to run.

---

## Table 7 — Diffusion steps (previously measured, cited only)

Model `experiments/dales_dtm_pixel_loss_1024_base_aug_20260703_135941/dales_01m_dtm`,
single DALES image `5120_54445.tif`, tile 1024 / overlap 256, blend `linear`, fusion
`none`, percentile normalization.

| Steps | Inference time (s) | MAE (m) | RMSE (m) | Mean error (m) | Median error (m) | P95 (m) | P99 (m) |
|---|---|---|---|---|---|---|---|
| 5 | N/A (cached) | 1.4220 | 1.7566 | −1.0704 | −1.1150 | 3.4150 | 4.4050 |
| 10 | 160.4 | 1.4427 | 1.7747 | −1.1081 | −1.1550 | 3.4250 | 4.4250 |
| 15 | 214.2 | 1.4533 | 1.7834 | −1.1179 | −1.1650 | 3.4450 | 4.4250 |
| 20 | 267.3 | 1.4388 | 1.7702 | −1.0972 | −1.1450 | 3.4250 | 4.4250 |
| 30 | 373.6 | 1.4224 | 1.7555 | −1.0760 | −1.1150 | 3.3750 | 4.4650 |
| 40 | 477.1 | 1.4212 | 1.7531 | −1.0752 | −1.1450 | 3.4150 | 4.4150 |
| 50 | 583.9 | 1.4267 | 1.7639 | −1.0779 | −1.1250 | 3.4250 | 4.4750 |
| 60 | 689.7 | 1.4368 | 1.7681 | −1.1023 | −1.1450 | 3.4250 | 4.4150 |
| 70 | 792.7 | 1.4520 | 1.7867 | −1.1002 | −1.1550 | 3.4450 | 4.4750 |

Source: `docs/reports/2026-07-06-dales-inference-steps-benchmark.md`. Reproduced
verbatim, not re-measured; it is also restated in
`2026-09-12-experiments-and-baselines.md` § "inference steps". That report and the
2026-07-06 benchmark are the authoritative copies — it appears here only because the
choice of 10 steps for every new run in Tables 1–6 rests on it.

MAE is flat across 5–70 steps (1.42 → 1.45) while inference time scales ~5×, which is why
all new runs in this report use 10 steps. Tables 3–5 therefore mix 10-step and 50-step
rows; the `Steps` column identifies which is which, and rows with different step counts
should not be compared as if they came from one sweep.

---

## Table 8 — Provenance / reproducibility audit

| Provenance source | Runs | Meaning |
|---|---|---|
| `inference_run.yaml` | 6 | Exact per-run snapshot present; fully reproducible |
| experiment `config.yaml` (no run snapshot) | 37 | Params inferred from the frozen experiment config |
| UNRECOVERABLE (no `blending_run.yaml`) | 10 | Blending runs with no snapshot; exact config lost |
| **Total audited** | **53** | 25 evaluation, 18 inference, 10 blending |

Source: `tools/audit_tiling_params.py`, output at
`logs/ablation/full_20260913_150956/A2_tiling_params.tsv`.

Only 3 of the 53 runs deviate from tile 512 / overlap 128, and all 3 use tile 1024 /
overlap 256: `dales_dtm_pixel_loss_1024_base_aug_20260703_135941/.../inference_steps` and
the two `..._steps10` runs under
`dales_dtm_pixel_percentile_1024_lr1e6_baseweights_from_best_2000_20260706/`. All three
belong to crop-1024 experiments outside Tables 1–6, so those tables are internally
consistent on tiling.
`tools/run_blending_experiment.py` now writes `blending_run.yaml`; it did not when the
10 unrecoverable runs were produced.

---

## Superseded / do-not-cite data

| Artefact | Problem | Disposition |
|---|---|---|
| `experiments/vae_reconstruction_nb_test/summary.json` | NB MAE 0.1839; no record of which LoRA was used; producing script no longer in repo | superseded by Table 1; do not cite |
| `experiments/vae_reconstruction_nb_test_trained_p1p99/summary.json` | NB MAE 0.0124 for nominally identical settings — contradicts the file above; no LoRA record | superseded by Table 1; do not cite |
| `experiments/vae_reconstruction_1024_compare/metrics.csv` | A single 1024 patch only (base 0.4368 m, LoRA 0.0891 m, already in metres) | citable only as a clearly labelled single-patch spot check |

Source: the three files listed in column 1.

The two NB reconstruction summaries disagree by 15×, and neither records `lora_path`, so
neither can be attributed to a VAE. `tools/eval_vae_reconstruction_split.py` records
`lora_path` in `run_manifest.json` specifically to prevent a repeat.
Stage B2_nb now settles which of the two was which: its base-VAE result (0.9510) and its
LoRA result (0.0128) show the 0.0124 file was a LoRA run and the 0.1839 file was neither
— it matches no configuration measured here, so it stays do-not-cite rather than being
reattributed.

---

## Reproduction

| Tool | Role | Notes |
|---|---|---|
| `scripts/ablation_vae_fusion.sh --full` | Stage runner for A2, B2_potsdam, B2_dales, B2_nb, C2probe, C1, C3, A1, C2 | Idempotent; writes `logs/ablation/<run>/summary.tsv` with per-stage wall clock. `--smoke` runs plumbing checks only |
| `tools/eval_vae_reconstruction_split.py` | VAE ceiling over a whole split (Table 1) | Arbitrary `--vae NAME=PATH` list (`none` = base VAE); metrics in metres, each tile denormalized with its own percentile bounds before accumulation; records `lora_path` in `run_manifest.json` |
| `tools/audit_tiling_params.py` | Tiling params/provenance of every existing run (Table 8) | Output `A2_tiling_params.tsv` |
| `tools/build_ablation_tables.py` | Assembles these tables from disk | |
| `tools/run_blending_experiment.py` | Blending sweep (Table 3) | Now accepts `--steps` and writes `blending_run.yaml` provenance; it did not before |

Run configuration for all **new** runs in this report: conda env `dsm`, GPU 1 (RTX 3090)
with `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `num_steps=10`, 4 fusion offsets (default
half-stride), tile size 512, tile overlap 128 unless the table states otherwise.
Pre-existing rows reproduced here were run at 50 steps under the same tiling.

---

## Conclusions

1. **The VAE is not the bottleneck.** With its LoRA the reconstruction ceiling is
   0.008–0.08 m against 0.60–1.82 m end-to-end (Table 2). Further VAE work cannot move
   the product; the ControlNet and the sampler own the remaining error.
2. **The base VAE would be**, consuming 41–77 % of the current error budget, which is why
   the de-scoped base-VAE ControlNet retrain remains unattractive.
3. **Fusion and blending winners are bias artefacts, not better estimators.** The winning
   extremum is whichever opposes the model's bias sign, and it inverts between datasets
   (`min` on Potsdam, `max` on DALES). Do not ship a global default; either measure bias
   per model or, better, remove the bias at its source — a calibrated model should make
   the averaging modes win.
4. **Averaging modes are interchangeable**; `shifted_trimmed_mean`, now measured, adds
   nothing over `shifted_median`.
5. **Overlap is the one monotone knob** (0.6675 → 0.5688 from overlap 0 to 256) and buys
   more per unit compute than diffusion steps do, though with diminishing returns past
   128 px.
6. **One loose end.** No true single-grid Potsdam baseline was run at 10 steps through
   `tools/infer.py`; Table 4 substitutes the A1 `linear` row, which is produced by a
   different tool. A single `fusion_mode=none` inference on Potsdam would remove the
   substitution. The previously suspected Potsdam harness discrepancy is **not** a loose
   end — it resolves to fusion mode plus step count, as shown under Table 3.
