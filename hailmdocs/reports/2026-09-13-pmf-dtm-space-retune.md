# PMF re-tuned in DTM space: closing the PMF-vs-SMRF/SBM comparability caveat

**Date:** 2026-09-13
**Status:** frozen point-in-time record. Numbers are read from the result directories
named below; nothing here is kept in sync with later code or runs.

Closes open item 1 of
[2026-09-12-smrf-sbm-baseline-completion](2026-09-12-smrf-sbm-baseline-completion.md) §4
and open item 4 of
[2026-09-12-experiments-and-baselines](2026-09-12-experiments-and-baselines.md) §, both of
which recorded that PMF-in-DTM-space had never been run. Until now the stored PMF results
(`morph_dales/`, `morph_nb/`, and the 2026-06-27 Potsdam report) were tuned on **nDSM MAE**
while SMRF and SBM were tuned on **DTM MAE**, so every published PMF-vs-SMRF/SBM comparison
carried an "approximate, not apples-to-apples" caveat.

PMF has now been tuned and evaluated on DTM MAE across all five evaluation groups. **The
caveat can be dropped, and dropping it changes no previously stated conclusion.**

All metrics in metres, target absolute DTM, error sign = prediction − reference.

## 1. Headline findings

1. **Re-tuning in DTM space barely moves PMF.** On all three tuning runs the grid selected
   the same window schedule and thresholds as the nDSM-tuned fits; only
   `gaussian_sigma_m` changed (§3). DALES and NB metrics shift by <0.02 m, within noise,
   and marginally *worse*.
2. **The ranking is unchanged and now directly comparable**: SMRF beats PMF on every
   group; PMF beats SBM everywhere except DALES RMSE (§2).
3. **The old Potsdam PMF figure (MAE 4.262 / RMSE 10.354) should not be read as a
   like-for-like predecessor of the 0.417 / 1.510 recorded here.** Two things differ, not
   one: metric space, and the `fill_nodata` EDT fix. See §4 — the fix, not the retune, is
   the likely main driver.
4. **PMF · Des Moines OOM-kills when run in the same process as the rest of the
   Potsdam group**, on a 31 GB machine. Run per-scene it completes fine (§5).

## 2. Results — all methods tuned on DTM MAE

MAE / RMSE in metres. SMRF and SBM columns are read from `smrf_dtm_*`, `sbm_dtm_*`,
`smrf_potsdam`, `sbm_potsdam` as recorded in the 09-11 and 09-12 reports.

| Group | n | PMF (DTM-tuned, **new**) | SMRF | SBM |
|---|---:|---|---|---|
| DALES | 11 | 0.3157 / 1.3875 | **0.2455 / 1.1509** | 0.3678 / 1.3566 |
| NB | 42 | 3.8511 / 5.5409 | **2.9345 / 4.5106** | 6.9485 / 9.1909 |
| Potsdam test | 14 | 0.4171 / 1.5104 | **0.2571 / 0.6955** | 0.4648 / 1.4792 |
| Des Moines | 1 | 1.0845 / 4.6030 | **0.8954 / 4.1834** | blocked (memory) |
| Kho Xang | 1 | 0.5766 / 1.2901 | **0.3644 / 0.6712** | 0.9687 / 2.5821 |

Mean error, PMF DTM-tuned: DALES +0.2325, NB +3.7968, Potsdam test +0.1301,
Des Moines +1.0752, Kho Xang +0.4879. All positive — PMF leaves the DTM above true ground,
the expected residual-building-height signature.

### New vs prior PMF rows

| Group | DTM-tuned (new) | nDSM-tuned (prior report) | Δ MAE |
|---|---|---|---|
| DALES | 0.3157 / 1.3875 | 0.3066 / 1.3303 | +0.009 |
| NB | 3.8511 / 5.5409 | 3.8400 / 5.5289 | +0.011 |
| Potsdam test | 0.4171 / 1.5104 | 4.262 / 10.354 † | not comparable (§4) |

† nDSM-space, and from a superseded pre-`fill_nodata`-fix run.

**Sign-convention note.** The prior rows give DALES mean error −0.2191 and NB −3.7852,
where this report gives +0.2325 and +3.7968. Same magnitude, opposite sign: those were
nDSM-space, and a DTM predicted too high yields a derived nDSM too low. Not a regression.

## 3. Selected parameters

Grid unchanged (324 combinations, `build_grid("pmf")`). Only `gaussian_sigma_m` differs
from the nDSM-tuned fits — every other selected value is identical.

| Run | Windows (m) | `initial_threshold_m` | `slope` | `max_threshold_m` | `gaussian_sigma_m` |
|---|---|---|---|---|---|
| DALES (new) | [2, 4, 8, 16, 32] | 0.15 | 0.05 | 1.0 | **0.5** (was 1.0) |
| NB (new) | [2, 4, 8, 16, 32] | 0.15 | 0.03 | 1.0 | **0.5** (was 1.0) |
| Potsdam (new) | [2, 4, 8, 16, 32] | 0.5 | 0.05 | 2.0 | **0.0** (was 1.0) |

Potsdam validation DTM MAE at the selected point: 0.4933 (324 combinations, 170 s,
6 val rasters, decimation 10). DALES/NB tuned on 32 val patches, decimation 2.

That the objective swap moves only the smoothing parameter is the substantive result here:
PMF's ground-classification parameters are insensitive to whether the score is taken in
DTM or nDSM space, which is why the caveat turned out to be harmless.

## 4. Why the Potsdam PMF number moved so far, and what not to conclude

The 09-12 report carries PMF · Potsdam at nDSM MAE 4.262 / RMSE 10.354, mean error
+3.965. This report records DTM MAE 0.4171 / RMSE 1.5104, mean error +0.1301. **Do not
attribute that gap to the retune.** Two independent changes separate the runs:

1. **Metric space.** The old figure is nDSM-space; this one is DTM-space.
2. **The `fill_nodata` EDT fix**, which 09-12 §"Superseded PMF runs (do not cite)" already
   flags as invalidating the pre-fix PMF runs. The old +3.965 m nDSM mean error is the
   signature of the prefill bug it fixed: nodata holes filled at 0 m dragged the DTM far
   below ground, inflating the derived nDSM.

Supporting evidence that the fix dominates: **Des Moines is essentially unchanged**
(1.0845 / 4.6030 here vs 1.076 / 4.587 in the 06-27 report — and with the sign flip,
+1.0752 vs −1.065). Des Moines has no large nodata holes, so the fill fix does nothing
there; Potsdam does, so it moves a lot. Isolating the two factors would need a re-run of
the old parameters under the fixed code, which was **not** done.

## 5. Memory: PMF · Des Moines cannot share a process with the Potsdam group

Two attempts to run the Potsdam group as one process (`run_morphological_baseline.py
--method pmf`, the `run_morph_all.sh` path) were OOM-killed by the system on a 31 GB
machine, both at the Des Moines scene. Both were killed with an empty log — stdout is
block-buffered through a pipe, so the progress trace was lost; `python -u` is required to
diagnose this class of failure.

Des Moines is 12000×18750 (0.9 GB per float32 band). PMF's `fill_nodata` calls
`distance_transform_edt(..., return_indices=True)`, which allocates int64 index arrays of
~3.6 GB at that size, on top of the ~8 live full-resolution bands `evaluate_scene` holds.
SMRF and SBM do most of their work on a block-min downsampled grid
(`working_cell_m` 0.5), which is why they cleared the same group in one process.

**Workaround used**, and what produced the numbers above: each scene evaluated in its own
process via single-scene mode with `--params_json`, so peak memory is bounded by one
scene. Des Moines then completes without incident. The Potsdam test aggregate was computed
from the 14 per-scene JSONs with the same pixel-weighted formulas the script uses
(p95/p99/median are unweighted scene means, as in the script).

This is a real limitation of the PMF path on large rasters, not a machine fluke, and it is
adjacent to the still-open SBM memory-scaling limit in 09-12 §4. Neither is fixed.

## 6. Result directories

- `results/baselines/pmf_dtm_dales/` — full run, aggregate CSV/JSON as usual
- `results/baselines/pmf_dtm_nb/` — full run, aggregate CSV/JSON as usual
- `results/baselines/pmf_dtm_potsdam/` — per-scene layout: `per_scene/*.json` (14 Potsdam
  tiles + `des_moines`), `metrics_khoxang.json`, `best_parameters.json`, and a
  hand-built `morph_test_metrics_aggregate.json`. **No** `morph_test_metrics_per_scene.csv`
  / `morph_height_bin_metrics.csv` for this group — single-scene mode does not emit them,
  so height-bin metrics are missing for the Potsdam group only.
- Historic nDSM-tuned runs left untouched at `morph_dales/`, `morph_nb/`.
- Logs: `results/baselines/logs/pmf_dtm_*.log`.

## 7. Open items

1. **Height-bin metrics missing for the PMF Potsdam group** (§6), because the per-scene
   workaround bypasses the aggregating code path. DALES and NB have them.
2. **The nodata-fix vs metric-space confound on Potsdam is not isolated** (§4).
3. **PMF `fill_nodata` memory on large rasters is unfixed** (§5). A block-wise or
   float32-index EDT would remove the need for the per-scene workaround.
4. **SBM · Des Moines still blocked**, unchanged from 09-12.
