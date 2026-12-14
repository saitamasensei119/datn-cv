# Fixing SBM's Des Moines memory-scaling OOM, and the resulting number

**Date:** 2026-09-15
**Status:** frozen point-in-time record. Numbers are read from the result directory named
below; nothing here is kept in sync with later code or runs.

Closes open item 2 of
[2026-09-12-smrf-sbm-baseline-completion](2026-09-12-smrf-sbm-baseline-completion.md) §3.2/§5
("Fix `_sbm_block_ground` for large rasters ... if an SBM · Des Moines number is wanted"),
repeated in [2026-09-12-experiments-and-baselines](2026-09-12-experiments-and-baselines.md) §6
item 3.

## 1. The bug and the fix

`_sbm_block_ground()` (`results/baselines/run_morphological_baseline.py`) reshapes the whole
padded working grid into a `(n_blocks, block_px**2)` float64 array — same total element count
as the scene, just re-shaped — and carries half a dozen same-sized temporaries (`residual`,
`order`, `z_sorted`, `g1`, `rank`, `keep`) through argsort/cumsum/skewness steps, all at once.
On Potsdam/DALES/NB/Kho Xang (≤ 6 M valid px working grid) this is a few hundred MB; on Des
Moines (900 MB GeoTIFF, 12000 × 18750 px, `block_size_m=80` → `block_px=80`) it is a
225,600,000-element array, i.e. ~1.7 GiB *per temporary*, several alive at once. Previous
sessions confirmed this OOMs (silently without a memory cap, or with a caught
`_ArrayMemoryError` under `ulimit -v 20 GB`).

The blocks in that array are independent of each other (each is detrended and
skewness-balanced on its own), so nothing requires processing all of them in one shot. The fix
chunks the same computation over block-rows, bounded by a new `max_chunk_cells` parameter
(default 4,000,000, threaded through `sbm_dtm` → `_sbm_block_ground`): small scenes still fit
in a single chunk (no behavior change, verified below), while Des Moines processes in ~75
chunks per offset instead of one. Peak per-chunk temporary is ~25 MB regardless of scene size.
No other change to the algorithm — chunking block-rows doesn't change any per-block
computation, so results are exact, not approximate.

Added `tests/test_smrf_sbm_filters.py::test_sbm_chunking_does_not_change_the_result`, which
runs the same scene through `sbm_dtm` with `max_chunk_cells=10_000_000` (one chunk) and
`max_chunk_cells=1` (smallest possible chunk, forcing one block-row at a time) and asserts
`np.array_equal` on the output DTM. Full suite (`pytest -q`, CPU-only) passes.

## 2. Verification before the full run

Per-repo convention, a smoke test preceded the full 900 MB run: a 4000×4000 crop of the Des
Moines DSM/nDSM/DTM (16 M valid px, no nodata in this window) through the same CLI path
(`--method sbm --params_json results/baselines/sbm_potsdam/best_parameters.json`). It finished
in 13.6 s wall clock, peak RSS 1.26 GB, and returned sane metrics (MAE 0.31 m on this window),
confirming the chunked path runs end-to-end on real data before committing to the full scene.

## 3. Full-scene result

Ran (single-scene CLI mode, tuned parameters reused from `sbm_potsdam/best_parameters.json` —
the same Potsdam-val-tuned parameters already used for the Potsdam Test + Kho Xang SBM numbers
in the 09-12 report, since Des Moines belongs to that same "Potsdam-group" scene set):

```
python results/baselines/run_morphological_baseline.py \
  --method sbm \
  --params_json results/baselines/sbm_potsdam/best_parameters.json \
  --input_dsm datasets/des_moines_city/dsm/des_moines.tif \
  --ref_ndsm datasets/des_moines_city/ndsm/des_moines.tif \
  --ref_dtm datasets/des_moines_city/dtm/des_moines.tif \
  --output_dir results/baselines/sbm_potsdam_des_moines \
  --save_rasters true
```

`block_size_m=80.0, block_overlap_frac=0.5, detrend=plane, min_ground_frac=0.05,
skew_target=-0.15, working_cell_m=0.5, elevation_threshold_m=0.05, elevation_scaler=1.25,
low_outlier_thresh_m=1.0, gaussian_sigma_m=0.0`.

Completed in 3 min 19 s wall clock, peak RSS 20.6 GB, no swap. That peak is not the SBM step —
it comes from the full-resolution ground-interpolation/EDT fill (`interpolate_ground` /
`fill_nodata`) shared by every method (PMF/SMRF/SBM) on a 225 M-pixel scene, the same cost
SMRF already paid successfully on this scene per the 09-12 report. The machine had 31 GB total
/ 26 GB free at the time, so this fits with margin but is worth knowing before running
alongside another memory-heavy job.

| Method | Scene | Valid px | MAE | RMSE | Mean err | p95 | p99 |
|---|---|---|---|---|---|---|---|
| SMRF (09-12 report) | Des Moines | 225,000,000 | **0.8954** | **4.1834** | +0.8839 | 5.6663 | 20.2212 |
| **SBM (this report)** | **Des Moines** | **225,000,000** | **1.1340** | **4.9058** | +1.0999 | 7.4502 | 22.3842 |

SBM is worse than SMRF on Des Moines, same as on every other dataset/scene evaluated so far
(DALES, NB, Potsdam Test, Kho Xang, per the 09-12 report) — this closes the gap without
changing that conclusion.

Metrics: `results/baselines/sbm_potsdam_des_moines/single_scene_metrics.json`. Rasters:
`results/baselines/sbm_potsdam_des_moines/rasters/des_moines/{DTM_pred,nDSM_pred_clipped,
error_signed,error_abs}.tif`.

## 4. What was deliberately left alone

- `results/baselines/sbm_potsdam/` (the frozen Potsdam Test + Kho Xang SBM aggregate from the
  09-12 report) was **not** touched or re-run; this Des Moines number lives in a separate
  `sbm_potsdam_des_moines/` directory rather than being merged into that aggregate's `"note"`
  field. Whoever next needs a single merged SBM aggregate covering all three scenes in that
  group should fold this number in then, rather than assume it already is.
- The PMF-in-DTM-space re-run (open item 1 of the same prior reports) is unrelated to this fix
  and remains open.

## Sources

- `results/baselines/run_morphological_baseline.py` (`_sbm_block_ground`, `sbm_dtm`) — code
  change, uncommitted at time of writing along with the rest of this session's working tree.
- `tests/test_smrf_sbm_filters.py::test_sbm_chunking_does_not_change_the_result`
- `results/baselines/sbm_potsdam_des_moines/{single_scene_metrics.json,best_parameters.json,rasters/des_moines/}`
- `results/baselines/sbm_potsdam/best_parameters.json` (reused, unmodified)
