> **Frozen record — not maintained.**  
> Recorded 2026-07-06. This file documents the state of the project on that date. Commands, paths and metrics in it have *not* been re-verified against later code, so treat them as history rather than instructions.  
> For current usage see [README.md](../../README.md) and [AGENTS.md](../../AGENTS.md).

---

# DALES Steps Benchmark Report
Model: `experiments/dales_dtm_pixel_loss_1024_base_aug_20260703_135941/dales_01m_dtm`
Tested on image: `5120_54445.tif`

## Metrics Comparison Table

| Steps | Inference Time (s) | MAE (m) | RMSE (m) | Mean Error (m) | Median Error (m) | P95 Abs Error (m) | P99 Abs Error (m) |
|---|---|---|---|---|---|---|---|
| 5 | N/A (cached) | 1.4220 | 1.7566 | -1.0704 | -1.1150 | 3.4150 | 4.4050 |
| 10 | 160.4 | 1.4427 | 1.7747 | -1.1081 | -1.1550 | 3.4250 | 4.4250 |
| 15 | 214.2 | 1.4533 | 1.7834 | -1.1179 | -1.1650 | 3.4450 | 4.4250 |
| 20 | 267.3 | 1.4388 | 1.7702 | -1.0972 | -1.1450 | 3.4250 | 4.4250 |
| 30 | 373.6 | 1.4224 | 1.7555 | -1.0760 | -1.1150 | 3.3750 | 4.4650 |
| 40 | 477.1 | 1.4212 | 1.7531 | -1.0752 | -1.1450 | 3.4150 | 4.4150 |
| 50 | 583.9 | 1.4267 | 1.7639 | -1.0779 | -1.1250 | 3.4250 | 4.4750 |
| 60 | 689.7 | 1.4368 | 1.7681 | -1.1023 | -1.1450 | 3.4250 | 4.4150 |
| 70 | 792.7 | 1.4520 | 1.7867 | -1.1002 | -1.1550 | 3.4450 | 4.4750 |

