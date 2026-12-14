> **Frozen record — not maintained.**  
> Recorded 2026-06-06. This file documents the state of the project on that date. Commands, paths and metrics in it have *not* been re-verified against later code, so treat them as history rather than instructions.  
> For current usage see [README.md](../../README.md) and [AGENTS.md](../../AGENTS.md).

---

# Tổng hợp kết quả so sánh DTM target vs nDSM target

Ngày tổng hợp: 2026-06-06

## Protocol

- Train dataset: Potsdam.
- Training budget: tối đa 20,000 iterations.
- Checkpoint dùng để infer/eval: `best_model` theo validation trong mỗi run 20k.
- Output so sánh chính: nDSM.
- DTM model được quy đổi sang nDSM bằng `nDSM = DSM - DTM_pred`.
- nDSM model dùng trực tiếp `pred_ndsm.tif`.
- DTM target dùng normalization `percentile`.
- nDSM target dùng normalization `log_global`.
- Eval trên 3 tập:
  - Potsdam raster test, không dùng patches.
  - Des Moines full city, 1 raster lớn.
  - Kho xăng full site, 1 raster lớn.
- Infer cả 3 tập đều dùng tiling.
- Metric chính:
  - MAE, MSE, RMSE.
  - Mean Error, Median Error.
  - P95/P99 Abs Error.
  - Fraction Error `> +2m`, `< -2m`, `> +5m`, `< -5m`.
- Metric theo độ cao vật thể:
  - Lưu trong `elevation_analysis.csv`.
  - Bins được tính theo GT nDSM.

## Experiment đã dùng

| Loss | Train target | Norm | Experiment | Ghi chú |
|---|---|---|---|---|
| Pixel | DTM | percentile | `experiments/potsdam_dtm_pixel_loss_20k` | `best_model` tại step 20000 |
| Pixel | nDSM | log_global | `experiments/potsdam_pixel_loss_fixed_20k` | `best_model` tại step 20000 |
| MSDAG | DTM | percentile | `experiments/potsdam_dtm_msdag_loss_20k` | `best_model` tại step 14000 trong run 20k |
| MSDAG | nDSM | log_global | `experiments/potsdam_msdag_loss_20k` | `best_model` tại step 20000 |

Ghi chú cho `potsdam_dtm_msdag_loss_20k`: model đã được train tới 20,000 iterations và checkpoint 20000 có tồn tại, nhưng best validation checkpoint nằm ở step 14000. Theo protocol hiện tại, dùng `best_model` là hợp lệ.

## Bảng kết quả chính

Tất cả metric dưới đây đều tính trên nDSM output.

| Loss | Train target | Norm | Experiment | Eval set | MAE | RMSE | Mean Err | Median Err | P95 Abs | P99 Abs | >+2m | <-2m | >+5m | <-5m |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pixel | DTM | percentile | `potsdam_dtm_pixel_loss_20k` | Potsdam raster test | 0.422570 m | 1.148325 m (±0.699851) | -0.396102 m | -0.050273 m | 1.629557 m | 5.025332 m | 0.000036 | 0.035885 | 0.000000 | 0.010131 |
| Pixel | DTM | percentile | `potsdam_dtm_pixel_loss_20k` | Des Moines full city | 2.151025 m | 3.663989 m | 2.072729 m | 0.887414 m | 8.207012 m | 13.619617 m | 0.349401 | 0.000309 | 0.133490 | 0.000000 |
| Pixel | DTM | percentile | `potsdam_dtm_pixel_loss_20k` | Kho xăng full site | 0.394531 m | 0.589133 m | -0.116897 m | -0.097312 m | 0.974886 m | 1.768359 m | 0.005879 | 0.000000 | 0.001005 | 0.000000 |
| Pixel | nDSM | log_global | `potsdam_pixel_loss_fixed_20k` | Potsdam raster test | 4.129173 m | 5.422792 m (±0.899216) | +3.609107 m | +2.649686 m | 10.627256 m | 12.608231 m | 0.584973 | 0.032933 | 0.287958 | 0.015470 |
| Pixel | nDSM | log_global | `potsdam_pixel_loss_fixed_20k` | Des Moines full city | 10.667443 m | 11.219836 m | 9.888892 m | 11.546116 m | 12.055977 m | 13.040094 m | 0.945994 | 0.031960 | 0.909149 | 0.022610 |
| Pixel | nDSM | log_global | `potsdam_pixel_loss_fixed_20k` | Kho xăng full site | 6.424731 m | 7.679280 m | 6.410843 m | 5.675449 m | 14.181727 m | 19.070169 m | 0.892180 | 0.000977 | 0.572993 | 0.000155 |
| MSDAG | DTM | percentile | `potsdam_dtm_msdag_loss_20k` | Potsdam raster test | 0.439438 m | 1.163008 m (±0.693703) | -0.419146 m | -0.072087 m | 1.676365 m | 5.054162 m | 0.000043 | 0.036698 | 0.000000 | 0.010205 |
| MSDAG | DTM | percentile | `potsdam_dtm_msdag_loss_20k` | Des Moines full city | 2.132424 m | 3.649896 m | 2.048303 m | 0.851344 m | 8.202371 m | 13.602070 m | 0.345776 | 0.000308 | 0.132594 | 0.000000 |
| MSDAG | DTM | percentile | `potsdam_dtm_msdag_loss_20k` | Kho xăng full site | 0.409052 m | 0.600605 m | -0.162032 m | -0.126792 m | 0.999429 m | 1.708741 m | 0.005433 | 0.000000 | 0.001011 | 0.000000 |
| MSDAG | nDSM | log_global | `potsdam_msdag_loss_20k` | Potsdam raster test | 2.719502 m | 3.366019 m (±0.538242) | +2.254792 m | +2.338494 m | 5.874418 m | 10.028186 m | 0.559926 | 0.029809 | 0.064586 | 0.014290 |
| MSDAG | nDSM | log_global | `potsdam_msdag_loss_20k` | Des Moines full city | 12.079007 m | 12.583888 m | 11.415170 m | 13.120457 m | 13.421807 m | 13.607650 m | 0.956494 | 0.026602 | 0.930914 | 0.018669 |
| MSDAG | nDSM | log_global | `potsdam_msdag_loss_20k` | Kho xăng full site | 3.550048 m | 4.783234 m | 3.355647 m | 2.033422 m | 10.277661 m | 13.038703 m | 0.505970 | 0.014120 | 0.265345 | 0.001807 |

## Nhận xét nhanh

- DTM target tốt hơn nDSM target rất rõ trên cả Pixel và MSDAG khi cùng đánh giá trên nDSM output.
- Trên Potsdam raster test:
  - Pixel DTM: MAE 0.423 m.
  - Pixel nDSM: MAE 4.129 m.
  - MSDAG DTM: MAE 0.439 m.
  - MSDAG nDSM: MAE 2.720 m.
- Trên Des Moines full city:
  - Pixel DTM: MAE 2.151 m.
  - Pixel nDSM: MAE 10.667 m.
  - MSDAG DTM: MAE 2.132 m.
  - MSDAG nDSM: MAE 12.079 m.
- Trên kho xăng full site:
  - Pixel DTM: MAE 0.395 m.
  - Pixel nDSM: MAE 6.425 m.
  - MSDAG DTM: MAE 0.409 m.
  - MSDAG nDSM: MAE 3.550 m.

## Gợi ý bảng cho report

Nên dùng 4 bảng chính trong phần kết quả và 2 bảng phụ trong appendix/supplementary.

### Bảng 1: Cấu hình thí nghiệm

Mục đích: chứng minh so sánh giữa DTM target và nDSM target là công bằng.

| Model | Train target | Norm | Loss | Train data | Max iter | Checkpoint |
|---|---|---|---|---|---:|---|
| Pixel-DTM | DTM | percentile | pixel | Potsdam | 20k | best |
| Pixel-nDSM | nDSM | log_global | pixel | Potsdam | 20k | best |
| MSDAG-DTM | DTM | percentile | msdag | Potsdam | 20k | best |
| MSDAG-nDSM | nDSM | log_global | msdag | Potsdam | 20k | best |

### Bảng 2: Kết quả chính trên Potsdam raster test

Mục đích: đánh giá in-domain trên test set chính của Potsdam.

| Loss | Train target | MAE | RMSE | P95 Abs | Mean Err |
|---|---|---:|---:|---:|---:|
| pixel | DTM | 0.422570 m | 1.148325 m | 1.629557 m | -0.396102 m |
| pixel | nDSM | 4.129173 m | 5.422792 m | 10.627256 m | +3.609107 m |
| msdag | DTM | 0.439438 m | 1.163008 m | 1.676365 m | -0.419146 m |
| msdag | nDSM | 2.719502 m | 3.366019 m | 5.874418 m | +2.254792 m |

### Bảng 3: Kết quả cross-dataset trên Des Moines full city

Mục đích: đánh giá khả năng generalization sang một đô thị lớn chưa dùng để train.

| Loss | Train target | MAE | RMSE | P95 Abs | Mean Err |
|---|---|---:|---:|---:|---:|
| pixel | DTM | 2.151025 m | 3.663989 m | 8.207012 m | 2.072729 m |
| pixel | nDSM | 10.667443 m | 11.219836 m | 12.055977 m | 9.888892 m |
| msdag | DTM | 2.132424 m | 3.649896 m | 8.202371 m | 2.048303 m |
| msdag | nDSM | 12.079007 m | 12.583888 m | 13.421807 m | 11.415170 m |

### Bảng 4: Kết quả cross-dataset trên kho xăng full site

Mục đích: đánh giá khả năng generalization sang khu công nghiệp/kho xăng.

| Loss | Train target | MAE | RMSE | P95 Abs | Mean Err |
|---|---|---:|---:|---:|---:|
| pixel | DTM | 0.394531 m | 0.589133 m | 0.974886 m | -0.116897 m |
| pixel | nDSM | 6.424731 m | 7.679280 m | 14.181727 m | 6.410843 m |
| msdag | DTM | 0.409052 m | 0.600605 m | 0.999429 m | -0.162032 m |
| msdag | nDSM | 3.550048 m | 4.783234 m | 10.277661 m | 3.355647 m |

### Bảng phụ A: Metric đầy đủ

Mục đích: lưu đầy đủ tất cả metric để appendix/supplementary. Bảng này có thể lấy trực tiếp từ phần "Bảng kết quả chính" phía trên hoặc từ các file `results_summary.txt`.

| Dataset | Loss | Target | MAE | MSE | RMSE | Mean | Median | P95 | P99 | >+2m | <-2m | >+5m | <-5m |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

### Bảng phụ B: Theo bins độ cao vật thể

Mục đích: phân tích model sai ở nhóm độ cao vật thể nào. Không nên đưa toàn bộ vào main text vì bảng dài; nên chọn 1-2 dataset quan trọng hoặc đưa vào appendix.

| Dataset | Model | Height bin | Pixels | MAE | RMSE | P95 Abs |
|---|---|---|---:|---:|---:|---:|

Nguồn dữ liệu cho bảng phụ B là các file `elevation_analysis.csv` trong từng thư mục evaluation.

## Đường dẫn kết quả chi tiết

### Pixel DTM - `experiments/potsdam_dtm_pixel_loss_20k`

| Phần | Đường dẫn tương đối |
|---|---|
| Config | `experiments/potsdam_dtm_pixel_loss_20k/config.yaml` |
| Training log | `experiments/potsdam_dtm_pixel_loss_20k/training/training_20260604-153850.log` |
| Training history | `experiments/potsdam_dtm_pixel_loss_20k/training/training_history.png` |
| Potsdam summary | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_ndsm_full_metrics/results_summary.txt` |
| Potsdam JSON | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_ndsm_full_metrics/results.json` |
| Potsdam bins | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_potsdam_tiles_ndsm_full_metrics/elevation_analysis.csv` |
| Des Moines summary | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_full_metrics/results_summary.txt` |
| Des Moines JSON | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_full_metrics/results.json` |
| Des Moines bins | `experiments/potsdam_dtm_pixel_loss_20k/evaluation_des_moines_ndsm_full_metrics/elevation_analysis.csv` |
| Kho xăng summary | `experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval/evaluation_ndsm_full_metrics/results_summary.txt` |
| Kho xăng JSON | `experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval/evaluation_ndsm_full_metrics/results.json` |
| Kho xăng bins | `experiments/potsdam_dtm_pixel_loss_20k/kho_xang_eval/evaluation_ndsm_full_metrics/elevation_analysis.csv` |

### Pixel nDSM - `experiments/potsdam_pixel_loss_fixed_20k`

| Phần | Đường dẫn tương đối |
|---|---|
| Config | `experiments/potsdam_pixel_loss_fixed_20k/config.yaml` |
| Training log | `experiments/potsdam_pixel_loss_fixed_20k/training/training_20260605-020126.log` |
| Training history | `experiments/potsdam_pixel_loss_fixed_20k/training/training_history.png` |
| Potsdam summary | `experiments/potsdam_pixel_loss_fixed_20k/evaluation_potsdam_tiles_full_metrics/results_summary.txt` |
| Potsdam JSON | `experiments/potsdam_pixel_loss_fixed_20k/evaluation_potsdam_tiles_full_metrics/results.json` |
| Potsdam bins | `experiments/potsdam_pixel_loss_fixed_20k/evaluation_potsdam_tiles_full_metrics/elevation_analysis.csv` |
| Des Moines summary | `experiments/potsdam_pixel_loss_fixed_20k/evaluation_des_moines_full_metrics/results_summary.txt` |
| Des Moines JSON | `experiments/potsdam_pixel_loss_fixed_20k/evaluation_des_moines_full_metrics/results.json` |
| Des Moines bins | `experiments/potsdam_pixel_loss_fixed_20k/evaluation_des_moines_full_metrics/elevation_analysis.csv` |
| Kho xăng summary | `experiments/potsdam_pixel_loss_fixed_20k/kho_xang_eval/evaluation_full_metrics/results_summary.txt` |
| Kho xăng JSON | `experiments/potsdam_pixel_loss_fixed_20k/kho_xang_eval/evaluation_full_metrics/results.json` |
| Kho xăng bins | `experiments/potsdam_pixel_loss_fixed_20k/kho_xang_eval/evaluation_full_metrics/elevation_analysis.csv` |

### MSDAG DTM - `experiments/potsdam_dtm_msdag_loss_20k`

| Phần | Đường dẫn tương đối |
|---|---|
| Config | `experiments/potsdam_dtm_msdag_loss_20k/config.yaml` |
| Training log | `experiments/potsdam_dtm_msdag_loss_20k/training/training_20260605-121007.log` |
| Training history | `experiments/potsdam_dtm_msdag_loss_20k/training/training_history.png` |
| Potsdam summary | `experiments/potsdam_dtm_msdag_loss_20k/evaluation_potsdam_tiles_ndsm_full_metrics/results_summary.txt` |
| Potsdam JSON | `experiments/potsdam_dtm_msdag_loss_20k/evaluation_potsdam_tiles_ndsm_full_metrics/results.json` |
| Potsdam bins | `experiments/potsdam_dtm_msdag_loss_20k/evaluation_potsdam_tiles_ndsm_full_metrics/elevation_analysis.csv` |
| Des Moines summary | `experiments/potsdam_dtm_msdag_loss_20k/evaluation_des_moines_ndsm_full_metrics/results_summary.txt` |
| Des Moines JSON | `experiments/potsdam_dtm_msdag_loss_20k/evaluation_des_moines_ndsm_full_metrics/results.json` |
| Des Moines bins | `experiments/potsdam_dtm_msdag_loss_20k/evaluation_des_moines_ndsm_full_metrics/elevation_analysis.csv` |
| Kho xăng summary | `experiments/potsdam_dtm_msdag_loss_20k/kho_xang_eval/evaluation_ndsm_full_metrics/results_summary.txt` |
| Kho xăng JSON | `experiments/potsdam_dtm_msdag_loss_20k/kho_xang_eval/evaluation_ndsm_full_metrics/results.json` |
| Kho xăng bins | `experiments/potsdam_dtm_msdag_loss_20k/kho_xang_eval/evaluation_ndsm_full_metrics/elevation_analysis.csv` |

### MSDAG nDSM - `experiments/potsdam_msdag_loss_20k`

| Phần | Đường dẫn tương đối |
|---|---|
| Config | `experiments/potsdam_msdag_loss_20k/config.yaml` |
| Training log | `experiments/potsdam_msdag_loss_20k/training/training_20260605-180930.log` |
| Training history | `experiments/potsdam_msdag_loss_20k/training/training_history.png` |
| Potsdam summary | `experiments/potsdam_msdag_loss_20k/evaluation_potsdam_tiles_full_metrics/results_summary.txt` |
| Potsdam JSON | `experiments/potsdam_msdag_loss_20k/evaluation_potsdam_tiles_full_metrics/results.json` |
| Potsdam bins | `experiments/potsdam_msdag_loss_20k/evaluation_potsdam_tiles_full_metrics/elevation_analysis.csv` |
| Des Moines summary | `experiments/potsdam_msdag_loss_20k/evaluation_des_moines_full_metrics/results_summary.txt` |
| Des Moines JSON | `experiments/potsdam_msdag_loss_20k/evaluation_des_moines_full_metrics/results.json` |
| Des Moines bins | `experiments/potsdam_msdag_loss_20k/evaluation_des_moines_full_metrics/elevation_analysis.csv` |
| Kho xăng summary | `experiments/potsdam_msdag_loss_20k/kho_xang_eval/evaluation_full_metrics/results_summary.txt` |
| Kho xăng JSON | `experiments/potsdam_msdag_loss_20k/kho_xang_eval/evaluation_full_metrics/results.json` |
| Kho xăng bins | `experiments/potsdam_msdag_loss_20k/kho_xang_eval/evaluation_full_metrics/elevation_analysis.csv` |

## File lệnh dùng để tái chạy

| Phần | Đường dẫn tương đối |
|---|---|
| Shell script tổng hợp | `scripts/run_missing_potsdam_target_evals.sh` |
| Báo cáo thiếu sót ban đầu | `docs/potsdam_target_eval_gap_report.md` |
| Báo cáo kết quả hiện tại | `docs/potsdam_target_eval_results_20k.md` |

## Ghi chú về Git

`.gitignore` đã được cập nhật để giữ lại các phần kết quả cần thiết:

- `docs/potsdam_target_eval_results_20k.md`
- `docs/potsdam_target_eval_gap_report.md`
- `scripts/run_missing_potsdam_target_evals.sh`
- `experiments/*_20k/config.yaml`
- `experiments/*_20k/training/*.log`
- `experiments/*_20k/training/*.png`
- `experiments/*_20k/evaluation_*_full_metrics/results_summary.txt`
- `experiments/*_20k/evaluation_*_full_metrics/results.json`
- `experiments/*_20k/evaluation_*_full_metrics/elevation_analysis.csv`
- `experiments/*_20k/kho_xang_eval/evaluation*_full_metrics/results_summary.txt`
- `experiments/*_20k/kho_xang_eval/evaluation*_full_metrics/results.json`
- `experiments/*_20k/kho_xang_eval/evaluation*_full_metrics/elevation_analysis.csv`
