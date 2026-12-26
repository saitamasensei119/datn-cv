# Danh Mục Hình Ảnh Phục Vụ Slide Báo Cáo ĐATN

> **Mục đích:** Theo dõi toàn bộ hình ảnh, biểu đồ, ảnh trực quan hóa định tính đã có trên máy cục bộ (`d:\datn cv`), đã sinh sẵn trên Server GPU, hoặc đã có script chờ chạy — kèm **nội dung chính xác của từng ảnh**, **vị trí slide gợi ý**, và **ý chính cần nói khi thuyết trình**.
> **Cập nhật lần cuối:** 26/12/2026

---

## Tóm tắt nhanh trạng thái kho ảnh

| Trạng thái | Số lượng | Ghi chú |
| :--- | :---: | :--- |
| **[ĐÃ CÓ TRÊN MÁY]** (`d:\datn cv\*.png`) | **7 ảnh** | Đã kiểm tra trực tiếp nội dung, sẵn sàng chèn ngay vào Slide (chủ yếu thuộc cụm ISPRS Potsdam) |
| **[ĐÃ SINH TRÊN SERVER]** (chờ tải về) | **5+ ảnh** | Đã chạy sinh kèm báo cáo Potsdam / Thể tích 3D (chưa copy về Windows) |
| **[ĐÃ CÓ SCRIPT — CHỜ CHẠY]** (~2–3 phút) | **10+ ảnh** | Bộ 5 biểu đồ FLAIR-HUB 300 DPI + bộ ảnh 6 ô Giải phẫu sai số Thể tích 3D |

---

## PHẦN 1. Hình ảnh ĐÃ CÓ SẴN trên máy cục bộ (`d:\datn cv\`)

### 1.1. Biểu đồ định lượng — Phân đoạn ISPRS Potsdam (14 bình đồ Test)

| # | Trạng thái | Tên file | Dung lượng | Nội dung chính xác trong ảnh | Slide gợi ý & Ý chính khi trình bày |
| :-: | :-: | :--- | :---: | :--- | :--- |
| 1 | `[x]` | [`fig1_grouped_inputs_comparison.png`](fig1_grouped_inputs_comparison.png) | 454 KB | **Biểu đồ cột nhóm 1×3 (300 DPI):** So sánh 4 kiến trúc (`U-Net`, `SegFormer`, `ConvNeXtV2-T`, `CMX`) × 5 chế độ đầu vào (`Chỉ RGB`, `RGB+DSM`, `RGB+GT nDSM`, `Train GT→Test Pred`, `Train Pred→Test Pred`) trên 3 chỉ số: **mIoU 5 lớp**, **Building IoU**, **Building BIoU (5 px)**. Số liệu nổi bật: `CMX GT nDSM` đạt đỉnh **82.43% mIoU / 93.28% Bld IoU / 33.97% BIoU**; `ConvNeXtV2 GT→Pred` đạt **82.45% mIoU**. | **Slide Kết quả Potsdam (Tổng quan):** Nhấn mạnh 3 ý: (1) Thêm độ cao giúp tăng vọt Building IoU (+2.0% → +2.9%) và BIoU (+2% → +3.5%); (2) `GT nDSM` thắng `DSM` trên cả 4/4 kiến trúc; (3) `Pred nDSM` từ `DSM2DTM` (in-domain) đạt ngang/vượt `DSM` thô. |
| 2 | `[x]` | [`fig3_per_class_iou_comparison.png`](fig3_per_class_iou_comparison.png) | 320 KB | **Biểu đồ cột 1×2 (300 DPI):** IoU chi tiết 5 lớp chính ISPRS (`Impervious`, `Building`, `Low Veg`, `Tree`, `Car`). **(a)** Tác động của 4 đầu vào trên `ConvNeXt V2-Tiny` (`Building`: `90.5% → 92.6% → 93.0% → 93.1%`); **(b)** So sánh 4 kiến trúc trên `RGB + GT nDSM` (`CMX` dẫn đầu `Impervious 84.7%` & `Building 93.3%`, `ConvNeXtV2` dẫn đầu `Tree 75.7%` & `Car 85.1%`). | **Slide Phân tích theo lớp (Potsdam):** Chứng minh chiều cao không chỉ tăng điểm trung bình mà **tác động tập trung mạnh nhất vào lớp `Building` (+2.5% IoU)** và cải thiện tách `Impervious / Low Veg / Tree`. |
| 3 | `[x]` | [`fig4_confusion_matrix_convnextv2_rgb_vs_ndsm.png`](fig4_confusion_matrix_convnextv2_rgb_vs_ndsm.png) | 545 KB | **Ma trận nhầm lẫn chuẩn hóa 6×6 (%) (300 DPI):** So sánh `ConvNeXtV2-T Chỉ RGB (81.49%)` vs `RGB + GT nDSM (82.41%)`, có khung viền đỏ tô nổi 2 cặp nhầm trọng yếu: **Building ↔ Impervious giảm từ 4.1% → 2.6%** (`Building` nhận đúng tăng từ `95.9% → 97.3%`, nhầm sang `Impervious` giảm gần một nửa `2.6% → 1.4%`); `Tree ↔ Low Veg`: `17.3% → 17.2%`. | **Slide Cơ chế cải thiện của nDSM:** Giải thích *tại sao* nDSM giúp tách mái nhà phẳng màu xám khỏi mặt đường bê tông (cùng phổ màu RGB nhưng khác hẳn độ cao tương đối). |

### 1.2. Ảnh trực quan hóa định tính — Toàn bình đồ `6000 × 6000` (ISPRS Potsdam)

| # | Trạng thái | Tên file | Dung lượng | Nội dung chính xác trong ảnh | Slide gợi ý & Ý chính khi trình bày |
| :-: | :-: | :--- | :---: | :--- | :--- |
| 4 | `[x]` | [`compare_inputs_convnextv2_tile_5_15.png`](compare_inputs_convnextv2_tile_5_15.png) | 3.07 MB | **Lưới 2×3 bình đồ Test `5_15` (6000×6000) trên `ConvNeXt V2-Tiny`:** [1] Ảnh RGB, [2] Ground Truth, [3] `Chỉ RGB`, [4] `RGB + DSM`, [5] `RGB + GT nDSM`, [6] `RGB + Pred nDSM`. Có chú giải bảng màu 6 lớp chuẩn ISPRS ở đáy. | **Slide Định tính — So sánh đầu vào (Potsdam):** Chỉ ra trên `Chỉ RGB`, nhiều cụm mái lớn/màu giống đường bị rỗng hoặc lẫn sang `Clutter/Impervious`; khi bổ sung `DSM / GT nDSM / Pred nDSM`, hình khối mái nhà sắc nét và liền mạch hơn hẳn. |
| 5 | `[x]` | [`compare_models_tile_5_15.png`](compare_models_tile_5_15.png) | 3.08 MB | **Lưới 2×3 bình đồ Test `5_15` (6000×6000) trên cùng đầu vào `RGB + nDSM`:** [1] Ảnh RGB, [2] Ground Truth, [3] `Dual-UNet R34`, [4] `SegFormer MiT-B2`, [5] `ConvNeXt V2-Tiny`, [6] `CMX MiT-B2`. | **Slide Định tính — So sánh 4 kiến trúc (Potsdam):** Minh họa chất lượng phân đoạn toàn cảnh của 4 họ kiến trúc (CNN cổ điển, Transformer, ConvNet hiện đại, Dual-stream Cross-Modal) khi nhận cùng nguồn độ cao sạch. |

### 1.3. Ảnh cận cảnh "Ca khó" `1024 × 1024` (ISPRS Potsdam — Zoom chi tiết biên & mái phức tạp)

| # | Trạng thái | Tên file | Dung lượng | Nội dung chính xác trong ảnh | Slide gợi ý & Ý chính khi trình bày |
| :-: | :-: | :--- | :---: | :--- | :--- |
| 6 | `[x]` | [`rank02_potsdam_4_15_r01_c03_y1000_x3000_1024px.png`](rank02_potsdam_4_15_r01_c03_y1000_x3000_1024px.png) | 1.76 MB | **Lưới 2×4 cận cảnh `1024×1024` (`potsdam_4_15`, Rank #2):** [RGB | nDSM | GT | Dual-UNet nDSM | SegFormer nDSM | ConvNeXtV2 RGB | ConvNeXtV2 nDSM | CMX nDSM]. **Ca kinh điển:** Mái nhà công nghiệp màu xám phẳng cực giống sân bê tông → `ConvNeXtV2 RGB` gãy nặng (**Bld IoU = 56.6%, BIoU = 5.9%**), còn thêm `nDSM` kéo vọt lên **94.9%–96.0% Bld IoU** (`ΔBldIoU = +39.09%`, `ΔBIoU = +11.74%`, `CMX BIoU = 17.6%`). | **Slide Ca khó #1 (Mái phẳng giống sân bê tông):** Ảnh "ăn tiền" nhất để chứng minh giá trị của `nDSM` — nhìn bằng mắt thường là thấy ngay `Chỉ RGB` bỏ sót gần nửa tòa nhà còn 4 mô hình có `nDSM` bắt trọn vẹn. |
| 7 | `[x]` | [`rank05_potsdam_3_14_r04_c03_y4000_x3000_1024px.png`](rank05_potsdam_3_14_r04_c03_y4000_x3000_1024px.png) | 1.84 MB | **Lưới 2×4 cận cảnh `1024×1024` (`potsdam_3_14`, Rank #5):** Mái nhà xen tán cây lớn & vùng bóng đổ/clutter phức tạp. `ConvNeXtV2 RGB`: `Bld IoU = 76.9%`, `BIoU = 24.0%`; khi thêm `nDSM`: tăng lên `91.0%–93.1%` (`ΔBldIoU = +16.18%`, `ΔBIoU = +9.73%`, sửa `16,405 px` nhầm `Tree ↔ LowVeg`, `Dual-UNet BIoU = 35.2%`, `CMX = 33.7%`). | **Slide Ca khó #2 (Tán cây che mái & bóng đổ):** Cho thấy `nDSM` không chỉ cứu mái nhà mà còn tách rõ tán cây cao (`Tree`) khỏi cỏ thấp (`Low Veg`) và sắc nét hóa đường biên tòa nhà. |

---

## PHẦN 2. Hình ảnh ĐÃ SINH TRÊN SERVER GPU (Chờ copy về máy)

Các hình này đã được các script tạo ra trên máy chủ Linux trong các lần chạy trước — bạn chỉ cần tải về thư mục `d:\datn cv\` (hoặc thư mục `slides_assets\`) để dùng ngay:

| # | Đã copy? | Tên file trên Server | Script đã sinh | Thư mục mặc định trên Server | Slide gợi ý & Nội dung |
| :-: | :-: | :--- | :--- | :--- | :--- |
| 8 | `[ ]` | `fig2_accuracy_vs_efficiency.png` | [`generate_report_charts.py`](scripts/generate_report_charts.py) | `experiments/report_charts_all4/` | **Slide Đánh đổi Hiệu năng vs Chi phí (Potsdam):** Scatter Pareto `Params (M) vs mIoU_5` và `Thời gian train vs mBIoU_5` của 4 kiến trúc. |
| 9 | `[ ]` | `vol_fig1_error_decomposition.png` | [`evaluate_potsdam_volume.py`](scripts/evaluate_potsdam_volume.py) | Thư mục `--out_dir` lần chạy Thể tích Potsdam | **Slide Phân rã sai số Thể tích 3D — Potsdam:** Thanh chồng 100% tách 5 nguồn sai số (`Biên FP 5px`, `Xa biên FP`, `Biên FN 5px`, `Lõi FN`, `Height-TP`). Cho thấy rõ **Biên 5px = 45–49%** (riêng phân đoạn) và **Height-TP = 61–67%** (E2E). |
| 10 | `[ ]` | `vol_fig2_tile_scatter_best_e2e.png` | [`evaluate_potsdam_volume.py`](scripts/evaluate_potsdam_volume.py) | Thư mục `--out_dir` lần chạy Thể tích Potsdam | **Slide Tương quan Thể tích 14 bình đồ Potsdam:** Scatter `V_GT vs V_Pred` (E2E `R² ≈ 0.94–0.954`, `Bias = -6.6%` dưới đường chéo `y = x`). |
| 11 | `[ ]` | `flair_vol_decomposition_gt_ndsm.png` | [`evaluate_flair_volume.py`](scripts/evaluate_flair_volume.py) | Thư mục `--out_dir` lần chạy Thể tích FLAIR | **Slide Phân rã sai số Thể tích 3D — FLAIR (GT nDSM):** So tỷ trọng `Biên 2px / Xa biên FP / Lõi FN` giữa 19 cấu hình (thấy rõ `Xa biên FP` bùng lên ở `UNet`/`ConvNeXtV2 GT nDSM`). |
| 12 | `[ ]` | `flair_vol_decomposition_pred_ndsm.png` | [`evaluate_flair_volume.py`](scripts/evaluate_flair_volume.py) | Thư mục `--out_dir` lần chạy Thể tích FLAIR | **Slide Phân rã sai số Thể tích 3D — FLAIR (End-to-End):** Chứng minh **`Height-TP (DSM2DTM Zero-Shot)` nuốt trọn 85.5%–90.6%** tổng sai số thể tích trên miền lạ đồi núi. |
| 13 | `[ ]` | `training_curves_*.png` *(tùy chọn)* | Các script `train_*.py` | `experiments/<run_name>/` | **Slide Phụ lục / Quá trình hội tụ:** Đường cong Loss & Val mIoU trong 100 epochs (nếu hội đồng hỏi về overfitting / lịch học). |

---

## PHẦN 3. Hình ảnh ĐÃ CÓ SCRIPT SẴN — Chỉ cần chạy 1 lệnh (~2–3 phút)

Nếu muốn Slide cho **FLAIR-HUB** và **Giải phẫu lỗi Thể tích 3D** đẹp đồng bộ 100% với cụm Potsdam ở Phần 1, chỉ cần chạy 2 lệnh sau trên Server rồi tải về:

### 3.1. Bộ 5 biểu đồ báo cáo FLAIR-HUB (300 DPI)
- **Script:** [`scripts/generate_flair_report_charts.py`](scripts/generate_flair_report_charts.py)
- **Lệnh chạy trên Server:**
  ```bash
  python3 scripts/generate_flair_report_charts.py \
    --exp_root /home/work2/datct/experiments \
    --out_dir /home/work2/datct/experiments/flair_report_charts_all19
  ```
- **Danh sách 5 ảnh đầu ra:**
  - `[ ]` `flair_fig1_grouped_inputs.png` — Cột nhóm 2×2 (4 kiến trúc × 5 đầu vào: `mIoU-12`, `Height-4`, `Building IoU`, `Building BIoU 2px`). *(Đặt đối xứng với `fig1` của Potsdam!)*
  - `[ ]` `flair_fig2_per_class_iou_12cls_convnextv2.png` — IoU chi tiết cả 12 lớp IGN tách 3 nhóm (`Height-4 / Ground-5 / Agri-3`).
  - `[ ]` `flair_fig3_cross_domain_and_gap_convnextv2.png` — Đối sánh Cross-Domain (`Val` vs `Test D012-2019` vs `Test D083-2020`) và `Val–Test Gap`.
  - `[ ]` `flair_fig4_confusion_matrix_12x12_convnextv2.png` — Ma trận nhầm lẫn 12×12 `Chỉ RGB` vs `RGB+GT nDSM` + Ma trận hiệu `ΔCM`.
  - `[ ]` `flair_fig5_accuracy_vs_efficiency.png` — Pareto Độ chính xác vs Params/Thời gian/VRAM trên FLAIR-HUB.

### 3.2. Bộ ảnh 6 ô "Giải phẫu Sai số Thể tích 3D" (Potsdam + FLAIR-HUB, 300 DPI)
- **Script:** [`scripts/visualize_volume_error_cases.py`](scripts/visualize_volume_error_cases.py)
- **Mỗi ảnh gồm 6 ô (2×3):** `[1] RGB` | `[2] Ground Truth` | `[3] Chênh lệch ΔH = Pred − GT nDSM` | `[4] Mask Error (Đối chiếu)` | `[5] Mask Error (Mục tiêu)` | `[6] Bản đồ sai số Thể tích ΔV(y,x)`.
- **Danh sách ảnh đầu ra tiêu biểu:**
  - `[ ]` `potsdam/case1_boundary_fp_clutter_lowbld_rank1_*.png` — Trực quan hóa lỗi phình biên `5 px` tràn sang `Clutter` & nhà thấp `< 8 m`.
  - `[ ]` `potsdam/case2_height_tp_dsm2dtm_rank1_*.png` — Trực quan hóa lỗi `DSM2DTM` ước lượng thấp mái nhà (`ΔH` âm xanh đậm → `Oracle Bias -6.61%`).
  - `[ ]` `potsdam/case3_rgb_vs_ndsm_gain_rank1_*.png` — Trực quan hóa bước nhảy giảm sai số thể tích khi thêm `nDSM`.
  - `[ ]` `flair/case1_d012_herbaceous_outlier_rank1_*.png` — **Ảnh bằng chứng kiểm toán dữ liệu:** Chụp tận mắt vùng lỗi IGN `D012-2019_UF-S1-10` (cỏ `Herbaceous` cao `64–69 m`) gây sập `R² = 0.24 / 0.46`.
  - `[ ]` `flair/case2_cross_domain_typical_rank1_*.png` — Mảnh điển hình giàu nhà trên miền lạ `D012/D083` cho thấy lợi ích của `GT nDSM` và độ hụt của `Pred nDSM` zero-shot.

---

## PHẦN 4. Bản đồ ghép ảnh vào dàn ý Slide bảo vệ (Gợi ý)

| Cụm Slide | Chủ đề Slide | Ảnh khuyên dùng (theo mã `#` ở trên) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Slide 1–3** | Đặt vấn đề, Mục tiêu & Sơ đồ Pipeline 3 tầng (`DSM2DTM` → Phân đoạn → Thể tích 3D) | *(Cần vẽ sơ đồ khối trên PowerPoint/Canva/Mermaid)* | `[ ]` Cần vẽ |
| **Slide 4–5** | Hai bộ dữ liệu đối chứng: ISPRS Potsdam (In-Domain, 5cm, phẳng) vs FLAIR-HUB (Cross-Domain, 20cm, dốc) | *(1 ảnh mẫu RGB+DSM+nDSM+Mask của mỗi bộ, hoặc cắt từ `#6` + `flair/case2`)* | `[ ]` Bổ sung |
| **Slide 6–7** | Kết quả Phân đoạn Potsdam (19 cấu hình — 4 kiến trúc × 5 đầu vào) | **`#1` `fig1_grouped_inputs_comparison.png`** + **`#2` `fig3_per_class_iou_comparison.png`** | `[x]` Sẵn sàng |
| **Slide 8** | Tại sao `nDSM` hiệu quả & đánh đổi tài nguyên (Potsdam) | **`#3` `fig4_confusion_matrix_convnextv2_rgb_vs_ndsm.png`** + `#8` `fig2_accuracy_vs_efficiency.png` | `[~]` Có 1/2 |
| **Slide 9–10** | Kết quả định tính Potsdam (Toàn bình đồ & Cận cảnh ca khó `1024×1024`) | **`#4` `compare_inputs_...`**, **`#5` `compare_models_...`**, **`#6` `rank02_...`**, **`#7` `rank05_...`** | `[x]` Sẵn sàng |
| **Slide 11–12** | Kết quả Phân đoạn FLAIR-HUB (Cross-Domain 12 lớp & sập `GT→Pred`) | `flair_fig1`, `flair_fig2`, `flair_fig3`, `flair_fig4` *(Phần 3.1)* | `[ ]` Chờ chạy |
| **Slide 13–14** | Ước lượng Thể tích 3D & Phân rã 5 nguồn sai số (Potsdam + FLAIR-HUB) | `#9` `vol_fig1`, `#10` `vol_fig2`, `#11–12` `flair_vol_decomposition_*` *(Phần 2)* | `[ ]` Chờ copy |
| **Slide 15** | Giải phẫu trực quan sai số Thể tích & Kiểm toán lỗi `DTM` gốc IGN (`D012-2019_UF-S1-10`) | `potsdam/case1`, `potsdam/case2`, `flair/case1_d012_herbaceous_outlier_*` *(Phần 3.2)* | `[ ]` Chờ chạy |
| **Slide 16** | Đề xuất cải tiến / Kết luận & Hướng phát triển | *(Bảng tóm tắt số liệu từ [`BAO_CAO_BANG_THE_TICH_3D_A4.md`](BAO_CAO_BANG_THE_TICH_3D_A4.md))* | `[x]` Có bảng |

---

## Nhật ký cập nhật ảnh mới (Ghi chú khi copy thêm từ Server)

- `26/12/2026`: Khởi tạo danh mục với **7 ảnh Potsdam** đã có sẵn trên máy cục bộ (`d:\datn cv\`) và danh sách đối chiếu đầy đủ ảnh trên Server / script chờ chạy.
- *(Thêm dòng mới tại đây mỗi khi bạn copy thêm ảnh vào máy hoặc chạy xong các script ở Phần 3.)*
