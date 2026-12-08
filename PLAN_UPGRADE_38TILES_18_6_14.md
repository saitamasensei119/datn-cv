# Kế Hoạch Nâng Cấp Thực Nghiệm Lên Toàn Bộ 38 Bình Đồ ISPRS Potsdam (18 Train / 6 Val / 14 Test) & Đồng Bộ Chỉ Số BIoU / Đa Checkpoint

Tài liệu này quy hoạch chi tiết toàn bộ các hạng mục cần điều chỉnh để nâng cấp hệ thống thực nghiệm lên **toàn bộ 38 bình đồ chuẩn quốc tế của ISPRS Potsdam** (**`18 Train / 6 Val / 14 Test` = 5.472 mảnh $512 \times 512$**), đồng thời đồng bộ 100% với các thông tin mới trong [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md) (Mục tiêu hạ nguồn **Ước lượng thể tích 3D tòa nhà $V_{\text{Building}}$**, chỉ số độ sắc nét đường viền **Boundary IoU – $\text{BIoU}$** và cơ chế **Lưu Đa Checkpoint `Multi-Criteria Checkpointing`**).

---

## 1. Mục Tiêu Hạ Nguồn Cốt Lõi & Quy Hoạch Phân Chia 38 Bình Đồ (`18 Train / 6 Val / 14 Test`)

### 1.1. Mục tiêu hạ nguồn của Đồ án (Downstream 3D Building Volume Estimation)
Kết quả phân đoạn ngữ nghĩa mặt nạ tòa nhà $\widehat{\Omega}_{\text{Building}}$ (`class_id = 1`) từ các nhánh thực nghiệm ($\text{RGB}$, $\text{RGB+DSM}$, $\text{RGB+nDSM}$) được sử dụng trực tiếp để tích phân thể tích 3D công trình trên mô hình độ cao chuẩn hóa $\text{nDSM}$:
$$V_{\text{Building}} = \sum_{(y, x) \in \widehat{\Omega}_{\text{Building}}} H_{\text{nDSM}}(y, x) \cdot \Delta S, \qquad \Delta S = \text{GSD}^2 = 0.05 \times 0.05 = 0.0025\text{ m}^2/\text{pixel}$$
Vì sai số thể tích $\Delta V_{\text{Building}}$ nhạy cảm nhất tại ranh giới mép mái nhà (nơi chiều cao nhảy bậc từ $0\text{ m}$ lên $10 - 20\text{ m}$ hoặc giao cắt với vòm cây cao *Tree*), mọi thực nghiệm trên 38 bình đồ phải theo dõi đồng thời:
- **Nhóm chỉ số chuẩn quốc tế ISPRS (5 lớp chính, bỏ *Clutter*):** $\text{mIoU}_5$, $\text{mBIoU}_5$, $\text{mF1}_5$.
- **Nhóm chỉ số chuyên biệt cho Tòa nhà (`class_id = 1: Building`):** $\text{IoU}_{\text{Building}}$, $\text{BIoU}_{\text{Building}}$ (Boundary IoU với bán kính dải biên $d = 5\text{ px} \equiv 25\text{ cm}$), $\text{F1}_{\text{Building}}$, $\text{Precision}_{\text{Building}}$, $\text{Recall}_{\text{Building}}$.

### 1.2. Phân chia 38 bình đồ theo quy chuẩn quốc tế ISPRS (`18 Train / 6 Val / 14 Test`)
1. **14 bình đồ Test độc lập (`14 × 144 = 2.016 mảnh 512×512`)**:
   - Tập Test chính thức của ISPRS Potsdam (toàn bộ dải bình đồ phía Đông thuộc các cột `_13`, `_14`, `_15`):
     `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13`
2. **24 bình đồ Phát triển (`24 × 144 = 3.456 mảnh 512×512`) — Chia tỷ lệ 3:1 thành `18 Train` và `6 Val`**:
   - **18 bình đồ Train (`2.592 mảnh 512×512`)**:
     `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11`
   - **6 bình đồ Validation (`864 mảnh 512×512`)**:
     `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` *(Tự động đồng bộ 1–1 theo thư mục `rasters/{train,val,test}` của mô hình `DSM2DTM` trên Server để đảm bảo 0% rò rỉ dữ liệu)*.

| Tập dữ liệu | Cấu hình cũ (12 tấm) | Cấu hình mới (38 tấm chuẩn ISPRS) | Số mảnh $512 \times 512$ mới | Tổng điểm ảnh ($\times 10^6$) | Phân bố 6 lớp thực tế trên 38 tấm (`Imp / Bld / LowV / Tree / Car / Clut`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | 8 tấm | **18 tấm** | **2.592 mảnh** | $679.48\text{ M}$ | `26.88% / 25.00% / 24.67% / 15.89% / 1.54% / 6.01%` |
| **Validation** | 2 tấm | **6 tấm** | **864 mảnh** | $226.49\text{ M}$ | `33.17% / 31.88% / 20.14% / 10.83% / 2.14% / 1.84%` |
| **Test** | 2 tấm | **14 tấm** | **2.016 mảnh** | $528.48\text{ M}$ | `31.47% / 23.92% / 21.01% / 17.04% / 1.97% / 4.59%` |
| **Tổng cộng** | **12 tấm** | **38 tấm** | **5.472 mảnh** | **$1.434,45\text{ M}$** | Toàn bộ 100% bộ dữ liệu ISPRS Potsdam |

---

## 2. Danh Sách Các Thành Phần Code & Tài Liệu Đồng Bộ Với Hồ Sơ Mốc

### Hạng mục 1: File Cấu hình Chia tập (`configs/potsdam_38tiles_split.json`) & Bộ Script Cắt Cache (`scripts/prepare_potsdam_*.py`)
- Thiết lập [`configs/potsdam_38tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_38tiles_split.json) làm cấu hình mặc định cho toàn bộ pipeline (`18 Train / 6 Val / 14 Test`).
- Kiểm tra động số lượng mảnh `2.592 / 864 / 2.016` từ file config và tự động dọn sạch bộ đệm 12 tấm cũ trước khi cắt bộ đệm 38 tấm mới.

### Hạng mục 2: Đồng bộ Chỉ số `Boundary IoU (BIoU)` & Cơ chế Lưu Đa Checkpoint (`Multi-Criteria Checkpointing`) theo Mục 5.3 Hồ sơ Mốc
Trong [`train_unet_resnet34_rgb.py`](file:///d:/datn%20cv/train_unet_resnet34_rgb.py), [`train_unet_resnet34_rgb_dsm.py`](file:///d:/datn%20cv/train_unet_resnet34_rgb_dsm.py) và `train_unet_resnet34_rgb_ndsm.py`:
1. **Tích hợp đầy đủ các chỉ số đường viền từ [`src/inference_mask_rgb.py`](file:///d:/datn%20cv/src/inference_mask_rgb.py):**
   - Trong vòng lặp Validation và bước đánh giá Test, ghi nhận và hiển thị đầy đủ:
     - $\text{mIoU}_5$ (`mIoU_5_foreground_classes`), $\text{mBIoU}_5$ (`mBIoU_5_foreground_classes`)
     - $\text{IoU}_{\text{Building}}$ (`building_iou`), $\text{BIoU}_{\text{Building}}$ (`building_biou`)
     - $\text{mIoU}_6$ (`mIoU_all_6_classes`), $\text{mBIoU}_6$ (`mBIoU_all_6_classes`), $\text{mF1}_5$, $\text{mF1}_6$, $\text{OA}$.
   - Trong bảng kết quả Test in ra màn hình, bổ sung thêm cột **`BIoU (%)`** cạnh cột `IoU (%)` và `F1 / Dice (%)` cho từng lớp trong 6 lớp.
2. **Cơ chế bắt dính 3 Checkpoints độc lập trong 1 lượt huấn luyện (`Multi-Criteria Checkpointing`):**
   - `checkpoints/best_miou5.pt`: Lưu khi **`val_metrics["mIoU_5_foreground_classes"]`** lập đỉnh mới $\rightarrow$ Dùng để chạy đánh giá Test chính thức và ghép 14 bình đồ $6000 \times 6000$ tại thư mục gốc `<output_dir>/`.
   - `checkpoints/best_building_iou.pt`: Lưu khi **`val_metrics["building_iou"]`** lập đỉnh mới $\rightarrow$ Luôn tự động chạy thêm lượt đánh giá Test & ghép 14 bình đồ $6000 \times 6000$ lưu riêng vào `<output_dir>/eval_best_building_iou/` để phục vụ trực tiếp bài toán tính thể tích 3D công trình.
   - `checkpoints/best_unet_resnet34_*.pt`: Lưu khi **`val_metrics["mIoU_all_6_classes"]`** lập đỉnh mới để tương thích ngược.

### Hạng mục 3: Cơ chế Ghép Cuốn Chiếu 14 Bình đồ Test $6000 \times 6000$ Tiết Kiệm RAM & Nén Đầu Ra Khi Infer
- **Ghép cuốn chiếu giải phóng RAM (*On-Demand Streaming Stitch & Flush*):** Chỉ khởi tạo bộ đệm `(6, 6000, 6000)` cho `tile_id` đang xét; ngay khi gom đủ `144/144` mảnh của bình đồ đó thì xuất ảnh $6000 \times 6000$ (`optimize=True, compress_level=6`) và `del stitch_buffers[tile_id]` ngay lập tức ($\le 864\text{ MB RAM}$).
- **Nén thể tích xác suất 3D (`.npz`):** Khi bật `--save_prob_volume`, lưu bằng `np.savez_compressed` giảm dung lượng gần 10 lần.
- **Đóng gói nén `.zip` kết quả Infer:** Tự động nén toàn bộ `test_metrics_*.json`, `training_curves_*.png`, `28 ảnh visual_comparisons`, `14 bình đồ 6000x6000` (của cả `best_miou5` và `eval_best_building_iou`) thành 1 file `<experiment_name>_eval_results.zip` duy nhất.

### Hạng mục 4: Hỗ trợ Khảo sát Đa mốc Epochs (`30 / 50 / 100 Epochs`) & Đồng bộ Toàn bộ Tài liệu Plan
- Cho phép truyền `--epochs {30, 50, 100}` với `--output_dir` riêng biệt (`experiments/unet_r34_rgb_dsm_ep{30,50,100}`).
- Cập nhật đồng bộ [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md), [`PLAN_UNET_R34_RGB.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB.md), [`PLAN_UNET_R34_RGB_DSM.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB_DSM.md) và [`PLAN_UNET_R34_RGB_NDSM.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB_NDSM.md) để tất cả đều có đầy đủ Mục 5.3 ($\text{BIoU}$ + `Multi-Criteria Checkpointing`) và quy mô 38 bình đồ (`18/6/14`).
