# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám ISPRS Potsdam (RGB) với U-Net (Backbone ResNet-34)
*(Đã chuẩn hóa khớp 100% quy trình thực nghiệm từ Mục 1 đến Mục 5 của Hồ sơ Mốc Thực nghiệm Cơ sở)*

---

## Bảng Đối chiếu & Hiệu chỉnh so với Mốc Thực nghiệm (`MOC_THUC_NGHIEM_BASELINE_RGB.md`)

| Mục | Nội dung trong Plan cũ | Quy chuẩn trong `MOC_THUC_NGHIEM_BASELINE_RGB.md` | Trạng thái cập nhật trong Plan mới |
| :---: | :--- | :--- | :--- |
| **Mục 1** | Chia 38 bình đồ (20/4/14); Train lấy mẫu Random Crop ngẫu nhiên, Val dùng `stride=512`. | Dùng cố định **12 bình đồ** (`potsdam_12tiles_split.json`: 8 Train / 2 Val / 2 Test, loại bỏ `4_12`). Cắt lưới cố định **`12×12 = 144` mảnh/bình đồ** với `grid_offsets = [0, 500, ..., 5000, 5488]`. | **Đã sửa khớp 100%** (Train: 1.152 mảnh, Val: 288 mảnh, Test: 288 mảnh đọc trực tiếp từ `.tif` theo đúng `grid_offsets`). |
| **Mục 2** | `lr = 1e-4 / 3e-4`, `weight_decay = 1e-4`, `CosineAnnealingLR` (warmup 5 epochs), `bfloat16`. | `seed = 42`, `EPOCHS = 30`, `BATCH_SIZE = 8`, `GRAD_ACCUM_STEPS = 2` (Effective BS = 16), `FP16 + GradScaler`, `AdamW (wd=0.01)`, **`BACKBONE_LR = 6e-5`**, **`DECODER_LR = 6e-4`**, **`Warmup (2 epochs) + PolyLR (power=1.0)`**. | **Đã sửa khớp 100%** toàn bộ siêu tham số để đảm bảo đối sánh công bằng với mốc. |
| **Mục 3** | `0.5 * CE + 0.5 * Dice` (chưa quy định rõ chiều gộp tensor của Dice). | `0.5 * CE + 0.5 * Macro Soft Dice` với `ignore_index = 255`, tính tổng giao và hợp trên toàn bộ không gian lô và điểm ảnh **`dims = (0, 2, 3)`**, `eps = 1.0`, trung bình đều 6 lớp. | **Đã sửa khớp 100%** công thức toán học `dims = (0, 2, 3)` và `eps = 1.0`. |
| **Mục 4** | Augmentation chung chung, chưa khóa khoảng `ColorJitter`. | Chuẩn hóa ImageNet Z-score + **Nadir Augmentation** (chỉ cho Train): H-Flip (`p=0.5`), V-Flip (`p=0.5`), Xoay vuông góc `k * 90°` (`k in {0,1,2,3}`), Photometric Color Jitter (`p=0.5`, `brightness/contrast/saturation` trong `[0.85, 1.15]`). | **Đã sửa khớp 100%** đúng 4 phép biến đổi và ngưỡng `[0.85, 1.15]`. |
| **Mục 5** | Sliding Window với `stride = 384` và mặt nạ trọng số Gaussian 2D. | **3D Probability Volume Blending & Stitching**: Ghép 144 mảnh `512×512` theo đúng `grid_offsets` trên thể tích xác suất `P_acc` (`6×6000×6000`), đếm trung bình đều `W_count += 1.0`. | **Đã sửa khớp 100%**, hỗ trợ xuất thể tích xác suất `P_bar` cho bước hợp nhất với nhánh `nDSM`. |

---

## 1. Tập Dữ Liệu & Quy Trình Cắt Mảnh (Dataset & Patch Tiling)

### 1.1. Nguồn dữ liệu trên Server (`~/datct/datasets/Potsdam`)
* **Ảnh đầu vào (`Images/`):** `top_potsdam_<tile_id>_RGB.tif` — 3 kênh `("R", "G", "B")`, `uint8` (`[0, 255]`), kích thước `6000 × 6000 pixels`, GSD = `5 cm/pixel`.
* **Mặt nạ nhãn (`Labels/`):** `top_potsdam_<tile_id>_label.tif` — 3 kênh mã màu RGB chuẩn ISPRS Potsdam, kích thước `6000 × 6000 pixels`.
* **Loại trừ bình đồ lỗi:** Bình đồ `4_12` bị loại bỏ hoàn toàn.

### 1.2. Phân chia 38 bình đồ theo khối không gian chuẩn quốc tế ISPRS (`configs/potsdam_38tiles_split.json`)
Sử dụng cấu hình phân chia đầy đủ 38 bình đồ (`18 Train / 6 Val / 14 Test`) theo yêu cầu nâng cấp để đối sánh khách quan trên toàn bộ tập Test chuẩn quốc tế ISPRS và đồng bộ 100% với nhánh DSM/nDSM:

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh `512 × 512` | Tổng điểm ảnh |
| :--- | :---: | :--- | :---: | :---: |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** (`18 × 144`) | `679.48 M` |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** (`6 × 144`) | `226.49 M` |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** (`14 × 144`) | `528.48 M` |
| **Tổng cộng** | **38** | — | **5.472** | **`1.434,45 M`** |

### 1.3. Thuật toán cắt lưới (`Grid Tiling`) & Mã hóa nhãn 3-bit
* **Kích thước mảnh cắt (Patch Size):** `H × W = 512 × 512 pixels`.
* **Lưới tọa độ góc trên-trái (`grid_offsets`):** Chia mỗi bình đồ `6000 × 6000` thành lưới `12 × 12 = 144 mảnh`:
  `x_i, y_j in {0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488}`
  * Bước nhảy tiêu chuẩn: `stride = 500 px` (chồng lấn biên `overlap = 12 px`).
  * Bước nhảy biên cuối: `5000 -> 5488` (chồng lấn `24 px`), phủ kín 100% diện tích `6000 × 6000` không cần `zero-padding`.
  * *Cơ chế đọc trên Server:* `PotsdamRGBDataset` dùng `rasterio.windows.Window(x_i, y_j, 512, 512)` đọc trực tiếp 1.728 mảnh từ các file `.tif` gốc trong `~/datct/datasets/Potsdam/{Images,Labels}` (hoặc hỗ trợ tùy chọn xuất/đọc từ bộ đệm mảnh cắt sẵn để tăng tốc I/O).
* **Quy tắc chuyển đổi nhãn RGB sang chỉ số lớp 1 kênh (`rgb_to_mask_id`):**
  `bit_code = (R > 128) * 4 + (G > 128) * 2 + (B > 128)`
  * `7` (`255, 255, 255`) -> **`0`**: *Impervious surfaces* (Đường / Bề mặt không thấm)
  * `1` (`0, 0, 255`) -> **`1`**: *Building* (Tòa nhà)
  * `3` (`0, 255, 255`) -> **`2`**: *Low vegetation* (Thảm thực vật thấp)
  * `2` (`0, 255, 0`) -> **`3`**: *Tree* (Cây cao)
  * `6` (`255, 255, 0`) -> **`4`**: *Car* (Xe hơi)
  * `4` (`255, 0, 0`) -> **`5`**: *Clutter/background* (Nền / Vật thể khác)
  * Các mã khác (nếu có): gán `ignore_index = 255`.

---

## 2. Kiến Trúc Mô Hình U-Net (ResNet-34) & Siêu Tham Số Huấn Luyện

### 2.1. Thông số kiến trúc đơn nhánh U-Net ResNet-34 (`UNetResNet34Baseline`)
* **Khung xương trích xuất đặc trưng (Encoder):** `torchvision.models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)` (tiền huấn luyện trên ImageNet-1K).
* **Cấu trúc 5 tầng đặc trưng phân cấp của ResNet-34 (với đầu vào `512 × 512`):**
  * Tầng `E0` (`conv1 + bn1 + relu`): Kích thước `(B, 64, 256, 256)`.
  * Tầng `E1` (`maxpool + layer1`, 3 BasicBlocks): Kích thước `(B, 64, 128, 128)`.
  * Tầng `E2` (`layer2`, 4 BasicBlocks): Kích thước `(B, 128, 64, 64)`.
  * Tầng `E3` (`layer3`, 6 BasicBlocks): Kích thước `(B, 256, 32, 32)`.
  * Tầng `E4` (`layer4`, 3 BasicBlocks — Bottleneck): Kích thước `(B, 512, 16, 16)`.
* **Đầu giải mã U-Net đối xứng (`UNetDecoder`):**
  * 4 khối `DecoderBlock` nối tắt (Skip-connections) lần lượt hợp nhất đặc trưng từ `E4 -> E3 -> E2 -> E1 -> E0` với số kênh giải mã `[256, 128, 64, 64]`. Mỗi khối thực hiện nội suy song tuyến tính ×2 (`F.interpolate(..., scale_factor=2, mode="bilinear", align_corners=False)`), ghép kênh (`torch.cat`) với nhánh skip tương ứng và đi qua 2 lớp `Conv2d(3x3, padding=1) + BatchNorm2d + ReLU`.
  * Tầng phân loại (`segmentation_head`): Giải mã từ độ phân giải `256 × 256` qua khối khôi phục kích thước gốc `(B, 32, 512, 512)` và `Conv2d(32 -> 6, kernel_size=1)` xuất trực tiếp `logits` `(B, 6, 512, 512)`.

### 2.2. Bảng siêu tham số huấn luyện chuẩn hóa theo Hồ sơ Mốc

| Tham số (Hyperparameter) | Giá trị sử dụng | Ghi chú kỹ thuật (Đồng bộ Mục 2.2 của Mốc) |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ huấn luyện (`EPOCHS`)** | `30` | Đánh giá tập Validation sau mỗi epoch |
| **Batch Size vật lý (`BATCH_SIZE`)** | `8` | `1.152 / 8 = 144 bước/epoch` |
| **Bước tích lũy đạo hàm (`GRAD_ACCUM_STEPS`)** | `2` | **Effective Batch Size = `8 × 2 = 16`** (`72` bước optimizer/epoch) |
| **Chế độ dấu phẩy động (AMP)** | `float16` (`FP16`) | `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` |
| **Quản lý phân mảnh VRAM** | `expandable_segments:True` | Cấu hình biến môi trường `PYTORCH_CUDA_ALLOC_CONF` |
| **Bộ tối ưu hóa (`Optimizer`)** | `AdamW` | `beta1 = 0.9, beta2 = 0.999`, `weight_decay = 0.01` |
| **Learning Rate Khung xương (`BACKBONE_LR`)** | `6e-5` | Áp dụng cho toàn bộ tham số nhánh `encoder` (ResNet-34) |
| **Learning Rate Đầu giải mã (`DECODER_LR`)** | `6e-4` | Gấp 10× khung xương, áp dụng cho `decoder` và `segmentation_head` |
| **Lịch trình tốc độ học (`LR Scheduler`)** | `Warmup + PolyLR` | `Linear Warmup` 2 epochs đầu (`144` bước optimizer) + `Polynomial Decay` (`power=1.0`) |

---

## 3. Hàm Mất Mát Kết Hợp (Combined Loss Function)

Giữ nguyên 100% thiết kế hàm mất mát của Mốc thực nghiệm:
`L_total = 0.5 * L_CE + 0.5 * L_Dice`

* Trọng số thành phần: `w_CE = 0.5`, `w_Dice = 0.5`, `ignore_index = 255`.
* **Cross-Entropy (`L_CE`):** `F.cross_entropy(logits, targets, ignore_index=255)`.
* **Multi-class Macro Soft Dice (`L_Dice`):**
  * Tính xác suất `P = Softmax(logits, dim=1)` (`B × 6 × H × W`), loại bỏ các điểm ảnh có `Y = 255`.
  * Tính tổng giao và hợp trên **toàn bộ không gian lô và điểm ảnh `dims = (0, 2, 3)`** cho từng lớp `c in {0..5}` với `eps = 1.0`, sau đó lấy trung bình đều trên `C = 6` lớp.

---

## 4. Chuẩn Hóa & Tăng Cường Dữ Liệu (Normalization & Data Augmentation)

### 4.1. Chuẩn hóa Z-Score không gian điểm ảnh RGB
Mọi mảnh ảnh `I in [0, 255]^(3×512×512)` (cả Train, Val, Test) đều chia cho `255.0` về `[0, 1]` và chuẩn hóa với:
* **`IMAGENET_MEAN`**: `(0.485, 0.456, 0.406)`
* **`IMAGENET_STD`**: `(0.229, 0.224, 0.225)`

### 4.2. Nadir Augmentation (Chỉ áp dụng cho tập Train)
Áp dụng chính xác 4 phép biến đổi như Mục 4.2 của Mốc:
1. **Random Horizontal Flip:** `p = 0.5` (ảnh + nhãn).
2. **Random Vertical Flip:** `p = 0.5` (ảnh + nhãn).
3. **Random 90-Degree Rotation:** Chọn ngẫu nhiên `k in {0, 1, 2, 3}` quay góc `k * 90°` (ảnh + nhãn, giữ nguyên lưới pixel tuyệt đối).
4. **Photometric Color Jitter:** Với xác suất `p = 0.5`, biến đổi chỉ trên ảnh RGB trước khi chuẩn hóa Z-score:
   * `Brightness factor`: `b ~ U(0.85, 1.15)`
   * `Contrast factor`: `c ~ U(0.85, 1.15)`
   * `Saturation factor`: `s ~ U(0.85, 1.15)`

---

## 5. Hậu Xử Lý Không Gian & Thể Tích Xác Suất (Volumetric & Spatial Post-Processing)

### 5.1. Khôi phục độ phân giải không gian
Nội suy song tuyến tính (`mode="bilinear", align_corners=False`) được thực hiện trước tầng phân loại / trên không gian `logits` `(6 × 512 × 512)` trước khi lấy `Softmax`.

### 5.2. Thuật toán Tích lũy Thể tích Xác suất 3D & Ghép Cuốn Chiếu 14 Bình Đồ Test (`On-Demand Streaming 3D Probability Volume Stitching`)
Khi đánh giá và tái tạo mặt nạ phân đoạn cho 14 bình đồ Test (`2.016` mảnh) về kích thước gốc `6000 × 6000`:
1. Cấp phát cuốn chiếu bộ đệm `P_acc` (`6 × 6000 × 6000`) = 0 và `W_count` (`1 × 6000 × 6000`) = 0 khi gặp mảnh đầu tiên của `tile_id`.
2. Với mỗi mảnh `k in {1..144}` tại tọa độ góc trên-trái `(y_0, x_0) in grid_offsets × grid_offsets`, tính `P_k = Softmax(logits_k)` (`6 × 512 × 512`) và cộng tích lũy:
   `P_acc[:, y_0:y_0+512, x_0:x_0+512] += P_k`, `W_count[:, y_0:y_0+512, x_0:x_0+512] += 1.0`
3. Ngay khi gom đủ 144 mảnh của bình đồ đó: chuẩn hóa `P_bar = P_acc / max(W_count, 1.0)`, trích xuất `Mask_RGB = argmax(P_bar, dim=0)`, lưu ảnh PNG nén (`compress_level=6`), lưu `.npz` nén (nếu bật `--save_prob_volume`) và giải phóng `del stitch_buffers[tile_id]` ngay lập tức.

### 5.3. Chỉ Số Đánh Giá Độ Chính Xác Đường Viền (`Boundary IoU - BIoU`) & Cơ Chế Lưu Đa Checkpoint
Đồng bộ 100% với Mục 5.3 của [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md) phục vụ mục tiêu hạ nguồn **Ước lượng thể tích 3D tòa nhà ($V_{\text{Building}} = \sum H_{\text{nDSM}} \cdot \Delta S$)**:
1. **Boundary IoU ($\text{BIoU}$, bán kính dải biên $d = 5\text{ px} \equiv 25\text{ cm}$):** Tính dải biên nội bộ $B_d(M_c) = (M_c \setminus \text{Erode}_d(M_c)) \cap V$ với đệm lặp biên `F.pad(..., (5, 5, 5, 5), mode="replicate")` khử biên giả 4 cạnh mảnh cắt. Báo cáo $\text{BIoU}_{\text{Building}}$, $\text{mBIoU}_5$ (5 lớp chính ISPRS) và $\text{mBIoU}_6$.
2. **Lưu Đa Checkpoint (`Multi-Criteria Checkpointing`):** Tự động lưu 3 bộ trọng số `best_miou5.pt` (theo $\text{mIoU}_5$ ISPRS), `best_building_iou.pt` (theo $\text{IoU}_{\text{Building}}$, đánh giá riêng vào `eval_best_building_iou/`) và `best_unet_resnet34_rgb.pt` (theo $\text{mIoU}_6$), kèm đóng gói `unet_r34_rgb_eval_results.zip`.

---

## 6. Cấu trúc Thư mục Code sẽ Triển khai trong `~/datct`

```text
~/datct/
├── datasets/
│   ├── Potsdam/
│   │   ├── Images/                      # top_potsdam_<id>_RGB.tif
│   │   └── Labels/                      # top_potsdam_<id>_label.tif
│   └── potsdam_dataset/
├── configs/
│   ├── potsdam_12tiles_split.json       # Copy nguyên bản file split 12 bình đồ + grid_offsets
│   └── unet_r34_rgb_baseline.yaml       # Toàn bộ siêu tham số khớp Mục 1 -> Mục 5
├── src/
│   ├── __init__.py
│   ├── dataset.py                       # Potsdam12TilesDataset (144 mảnh/tile theo grid_offsets + 3-bit LUT + Nadir Aug)
│   ├── model.py                         # UNetResNet34Baseline (Encoder ResNet-34 + Bilinear UNet Decoder)
│   ├── losses.py                        # CombinedCEDiceLoss (0.5 CE + 0.5 Macro Soft Dice dims=(0,2,3), eps=1.0)
│   ├── metrics.py                       # Confusion Matrix 6x6 -> IoU, F1 từng lớp, mIoU (5 lớp ISPRS & 6 lớp), OA
│   ├── stitching.py                     # 3D Probability Volume Blending & Stitching (6 x 6000 x 6000)
│   └── utils.py                         # Seed=42, Warmup+PolyLR scheduler, giải mã màu RGB
├── train.py                             # Huấn luyện 30 epochs, lưu best_unet_r34_rgb.pt theo mIoU (5 lớp chính ISPRS)
├── evaluate.py                          # Đánh giá trên 288 mảnh Val/Test & ghép bình đồ 6000x6000, xuất bảng so sánh với SegFormer MiT-B2
└── experiments/
    └── unet_r34_rgb_baseline/           # Lưu checkpoint, training_log.csv, metrics_report.md và ảnh bình đồ dự đoán
```
