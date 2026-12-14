# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám ISPRS Potsdam (RGB) với SegFormer MiT-B2
*(Chuẩn hóa 100% quy trình thực nghiệm Full Benchmark 38 bình đồ: 18 Train / 6 Val / 14 Test — Đồng bộ với `MOC_THUC_NGHIEM_BASELINE_RGB.md` và nhánh `U-Net ResNet-34`)*

---

## 1. Tập Dữ Liệu & Quy Trình Cắt Mảnh (Dataset & Patch Tiling)

### 1.1. Nguồn dữ liệu gốc trên Server (`datasets/Potsdam`)
- **Ảnh đầu vào (`Images/`):** `top_potsdam_<tile_id>_RGB.tif` — 3 kênh `("R", "G", "B")`, `uint8` (`[0, 255]`), kích thước `6000 × 6000 pixels`, GSD = `5 cm/pixel` ($0.05\text{ m/pixel}$).
- **Mặt nạ nhãn (`Labels/`):** `top_potsdam_<tile_id>_label.tif` — 3 kênh mã màu RGB chuẩn ISPRS Potsdam, kích thước `6000 × 6000 pixels`.
- **Giải mã tấm `4_12` sạch 100%:** Hàm `rgb_to_mask_id` trong [`scripts/prepare_potsdam_cache_server.py`](file:///d:/datn%20cv/scripts/prepare_potsdam_cache_server.py) dùng phân ngưỡng bit `> 128` nên mã màu nén `[5, 5, 218]` của tấm `4_12` vẫn ánh xạ chính xác vào lớp `1` (*Building*).

### 1.2. Phân chia 38 bình đồ chuẩn quốc tế ISPRS (`configs/potsdam_38tiles_split.json`)
Đồng bộ 1–1 với `rasters/{train,val,test}` của mô hình `DSM2DTM` trên Server (0% rò rỉ dữ liệu):

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh `512 × 512` | Tổng điểm ảnh |
| :--- | :---: | :--- | :---: | :---: |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** (`18 × 144`) | `679.48 M` |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** (`6 × 144`) | `226.49 M` |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** (`14 × 144`) | `528.48 M` |
| **Tổng cộng** | **38** | — | **5.472** | **`1.434,45 M`** |

### 1.3. Lưới cắt mảnh (`Grid Tiling`) & Mã hóa nhãn 3-bit
- **Kích thước mảnh cắt:** `512 × 512 pixels` ($25.6\text{ m} \times 25.6\text{ m}$).
- **Lưới tọa độ góc trên-trái (`grid_offsets`, `12 × 12 = 144` mảnh/bình đồ):**
  `[0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488]`
  - Bước nhảy chuẩn `stride = 500 px` (chồng lấn `12 px`), bước nhảy biên cuối `5000 -> 5488` (chồng lấn `24 px`), phủ kín 100% diện tích `6000 × 6000` không cần `zero-padding`.
- **Ánh xạ 6 lớp ISPRS Potsdam (`bit_code = (R > 128)*4 + (G > 128)*2 + (B > 128)`):**
  - `7` `(255, 255, 255)` → `0`: *Impervious surfaces* (Đường / Bề mặt không thấm)
  - `1` `(0, 0, 255)` → `1`: *Building* (Tòa nhà)
  - `3` `(0, 255, 255)` → `2`: *Low vegetation* (Thảm thực vật thấp)
  - `2` `(0, 255, 0)` → `3`: *Tree* (Cây cao)
  - `6` `(255, 255, 0)` → `4`: *Car* (Xe hơi)
  - `4` `(255, 0, 0)` → `5`: *Clutter/background* (Nền / Vật thể khác)
  - Nhãn bỏ qua: `ignore_index = 255`.

---

## 2. Kiến Trúc Mô Hình SegFormer MiT-B2 & Siêu Tham Số Huấn Luyện

### 2.1. Thông số kiến trúc đơn nhánh (`SegFormerRGBBaseline`)
Cài đặt tại [`src/model_segformer_rgb.py`](file:///d:/datn%20cv/src/model_segformer_rgb.py):
- **Checkpoint khởi tạo:** `nvidia/mit-b2` (tiền huấn luyện trên ImageNet-1K; hỗ trợ truyền đường dẫn cache cục bộ qua `--pretrained_model_name`; khi `--eval_only` sẽ khởi tạo kiến trúc offline không cần tải mạng rồi nạp trực tiếp checkpoint đã huấn luyện).
- **Tổng số tham số:** `27.35M` tham số (100% trainable).
- **Hierarchical Transformer Encoder (MiT-B2 — 4 tầng đa tỷ lệ với đầu vào `512 × 512`):**
  - `F1`: `(B,  64, 128, 128)` (`patch_size=7, stride=4, depth=3, heads=1, sr_ratio=8`)
  - `F2`: `(B, 128,  64,  64)` (`patch_size=3, stride=2, depth=4, heads=2, sr_ratio=4`)
  - `F3`: `(B, 320,  32,  32)` (`patch_size=3, stride=2, depth=6, heads=5, sr_ratio=2`)
  - `F4`: `(B, 512,  16,  16)` (`patch_size=3, stride=2, depth=3, heads=8, sr_ratio=1`)
- **Đầu giải mã All-MLP Decoder (`SegformerDecodeHead`):**
  - Chiếu tuyến tính 4 tầng về `decoder_hidden_size = 768`, nội suy về `128 × 128`, ghép kênh thành `(B, 3072, 128, 128)` → `linear_fuse (3072 -> 768)` + `classifier (768 -> 6)`.
- **Nội suy đầu ra:** `F.interpolate(..., size=(512, 512), mode="bilinear", align_corners=False)` khôi phục `logits` `(B, 6, 512, 512)` trước khi tính `Softmax` và `argmax`.

### 2.2. Bảng siêu tham số huấn luyện chuẩn hóa (100 Epochs)

| Tham số (Hyperparameter) | Giá trị sử dụng | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ huấn luyện (`epochs`)** | **`100`** | Đồng bộ chuẩn 100 epochs (chỉnh được qua `--epochs`) |
| **Batch Size vật lý (`batch_size`)** | `8` | `2.592 / 8 = 324` batch/epoch |
| **Tích lũy đạo hàm (`grad_accum_steps`)** | `2` | **Effective Batch Size = `16`** (`162` bước optimizer/epoch → **`16.200` bước**) |
| **Mixed Precision (AMP)** | `float16` (`FP16`) | `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` |
| **Quản lý VRAM** | `expandable_segments:True` | Biến môi trường `PYTORCH_CUDA_ALLOC_CONF` |
| **Bộ tối ưu hóa (`Optimizer`)** | `AdamW` | `beta1 = 0.9, beta2 = 0.999`, `weight_decay = 0.01` |
| **Learning Rate Khung xương (`backbone_lr`)** | `6e-5` | Nhóm `model.segformer` (MiT-B2 Encoder) qua `get_param_groups()` |
| **Learning Rate Đầu giải mã (`decoder_lr`)** | `6e-4` | Gấp 10× khung xương, áp dụng cho `model.decode_head` |
| **Lịch trình LR (`LR Scheduler`)** | `Warmup + PolyLR` | `Linear Warmup` 2 epochs đầu (`324` bước optimizer) + `Polynomial Decay` (`power=1.0`, `15.876` bước còn lại) |

---

## 3. Hàm Mất Mát Kết Hợp (Combined Loss Function)

$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{CE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}$$

- `CrossEntropyLoss(ignore_index=255)` kết hợp **Multi-class Macro Soft Dice Loss** trên xác suất `Softmax(logits, dim=1)`, tính tổng giao và hợp trên `dims = (0, 2, 3)` với `smooth = 1.0`, lấy trung bình đều trên cả `6` lớp (tối ưu đồng thời độ chính xác toàn cục và lớp diện tích nhỏ như *Car*).

---

## 4. Chuẩn Hóa & Tăng Cường Dữ Liệu (Normalization & Nadir Augmentation)

Sử dụng trực tiếp [`src/dataset.py`](file:///d:/datn%20cv/src/dataset.py):
- **Chuẩn hóa ImageNet Z-score (Train / Val / Test):** `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`.
- **Nadir Augmentation (chỉ áp dụng cho Train):**
  1. `Random Horizontal Flip` (`p = 0.5`, ảnh + nhãn)
  2. `Random Vertical Flip` (`p = 0.5`, ảnh + nhãn)
  3. `Random 90-Degree Rotation` (`k in {0, 1, 2, 3}`, ảnh + nhãn)
  4. `Photometric Color Jitter` (`p = 0.5`, chỉ trên ảnh RGB: `brightness/contrast/saturation ~ U(0.85, 1.15)`)

---

## 5. Đánh Giá Phân Đoạn, Đa Checkpoint & Hậu Xử Lý Không Gian

### 5.1. Bộ chỉ số đánh giá Region + Boundary ([`src/inference_mask_rgb.py`](file:///d:/datn%20cv/src/inference_mask_rgb.py))
- **Nhóm chỉ số vùng (Region-based):** Per-class `IoU`, `F1`, `Precision`, `Recall`; `mIoU_5` (5 lớp chính chuẩn ISPRS), `mIoU_6`, `Building IoU`, `mF1_5`, `mF1_6`, `OA`, `Confusion Matrix 6×6`.
- **Nhóm chỉ số đường viền (Boundary IoU — `d = 5 px ≡ 25 cm`, `replicate` padding khử biên giả 4 cạnh mảnh cắt):** Per-class `BIoU`, `mBIoU_5`, `mBIoU_6`, và trọng tâm **`Building BIoU`** phục vụ ước lượng thể tích 3D tòa nhà ($V_{\text{Building}} = \sum H_{\text{nDSM}} \cdot \Delta S$).
- **Hiệu năng & tài nguyên (`efficiency`):** `total_params_m`, `trainable_params_m`, `train_peak_vram_allocated_mb/reserved_mb`, `eval_peak_vram_allocated_mb/reserved_mb`, `total_train_time_sec/min/hours`, `avg_epoch_time_sec`, `time_to_best_epoch_hours`.

### 5.2. Cơ chế lưu 3 Best Checkpoints độc lập (`Multi-Criteria Checkpointing`)
Trong 1 lượt huấn luyện 100 epochs, [`train_segformer_mit_b2_rgb.py`](file:///d:/datn%20cv/train_segformer_mit_b2_rgb.py) lưu độc lập:
1. `checkpoints/best_miou5.pt` — theo `val_mIoU_5cls` → dùng đánh giá Test chính thức và ghép 14 bình đồ $6000 \times 6000$ tại `<output_dir>/` (`test_metrics_segformer_mit_b2_rgb.json` và `test_metrics_best_miou5.json`).
2. `checkpoints/best_miou6.pt` — theo `val_mIoU_6cls` (dự phòng tương thích ngược và phân tích cả lớp *Clutter*).
3. `checkpoints/best_building_iou.pt` — theo `val_building_iou` → tự động đánh giá Test & ghép 14 bình đồ riêng vào `<output_dir>/eval_best_building_iou/` (kèm bản sao `test_metrics_best_building_iou.json` tại gốc `<output_dir>/`).
4. `checkpoints/last_checkpoint.pt` — lưu trạng thái `model`, `optimizer`, `scheduler`, `scaler` và `history` để tự động resume nếu tiến trình bị ngắt.

### 5.3. Ghép cuốn chiếu 14 bình đồ Test $6000 \times 6000$ & Xuất trực tiếp không nén `.zip`
- Áp dụng **On-Demand Streaming 3D Probability Volume Stitching**: chỉ cấp phát bộ đệm `(6, 6000, 6000)` cho `tile_id` đang chạy và giải phóng ngay khi đủ 144 mảnh (tối đa ~864 MB RAM).
- Lưu 14 cặp ảnh `PNG` (`compress_level=6`) gồm mặt nạ chỉ số lớp (`_id_6000x6000.png`) và mặt nạ màu chuẩn ISPRS (`_color_6000x6000.png`), cùng 28 ảnh so sánh trực quan 3 cột (`visual_comparisons/`).
- Hỗ trợ tùy chọn `--save_prob_volume` lưu `.npz` float16 nén phục vụ Late Fusion với nhánh nDSM.
- **Không tự động tạo `.zip`** và không nhân bản `training_history.json` / `training_curves` vào `eval_best_building_iou/`.

---

## 6. Triển Khai & Lệnh Chạy Trên Server GPU

### 6.1. Các file cần đẩy lên Server
- [`src/model_segformer_rgb.py`](file:///d:/datn%20cv/src/model_segformer_rgb.py) *(đã cập nhật)*
- [`train_segformer_mit_b2_rgb.py`](file:///d:/datn%20cv/train_segformer_mit_b2_rgb.py) *(mới)*
- [`PLAN_SEGFORMER_MIT_B2_RGB.md`](file:///d:/datn%20cv/PLAN_SEGFORMER_MIT_B2_RGB.md) *(mới)*
- *(Dùng chung các file sẵn có trên Server: `src/dataset.py`, `src/inference_mask_rgb.py`, `configs/potsdam_38tiles_split.json`, `scripts/prepare_potsdam_cache_server.py`.)*

### 6.2. Lệnh huấn luyện & đánh giá chuẩn trên Server (100 epochs)
```bash
python train_segformer_mit_b2_rgb.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512 \
  --output_dir experiments/segformer_mit_b2_rgb_ep100 \
  --epochs 100 \
  --batch_size 8 \
  --grad_accum_steps 2 \
  --num_workers 4
```

*(Tùy chọn đối chiếu trực tiếp với kết quả U-Net ResNet-34 RGB trong bảng tổng kết Test: thêm `--unet_rgb_metrics experiments/unet_r34_rgb_baseline/test_metrics_best_miou5.json`.)*

### 6.3. Lệnh chỉ chạy đánh giá Test từ checkpoint đã có (`--eval_only`)
```bash
python train_segformer_mit_b2_rgb.py \
  --output_dir experiments/segformer_mit_b2_rgb_ep100 \
  --eval_only
```

### 6.4. Cấu trúc đầu ra sau khi hoàn tất
```text
experiments/segformer_mit_b2_rgb_ep100/
├── checkpoints/
│   ├── best_miou5.pt
│   ├── best_miou6.pt
│   ├── best_building_iou.pt
│   └── last_checkpoint.pt
├── training_history.json
├── training_curves_segformer_mit_b2_rgb.png
├── test_metrics_segformer_mit_b2_rgb.json
├── test_metrics_best_miou5.json
├── test_metrics_best_building_iou.json
├── Mask_RGB_Outputs/
│   ├── visual_comparisons/                  # 28 ảnh 3 cột [RGB | GT | Mask_RGB]
│   └── stitched_6000x6000/                  # 14 cặp ảnh ID + Color (6000x6000)
└── eval_best_building_iou/
    ├── test_metrics_segformer_mit_b2_rgb.json
    └── Mask_RGB_Outputs/
        ├── visual_comparisons/
        └── stitched_6000x6000/
```
