# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám Đa phương thức ISPRS Potsdam (RGB + DSM) với SegFormer MiT-B2 Đơn nhánh (Early Fusion 4 Kênh)
*(Chuẩn hóa 100% quy trình thực nghiệm Full Benchmark 38 bình đồ: 18 Train / 6 Val / 14 Test — Đồng bộ với `PLAN_SEGFORMER_MIT_B2_RGB.md` và `PLAN_UNET_R34_RGB_DSM.md`)*

---

## 1. Tập Dữ Liệu & Quy Trình Cắt Mảnh Đồng Bộ (RGB + DSM + Mask)

### 1.1. Nguồn dữ liệu gốc trên Server
- **Ảnh trực giao RGB (`datasets/Potsdam/Images/`):** `top_potsdam_<tile_id>_RGB.tif` — 3 kênh `("R", "G", "B")`, `uint8`, `6000 × 6000 px`, GSD = `5 cm/pixel`.
- **Mặt nạ nhãn (`datasets/Potsdam/Labels/`):** `top_potsdam_<tile_id>_label.tif` — mã hóa 3-bit (`> 128`) giải mã sạch cả tấm `4_12`.
- **Bản đồ bề mặt số DSM (`datasets/potsdam_dataset/potsdam/rasters/`):** `dsm_potsdam_<RR>_<CC>.tif` (`float32`, đơn vị mét), được [`scripts/prepare_potsdam_dsm_cache.py`](file:///d:/datn%20cv/scripts/prepare_potsdam_dsm_cache.py) tự động lấp điểm khuyết (`NaN`/`nodata`), căn chỉnh đúng `6000 × 6000` và cắt thành `5.472` mảnh `.npy` (`float32`, `512 × 512`) trùng khít 1–1 tên file với `images/*.jpg` và `masks/*.png`.

### 1.2. Phân chia 38 bình đồ chuẩn quốc tế ISPRS (`configs/potsdam_38tiles_split.json`)

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh `512 × 512` | Tổng điểm ảnh |
| :--- | :---: | :--- | :---: | :---: |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** (`18 × 144`) | `679.48 M` |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** (`6 × 144`) | `226.49 M` |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** (`14 × 144`) | `528.48 M` |
| **Tổng cộng** | **38** | *(Đồng bộ 1–1 với `DSM2DTM` trên Server)* | **5.472** | **`1.434,45 M`** |

- Lưới tọa độ cắt mảnh (`12 × 12 = 144` mảnh/bình đồ): `grid_offsets = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488]`.

---

## 2. Kiến Trúc SegFormer MiT-B2 Đơn Nhánh (Early Fusion 4 Kênh) & Siêu Tham Số

### 2.1. Thông số kiến trúc `SegFormerRGBDSMEarlyFusion` ([`src/model_segformer_rgb_dsm.py`](file:///d:/datn%20cv/src/model_segformer_rgb_dsm.py))

```mermaid
flowchart LR
    RGB["X_RGB (B, 3, 512, 512)<br/>ImageNet Z-Score"] --> CAT["Early Fusion Concat<br/>X_4ch (B, 4, 512, 512)"]
    DSM["X_DSM (B, 1, 512, 512)<br/>Local Rel Height D_rel"] --> CAT
    CAT --> PE["Overlap Patch Embed Stage 1<br/>Conv2d(4 -> 64, k=7, s=4, p=3)<br/>Ch 0..2: Pretrained RGB | Ch 3: Mean/Zero Init"]
    PE --> ENC["MiT-B2 Encoder (4 tầng)<br/>F1(64,128²) F2(128,64²) F3(320,32²) F4(512,16²)"]
    ENC --> DEC["All-MLP Decode Head (768)<br/>+ Bilinear Upsample ×4"]
    DEC --> OUT["Logits & Mask_RGB_DSM<br/>(B, 6, 512, 512)"]
```

- **Khởi tạo backbone:** `nvidia/mit-b2` (ImageNet-1K), giữ nguyên toàn bộ cấu trúc 4 tầng MiT-B2 và `All-MLP Decode Head` (`decoder_hidden_size=768`).
- **Mở rộng tầng nhúng đầu vào (`adapt_segformer_input_to_4ch`):**
  - Thay `segformer.encoder.patch_embeddings[0].proj` từ `Conv2d(3, 64, 7×7, stride=4, padding=3)` thành `Conv2d(4, 64, 7×7, stride=4, padding=3)` và cập nhật `config.num_channels = 4`.
  - Sao chép nguyên trọng số pretrained 3 kênh RGB (`weight[:, :3]`) và `bias`.
  - Kênh thứ 4 (DSM) khởi tạo theo `--dsm_init`:
    - `mean` *(mặc định)*: `weight[:, 3:4] = old_weight.mean(dim=1, keepdim=True)` — kế thừa bộ lọc biên/tương phản pretrained ngay từ bước 0.
    - `zero`: `weight[:, 3:4] = 0.0` — khởi đầu tương đương tuyệt đối nhánh chỉ RGB rồi học dần đóng góp DSM.
- **Tổng số tham số:** `27.35M` (`+3.136` tham số cho kênh thứ 4, gần như không tăng chi phí tính toán hay VRAM so với nhánh chỉ RGB).

### 2.2. Bảng siêu tham số huấn luyện (Đồng bộ 100% với `PLAN_SEGFORMER_MIT_B2_RGB.md`)

| Tham số | Giá trị mặc định | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ (`epochs`)** | **`100`** | `162` bước optimizer/epoch → **`16.200` bước optimizer** |
| **Batch Size (`batch_size × grad_accum`)** | `8 × 2` (`Eff BS = 16`) | Giữ nguyên so với nhánh RGB |
| **Mixed Precision (AMP)** | `float16` (`FP16`) + `GradScaler` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| **Optimizer** | `AdamW (wd = 0.01)` | `backbone_lr = 6e-5` (`model.segformer`), `decoder_lr = 6e-4` (`model.decode_head`) |
| **LR Scheduler** | `Warmup (2 epochs) + PolyLR (power=1.0)` | 324 bước warmup + 15.876 bước giảm tuyến tính về 0 |
| **Khởi tạo kênh 4 (`--dsm_init`)** | `mean` (`mean` / `zero`) | Truyền qua CLI |

---

## 3. Hàm Mất Mát Kết Hợp (Combined Loss Function)

$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{CE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}$$

- `CrossEntropyLoss(ignore_index=255)` + **Multi-class Macro Soft Dice Loss** (`dims=(0,2,3)`, `smooth=1.0`, trung bình đều 6 lớp).

---

## 4. Chuẩn Hóa 4 Kênh & Tăng Cường Dữ Liệu Đồng Bộ ([`src/dataset_rgb_dsm.py`](file:///d:/datn%20cv/src/dataset_rgb_dsm.py))

Sử dụng `build_rgb_dsm_dataloaders(..., dsm_channels=1)`:
1. **3 kênh RGB:** Chuẩn hóa ImageNet Z-score (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
2. **1 kênh DSM (`compute_dsm_1ch_rel_height` — Local Relative Height $D_{\text{rel}}$):**
   $$p_2 = \text{Percentile}(D, 2\%), \qquad D_{\text{rel}} = \frac{\text{clip}(D - p_2, 0.0, 30.0)}{10.0} - 1.0 \in [-1.0, +2.0]$$
   - Khử độ lệch cao độ nền tuyệt đối giữa 38 bình đồ Potsdam.
   - Giữ nguyên thứ tự độ cao vật lý và khớp thang đo với 3 kênh RGB sau chuẩn hóa ImageNet.
3. **Synchronized Nadir Augmentation (chỉ cho Train):**
   - `H-Flip (p=0.5)`, `V-Flip (p=0.5)`, `Rotate k×90°` áp dụng đồng bộ lên `(RGB, DSM, Mask)`.
   - `Photometric Color Jitter (p=0.5, [0.85, 1.15])` chỉ áp dụng lên 3 kênh RGB.

---

## 5. Đánh Giá Phân Đoạn, 3 Best Checkpoints & Ghép Bình Đồ Test

- **Chỉ số đánh giá ([`src/inference_mask_rgb.py`](file:///d:/datn%20cv/src/inference_mask_rgb.py)):** Per-class `IoU / BIoU (d=5px) / F1 / Precision / Recall`, `mIoU_5`, `mBIoU_5`, `Building IoU`, `Building BIoU`, `mIoU_6`, `mBIoU_6`, `mF1_5/6`, `OA`, `Confusion Matrix 6×6` và block `efficiency` (Peak VRAM Train/Infer, thời gian Train/Epoch).
- **3 Best Checkpoints độc lập:**
  - `checkpoints/best_miou5.pt` → đánh giá Test chính thức tại gốc `<output_dir>/` (`test_metrics_segformer_mit_b2_rgb_dsm.json` & `test_metrics_best_miou5.json`).
  - `checkpoints/best_miou6.pt` → lưu đỉnh `mIoU` cả 6 lớp (dự phòng tương thích ngược).
  - `checkpoints/best_building_iou.pt` → đánh giá riêng tại `<output_dir>/eval_best_building_iou/` + bản sao `test_metrics_best_building_iou.json` tại gốc cho bài toán ước lượng thể tích 3D tòa nhà.
  - `checkpoints/last_checkpoint.pt` → hỗ trợ auto-resume.
- **Ghép cuốn chiếu 14 bình đồ Test `6000×6000` (`Mask_RGB_DSM_Outputs/stitched_6000x6000/`):** Tối đa ~864 MB RAM, xuất ảnh so sánh **4 cột** `[RGB | DSM | GT | Pred]` (28 ảnh), tùy chọn `--save_prob_volume`, **không tự động tạo `.zip`**.

---

## 6. Triển Khai & Lệnh Chạy Trên Server GPU

### 6.1. Các file cần đẩy lên Server
- [`src/dataset_rgb_dsm.py`](file:///d:/datn%20cv/src/dataset_rgb_dsm.py) *(đã cập nhật hỗ trợ `dsm_channels=1`, tương thích ngược 100% với Dual-UNet)*
- [`src/model_segformer_rgb_dsm.py`](file:///d:/datn%20cv/src/model_segformer_rgb_dsm.py) *(mới)*
- [`train_segformer_mit_b2_rgb_dsm.py`](file:///d:/datn%20cv/train_segformer_mit_b2_rgb_dsm.py) *(mới)*
- [`PLAN_SEGFORMER_MIT_B2_RGB_DSM.md`](file:///d:/datn%20cv/PLAN_SEGFORMER_MIT_B2_RGB_DSM.md) *(mới)*

### 6.2. Lệnh huấn luyện & đánh giá chuẩn trên Server (100 epochs)
```bash
python train_segformer_mit_b2_rgb_dsm.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512 \
  --output_dir experiments/segformer_mit_b2_rgb_dsm_ep100 \
  --dsm_init mean \
  --epochs 100 \
  --batch_size 8 \
  --grad_accum_steps 2 \
  --num_workers 4
```

*(Tùy chọn in cột đối chiếu `ΔIoU` trực tiếp với nhánh RGB hoặc Dual-UNet RGB+DSM: truyền thêm `--segformer_rgb_metrics <path_json>` và/hoặc `--unet_rgb_dsm_metrics <path_json>`.)*

### 6.3. Lệnh chỉ chạy đánh giá Test từ checkpoint đã có (`--eval_only`)
```bash
python train_segformer_mit_b2_rgb_dsm.py \
  --output_dir experiments/segformer_mit_b2_rgb_dsm_ep100 \
  --eval_only
```
