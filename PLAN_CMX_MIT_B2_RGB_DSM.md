# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám Đa phương thức ISPRS Potsdam (RGB + DSM) với CMX (Dual-Branch SegFormer MiT-B2 + CM-FRM + FFM)
*(Chuẩn hóa 100% quy trình thực nghiệm Full Benchmark 38 bình đồ: 18 Train / 6 Val / 14 Test — Đồng bộ với `PLAN_SEGFORMER_MIT_B2_RGB.md`, `PLAN_SEGFORMER_MIT_B2_RGB_DSM.md` và `PLAN_UNET_R34_RGB_DSM.md`)*

---

## 1. Tập Dữ Liệu & Quy Trình Cắt Mảnh Đồng Bộ (RGB + DSM + Mask)

### 1.1. Nguồn dữ liệu gốc trên Server
- **Ảnh trực giao RGB (`datasets/Potsdam/Images/`):** `top_potsdam_<tile_id>_RGB.tif` — 3 kênh `("R", "G", "B")`, `uint8`, `6000 × 6000 px`, GSD = `5 cm/pixel`.
- **Mặt nạ nhãn (`datasets/Potsdam/Labels/`):** `top_potsdam_<tile_id>_label.tif` — mã hóa 3-bit (`> 128`) giải mã sạch cả tấm `4_12`.
- **Bản đồ bề mặt số DSM (`datasets/potsdam_dataset/potsdam/rasters/`):** `dsm_potsdam_<RR>_<CC>.tif` (`float32`, đơn vị mét), tái sử dụng trực tiếp bộ đệm `5.472` mảnh `.npy` (`float32`, `512 × 512`) đã cắt bởi [`scripts/prepare_potsdam_dsm_cache.py`](file:///d:/datn%20cv/scripts/prepare_potsdam_dsm_cache.py) tại `data/potsdam_512/{train,val,test}/dsm/`.

### 1.2. Phân chia 38 bình đồ chuẩn quốc tế ISPRS (`configs/potsdam_38tiles_split.json`)

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh `512 × 512` | Tổng điểm ảnh |
| :--- | :---: | :--- | :---: | :---: |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** (`18 × 144`) | `679.48 M` |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** (`6 × 144`) | `226.49 M` |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** (`14 × 144`) | `528.48 M` |
| **Tổng cộng** | **38** | *(Đồng bộ 1–1 với `DSM2DTM` trên Server)* | **5.472** | **`1.434,45 M`** |

- Lưới tọa độ cắt mảnh (`12 × 12 = 144` mảnh/bình đồ): `grid_offsets = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488]`.

---

## 2. Kiến Trúc CMX (`CMXMiTB2RGBDSM`) & Siêu Tham Số Huấn Luyện

### 2.1. Thông số kiến trúc ([`src/model_cmx_rgb_dsm.py`](file:///d:/datn%20cv/src/model_cmx_rgb_dsm.py))

```mermaid
flowchart LR
    RGB["X_RGB (B, 3, 512, 512)<br/>ImageNet Z-Score"] --> E_RGB["MiT-B2 RGB Encoder<br/>Stage 1..4 (64, 128, 320, 512)"]
    DSM["X_DSM (B, 3, 512, 512)<br/>[D_rel, Z_local, ||∇D||_2]"] --> E_DSM["MiT-B2 DSM Encoder<br/>Stage 1..4 (64, 128, 320, 512)"]
    E_RGB <-->|"Sau mỗi Stage i=1..4:<br/>CM-FRM hiệu chỉnh 2 chiều<br/>rồi truyền tiếp Stage i+1"| E_DSM
    E_RGB --> FFM["4× FFM<br/>FP32-Safe Cross-Attn + ChannelEmbed"]
    E_DSM --> FFM
    FFM --> DEC["All-MLP Decode Head (768)<br/>+ Bilinear Upsample ×4"]
    DEC --> OUT["Logits & Mask_RGB_DSM<br/>(B, 6, 512, 512)"]
```

- **Hai nhánh Encoder `nvidia/mit-b2` (ImageNet-1K):** Chạy xen kẽ từng tầng (`Stage 0 → 3`), hỗ trợ tương thích cả `transformers` v4 và v5+.
- **4 khối CM-FRM (`FeatureRectifyModule`, $\lambda_c = 0.5, \lambda_s = 0.5$):** Hiệu chỉnh 2 chiều theo kênh (`AvgPool + MaxPool → MLP + Sigmoid`) và không gian (`Conv1×1 → ReLU → Conv1×1 + Sigmoid`). Đặc trưng sau hiệu chỉnh đi tiếp vào Stage kế tiếp của 2 Encoder để triệt tiêu dần nhiễu bóng râm RGB và nhiễu mép DSM.
- **4 khối FFM (`FeatureFusionModule`, `ffm_heads = (1, 2, 4, 8)`):**
  - `CrossPath` dùng **Efficient Global Linear Cross-Attention** ($O(N d^2)$) tính `softmax` và tích ngữ cảnh trên `float32` để ổn định tuyệt đối dưới AMP FP16.
  - `ChannelEmbed` trộn không gian-kênh bằng `Conv1×1 + DWConv3×3 + ReLU + Conv1×1 + Residual + BatchNorm2d`.
- **Đầu giải mã `SegformerDecodeHead` (`decoder_hidden_size=768`, `num_classes=6`):** Giữ nguyên đầu giải mã All-MLP giống `SegFormer MiT-B2 RGB` và `Early Fusion 4 kênh` để tách biệt thuần túy tác động của cơ chế hợp nhất CMX.
- **Độ phức tạp tính toán đã kiểm chứng (`512 × 512`, `BS=1`, PyTorch `FlopCounterMode`):** **`65.45M` tham số** (`RGB_enc = 24.20M`, `DSM_enc = 24.20M`, `4× CM-FRM = 5.40M`, `4× FFM = 8.51M`, `All-MLP Decode Head = 3.15M`) | **`177.39 GFLOPs`** (**`88.70 GMACs`**).

### 2.2. Bảng siêu tham số huấn luyện (Tối ưu cho Server GPU 16GB VRAM)

| Tham số | Giá trị mặc định | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ (`epochs`)** | **`100`** | `162` bước optimizer/epoch → **`16.200` bước optimizer** |
| **Batch Size (`batch_size × grad_accum`)** | **`8 × 2` (`Eff BS = 16`)** | Đồng bộ 100% với SegFormer & Dual-UNet (Peak thực tế ~13 GB / 16 GB VRAM) |
| **Mixed Precision (AMP)** | `float16` (`FP16`) + `GradScaler` | `CrossAttention` ép `float32`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| **Optimizer** | `AdamW (wd = 0.01)` | `backbone_lr = 6e-5` (`rgb_encoder` + `dsm_encoder`), `decoder_lr = 6e-4` (`frms` + `ffms` + `decode_head`) |
| **Gradient Clipping (`--max_grad_norm`)** | `1.0` | Ổn định Cross-Attention ở các epoch đầu (đặt `0` để tắt) |
| **LR Scheduler** | `Warmup (2 epochs) + PolyLR (power=1.0)` | 324 bước warmup + 15.876 bước giảm tuyến tính về 0 |
| **Số kênh DSM (`--dsm_channels`)** | `3` (`3` / `1`) | Mặc định `3` (`[D_rel, Z_local, \|\|\nabla D\|\|_2]`) |
| **Gradient Checkpointing** | Tắt *(tùy chọn `--grad_checkpointing`)* | Bật nếu muốn giảm thêm ~30–40% Peak VRAM Train |

---

## 3. Hàm Mất Mát Kết Hợp (Combined Loss Function)

$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{CE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}$$

- `CrossEntropyLoss(ignore_index=255)` + **Multi-class Macro Soft Dice Loss** (`dims=(0,2,3)`, `smooth=1.0`, trung bình đều 6 lớp) tái sử dụng từ [`src/model_segformer_rgb.py`](file:///d:/datn%20cv/src/model_segformer_rgb.py).

---

## 4. Chuẩn Hóa & Tăng Cường Dữ Liệu Đồng Bộ ([`src/dataset_rgb_dsm.py`](file:///d:/datn%20cv/src/dataset_rgb_dsm.py))

Sử dụng trực tiếp `build_rgb_dsm_dataloaders(..., dsm_channels=3)` (không cần sửa file dataset):
1. **3 kênh RGB:** Chuẩn hóa ImageNet Z-score (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
2. **3 kênh DSM (`compute_dsm_3ch_features` — Local Terrain-Invariant):**
   - Kênh 0: Độ cao tương đối cục bộ $D_{\text{rel}} = \text{clip}(D - P_2, 0, 30) / 10 - 1 \in [-1.0, +2.0]$.
   - Kênh 1: Z-score cục bộ nội mảnh $Z_{\text{local}} = \text{clip}((D - \mu) / \max(\sigma, 0.5), -3, 3) / 1.5 \in [-2.0, +2.0]$.
   - Kênh 2: Độ lớn Gradient bề mặt $\|\nabla D\|_2 = \text{clip}(\sqrt{D_x^2 + D_y^2}, 0, 3) - 0.5 \in [-0.5, +2.5]$.
3. **Synchronized Nadir Augmentation (Train):** `H-Flip (p=0.5)`, `V-Flip (p=0.5)`, `Rotate k×90°` đồng bộ lên `(RGB, DSM, Mask)`; `Color Jitter (p=0.5, [0.85, 1.15])` chỉ lên RGB.

---

## 5. Đánh Giá Phân Đoạn, 3 Best Checkpoints & Ghép Bình Đồ Test

- **Chỉ số đánh giá ([`src/inference_mask_rgb.py`](file:///d:/datn%20cv/src/inference_mask_rgb.py)):** Per-class `IoU / BIoU (d=5px) / F1 / Precision / Recall`, `mIoU_5`, `mBIoU_5`, `Building IoU`, `Building BIoU`, `mIoU_6`, `mBIoU_6`, `mF1_5/6`, `OA`, `Confusion Matrix 6×6` và block `efficiency`.
- **3 Best Checkpoints độc lập + Auto-resume:**
  - `checkpoints/best_miou5.pt` → đánh giá Test chính thức tại gốc `<output_dir>/` (`test_metrics_cmx_mit_b2_rgb_dsm.json` & `test_metrics_best_miou5.json`).
  - `checkpoints/best_miou6.pt` → lưu đỉnh `mIoU` cả 6 lớp.
  - `checkpoints/best_building_iou.pt` → đánh giá riêng tại `<output_dir>/eval_best_building_iou/` + bản sao `test_metrics_best_building_iou.json` tại gốc.
  - `checkpoints/last_checkpoint.pt` → hỗ trợ auto-resume khi tiến trình bị ngắt.
- **Ghép cuốn chiếu 14 bình đồ Test `6000×6000` (`Mask_RGB_DSM_Outputs/stitched_6000x6000/`):** Tối đa ~864 MB RAM, xuất 28 ảnh so sánh **4 cột** `[RGB | DSM | GT | Pred]`, tùy chọn `--save_prob_volume`, **không tự động tạo `.zip`**.

---

## 6. Triển Khai & Lệnh Chạy Trên Server GPU (16GB VRAM)

### 6.1. Các file cần đẩy lên Server (3 file mới)
- [`src/model_cmx_rgb_dsm.py`](file:///d:/datn%20cv/src/model_cmx_rgb_dsm.py) *(mới)*
- [`train_cmx_mit_b2_rgb_dsm.py`](file:///d:/datn%20cv/train_cmx_mit_b2_rgb_dsm.py) *(mới)*
- [`PLAN_CMX_MIT_B2_RGB_DSM.md`](file:///d:/datn%20cv/PLAN_CMX_MIT_B2_RGB_DSM.md) *(mới)*
- *(Tái sử dụng trực tiếp trên Server: `src/dataset_rgb_dsm.py`, `src/dataset.py`, `src/model_segformer_rgb.py`, `src/inference_mask_rgb.py`, `configs/potsdam_38tiles_split.json`, `scripts/prepare_potsdam_cache_server.py`, `scripts/prepare_potsdam_dsm_cache.py`.)*

### 6.2. Kiểm tra nhanh 1 epoch trên Server (xác nhận Peak VRAM ~13GB / 16GB)
```bash
python train_cmx_mit_b2_rgb_dsm.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512 \
  --output_dir experiments/_smoke_cmx_rgb_dsm \
  --dsm_channels 3 \
  --epochs 1 \
  --batch_size 8 \
  --grad_accum_steps 2 \
  --num_workers 4
```

### 6.3. Lệnh huấn luyện & đánh giá chính thức (100 epochs, GPU 16GB VRAM)
```bash
python train_cmx_mit_b2_rgb_dsm.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512 \
  --output_dir experiments/cmx_mit_b2_rgb_dsm_ep100 \
  --dsm_channels 3 \
  --epochs 100 \
  --batch_size 8 \
  --grad_accum_steps 2 \
  --backbone_lr 6e-5 \
  --decoder_lr 6e-4 \
  --max_grad_norm 1.0 \
  --num_workers 4
```

*(Nếu cần giảm thêm VRAM có thể thêm cờ `--grad_checkpointing` hoặc chuyển `--batch_size 4 --grad_accum_steps 4`. Tùy chọn in cột đối chiếu `ΔIoU` trực tiếp: truyền thêm `--segformer_rgb_metrics <json>`, `--segformer_dsm_metrics <json>` và/hoặc `--unet_dsm_metrics <json>`.)*

### 6.4. Lệnh chỉ chạy đánh giá Test từ checkpoint đã có (`--eval_only`)
```bash
python train_cmx_mit_b2_rgb_dsm.py \
  --output_dir experiments/cmx_mit_b2_rgb_dsm_ep100 \
  --eval_only
```
