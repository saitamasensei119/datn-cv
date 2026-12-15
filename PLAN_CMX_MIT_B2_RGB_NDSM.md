# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám Đa phương thức ISPRS Potsdam (RGB + nDSM) với CMX (Dual-Branch SegFormer MiT-B2 + CM-FRM + FFM)
*(Chuẩn hóa 100% quy trình thực nghiệm Full Benchmark 38 bình đồ: 18 Train / 6 Val / 14 Test — Đồng bộ tuyệt đối với `PLAN_CMX_MIT_B2_RGB_DSM.md`, `PLAN_SEGFORMER_MIT_B2_RGB_NDSM.md` và `PLAN_UNET_R34_RGB_NDSM.md`)*

---

## 1. Tập Dữ Liệu & Quy Trình Cắt Mảnh Đồng Bộ (RGB + nDSM + Mask)

### 1.1. Nguồn dữ liệu gốc trên Server
- **Ảnh trực giao RGB (`datasets/Potsdam/Images/`):** `top_potsdam_<tile_id>_RGB.tif` — 3 kênh `("R", "G", "B")`, `uint8`, `6000 × 6000 px`, GSD = `5 cm/pixel`.
- **Mặt nạ nhãn (`datasets/Potsdam/Labels/`):** `top_potsdam_<tile_id>_label.tif` — mã hóa 3-bit (`> 128`) giải mã sạch cả tấm `4_12`.
- **Bản đồ chiều cao vật thể chuẩn hóa nDSM (`datasets/potsdam_dataset/potsdam/rasters/ndsm/` hoặc `--ndsm_dir`):**
  - Hỗ trợ cả **GT nDSM** (`ndsm_potsdam_<RR>_<CC>.tif`) lẫn **Predicted nDSM** sinh từ mô hình `DSM2DTM` (`pred_ndsm.tif` qua [`scripts/compute_ndsm_from_pred_dtm.py`](file:///d:/datn%20cv/scripts/compute_ndsm_from_pred_dtm.py)).
  - Tái sử dụng bộ đệm `5.472` mảnh `.npy` (`float32`, `512 × 512`) do [`scripts/prepare_potsdam_ndsm_cache.py`](file:///d:/datn%20cv/scripts/prepare_potsdam_ndsm_cache.py) tạo tại `data/potsdam_512/{train,val,test}/ndsm/` (tách biệt hoàn toàn với `dsm/`, tự động lấp `NaN`/`nodata`, kẹp ngưỡng vật lý $H \ge 0.0\text{ m}$ và đệm biên về `6000 × 6000`).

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

### 2.1. Thông số kiến trúc (Tái sử dụng nguyên vẹn [`src/model_cmx_rgb_dsm.py`](file:///d:/datn%20cv/src/model_cmx_rgb_dsm.py))

```mermaid
flowchart LR
    RGB["X_RGB (B, 3, 512, 512)<br/>ImageNet Z-Score"] --> E_RGB["MiT-B2 RGB Encoder<br/>Stage 1..4 (64, 128, 320, 512)"]
    NDSM["X_nDSM (B, 3, 512, 512)<br/>[H_lin, H_log, ||∇H||_2]"] --> E_NDSM["MiT-B2 nDSM Encoder<br/>Stage 1..4 (64, 128, 320, 512)"]
    E_RGB <-->|"Sau mỗi Stage i=1..4:<br/>CM-FRM hiệu chỉnh 2 chiều<br/>rồi truyền tiếp Stage i+1"| E_NDSM
    E_RGB --> FFM["4× FFM<br/>FP32-Safe Cross-Attn + ChannelEmbed"]
    E_NDSM --> FFM
    FFM --> DEC["All-MLP Decode Head (768)<br/>+ Bilinear Upsample ×4"]
    DEC --> OUT["Logits & Mask_RGB_nDSM<br/>(B, 6, 512, 512)"]
```

- **Kiểm soát biến số tuyệt đối (Ablation Parity):** Tái sử dụng 100% lớp `CMXMiTB2RGBDSM` (`2× nvidia/mit-b2` + `4× CM-FRM` + `4× FFM` với `CrossAttention` ép `float32` + `SegformerDecodeHead 768`).
  - Đối chiếu trực tiếp với `CMX MiT-B2 (RGB+DSM)` → tách biệt thuần túy giá trị của việc khử địa hình nền ($\text{DSM} \rightarrow \text{nDSM}$).
  - Đối chiếu trực tiếp với `SegFormer MiT-B2 Early Fusion 4ch (RGB+nDSM)` → đo lợi ích **Cross-Modal Dual-Branch Fusion (CM-FRM + FFM)** so với **Early Fusion** trên cùng đầu vào RGB+nDSM.
  - Đối chiếu trực tiếp với `Dual-UNet ResNet-34 (RGB+nDSM)` → đo lợi ích **Dual-Transformer (CMX)** so với **Dual-CNN (SE-Gated)** trên cùng biểu diễn 3 kênh nDSM `[H_lin, H_log, ||∇H||_2]`.
- **Độ phức tạp tính toán đã kiểm chứng (`512 × 512`, `BS=1`, PyTorch `FlopCounterMode`):** **`65.45M` tham số** (`RGB_enc = 24.20M`, `nDSM_enc = 24.20M`, `4× CM-FRM = 5.40M`, `4× FFM = 8.51M`, `All-MLP Decode Head = 3.15M`) | **`177.39 GFLOPs`** (**`88.70 GMACs`**).

### 2.2. Bảng siêu tham số huấn luyện (Đồng bộ 100% với `PLAN_CMX_MIT_B2_RGB_DSM.md`)

| Tham số | Giá trị mặc định | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ (`epochs`)** | **`100`** | `162` bước optimizer/epoch → **`16.200` bước optimizer** |
| **Batch Size (`batch_size × grad_accum`)** | **`8 × 2` (`Eff BS = 16`)** | Đồng bộ 100% với CMX RGB+DSM, SegFormer & Dual-UNet (Peak ~13 GB / 16 GB VRAM) |
| **Mixed Precision (AMP)** | `float16` (`FP16`) + `GradScaler` | `CrossAttention` ép `float32`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| **Optimizer** | `AdamW (wd = 0.01)` | `backbone_lr = 6e-5` (`rgb_encoder` + `dsm_encoder`), `decoder_lr = 6e-4` (`frms` + `ffms` + `decode_head`) |
| **Gradient Clipping (`--max_grad_norm`)** | `1.0` | Ổn định Cross-Attention ở các epoch đầu (đặt `0` để tắt) |
| **LR Scheduler** | `Warmup (2 epochs) + PolyLR (power=1.0)` | 324 bước warmup + 15.876 bước giảm tuyến tính về 0 |
| **Số kênh nDSM (`--ndsm_channels`)** | **`3`** (`3` / `1`) | Mặc định `3` (`[H_lin, H_log, \|\|\nabla H\|\|_2]`); tùy chọn `1` kèm `--ndsm_1ch_mode {linear, log}` |
| **Gradient Checkpointing** | Tắt *(tùy chọn `--grad_checkpointing`)* | Bật nếu chạy trên GPU VRAM < 16 GB |

---

## 3. Hàm Mất Mát Kết Hợp (Combined Loss Function)

$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{CE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}$$

- `CrossEntropyLoss(ignore_index=255)` + **Multi-class Macro Soft Dice Loss** (`dims=(0,2,3)`, `smooth=1.0`, trung bình đều 6 lớp) tái sử dụng từ [`src/model_segformer_rgb.py`](file:///d:/datn%20cv/src/model_segformer_rgb.py).

---

## 4. Chuẩn Hóa 3 Kênh nDSM & Tăng Cường Dữ Liệu Đồng Bộ ([`src/dataset_rgb_ndsm.py`](file:///d:/datn%20cv/src/dataset_rgb_ndsm.py))

Sử dụng trực tiếp `build_rgb_ndsm_dataloaders(..., ndsm_channels=3)` (không cần sửa file dataset):
1. **3 kênh RGB:** Chuẩn hóa ImageNet Z-score (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
2. **3 kênh nDSM (`compute_ndsm_3ch_features` — Physical Multi-Scale Height Normalization):**
   - **Kênh 0 — Chiều cao vật lý tuyến tính ($H_{\text{lin}}$):**
     $$H_{\text{lin}} = \frac{\text{clip}(\max(H, 0.0), 0.0, 35.0)}{11.67} - 1.0 \in [-1.0, +2.0]$$
     *(Cố định mốc mặt đất $H = 0.0\text{ m} \equiv -1.0$ trên toàn bộ 38 bình đồ, bảo toàn thang đo mét tuyệt đối).*
   - **Kênh 1 — Chiều cao nén Logarit ($H_{\text{log}}$):**
     $$H_{\text{log}} = \frac{\ln(1.0 + \text{clip}(\max(H, 0.0), 0.0, 35.0))}{\ln(36.0)} \cdot 2.0 - 1.0 \in [-1.0, +1.0]$$
     *(Phóng đại độ nhạy dải chiều cao thấp `0..3 m` để phân tách sắc nét Impervious/LowVeg vs Car vs Tree/Building).*
   - **Kênh 2 — Độ lớn Gradient bước nhảy chiều cao ($\|\nabla H\|_2$):**
     $$G_H = \text{clip}\left(\sqrt{H_x^2 + H_y^2}, 0.0, 3.0\right) - 0.5 \in [-0.5, +2.5]$$
     *(Làm nổi bật tường tòa nhà, thành xe, rìa tán cây và bất biến dấu 100% khi xoay/lật ảnh).*
3. **Synchronized Nadir Augmentation (chỉ cho Train):**
   - `H-Flip (p=0.5)`, `V-Flip (p=0.5)`, `Rotate k×90°` áp dụng đồng bộ lên `(RGB, nDSM, Mask)` trước khi trích xuất 3 kênh đặc trưng.
   - `Photometric Color Jitter (p=0.5, [0.85, 1.15])` chỉ áp dụng lên 3 kênh RGB.

---

## 5. Đánh Giá Phân Đoạn, 3 Best Checkpoints & Ghép Bình Đồ Test

- **Chỉ số đánh giá ([`src/inference_mask_rgb.py`](file:///d:/datn%20cv/src/inference_mask_rgb.py)):** Per-class `IoU / BIoU (d=5px) / F1 / Precision / Recall`, `mIoU_5`, `mBIoU_5`, `Building IoU`, `Building BIoU`, `mIoU_6`, `mBIoU_6`, `mF1_5/6`, `OA`, `Confusion Matrix 6×6` và block `efficiency`.
- **3 Best Checkpoints độc lập + Auto-resume:**
  - `checkpoints/best_miou5.pt` → đánh giá Test chính thức tại gốc `<output_dir>/` (`test_metrics_cmx_mit_b2_rgb_ndsm.json` & `test_metrics_best_miou5.json`).
  - `checkpoints/best_miou6.pt` → lưu đỉnh `mIoU` cả 6 lớp.
  - `checkpoints/best_building_iou.pt` → đánh giá riêng tại `<output_dir>/eval_best_building_iou/` + bản sao `test_metrics_best_building_iou.json` tại gốc cho bài toán ước lượng thể tích 3D tòa nhà ($V_{\text{Building}}$).
  - `checkpoints/last_checkpoint.pt` → hỗ trợ auto-resume khi tiến trình bị ngắt.
- **Ghép cuốn chiếu 14 bình đồ Test `6000×6000` (`Mask_RGB_nDSM_Outputs/stitched_6000x6000/`):** Tối đa ~864 MB RAM, xuất 28 ảnh so sánh **4 cột** `[RGB | nDSM (m) | GT | Pred]`, tùy chọn `--save_prob_volume`, **không tự động tạo `.zip`**.

---

## 6. Triển Khai & Lệnh Chạy Trên Server GPU (16GB VRAM)

### 6.1. Các file cần đẩy lên Server (chỉ 2 file mới)
- [`train_cmx_mit_b2_rgb_ndsm.py`](file:///d:/datn%20cv/train_cmx_mit_b2_rgb_ndsm.py) *(mới — nối trực tiếp `CMXMiTB2RGBDSM` với `dataset_rgb_ndsm.py` và `prepare_potsdam_ndsm_cache.py`)*
- [`PLAN_CMX_MIT_B2_RGB_NDSM.md`](file:///d:/datn%20cv/PLAN_CMX_MIT_B2_RGB_NDSM.md) *(mới)*
- *(Tái sử dụng 100% file sẵn có trên Server: `src/model_cmx_rgb_dsm.py`, `src/dataset_rgb_ndsm.py`, `src/dataset.py`, `src/model_segformer_rgb.py`, `src/inference_mask_rgb.py`, `configs/potsdam_38tiles_split.json`, `scripts/prepare_potsdam_cache_server.py`, `scripts/prepare_potsdam_ndsm_cache.py`.)*

### 6.2. Lệnh huấn luyện & đánh giá chuẩn trên Server — GT nDSM (100 epochs, GPU 16GB VRAM)
```bash
python train_cmx_mit_b2_rgb_ndsm.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512 \
  --output_dir experiments/cmx_mit_b2_rgb_ndsm_ep100 \
  --ndsm_channels 3 \
  --epochs 100 \
  --batch_size 8 \
  --grad_accum_steps 2 \
  --backbone_lr 6e-5 \
  --decoder_lr 6e-4 \
  --max_grad_norm 1.0 \
  --num_workers 4
```

*(Tùy chọn in cột đối chiếu `ΔIoU` trực tiếp với các nhánh khác: truyền thêm `--cmx_dsm_metrics <json>`, `--segformer_ndsm_metrics <json>` và/hoặc `--unet_ndsm_metrics <json>`.)*

### 6.3. Lệnh chạy với Predicted nDSM từ `DSM2DTM` (tách riêng bộ đệm cache)
```bash
python train_cmx_mit_b2_rgb_ndsm.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512_pred_ndsm \
  --ndsm_dir <thư_mục_chứa_pred_ndsm> \
  --output_dir experiments/cmx_mit_b2_rgb_pred_ndsm_ep100 \
  --ndsm_channels 3 \
  --epochs 100 \
  --batch_size 8 \
  --grad_accum_steps 2 \
  --num_workers 4
```

### 6.4. Lệnh chỉ chạy đánh giá Test từ checkpoint đã có (`--eval_only`)
```bash
python train_cmx_mit_b2_rgb_ndsm.py \
  --output_dir experiments/cmx_mit_b2_rgb_ndsm_ep100 \
  --eval_only
```
