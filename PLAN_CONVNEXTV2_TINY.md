# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám ISPRS Potsdam với ConvNeXt V2-Tiny + UPerNet trên 3 Đầu vào (RGB, RGB + DSM, RGB + nDSM)
*(Chuẩn hóa 100% quy trình thực nghiệm Full Benchmark 38 bình đồ: 18 Train / 6 Val / 14 Test — Đồng bộ với bộ `SegFormer MiT-B2`, `U-Net ResNet-34` và `CMX MiT-B2`)*

---

## 1. Tập Dữ Liệu & Phân Chia Chuẩn 38 Bình Đồ ([`configs/potsdam_38tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_38tiles_split.json))

Tái sử dụng trực tiếp bộ đệm 5.472 mảnh `512 × 512` (`12 × 12 = 144` mảnh/bình đồ, `grid_offsets = [0, 500, ..., 5000, 5488]`, giải mã nhãn 3-bit sạch cả tấm `4_12`) đồng bộ 1–1 với `DSM2DTM` trên Server:

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh `512 × 512` | Tổng điểm ảnh |
| :--- | :---: | :--- | :---: | :---: |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** | `679.48 M` |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** | `226.49 M` |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** | `528.48 M` |
| **Tổng cộng** | **38** | *(0% rò rỉ dữ liệu với `DSM2DTM`)* | **5.472** | **`1.434,45 M`** |

---

## 2. Kiến Trúc ConvNeXt V2-Tiny + UPerNet & Early Fusion 4 Kênh ([`src/model_convnextv2_seg.py`](file:///d:/datn%20cv/src/model_convnextv2_seg.py))

```mermaid
flowchart LR
    RGB["X_RGB (B, 3, 512, 512)<br/>ImageNet Z-Score"] --> CAT["3ch (RGB) hoặc<br/>Early Fusion 4ch (RGB + D_rel / H_lin)"]
    H["X_Height (B, 1, 512, 512)<br/>DSM D_rel hoặc nDSM H_lin"] -.-> CAT
    CAT --> STEM["Stem Patch Embed<br/>Conv2d(3/4 -> 96, k=4, s=4)<br/>Ch 0..2: Pretrained | Ch 3: Mean/Zero"]
    STEM --> BB["ConvNeXt V2-Tiny Backbone<br/>depths=[3,3,9,3], C=[96,192,384,768]<br/>(FP32-Safe GRN + DropPath=0.2)"]
    BB --> UPER["UPerNet Decoder (hs=256)<br/>PPM(1,2,3,6) + FPN 4 tầng"]
    BB -.->|"Chỉ pha Train (w=0.4)"| AUX["Auxiliary FCN Head<br/>(stage3: 384 -> 128 -> 6)"]
    UPER --> OUT["Bilinear ×4 -> Logits & Mask<br/>(B, 6, 512, 512)"]
```

- **Khung xương:** `facebook/convnextv2-tiny-1k-224` (FCMAE pretrain + ImageNet-1K finetune — đồng bộ chuẩn tiền huấn luyện ImageNet-1K với `ResNet-34` và `nvidia/mit-b2`), `depths = [3, 3, 9, 3]`, `hidden_sizes = [96, 192, 384, 768]` (`27.87M` tham số backbone).
- **Chống tràn số FP16 (`FP32SafeConvNextV2GRN`):** Toàn bộ 18 lớp `ConvNextV2GRN` được tự động bọc chạy phép `torch.norm(..., p=2, dim=(1, 2))` trên `float32` khi bật AMP FP16 (giữ nguyên tên khóa `weight`/`bias` của Hugging Face) nhằm triệt tiêu hoàn toàn nguy cơ tràn `inf/NaN` trên đặc trưng độ phân giải lớn `128 × 128`.
- **Early Fusion 4 kênh (`adapt_convnextv2_input_to_4ch`):** Mở rộng tầng `backbone.embeddings.patch_embeddings` từ `Conv2d(3 → 96, k=4, s=4)` sang `Conv2d(4 → 96, k=4, s=4)` (`+1.536` tham số); kênh `0..2` giữ nguyên trọng số RGB pretrained + `bias`, kênh thứ `4` khởi tạo theo `--dsm_init` / `--height_init` (`mean` mặc định hoặc `zero`).
- **Đầu giải mã UPerNet:** `hidden_size=256`, `pool_scales=(1, 2, 3, 6)`, `use_auxiliary_head=True` (`stage3`: `384 → 128 → 6`, trọng số `0.4` chỉ tính khi `model.train()`; pha `eval()` bỏ qua nhánh phụ).
  - **Độ phức tạp đã kiểm chứng (`512 × 512`, `BS=1`, `eval()`, PyTorch `FlopCounterMode`):**
    - Nhánh `RGB` (3 kênh): **`37.53M` tham số** | **`152.82 GFLOPs`** (`76.41 GMACs`).
    - Nhánh `RGB + DSM` / `RGB + nDSM` (Early Fusion 4 kênh): **`37.54M` tham số** | **`152.87 GFLOPs`** (`76.43 GMACs`).
  - *(Tùy chọn truyền `--decoder_hidden_size 512` nếu muốn dùng cấu hình UPerNet ADE20K đầy đủ `60.18M` params.)*

---

## 3. Chuẩn Hóa 3 Đầu Vào, Siêu Tham Số & Hàm Mất Mát

### 3.1. Bộ nạp dữ liệu & chuẩn hóa (Tái sử dụng 100% dataset sẵn có)
1. **Nhánh `RGB` ([`src/dataset.py`](file:///d:/datn%20cv/src/dataset.py)):** 3 kênh RGB chuẩn hóa ImageNet Z-score + Nadir Augmentation (`H-Flip`, `V-Flip`, `Rotate k×90°`, `Color Jitter [0.85, 1.15]`).
2. **Nhánh `RGB + DSM` ([`src/dataset_rgb_dsm.py`](file:///d:/datn%20cv/src/dataset_rgb_dsm.py), `dsm_channels=1`):** 3 kênh RGB + 1 kênh độ cao tương đối cục bộ $D_{\text{rel}} = \text{clip}(D - P_2, 0.0, 30.0) / 10.0 - 1.0 \in [-1.0, +2.0]$.
3. **Nhánh `RGB + nDSM` ([`src/dataset_rgb_ndsm.py`](file:///d:/datn%20cv/src/dataset_rgb_ndsm.py), `ndsm_channels=1`):** 3 kênh RGB + 1 kênh chiều cao vật lý toàn cục $H_{\text{lin}} = \text{clip}(\max(H, 0.0), 0.0, 35.0) / 11.67 - 1.0 \in [-1.0, +2.0]$ (tùy chọn `--ndsm_1ch_mode log`); hỗ trợ cả **GT nDSM** lẫn **Predicted nDSM** từ [`scripts/compute_ndsm_from_pred_dtm.py`](file:///d:/datn%20cv/scripts/compute_ndsm_from_pred_dtm.py).

### 3.2. Siêu tham số huấn luyện chuẩn hóa (100 Epochs)
| Tham số | Giá trị mặc định | Ghi chú |
| :--- | :--- | :--- |
| **Seed** | `42` | Cố định `random`, `numpy`, `torch`, `cuda` |
| **Epochs** | `100` | `162` bước optimizer/epoch → `16.200` bước |
| **Batch Size (`BS × Grad Accum`)** | `8 × 2` (`Eff BS = 16`) | Đồng bộ SegFormer / CMX / Dual-UNet |
| **AMP & VRAM** | `FP16 + GradScaler` | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `FP32SafeConvNextV2GRN` |
| **Optimizer (Chuẩn báo ConvNeXt V2 FCMAE — Chính thức)** | `AdamW (wd = 0.05, layer_decay = 0.9)` | `backbone_lr = 1e-4` (LLRD 7 mức `L0..L6`: `5.31e-5 → 1.00e-4`), `decoder_lr = 6e-4`, tự động đặt `wd = 0.0` cho toàn bộ `bias / LayerNorm / BatchNorm / GRN` *(mặc định CLI cố định `6e-5 / 0.01 / 1.0` nếu không truyền cờ)* |
| **Gradient Clipping (`--max_grad_norm`)** | `1.0` | Đặt `0` để tắt |
| **DropPath (`--drop_path_rate`)** | `0.2` | Chuẩn ConvNeXt V2-Tiny |
| **LR Scheduler** | `Warmup (2 ep) + PolyLR (power=1.0)` | 324 bước warmup + 15.876 bước decay về 0 |
| **Loss Function** | $\mathcal{L}_{\text{main}} + 0.4 \cdot \mathcal{L}_{\text{aux}}$ | $\mathcal{L} = 0.5\mathcal{L}_{\text{CE}} + 0.5\mathcal{L}_{\text{Dice}}$ (`ignore_index=255`, `smooth=1.0`) |

---

## 4. Đánh Giá, Đa Checkpoint & Ghép Bình Đồ Test (`6000 × 6000`)

- **Chỉ số ([`src/inference_mask_rgb.py`](file:///d:/datn%20cv/src/inference_mask_rgb.py)):** Per-class `IoU / BIoU (d=5px) / F1 / Prec / Rec`, `mIoU_5`, `mBIoU_5`, **`Building IoU`**, **`Building BIoU`**, `mIoU_6`, `mF1_5/6`, `OA`, `Confusion Matrix 6×6` và block `efficiency`.
- **3 Best Checkpoints độc lập + Auto-resume:** `checkpoints/best_miou5.pt` (đánh giá chính thức ở gốc `<output_dir>/`), `checkpoints/best_miou6.pt`, `checkpoints/best_building_iou.pt` (đánh giá riêng vào `<output_dir>/eval_best_building_iou/`), `checkpoints/last_checkpoint.pt`.
- **Ghép cuốn chiếu 14 bình đồ Test `6000 × 6000`:** On-Demand Streaming 3D Probability Volume Stitching ($\le 864\text{ MB}$ RAM), xuất ảnh so sánh 3 cột (RGB) / 4 cột (RGB+DSM, RGB+nDSM), tùy chọn `--save_prob_volume`, **không tạo `.zip`**.

---

## 5. Danh Sách File Triển Khai & Lệnh Chạy Trên Server GPU

### 5.1. Các file cần đẩy lên Server
- [`src/model_convnextv2_seg.py`](file:///d:/datn%20cv/src/model_convnextv2_seg.py) *(mới)*
- [`train_convnextv2_tiny_rgb.py`](file:///d:/datn%20cv/train_convnextv2_tiny_rgb.py) *(mới)*
- [`train_convnextv2_tiny_rgb_dsm.py`](file:///d:/datn%20cv/train_convnextv2_tiny_rgb_dsm.py) *(mới)*
- [`train_convnextv2_tiny_rgb_ndsm.py`](file:///d:/datn%20cv/train_convnextv2_tiny_rgb_ndsm.py) *(mới)*
- [`scripts/profile_flops.py`](file:///d:/datn%20cv/scripts/profile_flops.py) *(đã cập nhật đo ConvNeXt V2-Tiny UPerNet)*
- [`PLAN_CONVNEXTV2_TINY.md`](file:///d:/datn%20cv/PLAN_CONVNEXTV2_TINY.md) *(mới)*

### 5.2. Lệnh chạy chính thức 3 đầu vào theo chuẩn bài báo ConvNeXt V2 FCMAE (LLRD `0.9` + `wd=0.05`, 100 epochs)
Áp dụng cờ chuẩn báo `--backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9` (tự động chia 7 mức tầng `L0..L6` từ `5.31e-5` ở stem lên `1.00e-4` ở stage 4 và đặt `wd=0.0` cho `bias / LayerNorm / BatchNorm / GRN`):

```bash
# 1) Baseline RGB (3 kênh — LLRD chuẩn báo)
python train_convnextv2_tiny_rgb.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512 \
  --output_dir experiments/convnextv2_tiny_upernet_rgb_llrd_ep100 \
  --backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9 \
  --epochs 100 --batch_size 8 --grad_accum_steps 2 --num_workers 4

# 2) RGB + DSM (Early Fusion 4 kênh — LLRD chuẩn báo)
python train_convnextv2_tiny_rgb_dsm.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512 \
  --output_dir experiments/convnextv2_tiny_upernet_rgb_dsm_llrd_ep100 \
  --dsm_init mean \
  --backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9 \
  --epochs 100 --batch_size 8 --grad_accum_steps 2 --num_workers 4 \
  --convnext_rgb_metrics experiments/convnextv2_tiny_upernet_rgb_llrd_ep100/test_metrics_best_miou5.json

# 3) RGB + nDSM (Early Fusion 4 kênh — GT nDSM, LLRD chuẩn báo)
python train_convnextv2_tiny_rgb_ndsm.py \
  --config configs/potsdam_38tiles_split.json \
  --data_root data/potsdam_512 \
  --output_dir experiments/convnextv2_tiny_upernet_rgb_ndsm_llrd_ep100 \
  --height_init mean --ndsm_1ch_mode linear \
  --backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9 \
  --epochs 100 --batch_size 8 --grad_accum_steps 2 --num_workers 4 \
  --convnext_rgb_metrics experiments/convnextv2_tiny_upernet_rgb_llrd_ep100/test_metrics_best_miou5.json \
  --convnext_dsm_metrics experiments/convnextv2_tiny_upernet_rgb_dsm_llrd_ep100/test_metrics_best_miou5.json
```

*(Với Predicted nDSM từ `DSM2DTM`, truyền thêm `--data_root data/potsdam_512_pred_ndsm --ndsm_dir <thư_mục_pred_ndsm> --output_dir experiments/convnextv2_tiny_upernet_rgb_pred_ndsm_llrd_ep100`. Để chạy chỉ đánh giá Test từ checkpoint đã có, truyền `--eval_only`.)*

### 5.3. Tùy chọn Fixed-Recipe (không LLRD, đối sánh cùng công thức cố định SegFormer/UNet)
Nếu muốn chạy đối chiếu không dùng LLRD (`backbone_lr=6e-5, wd=0.01, layer_decay=1.0`), chỉ cần bỏ 4 cờ LLRD ở trên và đổi `--output_dir` sang `experiments/convnextv2_tiny_upernet_{rgb,rgb_dsm,rgb_ndsm}_ep100`.
