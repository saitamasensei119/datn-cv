# Kế hoạch Thực nghiệm Tổng thể: Phân đoạn Ảnh Viễn thám Đa phương thức trên Bộ Dữ Liệu FLAIR-HUB (12 Lớp Chuẩn IGN — Địa Hình Núi Dốc & Cross-Domain)

*(Tài liệu quy chuẩn đồng bộ cho toàn bộ **11 cấu hình thực nghiệm** trên **4 họ kiến trúc × 3 nhánh đầu vào**, tách biệt 100% với mã nguồn ISPRS Potsdam để bảo toàn khả năng tái lập và đối sánh song hành giữa **Địa hình Phẳng [Potsdam]** và **Địa hình Dốc Cross-Domain [FLAIR-HUB]**.)*

---

## 1. Động lực Khoa học & Giả thuyết Nghiên cứu

Trong chuỗi thực nghiệm chính của luận văn, hai bộ dữ liệu đóng vai trò bổ trợ chiến lược cho nhau:

| Tiêu chí | ISPRS Potsdam *(Bộ chuẩn 1)* | FLAIR-HUB Steep-Terrain Subset *(Bộ chuẩn 2)* |
| :--- | :--- | :--- |
| **Đặc trưng địa hình** | Đô thị phẳng (biến thiên DTM nhỏ) | **Địa hình núi dốc phức tạp** (`DTM_std >= 3.0 m`, cao độ tuyệt đối **`-7.08 m → 2.947,63 m`**) |
| **Độ phân giải (GSD)** | `5 cm/pixel` (cắt `512 × 512` từ bình đồ `6000 × 6000`) | `20 cm/pixel` (mảnh độc lập `512 × 512`, `~102 m × 102 m`) |
| **Kênh quang học sử dụng** | `3 kênh RGB` | **`3 kênh đầu RGB`** *(bỏ kênh NIR để đối sánh công bằng với Potsdam và làm rõ vai trò tách tầng độ cao)* |
| **Phân chia tập Test** | Cùng thành phố Potsdam (In-Domain) | **100% Cross-Domain** (2 tỉnh hoàn toàn mới `D012-2019` & `D083-2020`) |
| **Hệ thống nhãn** | 6 lớp ISPRS (`mIoU-5`, `mIoU-6`, `Building`) | **12 lớp chuẩn FLAIR IGN** (`mIoU-12`, `Height-4`, `Ground-5`, `Building`, `7 lớp hiếm -> 255`) |
| **Giả thuyết DSM vs nDSM** | Trên địa hình phẳng, `DSM - P2 ≈ nDSM` nên chênh lệch giữa `RGB+DSM` và `RGB+nDSM` hẹp | Trên sườn núi dốc, `DSM - P2` bị độ dốc mặt đất làm méo nghiêm trọng, còn **`nDSM = max(DSM - DTM, 0)`** giữ nguyên chiều cao vật lý công trình và tán cây bất kể ở độ cao `0 m` hay `2.900 m` |

---

## 2. Dữ Liệu FLAIR-HUB Subset & Bộ Đệm Phẳng (`data/flair_hub_512/`)

### 2.1. Nguồn dữ liệu & Tiêu chí lọc địa hình ([`scripts/download_flair_subset.py`](file:///d:/datn%20cv/scripts/download_flair_subset.py))
- **Nguồn trên Server:** `/home/work2/datct/datasets/flair_hub_subset` (`4.023` mảnh, `0` file thiếu, `0` điểm `NaN`/`nodata`).
- **Tiêu chí chọn lọc:** 6 vùng địa hình gập ghềnh (`DTM_std >= 3.0 m`), giữ toàn bộ mảnh có tỷ lệ công trình `Building >= 2%` + lấy mẫu `20%` mảnh Hard Background (`Building = 0%`, `Seed = 42`).
- **Phân chia tập Cross-Domain (theo chuẩn `split_flairhub` gốc của IGN):**

| Tập dữ liệu | Số mảnh `512 × 512` | Tỷ lệ | Các vùng địa lý (Domains) | Đặc điểm đánh giá |
| :--- | :---: | :---: | :--- | :--- |
| **Train** | **2.196** | `54.6%` | `D004-2021` (557), `D006-2020` (724), `D020-2019` (574), `D063-2019` (341) | 4 vùng núi/cao nguyên Pháp |
| **Validation** | **596** | `14.8%` | `D004-2021` (126), `D006-2020` (133), `D020-2019` (235), `D063-2019` (102) | Chung 4 vùng với Train (chọn best checkpoint) |
| **Test** | **1.231** | `30.6%` | **`D012-2019` (501), `D083-2020` (730)** | **100% tỉnh mới chưa từng thấy khi train** |
| **Tổng cộng** | **4.023** | `100%` | 6 domains × 3 modalities (`AERIAL_RGBI`, `DEM_ELEV`, `AERIAL_LABEL-COSIA`) | Khớp tuyệt đối 100% |

### 2.2. Ánh xạ 12 lớp chuẩn FLAIR (IGN, NeurIPS) từ 19 lớp CoSIA (`0..18`)
Tái hiện chính xác quy ước benchmark của chuỗi bài báo **FLAIR #1 / FLAIR #2 / FLAIR-HUB** (bao phủ **99.00% – 99.66%** toàn bộ điểm ảnh):

| ID mới | Mã CoSIA gốc | Tên lớp (FLAIR-12) | Train % | Val % | Test % | Nhóm phân tích |
| :---: | :---: | :--- | ---: | ---: | ---: | :--- |
| **0** | `0` | `Building` | 7.24% | 10.99% | 8.81% | **Height-Sensitive** *(trọng tâm 3D)* |
| **1** | `3` | `Impervious surface` | 9.43% | 12.95% | 12.52% | Ground-Surface (`~0 m`) |
| **2** | `4` | `Pervious surface` | 4.47% | 5.45% | 4.04% | Ground-Surface (`~0 m`) |
| **3** | `5` | `Bare soil` | 10.20% | 3.38% | 0.70% | Ground-Surface (`~0 m`) |
| **4** | `6` | `Water` | 1.73% | 0.89% | 0.80% | Ground-Surface (`~0 m`) |
| **5** | `8` | `Herbaceous` | 19.15% | 18.43% | 20.36% | Ground-Surface (`~0 m`) |
| **6** | `9` | `Agricultural land` | 2.43% | 1.64% | 2.87% | Nông nghiệp / mùa vụ |
| **7** | `10` | `Plowed land` | 0.30% | 0.04% | 1.19% | Nông nghiệp / mùa vụ |
| **8** | `11` | `Vineyard` | 0.20% | 0.44% | 1.25% | Nông nghiệp / mùa vụ |
| **9** | `12` | `Deciduous` | 18.98% | 30.08% | 26.96% | **Height-Sensitive** *(cây cao >5 m)* |
| **10** | `13` | `Coniferous` | 12.71% | 6.36% | 11.43% | **Height-Sensitive** *(cây cao >5 m)* |
| **11** | `14` | `Brushwood` | 12.16% | 8.97% | 8.73% | **Height-Sensitive** *(cây bụi 1–3 m)* |
| **`255`** | `1, 2, 7, 15, 16, 17, 18` | *Ignored (`other`)* | `1.00%` | `0.38%` | `0.34%` | Bỏ khỏi Loss & mIoU (`greenhouse, pool, snow, clear_cut, ligneous, mixed, undef`) |

### 2.3. Bộ đệm tiền xử lý phẳng ([`scripts/prepare_flair_hub_cache.py`](file:///d:/datn%20cv/scripts/prepare_flair_hub_cache.py))
Tạo cấu trúc đồng nhất 100% với `data/potsdam_512/` (~`8.4 GB` đĩa):
```text
data/flair_hub_512/
├── cache_manifest.json
├── train/  (2.196 mảnh)  -> images/*.jpg (RGB 3ch, q=96) | masks/*.png (0..11, 255) | dsm/*.npy | ndsm/*.npy
├── val/    (596 mảnh)    -> images/*.jpg | masks/*.png | dsm/*.npy | ndsm/*.npy
└── test/   (1.231 mảnh)  -> images/*.jpg | masks/*.png | dsm/*.npy | ndsm/*.npy
```
- `dsm/*.npy`: `band[0]` của `DEM_ELEV` (`float32`, `512 × 512`, đơn vị mét).
- `ndsm/*.npy`: $\max(\text{band}[0] - \text{band}[1], 0.0)$ (`float32`, kẹp ngưỡng dưới `0.0 m` xử lý lệch độ phân giải gốc `20 cm` DSM vs `1 m` DTM theo kinh nghiệm paper FLAIR-HUB).

---

## 3. Cơ Sở Thực Nghiệm Chốt Mốc `100 Epochs`

Trước khi nhân ra toàn bộ 11 cấu hình, đã tiến hành chạy thăm dò 3 mốc **30 / 50 / 100 epochs** trên mô hình `Dual-Encoder U-Net (ResNet-34) RGB + DSM` trên GPU **RTX 5070 Ti (16 GB)** ([`compare_flair_unet_r34_rgb_dsm_ep30_50_100.txt`](file:///d:/datn%20cv/compare_flair_unet_r34_rgb_dsm_ep30_50_100.txt)):

| Mốc | Best Ep (`mIoU-12`) | Val mIoU-12 | Test mIoU-12 | Val–Test Gap | Height-4 | Building IoU | Building BIoU (`2px`) | OA | Thời gian (RTX 5070 Ti) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `30 ep` | 29 | 53.35% | 45.77% | +7.58% | 44.75% | 76.13% | 20.40% | 62.80% | 20.1 phút | 6.0 GB |
| `50 ep` | 44 | 54.29% | 46.35% | +7.94% | 45.96% | 76.66% | 22.45% | 63.25% | 33.4 phút | 6.0 GB |
| **`100 ep`** | **83** *(Bld: 58)* | **55.81%** | **46.24%** *(Ep58: **47.39%**)* | +9.57% | **46.26%** *(Ep58: **47.35%**)* | **77.02%** | **25.94%** *(+5.54%)* | **63.91%** | **66.4 phút** | **6.0 GB** |

**Kết luận chốt lịch trình `100 epochs`:**
1. Các chỉ số trọng tâm (`Building IoU`, `Building BIoU +5.54%`, `Height-4`, `OA`) tiếp tục cải thiện rõ từ mốc 50 lên 100 epochs; checkpoint `best_building_iou` (Ep 58) của run 100 ep đạt đỉnh `Test mIoU-12 = 47.39%`.
2. **Không kéo dài lên 150–200 epochs** vì sau Ep ~60–80 bắt đầu xuất hiện dấu hiệu overfit cross-domain trên các lớp đất/mùa vụ (`Bare soil`, `Agricultural`, `Plowed`) và trên tỉnh mới `D083-2020`.
3. Giữ cứng **`100 epochs`** đảm bảo **đồng bộ tuyệt đối với toàn bộ bộ thực nghiệm ISPRS Potsdam (100 epochs)** và đủ thời gian hội tụ cho các kiến trúc Transformer (`SegFormer-B2`, `ConvNeXtV2-Tiny`, `CMX-MiT-B2`).

---

## 4. Ma Trận 11 Cấu Hình Thực Nghiệm (4 Họ Kiến Trúc × 3 Nhánh Đầu Vào)

Toàn bộ 11 cấu hình được tách thành **11 script độc lập** mang tiền tố `train_flair_*.py` (không sửa file Potsdam cũ):

| # | Họ kiến trúc | Nhánh đầu vào | Kiểu hợp nhất & kênh độ cao | Script FLAIR-HUB | Thư mục kết quả (`experiments/`) | Tham số | Peak VRAM dự kiến (16GB) | Thời gian dự kiến (100 ep) | Trạng thái |
| :-: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | **UNet-ResNet34** | `RGB` | Single-Branch (`3ch`) | [`train_flair_unet_resnet34_rgb.py`](file:///d:/datn%20cv/train_flair_unet_resnet34_rgb.py) | `flair_unet_r34_rgb_ep100` | ~24.4M | ~4.0 GB | ~40 phút | **Đã viết** |
| **2** | **UNet-ResNet34** | `RGB + DSM` | Dual-Encoder SE-Gated (`3ch + 3ch`) | [`train_flair_unet_resnet34_rgb_dsm.py`](file:///d:/datn%20cv/train_flair_unet_resnet34_rgb_dsm.py) | `flair_unet_r34_rgb_dsm_ep100` | 54.50M | **6.0 GB** *(đo thực)* | **66.4 phút** *(đo thực)* | **Đã chạy xong** |
| **3** | **UNet-ResNet34** | `RGB + nDSM` | Dual-Encoder SE-Gated (`3ch + 3ch`) | [`train_flair_unet_resnet34_rgb_ndsm.py`](file:///d:/datn%20cv/train_flair_unet_resnet34_rgb_ndsm.py) | `flair_unet_r34_rgb_ndsm_ep100` | 54.50M | ~6.0 GB | ~66 phút | **Đã viết** |
| **4** | **SegFormer-MiT-B2** | `RGB` | Single-Branch (`3ch`) | [`train_flair_segformer_mit_b2_rgb.py`](file:///d:/datn%20cv/train_flair_segformer_mit_b2_rgb.py) | `flair_segformer_mit_b2_rgb_ep100` | ~27.4M | ~6.5 GB | ~55 phút | **Đã viết** |
| **5** | **SegFormer-MiT-B2** | `RGB + DSM` | Early Fusion (`4ch`: RGB + `D_rel`) | [`train_flair_segformer_mit_b2_rgb_dsm.py`](file:///d:/datn%20cv/train_flair_segformer_mit_b2_rgb_dsm.py) | `flair_segformer_mit_b2_rgb_dsm_ep100` | ~27.4M | ~6.8 GB | ~58 phút | **Đã viết** |
| **6** | **SegFormer-MiT-B2** | `RGB + nDSM` | Early Fusion (`4ch`: RGB + `H_lin`) | [`train_flair_segformer_mit_b2_rgb_ndsm.py`](file:///d:/datn%20cv/train_flair_segformer_mit_b2_rgb_ndsm.py) | `flair_segformer_mit_b2_rgb_ndsm_ep100` | ~27.4M | ~6.8 GB | ~58 phút | **Đã viết** |
| **7** | **ConvNeXtV2-Tiny** | `RGB` | UPerNet (`3ch`, FP32-GRN + Aux 0.4 + **LLRD 0.9**) | [`train_flair_convnextv2_tiny_rgb.py`](file:///d:/datn%20cv/train_flair_convnextv2_tiny_rgb.py) | `flair_convnextv2_tiny_rgb_llrd_ep100` | ~37.5M | ~8.5 GB | ~75 phút | **Đã viết** |
| **8** | **ConvNeXtV2-Tiny** | `RGB + DSM` | Early Fusion UPerNet (`4ch` + **LLRD 0.9**) | [`train_flair_convnextv2_tiny_rgb_dsm.py`](file:///d:/datn%20cv/train_flair_convnextv2_tiny_rgb_dsm.py) | `flair_convnextv2_tiny_rgb_dsm_llrd_ep100` | ~37.5M | ~8.8 GB | ~78 phút | **Đã viết** |
| **9** | **ConvNeXtV2-Tiny** | `RGB + nDSM` | Early Fusion UPerNet (`4ch` + **LLRD 0.9**) | [`train_flair_convnextv2_tiny_rgb_ndsm.py`](file:///d:/datn%20cv/train_flair_convnextv2_tiny_rgb_ndsm.py) | `flair_convnextv2_tiny_rgb_ndsm_llrd_ep100` | ~37.5M | ~8.8 GB | ~78 phút | **Đã viết** |
| **10** | **CMX-MiT-B2** | `RGB + DSM` | Dual-Branch CM-FRM + FFM (`3ch + 3ch`) | [`train_flair_cmx_mit_b2_rgb_dsm.py`](file:///d:/datn%20cv/train_flair_cmx_mit_b2_rgb_dsm.py) | `flair_cmx_mit_b2_rgb_dsm_ep100` | ~65.5M | ~13.0 GB | ~130 phút | **Đã viết** |
| **11** | **CMX-MiT-B2** | `RGB + nDSM` | Dual-Branch CM-FRM + FFM (`3ch + 3ch`) | [`train_flair_cmx_mit_b2_rgb_ndsm.py`](file:///d:/datn%20cv/train_flair_cmx_mit_b2_rgb_ndsm.py) | `flair_cmx_mit_b2_rgb_ndsm_ep100` | ~65.5M | ~13.0 GB | ~130 phút | **Đã viết** |

> **Tổng thời gian ước tính trên RTX 5070 Ti (16 GB):** ~**13–14 giờ GPU** cho toàn bộ 11 cấu hình (rất nhẹ và khả thi).
>
> **Lưu ý kỹ thuật quan trọng khi triển khai Phase 2–4 (không sửa file Potsdam cũ):**
> - Trong [`src/model_segformer_rgb.py`](file:///d:/datn%20cv/src/model_segformer_rgb.py) và [`src/model_segformer_rgb_dsm.py`](file:///d:/datn%20cv/src/model_segformer_rgb_dsm.py), từ điển `id2label` đang khai báo cứng 6 lớp Potsdam — khi chuyển sang `num_classes=12`, cần viết 1 module wrapper riêng `src/model_flair_transformers.py` khởi tạo `id2label`/`label2id` đủ **12 lớp FLAIR** (tái sử dụng `adapt_segformer_input_to_4ch`, `patch_convnextv2_grn_fp32_safe`, `CMXMiTB2RGBDSM`).
> - **Riêng ConvNeXt V2-Tiny + UPerNet (Chuẩn bài báo FCMAE LLRD):** Chạy thống nhất theo cấu hình chuẩn báo `--backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9` (chia 7 mức tầng `L0..L6` từ `5.31e-5` ở stem lên `1.00e-4` ở stage 4, tự đặt `wd=0.0` cho `bias / LayerNorm / BatchNorm / GRN`), giữ nguyên nhánh **Auxiliary FCN Loss (`+ 0.4 * L_aux`)** khi train và bỏ qua khi `eval()` — đồng bộ 1–1 với [`PLAN_CONVNEXTV2_TINY.md`](file:///d:/datn%20cv/PLAN_CONVNEXTV2_TINY.md).
> - Riêng **CMX-MiT-B2** giữ `CrossAttention` ép `float32`, `BS=8 × Accum=2` (~13 GB / 16 GB VRAM), có sẵn tùy chọn `--grad_checkpointing` nếu cần dư bộ nhớ.

---

## 5. Quy Chuẩn Huấn Luyện, Hàm Mất Mát & Đánh Giá Đồng Bộ 100%

### 5.1. Siêu tham số cố định trên toàn bộ 11 cấu hình
- **Seed:** `42` (`random`, `numpy`, `torch`, `torch.cuda`).
- **Số epochs:** `100` (`275` mini-batch/epoch → `138` bước optimizer/epoch → **`13.800` bước optimizer**).
- **Batch Size:** `batch_size = 8`, `grad_accum_steps = 2` → **Effective Batch Size = `16`**, AMP `float16` + `GradScaler`.
- **Optimizer:** `AdamW` (`betas = (0.9, 0.999)`), `max_grad_norm = 1.0`, AMP `scaler.get_scale()` guard trước `scheduler.step()`:
  - *UNet-R34, SegFormer-MiT-B2, CMX-MiT-B2:* `weight_decay = 0.01`, `backbone_lr = 6e-5`, `decoder_lr = 6e-4`.
  - *ConvNeXt V2-Tiny + UPerNet (chuẩn bài báo FCMAE LLRD):* `weight_decay = 0.05`, `backbone_lr = 1e-4`, `decoder_lr = 6e-4`, `layer_decay = 0.9` (`L0..L6`: `5.31e-5 → 1.00e-4`, `wd = 0.0` cho `bias / norm / GRN`).
- **LR Scheduler:** `Linear Warmup (2 epochs = 276 bước)` + `Polynomial Decay (power = 1.0)`.

### 5.2. Hàm mất mát (`PresentClassCombinedCELossAndDiceLoss` trong [`src/metrics_flair_hub.py`](file:///d:/datn%20cv/src/metrics_flair_hub.py))

$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{CE}}(\text{ignore\_index}=255) + 0.5 \cdot \mathcal{L}_{\text{PresentMacroSoftDice}}$$

- Khắc phục nhược điểm sập lớp hiếm trên bài toán 12 lớp mất cân bằng: `Soft Dice` chỉ lấy trung bình trên các lớp thực sự có mặt trong batch (`gt_sum > 0`), còn `CrossEntropy` vẫn phạt mọi False Positive trên toàn bộ điểm ảnh hợp lệ.
- Đã kiểm chứng thực tế trên run `UNet-R34 RGB+DSM`: lớp siêu hiếm `Vineyard (0.20% train)` đạt `60.32%` IoU, `Plowed (0.30% train)` đạt `43.22%` IoU, `Water (1.7%)` đạt `80.32%` IoU.

### 5.3. Biểu diễn đặc trưng độ cao & Augmentation ([`src/dataset_flair_hub.py`](file:///d:/datn%20cv/src/dataset_flair_hub.py))
- **RGB:** Chuẩn hóa ImageNet-1K Z-score (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
- **DSM:**
  - *Dual-Encoder 3 kênh (`UNet-R34`, `CMX-B2`):* `[D - P2 (clip 0..30m), Patch Z-Score, ||∇D||_2]`.
  - *Early Fusion 1 kênh (`SegFormer-B2`, `ConvNeXtV2-Tiny`):* `[D - P2 (clip 0..30m)]` trong `[-1.0, +2.0]`.
- **nDSM (`max(DSM - DTM, 0.0)`):**
  - *Dual-Encoder 3 kênh (`UNet-R34`, `CMX-B2`):* `[H_lin (0..35m), H_log (0..35m), ||∇H||_2]`.
  - *Early Fusion 1 kênh (`SegFormer-B2`, `ConvNeXtV2-Tiny`):* `[H_lin (0..35m)]` trong `[-1.0, +2.0]`.
- **Augmentation đồng bộ (chỉ Train):** Hình học D4 (`HFlip 0.5`, `VFlip 0.5`, `Rotate k×90°`) áp dụng đồng thời lên `(RGB, Elev, Mask)` trước khi tính đặc trưng độ cao; Photometric Jitter trên RGB (`[0.80, 1.20]` + Hue `±0.03`) chống lệch màu/mùa giữa các tỉnh Pháp; tùy chọn `--modality_dropout` mặc định `0.0`.

### 5.4. Bộ chỉ số đánh giá & Đầu ra chuẩn hóa
- **Chỉ số chính thức (tính trên 1.231 mảnh Test Cross-Domain):**
  - `mIoU-12`, `mF1-12`, `OA`, `mBIoU-12` (`boundary_dilation = 2 px = 40 cm` ở GSD `20 cm/px`).
  - `Building IoU` & `Building BIoU` (trọng tâm công trình 3D).
  - `mIoU_height_classes` (`Building, Deciduous, Coniferous, Brushwood`) & `mIoU_ground_classes` (`Impervious, Pervious, Bare soil, Water, Herbaceous`).
  - **Phân tách theo từng tỉnh Test:** `D012-2019` (501 mảnh) và `D083-2020` (730 mảnh) + `Val–Test Gap`.
- **Checkpoints độc lập:** `best_miou12.pt` (đánh giá chính thức ở gốc `<output_dir>/`), `best_building_iou.pt` (đánh giá phụ tại `eval_best_building_iou/`), `last_checkpoint.pt` (auto-resume).
- **Trực quan hóa:** `24` ảnh so sánh (12 ảnh `D012-2019` + 12 ảnh `D083-2020`, ưu tiên mảnh có `Building >= 5%`), kèm biểu đồ `training_curves_*.png`, `training_history.json` và block `efficiency` (Params, Peak VRAM Train/Infer, thời gian train).

---

## 6. Lộ Trình Thực Thi & Lệnh Chạy Trên Server

### Giai đoạn 1 — Hoàn tất nhóm **UNet-ResNet34** *(Đã sẵn sàng chạy ngay)*
Kiểm chứng sớm bộ ba **`RGB` vs `RGB+DSM` vs `RGB+nDSM`** trên cùng kiến trúc CNN:
```bash
# 1.1. UNet-ResNet34 — Chỉ RGB (Baseline, ~40 phút)
python3 train_flair_unet_resnet34_rgb.py \
  --data_root data/flair_hub_512 \
  --epochs 100 \
  --output_dir experiments/flair_unet_r34_rgb_ep100

# 1.2. UNet-ResNet34 — RGB + DSM (Đã chạy xong tại experiments/flair_unet_r34_rgb_dsm_ep100)

# 1.3. UNet-ResNet34 — RGB + nDSM (~66 phút, tự in ΔIoU vs RGB & DSM)
python3 train_flair_unet_resnet34_rgb_ndsm.py \
  --data_root data/flair_hub_512 \
  --epochs 100 \
  --output_dir experiments/flair_unet_r34_rgb_ndsm_ep100
```

### Giai đoạn 2 — Nhóm **SegFormer-MiT-B2** *(3 cấu hình Early Fusion: `RGB`, `RGB+DSM`, `RGB+nDSM`)*
- Viết wrapper 12 lớp `src/model_flair_transformers.py` và 3 script `train_flair_segformer_mit_b2_{rgb,rgb_dsm,rgb_ndsm}.py`.
- Đánh giá sức mạnh Transformer đơn nhánh và Early Fusion 4 kênh trên địa hình dốc.

### Giai đoạn 3 — Nhóm **ConvNeXtV2-Tiny + UPerNet** *(3 cấu hình Early Fusion + Aux Head 0.4 + **Chuẩn báo LLRD 0.9** — Đã sẵn sàng chạy)*
Chạy thống nhất chuẩn bài báo ConvNeXt V2 FCMAE (`--backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9`) trên cả 3 nhánh:
```bash
# 3.1. ConvNeXt V2-Tiny + UPerNet — Chỉ RGB (LLRD chuẩn báo, ~75 phút)
python3 train_flair_convnextv2_tiny_rgb.py \
  --data_root data/flair_hub_512 \
  --output_dir experiments/flair_convnextv2_tiny_rgb_llrd_ep100 \
  --backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9 \
  --epochs 100 --batch_size 8 --grad_accum_steps 2 --num_workers 4

# 3.2. ConvNeXt V2-Tiny + UPerNet — Early Fusion RGB + DSM (LLRD chuẩn báo, ~78 phút)
python3 train_flair_convnextv2_tiny_rgb_dsm.py \
  --data_root data/flair_hub_512 \
  --output_dir experiments/flair_convnextv2_tiny_rgb_dsm_llrd_ep100 \
  --dsm_init mean \
  --backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9 \
  --epochs 100 --batch_size 8 --grad_accum_steps 2 --num_workers 4

# 3.3. ConvNeXt V2-Tiny + UPerNet — Early Fusion RGB + nDSM (LLRD chuẩn báo, ~78 phút)
python3 train_flair_convnextv2_tiny_rgb_ndsm.py \
  --data_root data/flair_hub_512 \
  --output_dir experiments/flair_convnextv2_tiny_rgb_ndsm_llrd_ep100 \
  --height_init mean --ndsm_1ch_mode linear \
  --backbone_lr 1e-4 --decoder_lr 6e-4 --weight_decay 0.05 --layer_decay 0.9 \
  --epochs 100 --batch_size 8 --grad_accum_steps 2 --num_workers 4
```

### Giai đoạn 4 — Nhóm **CMX-MiT-B2** *(2 cấu hình Dual-Branch Cross-Modal Fusion: `RGB+DSM`, `RGB+nDSM`)*
- Viết 2 script `train_flair_cmx_mit_b2_{rgb_dsm,rgb_ndsm}.py` (`4× CM-FRM + 4× FFM`, `BS=8 × Accum=2`).
- Chứng minh lợi ích của Cross-Modal Feature Rectification trên địa hình dốc và tổng hợp bảng so sánh toàn cục 11 cấu hình + biểu đồ báo cáo (Potsdam vs FLAIR-HUB).

### Mở rộng tùy chọn (Phase 5 — Nếu chạy `DSM2DTM` trên FLAIR-HUB)
- Toàn bộ các script `*_rgb_ndsm.py` đều hỗ trợ sẵn cờ `--ndsm_dir <path_to_pred_ndsm>` để đánh giá thêm nhánh **Predicted nDSM** sinh từ `DSM2DTM` mà không cần sửa code.
