# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám Đa phương thức ISPRS Potsdam (RGB + nDSM) với Dual-Encoder U-Net (Backbone ResNet-34) — Chuẩn 38 Bình Đồ (18 Train / 6 Val / 14 Test)
*(Chuẩn hóa 100% quy trình thực nghiệm từ Mục 1 đến Mục 5.3 của [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md) và đối sánh trực tiếp với nhánh [`PLAN_UNET_R34_RGB.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB.md) & [`PLAN_UNET_R34_RGB_DSM.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB_DSM.md) trên toàn bộ 38 bình đồ ISPRS Potsdam)*

> **Mục tiêu cốt lõi của Đồ án (Downstream Core Objective — 3D Building Volume Estimation):**  
> Ước lượng và đánh giá **thể tích 3D của các tòa nhà** qua sự kết hợp giữa mặt nạ phân đoạn ngữ nghĩa $\widehat{\Omega}_{\text{Building}}$ và mô hình độ cao chuẩn hóa $\text{nDSM}$:
> $$V_{\text{Building}} = \sum_{(y, x) \in \widehat{\Omega}_{\text{Building}}} H_{\text{nDSM}}(y, x) \cdot \Delta S, \qquad \Delta S = \text{GSD}^2 = 0.05 \times 0.05 = 0.0025\text{ m}^2/\text{pixel}$$
> Do đó, kế hoạch này tích hợp đầy đủ chỉ số độ chính xác đường viền **Boundary IoU ($\text{BIoU}$, $d=5\text{ px} \equiv 25\text{ cm}$ với `Replicate Edge Padding`)** và cơ chế **Lưu Đa Checkpoint (`best_miou5.pt`, `best_building_iou.pt`, `best_unet_resnet34_rgb_ndsm.pt`)** theo đúng Mục 5.3 của Hồ sơ Mốc để tối ưu hóa trực tiếp diện tích và biên tường của lớp **Tòa nhà (`class_id = 1: Building`)**, chống rò rỉ thể tích sang **Cây cao (*Tree*)** và **Bề mặt không thấm (*Impervious surfaces*)**.

---

## Bảng Đối chiếu Kỹ thuật: Tại sao thay `DSM` bằng `nDSM` ($\text{nDSM} = \text{DSM} - \text{DTM}$)?

| Tiêu chí / Mục | Nhánh `RGB + DSM` ([`PLAN_UNET_R34_RGB_DSM.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB_DSM.md)) | Nhánh `RGB + nDSM` (Kế hoạch này) | Ưu thế Vật lý & Toán học của `nDSM` cho Bài toán Thể tích 3D |
| :--- | :--- | :--- | :--- |
| **Bản chất vật lý của kênh độ cao** | **DSM** ($Z_{\text{DSM}} = Z_{\text{DTM}} + Z_{\text{nDSM}}$): Độ cao tuyệt đối so với mực nước biển, bị trộn lẫn độ dốc địa hình nền ($\text{DTM}$). | **nDSM** ($H_{\text{nDSM}} = Z_{\text{DSM}} - Z_{\text{DTM}} \ge 0\text{ m}$): Chiều cao thuần túy của vật thể tính từ mặt đất. | Mặt đất trên toàn bộ **38 bình đồ** đều quy về đúng mốc vật lý **$0.0\text{ m}$**; triệt tiêu hoàn toàn sai số địa hình dốc và hiện tượng học vẹt cao độ nền khi train dài `100 epochs`. |
| **Mục 1 (Nguồn dữ liệu & Bộ đệm 38 tấm)** | Đọc từ `rasters/dsm/dsm_potsdam_<RR>_<CC>.tif`, cắt **5.472 mảnh** vào `data/potsdam_512/{train,val,test}/dsm/*.npy`. | Đọc từ `/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/ndsm/ndsm_potsdam_<RR>_<CC>.tif` (hoặc `pred_ndsm.tif` từ mô hình `DSM2DTM`), cắt **5.472 mảnh** vào `data/potsdam_512/{train,val,test}/ndsm/*.npy`. | Khớp 100% **38 bình đồ (2.592 Train / 864 Val / 2.016 Test)** và lưới `grid_offsets`; giữ độc lập thư mục `ndsm/` với `dsm/` để chạy Ablation Study. |
| **Mục 2 (Kiến trúc & Huấn luyện 100 Epochs)** | `DualUNetResNet34RGBDSM` (2 nhánh ResNet-34 + 5 khối `SE-Gated Residual Fusion` tại $E_0..E_4$ + `UNetDecoder`). | `DualUNetResNet34RGBNDSM`: Giữ nguyên 100% kiến trúc Dual-Encoder ResNet-34 (`54.50M` tham số) và toàn bộ siêu tham số Mục 2.2 (`seed=42`, `EPOCHS = 100`, `BS=8`, `accum=2`, `FP16`, `AdamW`, `LR 6e-5 / 6e-4`, `Warmup 2 epochs + PolyLR`). | Kiểm soát biến số tuyệt đối: Mọi chênh lệch $\text{mIoU}_5$, $\text{IoU}_{\text{Building}}$ và $\text{BIoU}_{\text{Building}}$ giữa `RGB+DSM` và `RGB+nDSM` ở cùng mốc `100 epochs` phản ánh thuần túy giá trị của việc tách nền địa hình ($\text{DSM} \rightarrow \text{nDSM}$). |
| **Mục 3 (Hàm mất mát)** | `0.5 * CE + 0.5 * Macro Soft Dice (dims=(0,2,3), eps=1.0, ignore_index=255)`. | Giữ nguyên 100% hàm mất mát kết hợp `0.5 * CE + 0.5 * Macro Soft Dice`. | Đồng bộ hàm mục tiêu với Mốc cơ sở. |
| **Mục 4 (Chuẩn hóa kênh độ cao)** | Phải dùng **chuẩn hóa cục bộ theo mảnh** ($D - P_2$, Local Z-Score). Nhược điểm: nếu cả mảnh $512 \times 512$ nằm trọn trên mái nhà lớn hoặc toàn mặt cỏ, mốc $P_2$ và $\sigma_{\text{patch}}$ bị co giãn sai lệch giữa các mảnh. | **Chuẩn hóa Chiều cao Vật lý Toàn cục Đa thang đo (Physical Multi-Scale Height Normalization)**:<br>1. `Linear Height`: $\text{clip}(H, 0, 35) / 11.67 - 1$<br>2. `Log Height`: $\ln(1 + \text{clip}(H, 0, 35)) / \ln(36) \cdot 2 - 1$<br>3. `Edge Gradient`: $\text{clip}(\|\nabla H\|_2, 0, 3) - 0.5$ | **Bảo toàn thang đo mét tuyệt đối trên toàn bộ 5.472 mảnh**: $H = 0\text{m}$ luôn là mặt đường/cỏ, $H \approx 1.5\text{m}$ luôn là *Car*, $H > 2.5\text{m}$ luôn là *Tree* / *Building* dù mảnh cắt nằm ở bất kỳ đâu. |
| **Mục 5.1 – 5.3 (Hậu xử lý, BIoU, Hiệu năng & Đa Checkpoint)** | Ghép cuốn chiếu 14 bình đồ Test (`Streaming 3D Probability Volume Stitching` $6 \times 6000 \times 6000$) + $\text{BIoU}$ ($d=5\text{px}$) + `efficiency` (VRAM/thời gian) + `training_history.json` + 3 Checkpoints (`best_miou5`, `best_building_iou`, `best_miou6`). | Giữ nguyên 100% `Streaming Stitch & Flush`, đánh giá **Boundary IoU ($\text{BIoU}_{\text{Building}}, \text{mBIoU}_5, \text{mBIoU}_6$)**, ghi nhận `training_history.json` & block **`efficiency`** (Peak VRAM Train/Infer, thời gian Train/Epoch), xuất bản sao JSON riêng theo từng checkpoint (`test_metrics_best_miou5.json`, `test_metrics_best_building_iou.json`) và đánh giá kép cho cả **`best_miou5.pt`** & **`best_building_iou.pt`** (`eval_best_building_iou/`, không đóng gói `.zip`). | Tối ưu hóa trực tiếp độ sắc nét mép tường tòa nhà ($\text{BIoU}_{\text{Building}}$) để giảm thiểu sai số tích phân thể tích $\Delta V_{\text{Building}}$, đồng thời đối sánh công bằng cả chi phí VRAM và thời gian huấn luyện/suy luận. |

---

## 1. Tập Dữ Liệu & Quy Trình Cắt Mảnh Đồng Bộ 38 Bình Đồ (Dataset & Synchronized RGB + nDSM Tiling)

### 1.1. Nguồn dữ liệu sẵn có trên Server (`/home/work2/datct`)
* **Bộ đệm Ảnh trực giao RGB & Mặt nạ nhãn (`/home/work2/datct/data/potsdam_512/{train,val,test}/{images,masks}`):**
  * Tái sử dụng 100% bộ đệm **5.472 cặp ảnh `.jpg`** ($512 \times 512 \times 3$) và **nhãn `.png`** ($512 \times 512 \times 1$, giá trị $\in \{0..5\}$) đã cắt từ 38 bình đồ (`2.592 Train / 864 Val / 2.016 Test`).
* **Bản đồ độ cao tương đối nDSM (Hỗ trợ cả `GT nDSM` và `Predicted nDSM` từ mô hình `DSM2DTM`):**
  * **Nguồn mặc định:** `/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/ndsm/` (hoặc `rasters/{train,val,test}/ndsm/`).
  * **Nguồn tùy chọn từ mô hình `DSM2DTM` (`--ndsm_dir`):** Cho phép trỏ trực tiếp tới thư mục chứa các bình đồ `pred_ndsm.tif` (hoặc `nDSM = DSM - pred_dtm`) do mô hình `DSM2DTM` xuất ra.
  * Quy tắc ánh xạ mã bình đồ sang tên file nDSM chuẩn trên server (hỗ trợ tự động khớp nhiều biến thể tên file):
    $$\text{tile\_id} = \text{"r\_c"} \implies \text{ndsm\_id} = \text{f"\{int(r):02d\}\_\{int(c):02d\}"}$$
    Khớp tự động theo thứ tự ưu tiên:
    1. `ndsm_potsdam_{ndsm_id}.tif` / `ndsm_potsdam_{tile_id}.tif`
    2. `dsm_potsdam_{ndsm_id}_pred_ndsm.tif` / `dsm_potsdam_{ndsm_id}_ndsm.tif`
    3. `dsm_potsdam_{ndsm_id}_normalized_lastools.tif` / `{ndsm_id}_pred_ndsm.tif` / `{ndsm_id}.tif`
  * **Xử lý lệch biên pixel trên các bình đồ (`03_13`, `07_09`, v.v. có `shape = (6000, 5999)`):**
    * Khi kích thước bình đồ $(H, W)$ thiếu vài pixel ở biên phải/dưới ($5992 \le H, W \le 6000$), hệ thống thực hiện **đệm lặp biên phải/dưới (`np.pad(..., ((0, 6000-H), (0, 6000-W)), mode="edge")`)** để giữ khớp tuyệt đối tọa độ $(y, x)$ của mọi điểm ảnh với ảnh trực giao RGB.
  * **Làm sạch vật lý (Đặc biệt quan trọng cho cả `GT nDSM` và `Predicted nDSM`):**
    * Nội suy lấp đầy các điểm khuyết (`NaN`, `Inf`, `nodata`) bằng `distance_transform_edt`.
    * **Kẹp ngưỡng dưới vật lý $H_{\text{nDSM}} = \max(H_{\text{nDSM}}, 0.0\text{ m})$:** Khử hoàn toàn các dao động âm nhỏ (ví dụ $[-0.3\text{ m}, 0.0\text{ m}]$ trên mặt đường phẳng khi tính $\text{nDSM} = \text{DSM} - \widehat{\text{DTM}}$), đảm bảo hàm $\ln(1 + H)$ ở bước chuẩn hóa luôn xác định và ổn định số học 100%.

### 1.2. Phân chia 38 bình đồ theo khối không gian chuẩn quốc tế ISPRS ([`configs/potsdam_38tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_38tiles_split.json))
Giữ cố định 100% phân chia không gian 38 bình đồ (`18 Train / 6 Val / 14 Test`, tự động đồng bộ với `rasters/{train,val,test}` của DSM2DTM trên Server):

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh $512 \times 512$ | Tổng điểm ảnh | Phân bố 6 lớp (`Imp / Bld / LowV / Tree / Car / Clut`) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** | $679.48\text{ M}$ | `26.88% / 25.00% / 24.67% / 15.89% / 1.54% / 6.01%` |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** | $226.49\text{ M}$ | `33.17% / 31.88% / 20.14% / 10.83% / 2.14% / 1.84%` |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** | $528.48\text{ M}$ | `31.47% / 23.92% / 21.01% / 17.04% / 1.97% / 4.59%` |
| **Tổng cộng** | **38** | — | **5.472** | **$1.434,45\text{ M}$** | Toàn bộ 38 bình đồ ISPRS Potsdam |

### 1.3. Thuật toán cắt lưới (`Grid Tiling`) & Lưu trữ bộ đệm `ndsm/`
* **Kích thước mảnh cắt:** $H \times W = 512 \times 512\text{ pixels}$ ($25.6\text{ m} \times 25.6\text{ m}$).
* **Lưới tọa độ góc trên-trái (`grid_offsets`):** $12 \times 12 = 144\text{ mảnh/bình đồ}$:
  $$x_i, y_j \in \{0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488\}$$
* **Định dạng lưu trữ bộ đệm trong `/home/work2/datct/data/potsdam_512/{train,val,test}/`:**
  * `images/{patch_name}.jpg`: Ảnh RGB (`2.592 / 864 / 2.016` mảnh — sẵn có).
  * `masks/{patch_name}.png`: Mặt nạ nhãn `0..5` (`2.592 / 864 / 2.016` mảnh — sẵn có).
  * `ndsm/{patch_name}.npy`: Mảnh độ cao vật thể nDSM `float32` kích thước $(512, 512)$ (`2.592 / 864 / 2.016` mảnh), lưu tách biệt hoàn toàn với thư mục `dsm/`.

---

## 2. Kiến Trúc Mô Hình Dual-Encoder U-Net (ResNet-34) & Siêu Tham Số Huấn Luyện

### 2.1. Thông số kiến trúc Dual-Encoder Mid-level Fusion (`DualUNetResNet34RGBNDSM`)

```mermaid
flowchart LR
    subgraph Input["Đầu vào đồng bộ (512×512)"]
        RGB["X_RGB (B, 3, 512, 512)"]
        NDSM["X_nDSM (B, 3, 512, 512)<br/>[LinearHeight, LogHeight, ||∇H||]"]
    end

    subgraph Encoders["Hai nhánh Khung xương ResNet-34 (ImageNet-1K)"]
        E_RGB["RGB Encoder<br/>(E0..E4: 64, 64, 128, 256, 512)"]
        E_NDSM["nDSM Encoder<br/>(E0..E4: 64, 64, 128, 256, 512)"]
    end

    subgraph Fusion["Hợp nhất Đa tầng (Mid-level Fusion)"]
        F["5 Khối SE-Gated Residual Fusion<br/>F_i = E_i^RGB + Gate(Concat(E_i^RGB, E_i^nDSM))"]
    end

    subgraph Decoder["Đầu giải mã U-Net Đối xứng"]
        DEC["UNetDecoder (center -> up4..up1)<br/>+ Bilinear Upsample -> Conv(32 -> 6)"]
    end

    RGB --> E_RGB --> F
    NDSM --> E_NDSM --> F
    F --> DEC --> OUT["Logits & Mask_RGB_nDSM<br/>(B, 6, 512, 512)"]
```

* **Đồng nhất kiến trúc 100% với nhánh `RGB + DSM` (`54.50M` tham số):**
  1. **Nhánh Quang phổ (`rgb_encoder`):** `ResNet-34` (ImageNet-1K) trích xuất 5 tầng đặc trưng $E_0^{\text{RGB}}..E_4^{\text{RGB}}$ với số kênh $(64, 64, 128, 256, 512)$.
  2. **Nhánh Chiều cao Vật thể (`ndsm_encoder`):** `ResNet-34` (ImageNet-1K) trích xuất 5 tầng đặc trưng hình học $E_0^{\text{nDSM}}..E_4^{\text{nDSM}}$ từ 3 kênh biểu diễn chiều cao vật lý của nDSM.
  3. **Năm khối hợp nhất `SEGatedResidualFusion` ($F_0..F_4$):**
     $$F_i = E_i^{\text{RGB}} + \sigma(\text{SE}(\tilde{F}_i)) \odot \tilde{F}_i, \quad \tilde{F}_i = \text{Conv3x3}(\text{Conv1x1}(\text{Concat}(E_i^{\text{RGB}}, E_i^{\text{nDSM}})))$$
  4. **Đầu giải mã `UNetDecoder` đối xứng:** Giải mã qua 4 tầng nối tắt `up4..up1` và nội suy song tuyến tính về $(B, 6, 512, 512)$.

### 2.2. Bảng siêu tham số huấn luyện trên 38 Bình Đồ (1 lượt huấn luyện chuẩn 100 Epochs)

| Tham số (Hyperparameter) | Giá trị sử dụng | Ghi chú kỹ thuật (Chuẩn 18 Train / 6 Val / 14 Test) |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ huấn luyện (`--epochs`)** | `100` (mặc định) | Chạy **1 lượt duy nhất `100 epochs`** ($\mathbf{16.200\text{ bước optimizer}}$); vẫn cho phép truyền qua CLI nếu cần |
| **Batch Size vật lý (`BATCH_SIZE`)** | `8` | $2.592 / 8 = \mathbf{324\text{ bước DataLoader/epoch}}$ |
| **Bước tích lũy đạo hàm (`GRAD_ACCUM_STEPS`)** | `2` | **Effective Batch Size = $8 \times 2 = 16$** ($\mathbf{162\text{ bước optimizer/epoch}}$) |
| **Chế độ dấu phẩy động (AMP)** | `float16` (`FP16`) | `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` |
| **Quản lý phân mảnh VRAM** | `expandable_segments:True` | Cấu hình biến môi trường `PYTORCH_CUDA_ALLOC_CONF` |
| **Bộ tối ưu hóa (`Optimizer`)** | `AdamW` | $\beta_1 = 0.9, \beta_2 = 0.999$, `weight_decay = 0.01` |
| **Learning Rate Khung xương (`BACKBONE_LR`)** | $6 \times 10^{-5}$ (`6e-5`) | Áp dụng cho cả 2 nhánh `rgb_encoder` và `ndsm_encoder` |
| **Learning Rate Hợp nhất & Giải mã (`DECODER_LR`)** | $6 \times 10^{-4}$ (`6e-4`) | Gấp $10\times$ khung xương, áp dụng cho `fusion_blocks` ($F_0..F_4$) và `decoder` |
| **Lịch trình tốc độ học (`LR Scheduler`)** | `Warmup + PolyLR` | `Linear Warmup` 2 epochs đầu ($324$ bước optimizer) + `Polynomial Decay` ($\text{power}=1.0$) qua 98 epochs còn lại ($15.876$ bước) |
| **Cơ chế lưu Checkpoint (`Multi-Criteria`)** | 3 Checkpoints độc lập | Lưu `best_miou5.pt` ($\text{mIoU}_5$ ISPRS), `best_building_iou.pt` ($\text{IoU}_{\text{Building}}$) và `best_unet_resnet34_rgb_ndsm.pt` ($\text{mIoU}_6$) |

---

## 3. Hàm Mất Mát Kết Hợp (Combined Loss Function)

Giữ nguyên 100% hàm mất mát tại Mục 3 của [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md):

$$\mathcal{L}_{\text{total}}(Y, \hat{Y}) = 0.5 \cdot \mathcal{L}_{\text{CE}}(Y, \hat{Y}) + 0.5 \cdot \mathcal{L}_{\text{Dice}}(Y, \hat{Y})$$

* `ignore_index = 255`.
* **Multi-class Macro Soft Dice ($\mathcal{L}_{\text{Dice}}$):** Tính tổng giao và hợp trên toàn bộ không gian lô và điểm ảnh **`dims = (0, 2, 3)`** cho từng lớp $c \in \{0..5\}$ với $\epsilon = 1.0$, trung bình đều 6 lớp.

---

## 4. Chuẩn Hóa Chiều Cao Vật Lý nDSM & Tăng Cường Dữ Liệu (nDSM Physical Normalization & Data Augmentation)

### 4.1. Chuẩn hóa Z-Score cho RGB & Chuẩn hóa Chiều cao Vật lý Đa thang đo cho nDSM
1. **Nhánh Quang phổ RGB ($3 \times 512 \times 512$):**
   * Chia cho $255.0$ về $[0, 1]$ và chuẩn hóa theo thống kê ImageNet-1K (`IMAGENET_MEAN = (0.485, 0.456, 0.406)`, `IMAGENET_STD = (0.229, 0.224, 0.225)`).
2. **Nhánh Chiều cao Vật thể nDSM ($3 \times 512 \times 512$ — Global Physical Height Representation):**
   * Khác với DSM (phải ước lượng nền đất cục bộ $P_2$ và chuẩn hóa Z-score theo từng mảnh khiến giá trị độ cao bị co giãn tương đối), **nDSM đã có mốc mặt đất tuyệt đối $H = 0.0\text{ m}$ trên toàn bộ 38 bình đồ**.
   * Mỗi mảnh nDSM $H \in \mathbb{R}_{\ge 0}^{512 \times 512}$ (đơn vị: mét) được ánh xạ thành **3 kênh chiều cao vật lý cố định thang đo trên toàn tập** (vừa khớp tầng `conv1` 3 kênh của ResNet-34, vừa bảo toàn ngưỡng chiều cao vật lý giữa 6 lớp):
     * **Kênh 0 — Chiều cao vật lý tuyến tính (`Linear Physical Height` $H_{\text{lin}}$):**
       Cắt ngưỡng âm về $0.0\text{ m}$ và trần vật lý $H_{\max} = 35.0\text{ m}$, sau đó chuẩn hóa tuyến tính:
       $$H_{\text{lin}} = \frac{\text{clip}(H, 0.0, 35.0)}{11.67} - 1.0 \in [-1.0, +2.0]$$
     * **Kênh 1 — Chiều cao nén Logarit nhấn mạnh vật thể thấp (`Log-Compressed Height` $H_{\text{log}}$):**
       $$H_{\text{log}} = \frac{\ln\big(1.0 + \text{clip}(H, 0.0, 35.0)\big)}{\ln(1.0 + 35.0)} \cdot 2.0 - 1.0 \in [-1.0, +1.0]$$
       *(Phóng đại độ nhạy ở dải chiều cao thấp $0.0\text{ m} \rightarrow 3.0\text{ m}$, giúp phân biệt sắc nét giữa **Low vegetation / Impervious** ($0.0 - 0.3\text{ m}$), **Car** ($1.2 - 2.2\text{ m}$) và **Tree / Building** ($> 2.5\text{ m}$)).*
     * **Kênh 2 — Độ lớn Gradient bước nhảy chiều cao (`nDSM Edge / Vertical Step Magnitude` $\|\nabla H\|_2$):**
       $$G_{\text{nDSM}} = \text{clip}\left(\sqrt{(\partial_x H)^2 + (\partial_y H)^2}, 0.0, 3.0\right) - 0.5 \in [-0.5, +2.5]$$
       *(Do địa hình đồi dốc $\text{DTM}$ đã bị loại bỏ trong nDSM, $\|\nabla H\|_2 \approx 0$ trên toàn bộ mặt đường nghiêng hoặc sườn đồi, và chỉ bật xung sắc nét tại mép tường tòa nhà, thành xe hơi và ranh giới tán cây; bất biến dấu 100% khi xoay/lật ảnh).*

### 4.2. Tăng cường dữ liệu đồng bộ (`Synchronized Nadir Augmentation` — Chỉ áp dụng cho tập Train)
1. **Random Horizontal Flip ($p = 0.5$):** Lật ngang đồng thời `(RGB, nDSM, Mask)`.
2. **Random Vertical Flip ($p = 0.5$):** Lật dọc đồng thời `(RGB, nDSM, Mask)`.
3. **Random 90-Degree Rotation ($k \in \{0, 1, 2, 3\}$):** Xoay góc $k \times 90^\circ$ đồng thời `(RGB, nDSM, Mask)` trước khi trích xuất 3 kênh đặc trưng nDSM.
4. **Photometric Color Jitter ($p = 0.5$):** Điều chỉnh `Brightness`, `Contrast`, `Saturation` $\sim \mathcal{U}(0.85, 1.15)$ **CHỈ trên ảnh RGB**, giữ nguyên hoàn toàn độ cao vật lý `nDSM` và `Mask`.

---

## 5. Thuật Toán Hậu Xử Lý Không Gian, Chỉ Số Đường Viền BIoU & Đa Checkpoint (Mục 5.1 – 5.3 Hồ sơ Mốc)

### 5.1. Khôi phục độ phân giải không gian (`Bilinear Logit Upsampling`)
Nội suy song tuyến tính (`F.interpolate(..., mode="bilinear", align_corners=False)`) về $(B, 6, 512, 512)$ trên không gian `logits` trước khi tính `Softmax`/`argmax`.

### 5.2. Thuật toán Ghép Cuốn Chiếu Tiết Kiệm RAM (`On-Demand Streaming 3D Probability Volume Stitching`) & Lưu Trữ Nén PNG/NPZ
Khi tái tạo mặt nạ $\text{Mask}_{\text{RGB+nDSM}}$ cho **14 bình đồ tập Test (`2.016` mảnh)** về kích thước gốc $6000 \times 6000$:
1. **Cấp phát cuốn chiếu (On-Demand Allocation):** Chỉ khởi tạo bộ đệm $\mathcal{P}_{\text{acc}} \in \mathbb{R}^{6 \times 6000 \times 6000}$ và $\mathcal{W}_{\text{count}} \in \mathbb{R}^{1 \times 6000 \times 6000}$ cho `tile_id` khi gặp mảnh đầu tiên của bình đồ đó.
2. **Xả & Giải phóng RAM ngay lập tức (Flush-on-144-Patches):** Ngay khi tích lũy đủ `144/144` mảnh của một bình đồ:
   * Chuẩn hóa $\bar{\mathcal{P}} = \mathcal{P}_{\text{acc}} / \max(\mathcal{W}_{\text{count}}, 1.0)$ và lấy $\text{Mask}_{\text{RGB+nDSM}} = \arg\max_{c \in \{0..5\}} \bar{\mathcal{P}}(c, y, x)$.
   * Xuất ảnh $6000 \times 6000$ nén PNG (`optimize=True, compress_level=6`) và lưu file thể tích xác suất nén `.npz` (`np.savez_compressed`, giảm ~10 lần dung lượng so với `.npy` nếu bật `--save_prob_volume`).
   * Xóa ngay `del stitch_buffers[tile_id]` để giải phóng RAM (đảm bảo toàn bộ quá trình ghép 14 bình đồ chỉ chiếm tối đa `~864 MB RAM`).

### 5.3. Chỉ Số Đường Viền (`Boundary IoU - BIoU`), Hiệu Năng Phần Cứng (`efficiency`) & Lưu Đa Checkpoint (`Multi-Criteria Checkpointing`)
Tuân thủ 100% Mục 5.3 của [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md) và [`src/inference_mask_rgb.py`](file:///d:/datn%20cv/src/inference_mask_rgb.py):

1. **Đánh giá độ sắc nét đường viền với `Boundary IoU (BIoU)` ($d = 5\text{ pixels} \equiv 25\text{ cm}$ thực địa):**
   * Xác định dải biên nội bộ độ dày $d = 5\text{ px}$ qua phép co hình thái học $\text{Erode}_d(M_c) = -\text{MaxPool2d}(-M_c, k=11, s=1)$ sau khi **đệm lặp biên `F.pad(..., (5, 5, 5, 5), mode="replicate")`** để khử hoàn toàn biên giả tại 4 cạnh khung ảnh $512 \times 512$:
     $$B_d(M_c) = \big(M_c \setminus \text{Erode}_d(M_c)\big) \cap V, \qquad \text{BIoU}_c = \frac{\sum_{i=1}^{N} |B_d(G_c^{(i)}) \cap B_d(P_c^{(i)})|}{\sum_{i=1}^{N} |B_d(G_c^{(i)}) \cup B_d(P_c^{(i)})|}$$
   * Báo cáo đầy đủ trong bảng kết quả và file JSON:
     * **`building_iou` ($\text{IoU}_{\text{Building}}$) & `building_biou` ($\text{BIoU}_{\text{Building}}$):** Chỉ số trọng tâm quyết định trực tiếp độ chính xác tích phân thể tích 3D công trình $V_{\text{Building}}$.
     * **`mIoU_5_foreground_classes` ($\text{mIoU}_5$) & `mBIoU_5_foreground_classes` ($\text{mBIoU}_5$):** Trung bình 5 lớp chính chuẩn bài báo quốc tế ISPRS (không tính *Clutter*).
     * **`mIoU_all_6_classes` ($\text{mIoU}_6$) & `mBIoU_all_6_classes` ($\text{mBIoU}_6$):** Trung bình trên toàn bộ 6 lớp.

2. **Cơ chế bắt dính Đa Checkpoint trong 1 lượt huấn luyện (`Multi-Criteria Checkpointing`):**
   Trong suốt lượt huấn luyện **`100 Epochs`**, hệ thống tự động theo dõi và lưu độc lập **3 bộ trọng số tối ưu**:
   * **`checkpoints/best_miou5.pt`:** Đạt đỉnh theo **$\text{mIoU}_5$ (5 lớp chính chuẩn ISPRS, bỏ *Clutter*)** $\rightarrow$ Đánh giá Test & ghép 14 bình đồ $6000 \times 6000$ lưu tại thư mục gốc `<output_dir>/`, xuất `test_metrics_unet_r34_rgb_ndsm.json` kèm bản tách riêng **`test_metrics_best_miou5.json`** tại thư mục gốc.
   * **`checkpoints/best_building_iou.pt`:** Đạt đỉnh theo **$\text{IoU}_{\text{Building}}$ (lớp Tòa nhà `id = 1`)** $\rightarrow$ Tự động chạy lượt đánh giá Test thứ 2 & ghép 14 bình đồ $6000 \times 6000$ lưu riêng tại `<output_dir>/eval_best_building_iou/` (chỉ chứa kết quả đánh giá và đầu ra mặt nạ riêng của checkpoint này, không nhân bản `training_history.json` hay `training_curves_*.png` vào bên trong), đồng thời xuất bản tách riêng **`test_metrics_best_building_iou.json`** tại thư mục gốc `<output_dir>/` để tiện đối sánh.
   * **`checkpoints/best_unet_resnet34_rgb_ndsm.pt`:** Đạt đỉnh theo **$\text{mIoU}_6$ (cả 6 lớp)** để tương thích ngược với các thực nghiệm trước.

3. **Ghi nhận Lịch sử Huấn luyện (`training_history.json`), Hiệu năng Phần cứng (`efficiency`) & Biểu đồ Đường cong:**
   * **File lịch sử huấn luyện `<output_dir>/training_history.json`:** Cập nhật sau mỗi epoch, lưu đầy đủ: `last_epoch`, `gpu_name`, `total_params_m`, `trainable_params_m`, các mốc đỉnh Validation (`best_val_miou5`, `best_val_bld_iou`, `best_val_bld_biou`, `best_val_miou6`), thông số bộ nhớ & thời gian (`train_peak_vram_allocated_mb`, `train_peak_vram_reserved_mb`, `total_train_time_sec`, `total_train_time_min`, `total_train_time_hours`, `avg_epoch_time_sec`), và toàn bộ chuỗi `history` theo từng epoch (bao gồm `train_loss`, `val_loss`, `val_mIoU_6cls`, `val_mIoU_5cls`, `val_mBIoU_5cls`, `val_building_iou`, `val_building_biou`, `val_mF1_6cls`, `val_OA`, `epoch_time_sec`).
   * **Hỗ trợ Auto-Resume & `--eval_only` không mất số liệu phần cứng:** `checkpoints/last_checkpoint.pt` lưu kèm `best_val_bld_biou`, `train_peak_vram_allocated_mb`, `train_peak_vram_reserved_mb`, `total_train_time_sec` và `history` (`epoch_time_sec`). Khi chạy `--eval_only`, hệ thống tự động khôi phục thông số Peak VRAM và thời gian huấn luyện theo thứ tự ưu tiên từ `training_history.json` (fallback sang `last_checkpoint.pt`).
   * **Block `"efficiency"` & metadata trong các file `test_metrics_*.json` (và bảng tổng hợp console):** Ngoài các chỉ số phân đoạn và metadata (`selected_by`, `best_epoch`, `evaluated_checkpoint`, `evaluated_epoch`), mỗi file kết quả Test ghi nhận đầy đủ:
     * `gpu_name`, `total_params_m`, `trainable_params_m`
     * `train_peak_vram_allocated_mb` / `train_peak_vram_reserved_mb`
     * `eval_peak_vram_allocated_mb` / `eval_peak_vram_reserved_mb` (đo độc lập sau khi giải phóng hoàn toàn `optimizer`, `scheduler`, `scaler` của pha Train và gọi `torch.cuda.reset_peak_memory_stats`)
     * `total_train_time_sec` / `total_train_time_min` / `total_train_time_hours`, `avg_epoch_time_sec`, `time_to_best_epoch_sec` / `time_to_best_epoch_hours`
   * **Biểu đồ `training_curves_unet_r34_rgb_ndsm.png`:** Vẽ 2 đồ thị gồm đường cong Hàm mất mát (`Train Loss`, `Val Loss`) và đường cong Validation đầy đủ gồm **`Val Building IoU (%)`**, **`Val Building BIoU - Viền (%)`**, `Val mIoU 5-cls ISPRS (%)`, `Val mIoU 6-cls (%)`, `Val mF1 6-cls (%)` và `Val OA (%)`.
   * **Không đóng gói `.zip`:** Xuất trực tiếp các file JSON, biểu đồ PNG và thư mục ảnh mặt nạ/ghép bình đồ để giảm thời gian ghi đĩa và tránh trùng lặp dung lượng trên server.

---

## 6. Cấu Trúc Cây Thư Mục Trên Server (`/home/work2/datct`) & Lộ Trình Triển Khai Code

```text
/home/work2/datct/
├── configs/
│   ├── potsdam_38tiles_split.json               # (Mặc định) Cấu hình 38 bình đồ (18 Train / 6 Val / 14 Test)
│   └── potsdam_12tiles_split.json               # (Lưu trữ) Cấu hình 12 bình đồ cũ
├── datasets/
│   ├── Potsdam/
│   │   ├── Images/                              # (Sẵn có) 38 file top_potsdam_<tile_id>_RGB.tif
│   │   └── Labels/                              # (Sẵn có) 38 file top_potsdam_<tile_id>_label.tif
│   └── potsdam_dataset/
│       └── potsdam/
│           └── rasters/                         # (Sẵn có) Chứa ndsm/ndsm_potsdam_<RR>_<CC>.tif & {train,val,test}/ndsm/
├── data/
│   └── potsdam_512/
│       ├── train/                               # 18 bình đồ = 2.592 mảnh (images/*.jpg, masks/*.png, dsm/*.npy, ndsm/*.npy)
│       ├── val/                                 #  6 bình đồ =   864 mảnh (images/*.jpg, masks/*.png, dsm/*.npy, ndsm/*.npy)
│       └── test/                                # 14 bình đồ = 2.016 mảnh (images/*.jpg, masks/*.png, dsm/*.npy, ndsm/*.npy)
├── scripts/
│   ├── prepare_potsdam_cache_server.py          # (Đã nâng cấp 38 tấm) Cắt bộ đệm 5.472 mảnh RGB + Mask
│   ├── prepare_potsdam_dsm_cache.py             # (Đã nâng cấp 38 tấm) Cắt bộ đệm 5.472 mảnh DSM
│   └── prepare_potsdam_ndsm_cache.py            # [ĐÃ TẠO] Tự động tìm ndsm_potsdam_<RR>_<CC>.tif (hoặc pred_ndsm), khử nhiễu âm/nodata và cắt 5.472 mảnh ndsm/*.npy
├── src/
│   ├── dataset.py                               # (Sẵn có) Dataset nhánh chỉ RGB
│   ├── dataset_rgb_dsm.py                       # (Sẵn có) Dataset nhánh RGB + DSM
│   ├── dataset_rgb_ndsm.py                      # [ĐÃ TẠO] PotsdamRGBNDSMDataset: nạp (RGB, nDSM, Mask), chuẩn hóa chiều cao vật lý 3 kênh [LinearHeight, LogHeight, ||∇H||]
│   ├── model_unet_resnet34_rgb.py               # (Sẵn có) Model U-Net ResNet-34 chỉ RGB
│   ├── model_unet_resnet34_rgb_dsm.py           # (Dùng chung) DualUNetResNet34RGBDSM hỗ trợ cả nhánh DSM và nDSM
│   └── inference_mask_rgb.py                    # (Đã nâng cấp) SegmentationMetricsAccumulator tích hợp IoU, F1, BIoU (d=5px, replicate pad), Building IoU/BIoU, mIoU5/mBIoU5
├── train_unet_resnet34_rgb.py                   # (Đã nâng cấp 38 tấm + BIoU + Multi-Checkpoint + Efficiency VRAM/Time + Streaming Stitch)
├── train_unet_resnet34_rgb_dsm.py               # (Đã nâng cấp 38 tấm + BIoU + Multi-Checkpoint + Efficiency VRAM/Time + Streaming Stitch)
├── train_unet_resnet34_rgb_ndsm.py              # [ĐÃ TẠO] Huấn luyện nhánh RGB + nDSM (1 lượt 100 epochs), Multi-Checkpoint (best_miou5 & best_building_iou), ghi training_history.json & block efficiency (VRAM/thời gian), ghép cuốn chiếu 14 bình đồ 6000x6000 và in bảng đối sánh 3 nhánh (không đóng gói .zip)
└── experiments/
    ├── unet_r34_rgb_baseline/
    ├── unet_r34_rgb_dsm_ep{30,50,100}/
    └── unet_r34_rgb_ndsm_ep100/
        ├── checkpoints/
        │   ├── best_miou5.pt                    # Checkpoint đỉnh theo mIoU_5 (5 lớp chính ISPRS)
        │   ├── best_building_iou.pt             # Checkpoint đỉnh theo IoU_Building (lớp Tòa nhà id=1)
        │   ├── best_unet_resnet34_rgb_ndsm.pt   # Checkpoint đỉnh theo mIoU_6 (cả 6 lớp)
        │   └── last_checkpoint.pt               # Hỗ trợ Auto-Resume (lưu kèm best_val_bld_biou, Peak VRAM & tổng thời gian train)
        ├── training_history.json                # Lịch sử huấn luyện theo epoch (mất mát, IoU/BIoU, epoch_time_sec, Peak VRAM Train & tổng thời gian)
        ├── training_curves_unet_r34_rgb_ndsm.png # Biểu đồ Loss & Validation (có thêm Val Building IoU & Val Building BIoU - Viền)
        ├── test_metrics_unet_r34_rgb_ndsm.json  # Kết quả Test của best_miou5.pt (IoU, BIoU, F1, Precision, Recall + block efficiency)
        ├── test_metrics_best_miou5.json         # Bản tách riêng kết quả Test của best_miou5.pt tại thư mục gốc
        ├── test_metrics_best_building_iou.json  # Bản tách riêng kết quả Test của best_building_iou.pt tại thư mục gốc
        ├── Mask_RGB_nDSM_Outputs/               # 14 bình đồ 6000x6000 & 28 ảnh compare của best_miou5.pt
        └── eval_best_building_iou/              # Kết quả Test (test_metrics_unet_r34_rgb_ndsm.json) & 14 bình đồ 6000x6000 riêng của best_building_iou.pt (không nhân bản training_history.json / training_curves)
```
