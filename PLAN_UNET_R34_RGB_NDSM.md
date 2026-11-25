# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám Đa phương thức ISPRS Potsdam (RGB + nDSM) với Dual-Encoder U-Net (Backbone ResNet-34) — Chuẩn 38 Bình Đồ (18 Train / 6 Val / 14 Test)
*(Chuẩn hóa 100% quy trình thực nghiệm từ Mục 1 đến Mục 5 của [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md) và đối sánh trực tiếp với nhánh [`PLAN_UNET_R34_RGB.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB.md) & [`PLAN_UNET_R34_RGB_DSM.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB_DSM.md) trên toàn bộ 38 bình đồ ISPRS Potsdam)*

---

## Bảng Đối chiếu Kỹ thuật: Tại sao thay `DSM` bằng `nDSM` ($\text{nDSM} = \text{DSM} - \text{DTM}$)?

| Tiêu chí / Mục | Nhánh `RGB + DSM` ([`PLAN_UNET_R34_RGB_DSM.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB_DSM.md)) | Nhánh `RGB + nDSM` (Kế hoạch này) | Ưu thế Vật lý & Toán học của `nDSM` |
| :--- | :--- | :--- | :--- |
| **Bản chất vật lý của kênh độ cao** | **DSM** ($Z_{\text{DSM}} = Z_{\text{DTM}} + Z_{\text{nDSM}}$): Độ cao tuyệt đối so với mực nước biển, bị trộn lẫn độ dốc địa hình nền ($\text{DTM}$). | **nDSM** ($H_{\text{nDSM}} = Z_{\text{DSM}} - Z_{\text{DTM}} \ge 0\text{ m}$): Chiều cao thuần túy của vật thể tính từ mặt đất. | Mặt đất trên toàn bộ **38 bình đồ** đều quy về đúng mốc vật lý **$0.0\text{ m}$**; triệt tiêu hoàn toàn sai số và hiện tượng học vẹt địa hình nền khi train dài (50–100 epochs). |
| **Mục 1 (Nguồn dữ liệu & Bộ đệm 38 tấm)** | Đọc từ `rasters/dsm/dsm_potsdam_<RR>_<CC>.tif`, cắt **5.472 mảnh** vào `data/potsdam_512/{train,val,test}/dsm/*.npy`. | Đọc từ `/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/ndsm/ndsm_potsdam_<RR>_<CC>.tif` (hoặc thư mục `pred_ndsm` sinh từ mô hình `DSM2DTM`), cắt **5.472 mảnh** vào `data/potsdam_512/{train,val,test}/ndsm/*.npy`. | Khớp 100% **38 bình đồ (2.592 Train / 864 Val / 2.016 Test)** và lưới `grid_offsets`; giữ độc lập thư mục `ndsm/` với `dsm/` để chạy Ablation Study. |
| **Mục 2 (Kiến trúc & Đa mốc Epochs 30/50/100)** | `DualUNetResNet34RGBDSM` (2 nhánh ResNet-34 + 5 khối `SE-Gated Residual Fusion` tại $E_0..E_4$ + `UNetDecoder`). | `DualUNetResNet34RGBNDSM`: Giữ nguyên 100% kiến trúc Dual-Encoder ResNet-34 (`54.50M` tham số) và toàn bộ siêu tham số Mục 2.2 (`seed=42`, `EPOCHS ∈ {30, 50, 100}`, `BS=8`, `accum=2`, `FP16`, `AdamW`, `LR 6e-5 / 6e-4`, `Warmup 2 epochs + PolyLR`). | Kiểm soát biến số tuyệt đối: Mọi chênh lệch mIoU giữa `RGB+DSM` và `RGB+nDSM` ở cùng số Epochs (`30`, `50` hoặc `100`) phản ánh thuần túy giá trị của việc tách nền địa hình ($\text{DSM} \rightarrow \text{nDSM}$). |
| **Mục 3 (Hàm mất mát)** | `0.5 * CE + 0.5 * Macro Soft Dice (dims=(0,2,3), eps=1.0, ignore_index=255)`. | Giữ nguyên 100% hàm mất mát kết hợp `0.5 * CE + 0.5 * Macro Soft Dice`. | Đồng bộ hàm mục tiêu với Mốc cơ sở. |
| **Mục 4 (Chuẩn hóa kênh độ cao)** | Phải dùng **chuẩn hóa cục bộ theo mảnh** ($D - P_2$, Local Z-Score). Nhược điểm: nếu cả mảnh $512 \times 512$ nằm trọn trên mái nhà lớn hoặc toàn mặt cỏ, mốc $P_2$ và $\sigma_{\text{patch}}$ bị co giãn sai lệch giữa các mảnh. | **Chuẩn hóa Chiều cao Vật lý Toàn cục Đa thang đo (Physical Multi-Scale Height Normalization)**:<br>1. `Linear Height`: $\text{clip}(H, 0, 35) / 11.67 - 1$<br>2. `Log Height`: $\ln(1 + \text{clip}(H, 0, 35)) / \ln(36) \cdot 2 - 1$<br>3. `Edge Gradient`: $\text{clip}(\|\nabla H\|_2, 0, 3) - 0.5$ | **Bảo toàn thang đo mét tuyệt đối trên toàn bộ 5.472 mảnh**: $H = 0\text{m}$ luôn là mặt đường/cỏ, $H \approx 1.5\text{m}$ luôn là *Car*, $H > 2.5\text{m}$ luôn là *Tree* / *Building* dù mảnh cắt nằm ở bất kỳ đâu. |
| **Mục 5 (Hậu xử lý Streaming Stitch & Nén)** | Ghép cuốn chiếu 14 bình đồ Test (`Streaming 3D Probability Volume Stitching` $6 \times 6000 \times 6000$) + Nén `.npz` / `.zip`. | Giữ nguyên 100% `On-Demand Streaming Stitch & Flush` cho cả **14 bình đồ Test** (`2.016` mảnh) + nén `.npz` xác suất và đóng gói `unet_r34_rgb_ndsm_eval_results.zip`. | Tiết kiệm RAM (tối đa `~864 MB`), xuất đủ 14 bình đồ `Mask_RGB_nDSM` $6000 \times 6000$ và tự động in bảng đối sánh 3 chiều: `Chỉ RGB` vs `RGB + DSM` vs `RGB + nDSM`. |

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

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh $512 \times 512$ | Tổng điểm ảnh |
| :--- | :---: | :--- | :---: | :---: |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** | $679.48\text{ M}$ |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** | $226.49\text{ M}$ |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** | $528.48\text{ M}$ |
| **Tổng cộng** | **38** | — | **5.472** | **$1.434,45\text{ M}$** |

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

### 2.2. Bảng siêu tham số huấn luyện trên 38 Bình Đồ (Hỗ trợ khảo sát 30 / 50 / 100 Epochs)

| Tham số (Hyperparameter) | Giá trị sử dụng | Ghi chú kỹ thuật (Chuẩn 18 Train / 6 Val / 14 Test) |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ huấn luyện (`--epochs`)** | `30`, `50` hoặc `100` | Hỗ trợ truyền qua CLI kèm `--output_dir` riêng cho từng mốc |
| **Batch Size vật lý (`BATCH_SIZE`)** | `8` | $2.592 / 8 = \mathbf{324\text{ bước DataLoader/epoch}}$ |
| **Bước tích lũy đạo hàm (`GRAD_ACCUM_STEPS`)** | `2` | **Effective Batch Size = $8 \times 2 = 16$** ($\mathbf{162\text{ bước optimizer/epoch}}$) |
| **Chế độ dấu phẩy động (AMP)** | `float16` (`FP16`) | `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` |
| **Quản lý phân mảnh VRAM** | `expandable_segments:True` | Cấu hình biến môi trường `PYTORCH_CUDA_ALLOC_CONF` |
| **Bộ tối ưu hóa (`Optimizer`)** | `AdamW` | $\beta_1 = 0.9, \beta_2 = 0.999$, `weight_decay = 0.01` |
| **Learning Rate Khung xương (`BACKBONE_LR`)** | $6 \times 10^{-5}$ (`6e-5`) | Áp dụng cho cả 2 nhánh `rgb_encoder` và `ndsm_encoder` |
| **Learning Rate Hợp nhất & Giải mã (`DECODER_LR`)** | $6 \times 10^{-4}$ (`6e-4`) | Gấp $10\times$ khung xương, áp dụng cho `fusion_blocks` ($F_0..F_4$) và `decoder` |
| **Lịch trình tốc độ học (`LR Scheduler`)** | `Warmup + PolyLR` | `Linear Warmup` 2 epochs đầu ($324$ bước optimizer) + `Polynomial Decay` ($\text{power}=1.0$) |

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

## 5. Thuật Toán Hậu Xử Lý Ghép Cuốn Chiếu 14 Bình Đồ Test & Nén Đầu Ra

### 5.1. Khôi phục độ phân giải không gian (`Bilinear Logit Upsampling`)
Nội suy song tuyến tính (`F.interpolate(..., mode="bilinear", align_corners=False)`) về $(B, 6, 512, 512)$ trên không gian `logits` trước khi tính `Softmax`/`argmax`.

### 5.2. Thuật toán Ghép Cuốn Chiếu Tiết Kiệm RAM (`On-Demand Streaming 3D Probability Volume Stitching`) & Đóng Gói Nén
Khi tái tạo mặt nạ $\text{Mask}_{\text{RGB+nDSM}}$ cho **14 bình đồ tập Test (`2.016` mảnh)** về kích thước gốc $6000 \times 6000$:
1. **Cấp phát cuốn chiếu (On-Demand Allocation):** Chỉ khởi tạo bộ đệm $\mathcal{P}_{\text{acc}} \in \mathbb{R}^{6 \times 6000 \times 6000}$ và $\mathcal{W}_{\text{count}} \in \mathbb{R}^{1 \times 6000 \times 6000}$ cho `tile_id` khi gặp mảnh đầu tiên của bình đồ đó.
2. **Xả & Giải phóng RAM ngay lập tức (Flush-on-144-Patches):** Ngay khi tích lũy đủ `144/144` mảnh của một bình đồ:
   * Chuẩn hóa $\bar{\mathcal{P}} = \mathcal{P}_{\text{acc}} / \max(\mathcal{W}_{\text{count}}, 1.0)$ và lấy $\text{Mask}_{\text{RGB+nDSM}} = \arg\max_{c \in \{0..5\}} \bar{\mathcal{P}}(c, y, x)$.
   * Xuất ảnh $6000 \times 6000$ nén PNG (`optimize=True, compress_level=6`) và lưu file thể tích xác suất nén `.npz` (`np.savez_compressed`, giảm ~10 lần dung lượng so với `.npy` nếu bật `--save_prob_volume`).
   * Xóa ngay `del stitch_buffers[tile_id]` để giải phóng RAM (đảm bảo toàn bộ quá trình ghép 14 bình đồ chỉ chiếm tối đa `~864 MB RAM`).
3. **Đóng gói nén kết quả tự động (`unet_r34_rgb_ndsm_eval_results.zip`):**
   * Tự động nén `test_metrics_unet_r34_rgb_ndsm.json`, `training_curves_unet_r34_rgb_ndsm.png`, `28 ảnh visual_comparisons` (2 ảnh/bình đồ Test) và `14 bình đồ 6000x6000` thành 1 file `.zip` duy nhất trong `--output_dir`.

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
│   └── prepare_potsdam_ndsm_cache.py            # [SẼ TẠO] Tự động tìm ndsm_potsdam_<RR>_<CC>.tif (hoặc pred_ndsm), khử nhiễu âm/nodata và cắt 5.472 mảnh ndsm/*.npy
├── src/
│   ├── dataset.py                               # (Sẵn có) Dataset nhánh chỉ RGB
│   ├── dataset_rgb_dsm.py                       # (Sẵn có) Dataset nhánh RGB + DSM
│   ├── dataset_rgb_ndsm.py                      # [SẼ TẠO] PotsdamRGBNDSMDataset: nạp (RGB, nDSM, Mask), chuẩn hóa chiều cao vật lý 3 kênh [LinearHeight, LogHeight, ||∇H||]
│   ├── model_unet_resnet34_rgb.py               # (Sẵn có) Model U-Net ResNet-34 chỉ RGB
│   └── model_unet_resnet34_rgb_dsm.py           # (Dùng chung) DualUNetResNet34RGBDSM hỗ trợ cả nhánh DSM và nDSM
├── train_unet_resnet34_rgb.py                   # (Đã nâng cấp 38 tấm + Streaming Stitch & ZIP)
├── train_unet_resnet34_rgb_dsm.py               # (Đã nâng cấp 38 tấm + Streaming Stitch & ZIP)
├── train_unet_resnet34_rgb_ndsm.py              # [SẼ TẠO] Huấn luyện nhánh RGB + nDSM (30/50/100 epochs), ghép cuốn chiếu 14 bình đồ 6000x6000, nén .zip và in bảng đối sánh 3 nhánh: RGB vs RGB+DSM vs RGB+nDSM
└── experiments/
    ├── unet_r34_rgb_baseline/
    ├── unet_r34_rgb_dsm_ep{30,50,100}/
    └── unet_r34_rgb_ndsm_ep{30,50,100}/
```

### Lộ trình 3 file cần viết bổ sung khi triển khai nhánh `RGB + nDSM`:
1. **`scripts/prepare_potsdam_ndsm_cache.py`:** Quét tự động `ndsm_potsdam_<RR>_<CC>.tif` (hoặc `pred_ndsm.tif` từ thư mục `--ndsm_dir`), đồng bộ 38 bình đồ (`18/6/14`), xử lý `nodata` & lệch biên pixel (`03_13`, `07_09`), cắt ngưỡng âm $\text{nDSM} < 0 \rightarrow 0.0\text{ m}$ và xuất 5.472 mảnh `data/potsdam_512/{train,val,test}/ndsm/*.npy`.
2. **`src/dataset_rgb_ndsm.py`:** Xây dựng hàm `compute_ndsm_3ch_features` (`[Linear Height, Log Height, Edge Gradient ||∇H||_2]`) và lớp `PotsdamRGBNDSMDataset` với `Synchronized Nadir Augmentation`.
3. **`train_unet_resnet34_rgb_ndsm.py`:** Tái sử dụng kiến trúc `DualUNetResNet34RGBDSM` trong [`src/model_unet_resnet34_rgb_dsm.py`](file:///d:/datn%20cv/src/model_unet_resnet34_rgb_dsm.py), hỗ trợ `--epochs {30,50,100}` và `--output_dir`, ghép cuốn chiếu 14 bình đồ Test $6000 \times 6000$, nén gói `unet_r34_rgb_ndsm_eval_results.zip` và tự động đối sánh kết quả với nhánh `RGB` và `RGB + DSM` ở cùng mốc Epochs.
