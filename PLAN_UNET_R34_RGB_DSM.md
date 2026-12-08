# Kế hoạch Triển khai: Phân đoạn Ảnh Viễn thám Đa phương thức ISPRS Potsdam (RGB + DSM) với Dual-Encoder U-Net (Backbone ResNet-34)
*(Chuẩn hóa 100% quy trình thực nghiệm từ Mục 1 đến Mục 5 của [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md) và mở rộng đồng bộ từ [`PLAN_UNET_R34_RGB.md`](file:///d:/datn%20cv/PLAN_UNET_R34_RGB.md))*

---

## Bảng Đối chiếu Thiết kế giữa Nhánh Baseline RGB và Nhánh Đa phương thức RGB + DSM

| Mục | Quy chuẩn trong `MOC_THUC_NGHIEM_BASELINE_RGB.md` | Thiết kế trong Nhánh `RGB + DSM` (Dual-Encoder U-Net ResNet-34) | Mục tiêu Cải thiện & Tính Công bằng |
| :---: | :--- | :--- | :--- |
| **Mục 1** | **12 bình đồ cố định** ([`configs/potsdam_12tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_12tiles_split.json): 8 Train / 2 Val / 2 Test, loại bỏ `4_12`). Cắt lưới cố định **`12×12 = 144` mảnh/bình đồ** (`grid_offsets = [0, 500, ..., 5000, 5488]`). Mã hóa nhãn 3-bit (`0..5`). | Giữ nguyên 100% 12 bình đồ (1.152 Train / 288 Val / 288 Test) và lưới tọa độ `grid_offsets`. Tái sử dụng bộ đệm `images/*.jpg` & `masks/*.png` sẵn có, cắt đồng bộ thêm `dsm/*.npy` (`float32`, $512 \times 512$) từ bình đồ DSM tương ứng. | Khớp tuyệt đối từng điểm ảnh giữa `RGB`, `DSM` và `Mask` trên toàn bộ 1.728 mảnh. |
| **Mục 2** | `seed = 42`, `EPOCHS = 30`, `BATCH_SIZE = 8`, `GRAD_ACCUM_STEPS = 2` (Effective BS = 16), `FP16 + GradScaler`, `AdamW (wd=0.01)`, **`BACKBONE_LR = 6e-5`**, **`DECODER_LR = 6e-4`**, **`Warmup (2 epochs) + PolyLR (power=1.0)`**. | **Dual-Encoder Mid-level Fusion U-Net**: 2 nhánh Encoder `ResNet-34` (ImageNet-1K) cho RGB và DSM; hợp nhất đặc trưng đa tầng tại 5 mức `E0..E4` qua khối `SE-Gated Residual Fusion` trước khi vào `UNetDecoder`. Giữ nguyên 100% siêu tham số huấn luyện. | Bổ sung hình học độ cao để tách *Tree* vs *Low vegetation* và *Building* vs *Impervious* mà không thay đổi chế độ tối ưu hóa. |
| **Mục 3** | `0.5 * CE + 0.5 * Macro Soft Dice` với `ignore_index = 255`, tính tổng giao và hợp trên **`dims = (0, 2, 3)`**, `eps = 1.0`, trung bình đều 6 lớp. | Giữ nguyên 100% công thức toán học và trọng số `0.5 * CE + 0.5 * Macro Soft Dice (dims=(0,2,3), eps=1.0)`. | Đảm bảo mọi mức tăng mIoU/F1 đều đến từ thông tin độ cao DSM và kiến trúc hợp nhất. |
| **Mục 4** | Chuẩn hóa ImageNet Z-score cho RGB + **Nadir Augmentation** (Train): H-Flip (`p=0.5`), V-Flip (`p=0.5`), Xoay `k * 90°`, Photometric Color Jitter (`p=0.5`, `[0.85, 1.15]`). | - **RGB**: Chuẩn hóa ImageNet Z-Score.<br>- **DSM**: Chuẩn hóa cục bộ bất biến địa hình (**Local Terrain-Invariant Normalization**: khử nền phân vị thấp cục bộ $P_2$, Z-score cục bộ & độ lớn Gradient bề mặt $\|\nabla D\|_2$).<br>- **Augmentation**: Lật/xoay đồng bộ `(RGB, DSM, Mask)`; Color Jitter chỉ tác động lên `RGB`. | Triệt tiêu độ lệch cao độ địa hình tuyệt đối giữa các bình đồ DSM và tránh đảo dấu đạo hàm khi lật/xoay ảnh. |
| **Mục 5** | **3D Probability Volume Blending & Stitching**: Tích lũy xác suất Softmax 144 mảnh `512×512` lên thể tích `P_acc` (`6×6000×6000`), chia trung bình `W_count`. | Giữ nguyên 100% thuật toán `3D Probability Volume Blending & Stitching` trên bình đồ Test (`3_14`, `5_14`), xuất `Mask_RGB_DSM` (`6000×6000`) và thể tích xác suất `P_bar`. | Loại bỏ hoàn toàn vết cắt biên và đối sánh trực tiếp với bình đồ dự đoán của nhánh RGB. |

---

## 1. Tập Dữ Liệu & Quy Trình Cắt Mảnh Đồng Bộ (Dataset & Synchronized Patch Tiling)

### 1.1. Thông số kỹ thuật dữ liệu gốc sẵn có trên Server (`/home/work2/datct`)
* **Ảnh trực giao RGB (`/home/work2/datct/datasets/Potsdam/Images/`):** `top_potsdam_<tile_id>_RGB.tif` — 3 kênh $(\text{"R"}, \text{"G"}, \text{"B"})$, kiểu `uint8` ($[0, 255]$), kích thước $6000 \times 6000\text{ pixels}$, GSD = $5\text{ cm/pixel}$.
* **Mặt nạ nhãn (`/home/work2/datct/datasets/Potsdam/Labels/`):** `top_potsdam_<tile_id>_label.tif` — 3 kênh mã màu RGB chuẩn ISPRS Potsdam, kích thước $6000 \times 6000\text{ pixels}$.
* **Bộ đệm RGB + Mask đã cắt sẵn (`/home/work2/datct/data/potsdam_512/{train,val,test}/{images,masks}`):** Đã tồn tại 1.728 cặp ảnh `.jpg` và nhãn `.png` từ nhánh `unet_r34_rgb_baseline`.
* **Bản đồ bề mặt số DSM (`/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/`):**
  * Dữ liệu độ cao tuyệt đối dạng GeoTIFF 1 kênh (`float32`, đơn vị: mét).
  * Quy tắc ánh xạ mã bình đồ sang tên file DSM chuẩn trên server:
    $$\text{tile\_id} = \text{"r\_c"} \implies \text{dsm\_id} = \text{f"\{int(r):02d\}\_\{int(c):02d\}"} \implies \text{dsm\_potsdam\_\{dsm\_id\}.tif}$$
    *(Ví dụ: `2_11` $\rightarrow$ `dsm_potsdam_02_11.tif`, `6_8` $\rightarrow$ `dsm_potsdam_06_08.tif`, `3_14` $\rightarrow$ `dsm_potsdam_03_14.tif`)*.
  * Thứ tự ưu tiên tự động dò tìm file DSM cho từng bình đồ trên server:
    1. `/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/dsm/dsm_potsdam_<dsm_id>.tif`
    2. `/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/{train,val,test}/dsm/dsm_potsdam_<dsm_id>.tif`
    3. `/home/work2/datct/datasets/potsdam_dataset/1_DSM/dsm_potsdam_<dsm_id>.tif` (hoặc thư mục truyền qua `--dsm_dir`).
  * **Đồng bộ lưới không gian & Xử lý `nodata`:** Khi đọc file GeoTIFF DSM bằng `rasterio` / `tifffile` / `PIL`, nếu có điểm ảnh khuyết (`NaN`, `inf`, hoặc `nodata <= -9999`) hay lệch kích thước so với $6000 \times 6000$, hệ thống tự động nội suy lấp đầy điểm khuyết và căn chỉnh chính xác về lưới $6000 \times 6000\text{ pixels}$ của ảnh RGB tương ứng.
* **Bình đồ bị loại bỏ:** Tấm `4_12` bị loại bỏ hoàn toàn theo Mục 1.1 của Hồ sơ Mốc.

### 1.2. Phân chia 38 bình đồ theo khối không gian chuẩn quốc tế ISPRS ([`configs/potsdam_38tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_38tiles_split.json))
Sử dụng cố định danh sách 38 bình đồ (`18 Train / 6 Val / 14 Test`) đồng bộ với nhánh Baseline RGB và mô hình DSM2DTM trên Server:

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh $512 \times 512$ | Tổng điểm ảnh |
| :--- | :---: | :--- | :---: | :---: |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** | $679.48\text{ M}$ |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** | $226.49\text{ M}$ |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** | $528.48\text{ M}$ |
| **Tổng cộng** | **38** | — | **5.472** | **$1.434,45\text{ M}$** |

### 1.3. Thuật toán cắt lưới (`Grid Tiling`) & Tổ chức bộ đệm đa phương thức
* **Kích thước mảnh cắt (Patch Size):** $H \times W = 512 \times 512\text{ pixels}$ ($25.6\text{ m} \times 25.6\text{ m}$).
* **Lưới tọa độ góc trên-trái (`grid_offsets`):** Chia mỗi bình đồ $6000 \times 6000$ thành lưới $12 \times 12 = \mathbf{144\text{ mảnh}}$:
  $$x_i, y_j \in \{0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488\}$$
  * Bước nhảy tiêu chuẩn: $\text{stride} = 500\text{ px}$ ($\text{overlap} = 12\text{ px}$).
  * Bước nhảy biên cuối: $5000 \rightarrow 5488$ ($\text{overlap} = 24\text{ px}$), phủ kín $100\%$ diện tích $6000 \times 6000$ không cần `zero-padding`.
* **Quy tắc mã hóa nhãn 3-bit (`rgb_to_mask_id`):** Giữ nguyên ánh xạ 6 lớp (`0: Impervious surfaces`, `1: Building`, `2: Low vegetation`, `3: Tree`, `4: Car`, `5: Clutter/background`, `ignore_index = 255`).
* **Định dạng lưu trữ bộ đệm trong `data/potsdam_512/{train,val,test}/`:**
  * `images/{patch_name}.jpg`: Ảnh RGB (`quality=96, subsampling=0`) — **tái sử dụng trực tiếp bộ đệm sẵn có**.
  * `masks/{patch_name}.png`: Mặt nạ nhãn 1 kênh `uint8` (`mode="L"`, giá trị $\in \{0..5\}$) — **tái sử dụng trực tiếp bộ đệm sẵn có**.
  * `dsm/{patch_name}.npy`: Mảnh độ cao DSM `float32` kích thước $(512, 512)$ không suy hao (lossless floating-point), đặt trùng khít tên `potsdam_{tile_id}_r{row:02d}_c{col:02d}_y{y0:04d}_x{x0:04d}` với ảnh RGB và nhãn.

---

## 2. Kiến Trúc Mô Hình Dual-Encoder U-Net (ResNet-34) & Siêu Tham Số Huấn Luyện

### 2.1. Thông số kiến trúc Dual-Encoder Mid-level Fusion (`DualUNetResNet34RGBDSM`)

```mermaid
flowchart LR
    subgraph Input["Đầu vào đồng bộ (512×512)"]
        RGB["X_RGB (B, 3, 512, 512)"]
        DSM["X_DSM (B, 3, 512, 512)<br/>[RelHeight, LocalZ, ||∇D||]"]
    end

    subgraph Encoders["Hai nhánh Khung xương ResNet-34 (ImageNet-1K)"]
        E_RGB["RGB Encoder<br/>(E0..E4: 64, 64, 128, 256, 512)"]
        E_DSM["DSM Encoder<br/>(E0..E4: 64, 64, 128, 256, 512)"]
    end

    subgraph Fusion["Hợp nhất Đa tầng (Mid-level Fusion)"]
        F["5 Khối SE-Gated Residual Fusion<br/>F_i = E_i^RGB + Gate(Concat(E_i^RGB, E_i^DSM))"]
    end

    subgraph Decoder["Đầu giải mã U-Net Đối xứng"]
        DEC["UNetDecoder (center -> up4..up1)<br/>+ Bilinear Upsample -> Conv(32 -> 6)"]
    end

    RGB --> E_RGB --> F
    DSM --> E_DSM --> F
    F --> DEC --> OUT["Logits & Mask_RGB_DSM<br/>(B, 6, 512, 512)"]
```

1. **Nhánh Khung xương Quang phổ (`rgb_encoder` — ResNet-34 ImageNet-1K):**
   * Nhận tensor ảnh trực giao $X_{\text{RGB}} \in \mathbb{R}^{B \times 3 \times 512 \times 512}$.
   * Trích xuất 5 tầng đặc trưng phân cấp $E_0^{\text{RGB}}, E_1^{\text{RGB}}, E_2^{\text{RGB}}, E_3^{\text{RGB}}, E_4^{\text{RGB}}$ có kích thước lần lượt:
     * $E_0$: $(B, 64, 256, 256)$ (`conv1 + bn1 + relu`)
     * $E_1$: $(B, 64, 128, 128)$ (`maxpool + layer1`, 3 BasicBlocks)
     * $E_2$: $(B, 128, 64, 64)$ (`layer2`, 4 BasicBlocks)
     * $E_3$: $(B, 256, 32, 32)$ (`layer3`, 6 BasicBlocks)
     * $E_4$: $(B, 512, 16, 16)$ (`layer4`, 3 BasicBlocks)
2. **Nhánh Khung xương Hình học Độ cao (`dsm_encoder` — ResNet-34 ImageNet-1K):**
   * Nhận tensor biểu diễn hình học 3 kênh bất biến hướng từ DSM $X_{\text{DSM}} \in \mathbb{R}^{B \times 3 \times 512 \times 512}$ (chi tiết tại Mục 4.1, hoặc hỗ trợ tùy chọn 1 kênh tự động khởi tạo `conv1` bằng trung bình trọng số RGB).
   * Trích xuất 5 tầng đặc trưng hình học đồng kích thước $E_0^{\text{DSM}}, E_1^{\text{DSM}}, E_2^{\text{DSM}}, E_3^{\text{DSM}}, E_4^{\text{DSM}}$.
3. **Khối Hợp nhất Đặc trưng Đa tầng (`SE-Gated Residual Fusion Blocks` tại 5 tầng $i \in \{0..4\}$):**
   * Tại mỗi độ phân giải $i$ với số kênh $C_i \in \{64, 64, 128, 256, 512\}$:
     * **Bước 1 (Ghép & Nén kênh):** Ghép đặc trưng hai nhánh $\text{Concat}(E_i^{\text{RGB}}, E_i^{\text{DSM}}) \in \mathbb{R}^{B \times 2C_i \times H_i \times W_i}$ và đưa qua khối `Conv2d(2*C_i -> C_i, 1x1, bias=False) + BatchNorm2d + ReLU` để thu được đặc trưng giao thoa $\tilde{F}_i \in \mathbb{R}^{B \times C_i \times H_i \times W_i}$.
     * **Bước 2 (Cổng chú ý kênh — Squeeze-and-Excitation Gate):** Tính vector trọng số kênh $g_i = \sigma(\text{MLP}(\text{GAP}(\tilde{F}_i))) \in (0, 1)^{B \times C_i \times 1 \times 1}$.
     * **Bước 3 (Cộng nối tắt neo theo nhánh RGB):**
       $$F_i = E_i^{\text{RGB}} + g_i \odot \tilde{F}_i$$
     * *Ý nghĩa kỹ thuật:* Liên kết tắt $E_i^{\text{RGB}}$ bảo toàn toàn bộ năng lực phân loại quang phổ của nhánh RGB cơ sở, trong khi nhánh bổ sung được điều biến bởi cổng $g_i$ giúp bơm thông tin chênh lệch chiều cao và độ dốc mép vật thể vào đúng các vùng nhạy cảm (*Tree* vs *Low vegetation*, *Building* vs *Impervious*, vùng bóng râm).
4. **Đầu giải mã U-Net đối xứng (`UNetDecoder`):**
   * Giữ nguyên 100% cấu trúc giải mã đối xứng của [`src/model_unet_resnet34_rgb.py`](file:///d:/datn%20cv/src/model_unet_resnet34_rgb.py) để đảm bảo so sánh công bằng:
     * `center`: `ConvBNReLU(512 -> 512)` trên $F_4$ $(16 \times 16)$.
     * `up4`: Nội suy song tuyến tính $\times 2$ + ghép $F_3$ $(256)$ $\rightarrow$ `ConvBNReLU(768 -> 256)` $(32 \times 32)$.
     * `up3`: Nội suy song tuyến tính $\times 2$ + ghép $F_2$ $(128)$ $\rightarrow$ `ConvBNReLU(384 -> 128)` $(64 \times 64)$.
     * `up2`: Nội suy song tuyến tính $\times 2$ + ghép $F_1$ $(64)$ $\rightarrow$ `ConvBNReLU(192 -> 64)` $(128 \times 128)$.
     * `up1`: Nội suy song tuyến tính $\times 2$ + ghép $F_0$ $(64)$ $\rightarrow$ `ConvBNReLU(128 -> 64)` $(256 \times 256)$.
     * `final_conv` & `classifier`: Nội suy song tuyến tính $\times 2$ về đúng độ phân giải điểm ảnh gốc $(512 \times 512)$ $\rightarrow$ `ConvBNReLU(64 -> 32)` $\rightarrow$ `Conv2d(32 -> 6, 1x1)` xuất `logits` $(B, 6, 512, 512)$.

### 2.2. Bảng siêu tham số huấn luyện (Đồng bộ 100% với Mục 2.2 của Hồ sơ Mốc)

| Tham số (Hyperparameter) | Giá trị sử dụng | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ huấn luyện (`EPOCHS`)** | `30` | Đánh giá tập Validation sau mỗi epoch |
| **Batch Size vật lý (`BATCH_SIZE`)** | `8` | $1.152 / 8 = 144\text{ bước/epoch}$ |
| **Bước tích lũy đạo hàm (`GRAD_ACCUM_STEPS`)** | `2` | **Batch Size hiệu dụng (Effective Batch Size) = $8 \times 2 = 16$** |
| **Chế độ dấu phẩy động (AMP)** | `float16` (`FP16`) | `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` |
| **Quản lý phân mảnh VRAM** | `expandable_segments:True` | Cấu hình biến môi trường `PYTORCH_CUDA_ALLOC_CONF` |
| **Bộ tối ưu hóa (`Optimizer`)** | `AdamW` | $\beta_1 = 0.9, \beta_2 = 0.999$, `weight_decay = 0.01` |
| **Learning Rate Khung xương (`BACKBONE_LR`)** | $6 \times 10^{-5}$ (`6e-5`) | Áp dụng cho cả 2 nhánh `rgb_encoder` và `dsm_encoder` |
| **Learning Rate Hợp nhất & Giải mã (`DECODER_LR`)** | $6 \times 10^{-4}$ (`6e-4`) | Gấp $10\times$ khung xương, áp dụng cho `fusion_blocks` ($F_0..F_4$) và `decoder` |
| **Lịch trình tốc độ học (`LR Scheduler`)** | `Warmup + PolyLR` | `Linear Warmup` 2 epochs đầu ($144$ bước optimizer) + `Polynomial Decay` ($\text{power}=1.0$) |

---

## 3. Hàm Mất Mát Kết Hợp (Combined Loss Function)

Giữ nguyên 100% hàm mất mát kết hợp tại Mục 3 của [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md):

$$\mathcal{L}_{\text{total}}(Y, \hat{Y}) = 0.5 \cdot \mathcal{L}_{\text{CE}}(Y, \hat{Y}) + 0.5 \cdot \mathcal{L}_{\text{Dice}}(Y, \hat{Y})$$

* Nhãn bỏ qua: `ignore_index = 255`.
* **Cross-Entropy ($\mathcal{L}_{\text{CE}}$):** Trung bình trên tập điểm ảnh hợp lệ $\Omega = \{i \mid Y_i \neq 255\}$.
* **Multi-class Macro Soft Dice ($\mathcal{L}_{\text{Dice}}$):** Tính tổng giao và hợp trên toàn bộ không gian lô và điểm ảnh **`dims = (0, 2, 3)`** cho từng lớp $c \in \{0..5\}$ với hệ số làm trơn $\epsilon = 1.0$, sau đó lấy trung bình đều trên $C = 6$ lớp.

---

## 4. Chuẩn Hóa Đa Phương Thức & Tăng Cường Dữ Liệu (Multimodal Normalization & Data Augmentation)

### 4.1. Chuẩn hóa Z-Score cho RGB & Chuẩn hóa Cục bộ Bất biến Địa hình cho DSM
1. **Nhánh Quang phổ RGB ($3 \times 512 \times 512$):**
   * Chia cho $255.0$ về $[0, 1]$ và chuẩn hóa theo thống kê ImageNet-1K:
     * `IMAGENET_MEAN` $= (0.485, 0.456, 0.406)$
     * `IMAGENET_STD` $= (0.229, 0.224, 0.225)$
2. **Nhánh Hình học Độ cao DSM ($3 \times 512 \times 512$ — Local Terrain-Invariant Representation):**
   * Do DSM gốc lưu độ cao tuyệt đối so với mực nước biển ($Z_{\text{DSM}} = Z_{\text{DTM}} + Z_{\text{nDSM}}$), nền địa hình giữa các bình đồ Potsdam chênh lệch hàng chục mét. Để mô hình học được **độ cao vật thể và cấu trúc hình học cục bộ** mà không bị phụ thuộc vào độ cao địa hình tuyệt đối của từng khu vực, mỗi mảnh DSM $D \in \mathbb{R}^{512 \times 512}$ được chuyển thành tensor 3 kênh hình học bổ trợ nhau (vừa tận dụng trọn vẹn tầng `conv1` 3 kênh của ResNet-34 ImageNet, vừa **bất biến dấu 100%** khi xoay/lật):
     * **Kênh 0 — Độ cao tương đối cục bộ ước lượng (`Local Relative Height` $D_{\text{rel}}$):**
       Lấy phân vị thấp $p_2 = \text{Percentile}(D, 2\%)$ làm mốc mặt đất cục bộ trong mảnh $25.6\text{ m} \times 25.6\text{ m}$, cắt ngưỡng trần vật lý $\Delta_{\max} = 30.0\text{ m}$ (khử nhiễu spike) và đưa về thang chuẩn:
       $$D_{\text{rel}} = \frac{\text{clip}(D - p_2, 0.0, 30.0)}{10.0} - 1.0$$
       *(Giữ nguyên thứ tự độ cao vật lý thực tế: mặt đường/cỏ $\approx -1.0$, xe hơi $\approx -0.85$, cây cao/tòa nhà $> -0.5$).*
     * **Kênh 1 — Chuẩn hóa Z-Score cục bộ trong mảnh (`Local Patch Z-Score` $D_{\text{z}}$):**
       $$D_{\text{z}} = \text{clip}\left(\frac{D - \mu_D}{\max(\sigma_D, 0.5\text{ m})}, -3.0, 3.0\right)$$
       *(Làm nổi bật tương phản hình học nội bộ của mảnh ngay cả ở vùng có độ chênh cao nhỏ).*
     * **Kênh 2 — Độ lớn Gradient bề mặt (`Surface Slope / Gradient Magnitude` $\|\nabla D\|_2$):**
       Tính đạo hàm không gian theo hai phương $x, y$ bằng toán tử Sobel/sai phân hữu hạn trên đơn vị mét:
       $$G = \text{clip}\left(\sqrt{(\partial_x D)^2 + (\partial_y D)^2}, 0.0, 5.0\right) / 1.0 - 0.5$$
       *(Làm sắc nét biên thẳng đứng của tường tòa nhà, viền xe hơi và tán cây; đặc biệt $\|\nabla D\|_2$ là vô hướng nên không bị đảo dấu khi áp dụng lật ngang, lật dọc hay xoay $90^\circ$).*

### 4.2. Tăng cường dữ liệu đồng bộ (`Synchronized Nadir Augmentation` — Chỉ áp dụng cho tập Train)
* **Thứ tự thực thi:** Tính hoặc nạp mảnh `DSM` đồng bộ với mảnh `RGB` và `Mask`, sau đó áp dụng các phép biến đổi hình học với **cùng một bộ số ngẫu nhiên** cho cả 3 thành phần `(RGB, DSM, Mask)`:
  1. **Lật ngang ngẫu nhiên (`Random Horizontal Flip`):** Xác suất $p = 0.5$, lật đồng thời `RGB`, `DSM` và `Mask`.
  2. **Lật dọc ngẫu nhiên (`Random Vertical Flip`):** Xác suất $p = 0.5$, lật đồng thời `RGB`, `DSM` và `Mask`.
  3. **Xoay góc vuông ngẫu nhiên (`Random 90-Degree Rotation`):** Chọn ngẫu nhiên $k \in \{0, 1, 2, 3\}$ tương ứng góc quay $\theta = k \times 90^\circ \in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$, xoay đồng thời `RGB`, `DSM` và `Mask` (giữ nguyên lưới pixel tuyệt đối).
  4. **Nhiễu quang học bức xạ (`Photometric Color Jitter`):** Với xác suất $p = 0.5$, điều chỉnh ngẫu nhiên **CHỈ trên ảnh RGB** (giữ nguyên tuyệt đối `DSM` và `Mask`):
     * `Brightness factor`: $b \sim \mathcal{U}(0.85, 1.15)$
     * `Contrast factor`: $c \sim \mathcal{U}(0.85, 1.15)$
     * `Saturation factor`: $s \sim \mathcal{U}(0.85, 1.15)$

---

## 5. Thuật Toán Hậu Xử Lý Không Gian & Thể Tích Xác Suất (Volumetric & Spatial Post-Processing)

### 5.1. Khôi phục độ phân giải không gian (`Bilinear Logit Upsampling`)
Mọi phép nâng độ phân giải trong `UNetDecoder` và bước khôi phục từ $256 \times 256$ lên $512 \times 512$ đều dùng nội suy song tuyến tính (`F.interpolate(..., mode="bilinear", align_corners=False)`) trên không gian đặc trưng/`logits` trước khi tính `Softmax`/`argmax`.

### 5.2. Thuật toán Ghép Cuốn Chiếu 14 Bình Đồ Test (`On-Demand Streaming 3D Probability Volume Stitching`) & Đóng Gói Nén
Khi tái tạo mặt nạ dự đoán $\text{Mask}_{\text{RGB+DSM}}$ cho **14 bình đồ lớn $6000 \times 6000$ trên tập Test (`2.016` mảnh)** từ 144 cặp mảnh cắt `(RGB_k, DSM_k)` kích thước $512 \times 512$/bình đồ theo lưới `grid_offsets`:
1. Cấp phát cuốn chiếu bộ đệm $\mathcal{P}_{\text{acc}} \in \mathbb{R}^{6 \times 6000 \times 6000}$ và $\mathcal{W}_{\text{count}} \in \mathbb{R}^{1 \times 6000 \times 6000}$ khi gặp mảnh đầu tiên của `tile_id`.
2. Với mỗi mảnh thứ $k \in \{1..144\}$ tại tọa độ góc trên-trái $(y_0, x_0)$, đưa cặp `(RGB_k, DSM_k)` qua `DualUNetResNet34RGBDSM` để tính xác suất $P_k = \text{Softmax}(\text{logits}_k) \in [0, 1]^{6 \times 512 \times 512}$ và cộng tích lũy:
   $$\mathcal{P}_{\text{acc}}[:, y_0:y_0+512, x_0:x_0+512] \mathrel{+}= P_k, \qquad \mathcal{W}_{\text{count}}[:, y_0:y_0+512, x_0:x_0+512] \mathrel{+}= 1.0$$
3. Ngay khi gom đủ 144 mảnh của bình đồ đó: chuẩn hóa $\bar{\mathcal{P}} = \mathcal{P}_{\text{acc}} / \max(\mathcal{W}_{\text{count}}, 1.0)$, trích xuất $\text{Mask}_{\text{RGB+DSM}} = \arg\max_{c \in \{0..5\}} \bar{\mathcal{P}}(c, y, x)$, lưu ảnh PNG nén (`compress_level=6`), lưu file xác suất `.npz` nén (`np.savez_compressed` nếu bật `--save_prob_volume`) và xóa ngay `del stitch_buffers[tile_id]` để giải phóng RAM ($\le 864\text{ MB}$).

### 5.3. Chỉ Số Đánh Giá Độ Chính Xác Đường Viền (`Boundary IoU - BIoU`) & Cơ Chế Lưu Đa Checkpoint (`Multi-Criteria Checkpointing`)
Đồng bộ 100% với Mục 5.3 của [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md) phục vụ mục tiêu hạ nguồn **Ước lượng thể tích 3D tòa nhà ($V_{\text{Building}} = \sum_{(y,x)\in\widehat{\Omega}_{\text{Building}}} H_{\text{nDSM}}(y,x)\cdot \Delta S$)**:
1. **Boundary IoU ($\text{BIoU}$, bán kính dải biên $d = 5\text{ px} \equiv 25\text{ cm}$ thực địa):**
   - Xác định dải biên nội bộ $B_d(M_c) = (M_c \setminus \text{Erode}_d(M_c)) \cap V$ qua phép co hình thái học `MaxPool2d(k=11)` sau khi đệm lặp biên `F.pad(..., (5, 5, 5, 5), mode="replicate")` để khử biên giả tại 4 cạnh mảnh cắt $512 \times 512$.
   - Báo cáo đầy đủ $\text{BIoU}_{\text{Building}}$ (`building_biou`), $\text{mBIoU}_5$ (`mBIoU_5_foreground_classes`, bỏ *Clutter*) và $\text{mBIoU}_6$ (`mBIoU_all_6_classes`).
2. **Cơ chế bắt dính Đa Checkpoint trong 1 lượt huấn luyện (`Multi-Criteria Checkpointing` — Hỗ trợ `--epochs {30, 50, 100}`):**
   - `checkpoints/best_miou5.pt`: Đạt đỉnh theo **$\text{mIoU}_5$ (5 lớp chính ISPRS)** $\rightarrow$ Đánh giá Test & ghép 14 bình đồ $6000 \times 6000$ tại thư mục gốc `<output_dir>/`.
   - `checkpoints/best_building_iou.pt`: Đạt đỉnh theo **$\text{IoU}_{\text{Building}}$ (lớp Tòa nhà `id = 1`)** $\rightarrow$ Đánh giá Test & ghép 14 bình đồ $6000 \times 6000$ lưu riêng tại `<output_dir>/eval_best_building_iou/`.
   - `checkpoints/best_unet_resnet34_rgb_dsm.pt`: Đạt đỉnh theo **$\text{mIoU}_6$ (cả 6 lớp)** để tương thích ngược, kèm đóng gói `unet_r34_rgb_dsm_eval_results.zip`.

---

## 6. Cấu Trúc Cây Thư Mục Trên Server (`/home/work2/datct`) & Lộ Trình Triển Khai Code

Hệ thống được thiết kế khớp 100% với cây thư mục hiện tại trên server `/home/work2/datct`:

```text
/home/work2/datct/
├── configs/
│   └── potsdam_12tiles_split.json             # (Sẵn có) Cấu hình 12 bình đồ & grid_offsets
├── datasets/
│   ├── Potsdam/
│   │   ├── Images/                            # (Sẵn có) top_potsdam_<tile_id>_RGB.tif
│   │   └── Labels/                            # (Sẵn có) top_potsdam_<tile_id>_label.tif
│   └── potsdam_dataset/
│       └── potsdam/
│           └── rasters/                       # (Sẵn có) Chứa dsm/ và {train,val,test}/dsm/dsm_potsdam_<RR>_<CC>.tif
├── data/
│   └── potsdam_512/
│       ├── train/
│       │   ├── images/                        # (Sẵn có - 1.152 mảnh .jpg)
│       │   ├── masks/                         # (Sẵn có - 1.152 mảnh .png)
│       │   └── dsm/                           # [TỰ ĐỘNG TẠO - 1.152 mảnh .npy float32]
│       ├── val/
│       │   ├── images/                        # (Sẵn có - 288 mảnh .jpg)
│       │   ├── masks/                         # (Sẵn có - 288 mảnh .png)
│       │   └── dsm/                           # [TỰ ĐỘNG TẠO - 288 mảnh .npy float32]
│       └── test/
│           ├── images/                        # (Sẵn có - 288 mảnh .jpg)
│           ├── masks/                         # (Sẵn có - 288 mảnh .png)
│           └── dsm/                           # [TỰ ĐỘNG TẠO - 288 mảnh .npy float32]
├── scripts/
│   ├── prepare_potsdam_cache_server.py        # (Sẵn có) Cắt bộ đệm RGB + Mask
│   └── prepare_potsdam_dsm_cache.py           # [MỚI] Tự động tìm dsm_potsdam_<RR>_<CC>.tif trong datasets/potsdam_dataset/potsdam/rasters, xử lý nodata và cắt 1.728 mảnh dsm/*.npy
├── src/
│   ├── dataset.py                             # (Sẵn có) Dataset nhánh chỉ RGB
│   ├── dataset_rgb_dsm.py                     # [MỚI] PotsdamRGBDSMDataset: nạp cặp (RGB, DSM, Mask), chuẩn hóa DSM cục bộ 3 kênh [RelHeight, LocalZ, ||∇D||] & Nadir Augmentation đồng bộ
│   ├── model_unet_resnet34_rgb.py             # (Sẵn có) Model U-Net ResNet-34 đơn nhánh RGB & CombinedCELossAndDiceLoss
│   ├── model_unet_resnet34_rgb_dsm.py         # [MỚI] DualUNetResNet34RGBDSM: 2 nhánh Encoder ResNet-34 + 5 khối SE-Gated Residual Fusion (E0..E4) + UNetDecoder đối xứng
│   └── inference_mask_rgb.py                  # (Sẵn có) SegmentationMetricsAccumulator (IoU, F1, mIoU 5 lớp ISPRS & 6 lớp, OA)
├── train_unet_resnet34_rgb.py                 # (Sẵn có) Script huấn luyện nhánh RGB
├── train_unet_resnet34_rgb_dsm.py             # [MỚI] Script huấn luyện 30 epochs, đánh giá Val/Test, ghép bình đồ 6000x6000 và tự động đối sánh với experiments/unet_r34_rgb_baseline
└── experiments/
    ├── unet_r34_rgb_baseline/                 # (Sẵn có) Kết quả nhánh U-Net ResNet-34 chỉ RGB
    └── unet_r34_rgb_dsm/                      # [MỚI] Lưu toàn bộ kết quả nhánh U-Net ResNet-34 (RGB + DSM)
        ├── checkpoints/
        │   ├── best_unet_resnet34_rgb_dsm.pt  # Checkpoint đạt đỉnh Val mIoU
        │   └── last_checkpoint.pt             # Hỗ trợ Resume tự động nếu ngắt kết nối
        ├── training_curves_unet_r34_rgb_dsm.png
        ├── test_metrics_unet_r34_rgb_dsm.json
        └── Mask_RGB_DSM_Outputs/
            ├── class_id_masks/                # 288 mặt nạ 1 kênh (0..5) trên tập Test
            ├── color_rgb_masks/               # 288 mặt nạ màu trực quan
            ├── visual_comparisons/            # Panel 4 cột: Ảnh RGB | Bản đồ DSM | Ground Truth | Dự đoán RGB+DSM
            └── stitched_6000x6000/            # Bình đồ 6000x6000 hoàn chỉnh cho tile 3_14 và 5_14
```

### Các bước triển khai thực thi (Execution Steps)
1. **Bước 1 (`scripts/prepare_potsdam_dsm_cache.py`):** Viết trình cắt dữ liệu DSM đồng bộ với 1.728 mảnh RGB sẵn có trong `data/potsdam_512/{train,val,test}/dsm/`. Hỗ trợ tự động đọc từ thư mục chứa DSM (`--dsm_dir`, hỗ trợ cả định dạng tên `dsm_potsdam_02_11.tif` của `1_DSM.zip` lẫn `2_11.tif` trong `potsdam_dataset`), kiểm tra kích thước $6000 \times 6000$, xử lý `NaN/nodata` và xuất `.npy` `float32`.
2. **Bước 2 (`src/dataset_rgb_dsm.py`):** Xây dựng `PotsdamRGBDSMDataset` và `build_rgb_dsm_dataloaders` thực hiện biến đổi hình học đồng bộ `(RGB, DSM, Mask)`, biến đổi màu sắc riêng cho `RGB`, và chuẩn hóa DSM cục bộ thành 3 kênh hình học `[Local Relative Height, Local Z-Score, Gradient Magnitude]`.
3. **Bước 3 (`src/model_unet_resnet34_rgb_dsm.py`):** Xây dựng kiến trúc `DualUNetResNet34RGBDSM` với 2 nhánh Encoder `ResNet-34` (ImageNet-1K), 5 khối hợp nhất `SEGatedResidualFusion` tại $E_0..E_4$, và `UNetDecoder` đối xứng; tái sử dụng `CombinedCELossAndDiceLoss` từ [`src/model_unet_resnet34_rgb.py`](file:///d:/datn%20cv/src/model_unet_resnet34_rgb.py).
4. **Bước 4 (`train_unet_resnet34_rgb_dsm.py`):** Viết script huấn luyện 30 epochs với cấu hình siêu tham số khớp 100% Mục 2.2 (`seed=42`, `BS=8`, `grad_accum=2`, `FP16`, `AdamW wd=0.01`, `backbone_lr=6e-5`, `decoder_lr=6e-4`, `Warmup 2 epochs + PolyLR`), kèm quy trình suy luận ghép bình đồ $6000 \times 6000$ bằng `3D Probability Volume Blending` và bảng đối sánh trực tiếp từng lớp (đặc biệt là *Low vegetation*, *Tree*, *Building*) với mốc trong [`MOC_THUC_NGHIEM_BASELINE_RGB.md`](file:///d:/datn%20cv/MOC_THUC_NGHIEM_BASELINE_RGB.md).
