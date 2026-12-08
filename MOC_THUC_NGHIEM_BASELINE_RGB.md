# HỒ SƠ MỐC THỰC NGHIỆM CƠ SỞ (BASELINE MILESTONE REFERENCE)
**Tên nhánh thực nghiệm:** Nhánh Cơ Sở (Baseline — Chỉ RGB) với Khung Xương SegFormer MiT-B2  
**Bộ dữ liệu:** ISPRS 2D Semantic Labeling Benchmark – Potsdam (Chuẩn hóa mở rộng lên 38 bình đồ: 18 Train / 6 Val / 14 Test)  
**Trạng thái:** Đã hoàn tất huấn luyện & Kiểm thử định lượng trên tập Test  

> **Mục tiêu cốt lõi của Đồ án (Downstream Core Objective):**  
> Ước lượng và đánh giá **thể tích 3D của các tòa nhà (3D Building Volume Estimation)** qua các phương pháp kết hợp phân đoạn ngữ nghĩa ảnh trực giao ($\text{RGB}$, $\text{RGB+DSM}$, $\text{RGB+nDSM}$) và mô hình độ cao số ($\text{DSM} / \text{DTM} / \text{nDSM}$):
> $$V_{\text{Building}} = \sum_{(y, x) \in \widehat{\Omega}_{\text{Building}}} H_{\text{nDSM}}(y, x) \cdot \Delta S, \qquad \Delta S = \text{GSD}^2 = 0.05 \times 0.05 = 0.0025\text{ m}^2/\text{pixel}$$
> Do đó, bên cạnh các chỉ số chuẩn quốc tế **$\text{mIoU}_5$ & $\text{mBIoU}_5$ (5 lớp chính ISPRS, bỏ *Clutter*)**, các thực nghiệm tập trung phân tích sâu độ chính xác diện tích và đường viền của **lớp Tòa nhà (`class_id = 1: Building` — $\text{IoU}_{\text{Building}}, \text{BIoU}_{\text{Building}}, \text{F1}_{\text{Building}}, \text{Precision}_{\text{Building}}, \text{Recall}_{\text{Building}}$)** cũng như khả năng phân tách ranh giới giữa **Tòa nhà (*Building*)** với **Cây cao (*Tree*)** và **Bề mặt không thấm (*Impervious surfaces*)** để chống rò rỉ hoặc hao hụt thể tích 3D.

---

## 1. Tập Dữ Liệu & Quy Trình Cắt Mảnh (Dataset & Patch Tiling)

### 1.1. Thông số kỹ thuật dữ liệu gốc
- **Nguồn dữ liệu:** ISPRS Potsdam (True Orthophoto – TOP & Pixel-level Ground Truth Masks).
- **Không gian đầu vào:** Ảnh trực giao 3 kênh quang phổ nhìn thấy $(\text{"R"}, \text{"G"}, \text{"B"})$, kiểu dữ liệu `uint8` ($[0, 255]$).
- **Độ phân giải mặt đất (GSD):** $\mathbf{5\text{ cm/pixel}}$ ($0.05\text{ m/pixel}$).
- **Kích thước bình đồ gốc:** $6000 \times 6000\text{ pixels}$ (tương ứng diện tích thực tế $300\text{ m} \times 300\text{ m}$ mỗi bình đồ).
- **Bình đồ bị loại bỏ khi kiểm định:** Tấm `4_12` (do nhãn gốc bị lệch giá trị mã màu nén `[5, 5, 218]` thay vì `[0, 0, 255]`).

### 1.2. Phân chia 38 bình đồ theo khối không gian chuẩn quốc tế ISPRS (`18 Train / 6 Val / 14 Test`)
Cấu hình đầy đủ 38 bình đồ được lưu tại [`configs/potsdam_38tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_38tiles_split.json) (đồng thời lưu giữ bản 12 bình đồ tại [`configs/potsdam_12tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_12tiles_split.json)) để dùng chung cho tất cả các nhánh tiếp theo của đồ án (bao gồm cả nhánh DSM/nDSM):

| Tập dữ liệu | Số bình đồ | Danh sách mã bình đồ (`tile_id`) | Số mảnh $512 \times 512$ ($12 \times 12$/tấm) | Tổng điểm ảnh | Phân bố 6 lớp (`Imp / Bld / LowV / Tree / Car / Clut`) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Train** | **18** | `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11` | **2.592** | $679.48\text{ M}$ | `26.88% / 25.00% / 24.67% / 15.89% / 1.54% / 6.01%` |
| **Validation** | **6** | `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` | **864** | $226.49\text{ M}$ | `33.17% / 31.88% / 20.14% / 10.83% / 2.14% / 1.84%` |
| **Test** | **14** | `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13` | **2.016** | $528.48\text{ M}$ | `31.47% / 23.92% / 21.01% / 17.04% / 1.97% / 4.59%` |
| **Tổng cộng** | **38** | *(Tự động đồng bộ với `rasters/{train,val,test}` của DSM2DTM trên Server)* | **5.472** | **$1.434,45\text{ M}$** | Toàn bộ 38 bình đồ ISPRS Potsdam |

*(Ghi chú: Tấm `4_12` có mã màu nén `[5, 5, 218]` được giải mã chuẩn xác 100% nhờ phép phân ngưỡng bit `> 128` trong hàm `rgb_to_mask_id`).*

### 1.3. Thuật toán cắt lưới (Grid Tiling) & Mã hóa nhãn 3-bit
- **Kích thước mảnh cắt (Patch Size):** $H \times W = 512 \times 512\text{ pixels}$ ($25.6\text{ m} \times 25.6\text{ m}$).
- **Lưới tọa độ góc trên-trái (`grid_offsets`):** Chia mỗi bình đồ $6000 \times 6000$ thành lưới $12 \times 12 = \mathbf{144\text{ mảnh}}$:
  $$x_i, y_j \in \{0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488\}$$
  - Bước nhảy tiêu chuẩn: $\text{stride} = 500\text{ px}$ (độ chồng lấn biên $\text{overlap} = 12\text{ px}$).
  - Bước nhảy biên cuối: Từ $5000 \rightarrow 5488$ (chồng lấn $24\text{ px}$), đảm bảo phủ kín $100\%$ diện tích $6000 \times 6000$ mà không cần độn viền đen (`zero-padding`).
- **Quy tắc chuyển đổi nhãn RGB sang chỉ số lớp 1 kênh (`rgb_to_mask_id`):**
  - Nhị phân hóa từng kênh màu theo ngưỡng $128$ để chống nhiễu nén:
    $$\text{bit\_code} = \mathbb{I}(R > 128) \cdot 4 + \mathbb{I}(G > 128) \cdot 2 + \mathbb{I}(B > 128)$$
  - Bảng ánh xạ 6 lớp và phân bố tỷ lệ điểm ảnh thực tế:

| Mã lớp (`id`) | Tên lớp (ISPRS) | Tên tiếng Việt | Màu RGB gốc | Mã 3-bit | Tỷ lệ Train (18 tấm) | Tỷ lệ Val (6 tấm) | Tỷ lệ Test (14 tấm) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`0`** | *Impervious surfaces* | Đường / Bề mặt không thấm | `(255, 255, 255)` | `7` (`111`) | 26.88% | 33.17% | 31.47% |
| **`1`** | *Building* | Tòa nhà | `(0, 0, 255)` | `1` (`001`) | 25.00% | 31.88% | 23.92% |
| **`2`** | *Low vegetation* | Thảm thực vật thấp | `(0, 255, 255)` | `3` (`011`) | 24.67% | 20.14% | 21.01% |
| **`3`** | *Tree* | Cây cao | `(0, 255, 0)` | `2` (`010`) | 15.89% | 10.83% | 17.04% |
| **`4`** | *Car* | Xe hơi | `(255, 255, 0)` | `6` (`110`) | 1.54% | 2.14% | 1.97% |
| **`5`** | *Clutter/background* | Nền / Vật thể khác | `(255, 0, 0)` | `4` (`100`) | 6.01% | 1.84% | 4.59% |

- **Định dạng lưu trữ trong [`potsdam_rgb_12tiles_512.zip`](file:///d:/datn%20cv/potsdam_rgb_12tiles_512.zip) (`216.12 MB`):**
  - Ảnh RGB: `.jpg` (`quality=96, subsampling=0`, 3 kênh `RGB`).
  - Mặt nạ nhãn: `.png` (`mode="L"`, 1 kênh `uint8` không suy hao, giá trị $\in \{0..5\}$, `ignore_index = 255`).

---

## 2. Kiến Trúc Mô Hình & Siêu Tham Số Huấn Luyện (Hyperparameters)

### 2.1. Thông số kiến trúc đơn nhánh SegFormer MiT-B2 (`SegFormerRGBBaseline`)
- **Checkpoint khởi tạo:** `nvidia/mit-b2` (tiền huấn luyện trên ImageNet-1K).
- **Tổng số tham số:** $27.35\text{M}$ tham số (100% trainable).
- **Cấu trúc 4 tầng Hierarchical Transformer Encoder (MiT-B2):**
  - Tầng $F_1$: Kích thước $(B, 64, \frac{H}{4}, \frac{W}{4}) = (B, 64, 128, 128)$, `patch_size=7, stride=4, depth=3, heads=1, sr_ratio=8`.
  - Tầng $F_2$: Kích thước $(B, 128, \frac{H}{8}, \frac{W}{8}) = (B, 128, 64, 64)$, `patch_size=3, stride=2, depth=4, heads=2, sr_ratio=4`.
  - Tầng $F_3$: Kích thước $(B, 320, \frac{H}{16}, \frac{W}{16}) = (B, 320, 32, 32)$, `patch_size=3, stride=2, depth=6, heads=5, sr_ratio=2`.
  - Tầng $F_4$: Kích thước $(B, 512, \frac{H}{32}, \frac{W}{32}) = (B, 512, 16, 16)$, `patch_size=3, stride=2, depth=3, heads=8, sr_ratio=1`.
- **Đầu giải mã All-MLP Decoder (`SegformerDecodeHead`):**
  - Chiếu tuyến tính cả 4 tầng đặc trưng về số kênh ẩn `decoder_hidden_size = 768`, nội suy về độ phân giải $128 \times 128$, ghép nối thành tensor $(B, 3072, 128, 128)$ qua tầng `linear_fuse` (`Conv2d(3072 -> 768, 1x1) + BatchNorm2d + ReLU`) và tầng phân loại `classifier` (`Conv2d(768 -> 6, 1x1)`).
- **Tầng nội suy đầu ra:** Nội suy song tuyến tính (`F.interpolate(..., size=(512, 512), mode="bilinear", align_corners=False)`) để khôi phục từ $(B, 6, 128, 128)$ về đúng không gian điểm ảnh gốc $(B, 6, 512, 512)$.

### 2.2. Bảng siêu tham số huấn luyện trên GPU NVIDIA Tesla T4 (15GB VRAM)

| Tham số (Hyperparameter) | Giá trị sử dụng | Ghi chú kỹ thuật |
| :--- | :--- | :--- |
| **Seed ngẫu nhiên (`seed`)** | `42` | Cố định cho `random`, `numpy`, `torch`, `torch.cuda` |
| **Số chu kỳ huấn luyện (`EPOCHS`)** | `30` | Đạt đỉnh Validation tại **Epoch 19** |
| **Batch Size vật lý (`BATCH_SIZE`)** | `8` | $1.152 / 8 = 144\text{ bước/epoch}$ (tránh tràn 3.0 GiB ở tầng `linear_fuse`) |
| **Bước tích lũy đạo hàm (`GRAD_ACCUM_STEPS`)** | `2` | **Batch Size hiệu dụng (Effective Batch Size) = $8 \times 2 = 16$** |
| **Chế độ dấu phẩy động (AMP)** | `float16` (`FP16`) | `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` |
| **Quản lý phân mảnh VRAM** | `expandable_segments:True` | Cấu hình biến môi trường `PYTORCH_CUDA_ALLOC_CONF` |
| **Bộ tối ưu hóa (`Optimizer`)** | `AdamW` | $\beta_1 = 0.9, \beta_2 = 0.999$, `weight_decay = 0.01` |
| **Learning Rate Khung xương (`BACKBONE_LR`)** | $6 \times 10^{-5}$ (`6e-5`) | Áp dụng cho toàn bộ tham số `segformer.encoder` |
| **Learning Rate Đầu giải mã (`DECODER_LR`)** | $6 \times 10^{-4}$ (`6e-4`) | Gấp $10\times$ khung xương, áp dụng cho `decode_head` mới khởi tạo |
| **Lịch trình tốc độ học (`LR Scheduler`)** | `Warmup + PolyLR` | `Linear Warmup` 2 epochs đầu ($144$ bước optimizer) + `Polynomial Decay` ($\text{power}=1.0$) |

---

## 3. Hàm Mất Mát Kết Hợp (Combined Loss Function)

Để xử lý mất cân bằng lớp nghiêm trọng (đặc biệt là lớp *Car* chỉ chiếm $1.39\%$ diện tích), mô hình sử dụng hàm mất mát hỗn hợp kết hợp giữa **Cross-Entropy Loss ($\mathcal{L}_{\text{CE}}$)** và **Macro Soft Dice Loss ($\mathcal{L}_{\text{Dice}}$)**:

$$\mathcal{L}_{\text{total}}(Y, \hat{Y}) = w_{\text{CE}} \cdot \mathcal{L}_{\text{CE}}(Y, \hat{Y}) + w_{\text{Dice}} \cdot \mathcal{L}_{\text{Dice}}(Y, \hat{Y})$$

Trong đó:
- Trọng số thành phần: $w_{\text{CE}} = 0.5$, $w_{\text{Dice}} = 0.5$, nhãn bỏ qua `ignore_index = 255`.
- **Thành phần Cross-Entropy ($\mathcal{L}_{\text{CE}}$):**
  $$\mathcal{L}_{\text{CE}} = -\frac{1}{|\Omega|} \sum_{i \in \Omega} \sum_{c=0}^{C-1} y_{i,c} \log(p_{i,c})$$
  với $\Omega = \{i \mid Y_i \neq 255\}$ là tập điểm ảnh hợp lệ và $p_{i,c} = \frac{\exp(\text{logit}_{i,c})}{\sum_{k=0}^{C-1}\exp(\text{logit}_{i,k})}$.
- **Thành phần Multi-class Macro Soft Dice ($\mathcal{L}_{\text{Dice}}$):**
  Tính tổng giao và hợp trên toàn bộ không gian lô và điểm ảnh $(B, H, W)$ (`dims = (0, 2, 3)`) cho từng lớp $c \in \{0..5\}$, sau đó lấy trung bình đều trên $C = 6$ lớp với hệ số làm trơn $\epsilon = 1.0$:
  $$\mathcal{L}_{\text{Dice}} = 1 - \frac{1}{C} \sum_{c=0}^{C-1} \frac{2 \sum_{b,h,w} p_{b,c,h,w}\, y_{b,c,h,w} + \epsilon}{\sum_{b,h,w} p_{b,c,h,w} + \sum_{b,h,w} y_{b,c,h,w} + \epsilon}$$

---

## 4. Chuẩn Hóa & Tăng Cường Dữ Liệu (Normalization & Data Augmentation)

### 4.1. Chuẩn hóa Z-Score không gian điểm ảnh RGB
Mọi mảnh ảnh $I \in [0, 255]^{3 \times 512 \times 512}$ (cả Train, Val, Test) đều được chia cho $255.0$ về $[0, 1]$ và chuẩn hóa theo thống kê ImageNet-1K của backbone `nvidia/mit-b2`:
- **`IMAGENET_MEAN`**: $\mu = (0.485, 0.456, 0.406)$ cho 3 kênh $(R, G, B)$.
- **`IMAGENET_STD`**: $\sigma = (0.229, 0.224, 0.225)$ cho 3 kênh $(R, G, B)$.

### 4.2. Tăng cường dữ liệu ảnh trực giao nhìn từ đỉnh (Nadir Augmentation — Chỉ áp dụng cho tập Train)
1. **Lật ngang ngẫu nhiên (`Random Horizontal Flip`):** Xác suất $p = 0.5$, áp dụng đồng thời lên ảnh RGB và mặt nạ nhãn.
2. **Lật dọc ngẫu nhiên (`Random Vertical Flip`):** Xác suất $p = 0.5$, áp dụng đồng thời lên ảnh RGB và mặt nạ nhãn.
3. **Xoay góc vuông ngẫu nhiên (`Random 90-Degree Rotation`):** Chọn ngẫu nhiên $k \in \{0, 1, 2, 3\}$ tương ứng góc quay $\theta = k \times 90^\circ \in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ cho cả ảnh và nhãn (giữ nguyên lưới pixel tuyệt đối, không làm biến dạng nhãn).
4. **Nhiễu quang học bức xạ (`Photometric Color Jitter`):** Với xác suất $p = 0.5$, điều chỉnh ngẫu nhiên chỉ trên ảnh RGB (giữ nguyên nhãn):
   - Độ sáng (`Brightness factor`): $b \sim \mathcal{U}(0.85, 1.15)$
   - Độ tương phản (`Contrast factor`): $c \sim \mathcal{U}(0.85, 1.15)$
   - Độ bão hòa màu (`Saturation factor`): $s \sim \mathcal{U}(0.85, 1.15)$

---

## 5. Thuật Toán Hậu Xử Lý Không Gian & Thể Tích Xác Suất (Volumetric & Spatial Post-Processing)

### 5.1. Khôi phục độ phân giải không gian từ đầu giải mã (`Bilinear Logit Upsampling`)
Do đầu giải mã All-MLP xuất đặc trưng hợp nhất ở độ phân giải $\frac{H}{4} \times \frac{W}{4} = 128 \times 128$, mô hình thực hiện nội suy song tuyến tính trực tiếp trên không gian `logits` 3 chiều $(C \times H \times W)$ trước khi lấy `softmax`/`argmax` để biên phân đoạn mịn và không bị răng cưa khối $4 \times 4$.

### 5.2. Thuật toán Tích lũy Thể tích Xác suất 3D & Ghép mảnh Bình đồ (`3D Probability Volume Blending & Stitching`)
Khi tái tạo mặt nạ $\text{Mask}_{\text{RGB}}$ cho toàn bộ bình đồ lớn $6000 \times 6000$ từ 144 mảnh cắt $512 \times 512$ có chồng lấn biên ($12\text{ px}$ và $24\text{ px}$), để triệt tiêu hoàn toàn vết cắt biên (seam/boundary artifacts), thuật toán hậu xử lý thực hiện trên **không gian thể tích xác suất 3D** $(C \times H_{\text{full}} \times W_{\text{full}}) = (6 \times 6000 \times 6000)$:
1. Khởi tạo tensor tích lũy xác suất $\mathcal{P}_{\text{acc}} \in \mathbb{R}^{6 \times 6000 \times 6000}$ bằng $0$ và ma trận đếm số lần chồng lấn $\mathcal{W}_{\text{count}} \in \mathbb{R}^{1 \times 6000 \times 6000}$ bằng $0$.
2. Với mỗi mảnh dự đoán thứ $k$ tại tọa độ góc trên-trái $(y_0, x_0)$, tính thể tích xác suất Softmax $P_k = \text{Softmax}(\text{logits}_k) \in [0, 1]^{6 \times 512 \times 512}$ và cộng tích lũy vào vùng tương ứng:
   $$\mathcal{P}_{\text{acc}}[:, y_0:y_0+512, x_0:x_0+512] \mathrel{+}= P_k$$
   $$\mathcal{W}_{\text{count}}[:, y_0:y_0+512, x_0:x_0+512] \mathrel{+}= 1.0$$
3. Chuẩn hóa thể tích xác suất trung bình trên toàn bình đồ:
   $$\bar{\mathcal{P}}(c, y, x) = \frac{\mathcal{P}_{\text{acc}}(c, y, x)}{\max(\mathcal{W}_{\text{count}}(1, y, x), 1.0)}$$
4. Trích xuất mặt nạ phân đoạn cuối cùng:
   $$\text{Mask}_{\text{RGB}}(y, x) = \arg\max_{c \in \{0..5\}} \bar{\mathcal{P}}(c, y, x)$$

*(Thể tích xác suất $\bar{\mathcal{P}} \in [0, 1]^{6 \times H \times W}$ này cũng chính là đầu ra trung gian để hợp nhất xác suất — Late/Score Fusion — hoặc hậu xử lý hình học 3D với nhánh độ cao `nDSM` ở bước tiếp theo).*

### 5.3. Chỉ Số Đánh Giá Độ Chính Xác Đường Viền (`Boundary IoU - BIoU`) & Cơ Chế Lưu Đa Checkpoint

Do phần lớn sai số khi tích phân thể tích 3D tòa nhà ($\Delta V_{\text{Building}}$) phát sinh tại vùng ranh giới mép tường (nơi chiều cao $H_{\text{nDSM}}$ thay đổi đột ngột từ $0\text{ m}$ lên $10 - 20\text{ m}$ hoặc tiếp giáp tán cây cao *Tree*), bộ đánh giá [`src/inference_mask_rgb.py`](file:///d:/datn%20cv/src/inference_mask_rgb.py) tích hợp chỉ số **Boundary IoU ($\text{BIoU}$, Cheng et al., CVPR 2021)** bên cạnh $\text{IoU}$ diện tích truyền thống:

1. **Công thức toán học của $\text{BIoU}$ với bán kính dải biên $d = 5\text{ pixels}$ ($\equiv 25\text{ cm}$ thực địa):**
   - Với mặt nạ nhị phân Ground Truth $G_c \in \{0, 1\}^{H \times W}$ và Dự đoán $P_c \in \{0, 1\}^{H \times W}$ của lớp $c \in \{0..5\}$, dải biên nội bộ độ dày $d$ pixels tính từ đường viền vật thể được xác định qua phép co hình thái học ($\text{Erode}_d$ với nhân $(2d+1) \times (2d+1) = 11 \times 11$):
     $$B_d(M_c) = \big(M_c \setminus \text{Erode}_d(M_c)\big) \cap V, \qquad V = \{(y, x) \mid Y(y, x) \neq 255\}$$
   - **Khử biên giả tại 4 cạnh khung ảnh $512 \times 512$ (`Replicate Edge Padding`):** Trước khi thực hiện phép co $\text{Erode}_d(M_c) = -\text{MaxPool2d}(-M_c, k=2d+1)$, mặt nạ được đệm lặp biên `F.pad(..., (d, d, d, d), mode="replicate")` để các tòa nhà bị cắt ngang ở rìa mảnh không sinh ra đường biên nhân tạo dọc theo cạnh mảnh cắt.
   - **Tích lũy toàn cục trên toàn tập Validation (864 mảnh) & Test (2.016 mảnh):**
     $$\text{BIoU}_c = \frac{\sum_{i=1}^{N} \big| B_d(G_c^{(i)}) \cap B_d(P_c^{(i)}) \big|}{\sum_{i=1}^{N} \big| B_d(G_c^{(i)}) \cup B_d(P_c^{(i)}) \big|}$$
   - Các chỉ số xuất ra:
     - **$\text{BIoU}_{\text{Building}}$ (`building_biou`):** Độ chính xác đường viền mép mái nhà (lớp `id = 1`).
     - **$\text{mBIoU}_5$ (`mBIoU_5_foreground_classes`):** Trung bình Boundary IoU của 5 lớp chính chuẩn ISPRS (bỏ *Clutter*).
     - **$\text{mBIoU}_6$ (`mBIoU_all_6_classes`):** Trung bình Boundary IoU của cả 6 lớp.

2. **Cơ chế bắt dính Đa Checkpoint trong 1 lượt huấn luyện (`Multi-Criteria Checkpointing`):**
   Trong mỗi chu kỳ huấn luyện (30 / 50 / 100 Epochs), hệ thống tự động theo dõi và lưu độc lập 3 bộ trọng số tối ưu:
   - `checkpoints/best_miou5.pt`: Đạt đỉnh theo **$\text{mIoU}_5$ (5 lớp chính chuẩn bài báo ISPRS, bỏ *Clutter*)** $\rightarrow$ Đánh giá Test lưu tại thư mục gốc `<output_dir>/`.
   - `checkpoints/best_building_iou.pt`: Đạt đỉnh theo **$\text{IoU}_{\text{Building}}$ (lớp Tòa nhà `id = 1`)** $\rightarrow$ Đánh giá Test & ghép 14 bình đồ $6000 \times 6000$ lưu riêng tại `<output_dir>/eval_best_building_iou/` để phục vụ trực tiếp bài toán tính thể tích 3D công trình.
   - `checkpoints/best_unet_resnet34_rgb_dsm.pt`: Đạt đỉnh theo **$\text{mIoU}_6$ (cả 6 lớp)** để tương thích ngược với các thực nghiệm trước.

---

## 6. Mốc Kết Quả Thực Nghiệm Cơ Sở (Baseline Quantitative Milestone)

Kết quả đạt được từ checkpoint tốt nhất (**Epoch 19**, `best_segformer_mit_b2_rgb.pt`) dùng làm **cột mốc chuẩn (Baseline)** để đối sánh với các nhánh cải tiến tiếp theo trong đồ án:

### 6.1. Điểm tổng hợp trên tập Validation và tập Test
- **Tập Validation (288 mảnh — Bình đồ `3_13`, `6_9`):**
  - $\text{mIoU}$ (5 lớp chính chuẩn ISPRS): **`80.18%`** (Đỉnh cao nhất đạt `80.46%` ở Epoch 22)
  - $\text{mIoU}$ (Tất cả 6 lớp): **`75.68%`**
  - $\text{Mean F1-Score}$ (6 lớp): **`85.62%`**
  - $\text{Overall Pixel Accuracy (OA)}$: **`87.95%`**
- **Tập Test độc lập (288 mảnh — Bình đồ `3_14`, `5_14`):**
  - $\text{mIoU}$ (5 lớp chính chuẩn ISPRS): **`79.89%`**
  - $\text{mIoU}$ (Tất cả 6 lớp): **`72.51%`**
  - $\text{Mean F1-Score}$ (5 lớp chính chuẩn ISPRS): **`88.70%`**
  - $\text{Mean F1-Score}$ (Tất cả 6 lớp): **`82.67%`**
  - $\text{Overall Pixel Accuracy (OA)}$: **`87.11%`**

### 6.2. Bảng điểm chi tiết từng lớp trên tập Test (Mốc tham chiếu Baseline RGB)

| Mã lớp | Tên lớp (ISPRS Potsdam) | Tên tiếng Việt | IoU (%) | F1 / Dice (%) | Ghi chú đặc tính làm mốc so sánh với nhánh nDSM |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **`0`** | *Impervious surfaces* | Đường / Bề mặt không thấm | **79.06%** | **88.31%** | Nhạy cảm nhẹ tại vùng bóng đổ của tòa nhà/cây |
| **`1`** | *Building* | Tòa nhà | **90.69%** | **95.12%** | Rất cao nhờ Self-Attention nắm bắt ngữ cảnh mái nhà |
| **`2`** | *Low vegetation* | Thảm thực vật thấp | **73.24%** | **84.55%** | **Cần cải thiện bằng nDSM** (dễ nhầm màu xanh với *Tree*) |
| **`3`** | *Tree* | Cây cao | **75.53%** | **86.06%** | **Cần cải thiện bằng nDSM** (thiếu chiều cao để tách khỏi cỏ) |
| **`4`** | *Car* | Xe hơi | **80.92%** | **89.45%** | Cao vượt trội nhờ kết hợp hàm mất mát $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{Dice}}$ |
| **`5`** | *Clutter/background* | Nền / Vật thể khác | **35.63%** | **52.54%** | Lớp hỗn tạp, thiếu thông tin hình học độ cao |
| — | **Trung bình 5 lớp chính** | *(Chuẩn đánh giá ISPRS)* | **79.89%** | **88.70%** | **Mốc Baseline chính** |
| — | **Trung bình cả 6 lớp** | *(Tính cả Clutter)* | **72.51%** | **82.67%** | **Mốc Baseline toàn cục** |
