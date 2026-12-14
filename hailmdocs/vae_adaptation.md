# VAE Adaptation for Single-Channel Elevation Data

Tài liệu này mô tả chi tiết phương pháp, cấu hình huấn luyện và quy trình đánh giá đối với mô hình Variational Autoencoder (VAE) được tùy biến kênh và tích hợp LoRA để xử lý dữ liệu cao độ đơn kênh (DSM/DTM).

---

## 1. Biến đổi cấu trúc kênh (Channel Modification)
Mô hình VAE mặc định trong Stable Diffusion 1.5 (`runwayml/stable-diffusion-v1-5`) được thiết kế cho dữ liệu ảnh RGB 3 kênh. Để tương thích với dữ liệu bản đồ cao độ đơn kênh (1-channel elevation maps), cấu trúc lớp đầu tiên của Encoder và lớp cuối cùng của Decoder được tùy biến như sau:
* **Encoder (`conv_in`):** Số kênh đầu vào thay đổi từ $3 \rightarrow 1$. Trọng số (weights) của kênh đơn này được khởi tạo bằng cách lấy trung bình cộng trọng số của 3 kênh gốc ($\text{mean}(dim=1)$). Trọng số bias được giữ nguyên.
* **Decoder (`conv_out`):** Số kênh đầu ra thay đổi từ $3 \rightarrow 1$. Trọng số của kênh đầu ra được khởi tạo bằng cách lấy trung bình cộng trọng số đầu ra của 3 kênh gốc ($\text{mean}(dim=0)$). Giá trị bias được tính bằng trung bình cộng bias của 3 kênh cũ.
* **Cấu hình mô hình:** Tham số `in_channels` và `out_channels` trong config của VAE được cập nhật chính thức thành `1`.

Xem mã nguồn chi tiết tại [vae_modifier.py:L21-77](../src/models/vae_modifier.py#L21-L77).

---

## 2. Chiến lược đóng băng và Tích hợp LoRA (Frozen Backbone & LoRA)
Để tối ưu hóa quá trình huấn luyện và tránh làm hỏng các đặc trưng không gian cao cấp đã được học từ mô hình lớn, chiến lược cập nhật tham số hiệu quả được áp dụng:
* **Frozen Backbone:** Toàn bộ các lớp mạng xương sống gốc của VAE được đóng băng hoàn toàn, không cập nhật gradient trong quá trình huấn luyện.
* **Trainable Parameters:** Chỉ cho phép cập nhật trọng số tại:
  1. Hai lớp sửa đổi kênh đầu vào/đầu ra (`conv_in` và `conv_out`).
  2. Các bộ điều hợp LoRA (LoRA adapters) được gắn vào các lớp attention và tích chập quan trọng.
* **Cấu hình LoRA (Potsdam):**
  * Các mô-đun đích (target modules): `conv1`, `conv2`, `to_q`, `to_k`, `to_v`, `to_out.0`
  * Rank ($r$): 4
  * LoRA Alpha ($\alpha$): 4
  * LoRA Dropout: 0.0

---

## 3. Tập dữ liệu & Tiền xử lý (Dataset & Preprocessing)

Mô hình VAE được huấn luyện trên tập dữ liệu:
* **Tập dữ liệu:** ISPRS Potsdam Benchmark (Dữ liệu thành phố Potsdam).
* **Dữ liệu huấn luyện:** Chỉ sử dụng các patch ảnh DSM kích thước $512 \times 512$ thuộc 18 ô ảnh chỉ định cho tập Train (như `02_10`, `02_11`, `03_10`,...).
* **Sự cách ly dữ liệu:** Loại bỏ hoàn toàn 6 ảnh thuộc tập Validation (đuôi cột `_12`) và 14 ảnh thuộc tập Test gốc của Potsdam để đảm bảo tính khách quan và ngăn ngừa rò rỉ thông tin (data leakage).
* **Tiền xử lý cao độ:** Trước khi nạp vào VAE, các giá trị cao độ thô của DSM được loại bỏ outliers và chuẩn hóa min-max cục bộ về khoảng $[-1, 1]$ nhằm giữ ổn định cho quá trình huấn luyện.

---

## 4. Hàm mất mát & Tối ưu hóa (Loss Function & Optimization)
* **Reconstruction Loss:** VAE tối ưu hóa trực tiếp hàm lỗi bình phương trung bình (MSE Loss) giữa ảnh cao độ gốc $x$ và ảnh được tái tạo lại $\hat{x}$ sau khi đi qua Encoder và Decoder:
  $$\mathcal{L}_{\text{rec}} = \text{MSE}(x, \hat{x}) = \frac{1}{N}\sum_{i=1}^{N}(x_i - \hat{x}_i)^2$$
* **Thuật toán tối ưu:** AdamW.
* **Tốc độ học (Learning Rate):** $1e-4$.
* **Kích thước lô (Batch Size):** 8.
* **Thời gian huấn luyện:** 20 epoch.

---

## 5. Kết quả đánh giá độc lập (Reconstruction Fidelity)
Chất lượng tái tạo địa hình được đánh giá nghiêm ngặt thông qua hai tập độc lập:

### A. Đánh giá trên tập Validation (trong quá trình Train)
* **Kết quả:** Đạt MSE Validation là **$1.028 \times 10^{-4}$** tại epoch thứ 20.
* **Nhật ký huấn luyện:** Được lưu trữ đầy đủ tại [training_history.json](../models/vae_model_lora_potsdam/training_history.json).

### B. Đánh giá độc lập trên tập Test (Test Split - Potsdam)
Để đánh giá khả năng tổng quát hóa thực tế của VAE LoRA trên các khu vực hoàn toàn chưa được nhìn thấy trong huấn luyện, mô hình đã được chạy kiểm thử trên toàn bộ **2016 patches** thuộc tập test độc lập của Potsdam:
* **Normalized MSE:** $1.2806 \times 10^{-4}$ (Sai số rất gần với tập Validation, chứng tỏ mô hình không bị quá khớp).
* **Normalized RMSE:** 0.011317
* **Normalized MAE:** 0.003727
* **Sai số cao độ thực tế (Real-world metrics):**
  * **RMSE:** **0.239552 mét** (~24 cm)
  * **MAE:** **0.060559 mét** (~6 cm)

Sai số siêu nhỏ này (lệch trung bình chỉ ~6 cm độ cao địa hình) đảm bảo rằng khi ControlNet thực hiện tính toán hàm loss trong Latent Space hoặc khi giải mã DTM/nDSM từ Latent Space về dạng vật lý (elevation meters), thông tin địa hình thực tế không bị suy hao hay biến dạng.

---

## 6. Tái lập (Reproduction)

```bash
python tools/train_vae.py --base_model runwayml/stable-diffusion-v1-5 \
                          --data_dir datasets/potsdam_dataset/potsdam/patches/train/dsm \
                          --output_dir models/vae_model_lora_potsdam \
                          --lora_rank 4 --lora_alpha 4 \
                          --lr 1e-4 --batch_size 8 --epochs 20
```

Giá trị mặc định của `--epochs` trong [`tools/train_vae.py`](../tools/train_vae.py) là 50;
kết quả ở mục 5 lấy từ epoch 20. Các mặc định khác (`lora_rank=4`, `lora_alpha=4`,
`lr=1e-4`, `batch_size=8`) trùng với cấu hình mô tả ở trên.

VAE đã fine-tune được nạp qua `model.vae_path`:

```bash
python tools/train.py --config configs/base_train.yaml \
                      --overlay configs/datasets/potsdam_dtm.yaml \
                                configs/norm/percentile.yaml \
                                configs/losses/pixel.yaml \
                      --set model.vae_path=models/vae_model_lora_potsdam/best_model
```

Mỗi dataset có VAE riêng đã huấn luyện: `models/vae_model_lora_potsdam/`,
`models/vae_model_lora_nb_dtm/`, `models/vae_model_lora_nb_dtm_p1p99/`.
Kiểm tra chất lượng tái tạo bằng
[`tools/eval_vae_reconstruction_tiles.py`](../tools/eval_vae_reconstruction_tiles.py).

Mã nguồn: [`src/models/vae_modifier.py`](../src/models/vae_modifier.py)
(`modify_vae_for_single_channel`, `load_vae_with_lora`).
