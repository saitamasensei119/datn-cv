# Kế Hoạch Nâng Cấp Thực Nghiệm Lên Toàn Bộ 38 Bình Đồ ISPRS Potsdam (18 Train / 6 Val / 14 Test)

Tài liệu này quy hoạch chi tiết toàn bộ các hạng mục cần điều chỉnh để nâng cấp hệ thống thực nghiệm từ tập con **12 bình đồ** (`8 Train / 2 Val / 2 Test` = 1.728 mảnh) lên **toàn bộ 38 bình đồ chuẩn quốc tế của ISPRS Potsdam** (**`18 Train / 6 Val / 14 Test` = 5.472 mảnh $512 \times 512$**) theo yêu cầu của Giảng viên hướng dẫn.

---

## 1. Ý Nghĩa Khoa Học & Quy Hoạch Phân Chia 38 Bình Đồ (`18 Train / 6 Val / 14 Test`)

Bộ dữ liệu **ISPRS Potsdam 2D Semantic Labeling Benchmark** có tổng cộng **38 bình đồ ($6000 \times 6000$ px)**. Tỷ lệ **`18 Train + 6 Val + 14 Test = 38 bình đồ`** chính là **quy chuẩn đánh giá đầy đủ (Full Benchmark Protocol)** trong các công bố quốc tế (IEEE TGRS, ISPRS Journal) và khớp hoàn toàn với cấu trúc chia tập của mô hình sinh địa hình `DSM2DTM` trên Server:

1. **14 bình đồ Test độc lập (`14 × 144 = 2.016 mảnh 512×512`)**:
   - Là **14 bình đồ Test chính thức (Official Benchmark Evaluation Set)** do ban tổ chức ISPRS quy định (toàn bộ dải bình đồ phía Đông thuộc các cột `_13`, `_14`, `_15`):
     `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13`
2. **24 bình đồ Phát triển (`24 × 144 = 3.456 mảnh 512×512`) — Chia tỷ lệ 3:1 thành `18 Train` và `6 Val`**:
   - **18 bình đồ Train (`2.592 mảnh 512×512`)**:
     `2_10, 2_11, 3_10, 3_11, 4_10, 4_11, 5_10, 5_11, 6_7, 6_8, 6_9, 6_10, 6_11, 7_7, 7_8, 7_9, 7_10, 7_11`
   - **6 bình đồ Validation (`864 mảnh 512×512`)**:
     `2_12, 3_12, 4_12, 5_12, 6_12, 7_12` *(Trải đều 1 bình đồ trên mỗi hàng từ Bắc xuống Nam của thành phố Potsdam; đồng thời hỗ trợ tự động đồng bộ 1–1 theo thư mục `rasters/{train,val,test}` của mô hình `DSM2DTM` trên Server để đảm bảo 0% rò rỉ dữ liệu giữa 2 giai đoạn)*.

> [!NOTE]
> **Về bình đồ `4_12`:** Trong bộ nhãn gốc của ISPRS, file `top_potsdam_4_12_label.tif` có mã màu nén bị lệch nhẹ (`[5, 5, 218]` thay vì `[0, 0, 255]`). Tuy nhiên, nhờ hàm `rgb_to_mask_id()` chúng ta đã thiết kế dùng phép phân ngưỡng bit **`> 128`** (`(rgb > 128)`), tấm `4_12` đã được kiểm định giải mã chính xác **100%** ra đủ 6 lớp (`Imp: 33.3%, Bld: 33.6%, LowV: 20.1%, Tree: 7.6%, Car: 2.5%, Clut: 2.9%`), hoàn toàn không có bất kỳ điểm ảnh lỗi nào!

### Bảng đối chiếu quy mô dữ liệu trước và sau khi nâng cấp (Đã kiểm định trên 38 bình đồ):

| Tập dữ liệu | Cấu hình cũ (12 tấm) | Cấu hình mới (38 tấm chuẩn ISPRS) | Số mảnh $512 \times 512$ mới | Tổng điểm ảnh ($\times 10^6$) | Phân bố 6 lớp thực tế trên 38 tấm (`Imp / Bld / LowV / Tree / Car / Clut`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | 8 tấm | **18 tấm** | **2.592 mảnh** | $679.48\text{ M}$ | `26.88% / 25.00% / 24.67% / 15.89% / 1.54% / 6.01%` |
| **Validation** | 2 tấm | **6 tấm** | **864 mảnh** | $226.49\text{ M}$ | `33.17% / 31.88% / 20.14% / 10.83% / 2.14% / 1.84%` |
| **Test** | 2 tấm | **14 tấm** | **2.016 mảnh** | $528.48\text{ M}$ | `31.47% / 23.92% / 21.01% / 17.04% / 1.97% / 4.59%` |
| **Tổng cộng** | **12 tấm** | **38 tấm** | **5.472 mảnh** | **$1.434,45\text{ M}$** | Toàn bộ 100% bộ dữ liệu ISPRS Potsdam |

---

## 2. Danh Sách Chính Xác Các File & Thành Phần Code Cần Sửa Đổi

Qua rà soát toàn bộ mã nguồn hiện tại trong dự án, **toàn bộ kiến trúc mô hình (`src/model_*.py`), hàm mất mát (`0.5 CE + 0.5 Dice`), chuẩn hóa và phép tăng cường dữ liệu (`src/dataset*.py`) KHÔNG CẦN SỬA**, chỉ cần nâng cấp **4 hạng mục trong cấu hình, bộ đệm và vòng lặp Infer/Ghép mảnh Test**:

### Hạng mục 1: File Cấu hình Chia tập (`configs/potsdam_38tiles_split.json`)
- **Hiện trạng:** [`configs/potsdam_12tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_12tiles_split.json) chỉ chứa danh sách `8 / 2 / 2` bình đồ.
- **Nội dung sửa đổi:**
  - Tạo file cấu hình chuẩn mới [`configs/potsdam_38tiles_split.json`](file:///d:/datn%20cv/configs/potsdam_38tiles_split.json) (và đặt làm mặc định) với `18 Train / 6 Val / 14 Test`.
  - Hỗ trợ chế độ **Auto-Sync từ thư mục `rasters/{train,val,test}` trên Server**: Nếu trên Server (`/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/`) đã chia sẵn 3 thư mục con `train/` (18 tấm), `val/` (6 tấm), `test/` (14 tấm) từ mô hình `DSM2DTM`, script sẽ tự động đọc danh sách mã bình đồ từ 3 thư mục này để đảm bảo **tập Train/Val/Test của bước sinh `nDSM` và bước Phân đoạn ảnh khớp nhau 100%**.

### Hạng mục 2: Các Script Cắt Bộ Đệm (`scripts/prepare_potsdam_*.py`)
- **Các file bị ảnh hưởng:**
  1. [`scripts/prepare_potsdam_cache_server.py`](file:///d:/datn%20cv/scripts/prepare_potsdam_cache_server.py) (cắt RGB `.jpg` + Mask `.png`)
  2. [`scripts/prepare_potsdam_dsm_cache.py`](file:///d:/datn%20cv/scripts/prepare_potsdam_dsm_cache.py) (cắt DSM `.npy`)
  3. `scripts/prepare_potsdam_ndsm_cache.py` (cắt nDSM `.npy`)
  4. [`scripts/prepare_potsdam_12tiles.py`](file:///d:/datn%20cv/scripts/prepare_potsdam_12tiles.py) (cập nhật hỗ trợ cắt & nén `.zip` cho cả cấu hình 38 tấm)
- **Nội dung sửa đổi:**
  - **Xóa bỏ điều kiện kiểm tra gán cứng `if n_train == 1152 and n_val == 288 and n_test == 288:`** (dòng 148 của `prepare_potsdam_cache_server.py` và dòng 253 của `prepare_potsdam_dsm_cache.py`).
  - **Thay bằng kiểm tra động theo file config:**
    ```python
    n_offsets = len(cfg["grid_offsets"]) ** 2            # 12 x 12 = 144 mảnh/bình đồ
    exp_train = len(cfg["splits"]["train"]) * n_offsets  # 18 x 144 = 2.592
    exp_val   = len(cfg["splits"]["val"]) * n_offsets    #  6 x 144 =   864
    exp_test  = len(cfg["splits"]["test"]) * n_offsets   # 14 x 144 = 2.016
    ```
  - **Tự động dọn sạch thư mục đệm cũ khi đổi quy mô tập dữ liệu:** Vì một số bình đồ ở cấu hình 12 tấm cũ nằm ở tập Train (ví dụ `2_13`, `5_13`), nhưng trong chuẩn 38 tấm quốc tế lại thuộc tập **14 tấm Test chính thức**, nên khi chuyển từ 12 tấm lên 38 tấm, script sẽ **xóa sạch các file mảnh cũ trong `data/potsdam_512/{train,val,test}` trước khi cắt mới** để tránh bị lẫn file cũ giữa Train và Test.

### Hạng mục 3: Cơ chế Ghép 14 Bình đồ Test $6000 \times 6000$ Tiết Kiệm RAM & Nén Đầu Ra Khi Infer (`train_unet_*.py`)
- **Hiện trạng khi Infer/Test trên 14 bình đồ (`2.016` mảnh):**
  1. Biến `stitch_buffers` đang **gán cứng chỉ 2 khóa `"3_14"` và `"5_14"`** (thiếu 12 bình đồ Test còn lại).
  2. Nếu giữ đồng thời 14 bộ đệm `(6, 6000, 6000) float32` trong RAM sẽ chiếm $14 \times 864\text{ MB} = \mathbf{12.1\text{ GB RAM}}$.
  3. **Về cơ chế nén khi Infer hiện tại:**
     - Ảnh bình đồ $6000 \times 6000$ mới chỉ lưu dạng `.png` rời rạc (`compress_level` mặc định).
     - Thể tích xác suất (`--save_prob_volume`) đang lưu bằng `np.save(..., avg_prob.astype(np.float16))` — tức là chỉ mới **hạ độ chính xác từ `float32` xuống `float16` (`432 MB/tấm`) chứ CHƯA NÉN** (nếu lưu 14 tấm `.npy` không nén sẽ tốn **$6.05\text{ GB}$**!).
     - Ngoài ra, đang lưu toàn bộ $2.016 \times 2 = \mathbf{4.032\text{ file ảnh mảnh lẻ } 512 \times 512}$ ra thư mục rời rạc mà chưa gom nén thành gói `.zip` để tải về máy cá nhân.
- **Nội dung nâng cấp (Streaming Stitch + Nén toàn diện khi Infer):**
  1. **Ghép cuốn chiếu giải phóng RAM ngay lập tức (*On-Demand Streaming Stitch & Flush*):**
     - Chỉ khởi tạo bộ đệm `(6, 6000, 6000)` cho `tile_id` đang xét; ngay khi gom đủ `144/144` mảnh của bình đồ đó thì xuất ảnh $6000 \times 6000$ ra đĩa và **`del stitch_buffers[tile_id]` ngay lập tức** $\rightarrow$ tại mọi thời điểm chỉ tốn **tối đa `864 MB RAM`** cho cả 14 bình đồ Test.
  2. **Nén thể tích xác suất 3D (`np.savez_compressed` `.npz` thay cho `.npy`):**
     - Khi bật `--save_prob_volume`, lưu bằng `np.savez_compressed(..., prob=avg_prob.astype(np.float16))` giúp giảm dung lượng mỗi bình đồ xác suất từ `432 MB` xuống chỉ còn **`~45–60 MB/bình đồ`** (giảm gần 10 lần).
  3. **Tối ưu & Đóng gói nén `.zip` kết quả Infer:**
     - Mặc định chỉ lưu 14 bình đồ ghép $6000 \times 6000$ (`optimize=True, compress_level=6`) + 28 ảnh so sánh trực quan (mỗi bình đồ Test trích 2 ảnh tiêu biểu) để tốc độ Infer cực nhanh và không tạo ra 4.032 file nhỏ làm rác ổ cứng (thêm cờ `--save_patch_masks` nếu muốn lưu cả 4.032 mảnh lẻ).
     - Cuối bước Test/Infer, **tự động nén toàn bộ kết quả báo cáo** (`test_metrics_*.json`, `training_curves_*.png`, `visual_comparisons/*.png`, `stitched_6000x6000/*.png`) thành **1 file `<experiment_name>_eval_results.zip` duy nhất (~40–60 MB)** để bạn tải từ Server/Colab về máy cá nhân chỉ bằng 1 cú click.

### Hạng mục 4: Cập nhật Siêu tham số Bước lặp & Tài liệu Mốc Thực Nghiệm
- **Các thông số giữ nguyên 100%:** `seed = 42`, `EPOCHS = 30`, `BATCH_SIZE = 8`, `GRAD_ACCUM_STEPS = 2` (`Effective Batch Size = 16`), `BACKBONE_LR = 6e-5`, `DECODER_LR = 6e-4`, `AdamW (weight_decay = 0.01)`, `Linear Warmup 2 epochs + Polynomial Decay (power = 1.0)`, `Loss = 0.5 CE + 0.5 Macro Soft Dice`.
- **Các thông số tự động thay đổi theo quy mô 18 bình đồ Train (`2.592` mảnh):**
  - Số bước DataLoader mỗi Epoch: từ $144 \rightarrow \mathbf{324\text{ bước/epoch}}$.
  - Số bước cập nhật Optimizer mỗi Epoch (`steps_per_epoch`): từ $72 \rightarrow \mathbf{162\text{ bước/epoch}}$.
  - Số bước Warmup (2 epochs đầu): từ $144 \rightarrow \mathbf{324\text{ bước optimizer}}$.
  - Tổng số bước cập nhật Optimizer trong 30 Epochs: từ $2.160 \rightarrow \mathbf{4.860\text{ bước optimizer}}$.

---

## 3. Lộ Trình Thực Thi (Execution Steps)

1. **Bước 1:** Tạo cấu hình chuẩn 38 bình đồ (`configs/potsdam_38tiles_split.json`, hỗ trợ tự động đồng bộ danh sách 18/6/14 với thư mục `rasters/{train,val,test}` của `DSM2DTM` trên Server).
2. **Bước 2:** Cập nhật `scripts/prepare_potsdam_cache_server.py` và `scripts/prepare_potsdam_dsm_cache.py` (kiểm tra động `2.592 / 864 / 2.016` mảnh và tự động dọn sạch mảnh cũ khi chuyển từ 12 tấm lên 38 tấm).
3. **Bước 3:** Cập nhật `train_unet_resnet34_rgb.py`, `train_unet_resnet34_rgb_dsm.py` (và Colab Notebook) với thuật toán ghép cuốn chiếu 14 bình đồ Test tiết kiệm RAM (*Streaming Stitch & Flush*) + cơ chế nén `.npz` / đóng gói `.zip` kết quả Infer.
4. **Bước 4:** Cập nhật các tài liệu kế hoạch (`MOC_THUC_NGHIEM_BASELINE_RGB.md`, `PLAN_UNET_R34_*.md`) lên chuẩn 38 bình đồ (`18 Train / 6 Val / 14 Test`).
