> **Frozen record — not maintained.**  
> Recorded 2026-06-27. This file documents the state of the project on that date. Commands, paths and metrics in it have *not* been re-verified against later code, so treat them as history rather than instructions.  
> For current usage see [README.md](../../README.md) and [AGENTS.md](../../AGENTS.md).

---

# Báo cáo Kỹ thuật: Phương pháp Sinh DTM dựa trên Phân loại Mặt đất (Segmentation)

Tài liệu này trình bày chi tiết về kiến trúc mô hình, phương pháp huấn luyện, quy trình chạy dự đoán trên ảnh lớn (Inference), thuật toán nội suy địa hình DTM từ kết quả phân loại mặt đất nhị phân và kết quả đánh giá thực nghiệm trên các tập dữ liệu. Báo cáo này phục vụ cho việc đánh giá và so sánh tổng quan với phương pháp tiếp cận sinh trực tiếp bằng mô hình Diffusion.

---

## 1. Tổng quan phương pháp (Pipeline Overview)

Phương pháp này tiếp cận bài toán sinh Mô hình địa hình số (DTM) từ Mô hình cao độ số (DSM) bằng cách tách biệt hai giai đoạn: **Nhận diện** và **Nội suy hình học**:

```mermaid
graph TD
    A[DSM GeoTIFF] --> B[Tiled Inference - UperNet]
    B --> C[Mặt nạ phân loại Ground/Non-ground]
    C --> D[Lọc bỏ điểm cao độ Non-ground]
    A --> D
    D --> E[Nội suy lấp đầy vùng trống - EDT]
    E --> F[Làm mịn bề mặt - Gaussian Blur]
    F --> G[Trộn cao độ Blend]
    G --> H[DTM dự đoán]
    A --> I[Tính nDSM: DSM - DTM]
    H --> I
    I --> J[Clip âm về 0 & Gán Nodata]
    J --> K[nDSM dự đoán hoàn chỉnh]
```

---

## 2. Kiến trúc mô hình Phân loại (Model Architecture)

Mô hình sử dụng kiến trúc ghép nối giữa bộ trích xuất đặc trưng (Backbone) mạnh mẽ và đầu phân loại ngữ nghĩa phân cấp (Segmentation Head):

*   **Kiến trúc tổng thể**: **UperNet (Unified Perceptual Parsing Network)**. UperNet được thiết kế để khai thác tối đa đặc trưng đa tỷ lệ từ nhiều cấp độ phân giải của backbone, rất hiệu quả cho việc phân định các đối tượng có kích thước đa dạng từ toà nhà khổng lồ đến cây cối nhỏ.
*   **Backbone**: **ConvNeXt** (Cấu hình cơ bản).
    *   **stages**: 4 stages tương ứng với các mức giảm phân giải (downsampling rate): $4\times, 8\times, 16\times, 32\times$.
    *   **depths**: `[3, 3, 9, 3]` (số block tích chập trong mỗi stage).
    *   **hidden_sizes**: `[96, 192, 384, 768]`.
    *   **Hàm kích hoạt**: GELU.
*   **Task Formulation**: Phân loại nhị phân pixel (Binary semantic segmentation) với 2 lớp mục tiêu:
    *   `Lớp 0 (Ground)`: Điểm mặt đất tự nhiên (đường đi, thảm cỏ, khoảng đất trống).
    *   `Lớp 1 (Non-ground)`: Các cấu trúc nhân tạo hoặc tự nhiên nổi trên mặt đất (nhà cửa, nhà xưởng, cây cối, xe cộ).
*   Chi tiết cấu trúc mạng được định cấu hình tại [config.json](../../segmentation/segmentation_output/best_model/config.json).

---

## 3. Quy trình và tham số Huấn luyện (Training Methodology)

### 3.1. Dữ liệu huấn luyện
Mô hình được huấn luyện trên tập dữ liệu **ISPRS Potsdam Dataset** được cắt thành các patch nhỏ:
*   **Kích thước patch**: $512 \times 512$ pixel.
*   **Số lượng mẫu**: 2592 patch để huấn luyện (Train), 864 patch để kiểm thử chéo (Val) và 2016 patch để đánh giá cuối (Test).
*   **Cách gán nhãn Ground-Truth (GT) mask**: Nhãn nhị phân được trích xuất gián tiếp từ bản đồ cao độ chuẩn nDSM (cao độ tương đối so với mặt đất):
    $$\text{Mask}(x,y) = \begin{cases} 1 \text{ (Non-ground)} & \text{nếu } \text{nDSM}(x,y) > 0.5\text{m} \\ 0 \text{ (Ground)} & \text{nếu } \text{nDSM}(x,y) \le 0.5\text{m} \end{cases}$$
    Các khu vực khuyết dữ liệu (Nodata hoặc giá trị cực âm) được quy ước mặc định về Ground (Lớp 0).

### 3.2. Siêu tham số (Hyperparameters)
*   **Bộ tối ưu hóa**: AdamW (Weight Decay $= 0.01$).
*   **Tốc độ học (Learning Rate)**: $1 \times 10^{-5}$ cố định.
*   **Hàm mất mát (Loss Function)**: Cross Entropy Loss nhị phân. Các điểm có giá trị 255 (ignore index) sẽ bị bỏ qua khi tính loss.
*   **Batch Size**: 4.
*   **Số Epoch**: 100.
*   **Chuẩn hoá đầu vào**: Mỗi patch DSM được chuẩn hoá độc lập về dải $[0, 1]$ bằng phương pháp Min-Max Scaling trước khi đưa vào mạng:
    $$\text{DSM}_{\text{norm}} = \frac{\text{DSM} - \text{DSM}_{\text{min}}}{\text{DSM}_{\text{max}} - \text{DSM}_{\text{min}}}$$

Mã nguồn chi tiết của quá trình train và eval patch được định nghĩa tại [dsm2dtmnb.py](../../segmentation/dsm2dtmnb.py).

---

## 4. Quy trình Inference trên Ảnh Raster lớn (Tiled Inference)

Để dự đoán trên các ảnh viễn thám cực lớn (ví dụ: các ô gạch Potsdam $6000\times6000$px hoặc Des Moines $15000\times15000$px) mà không bị lỗi tràn bộ nhớ GPU (Out-Of-Memory), thuật toán chạy dự đoán theo cơ chế lưới trượt:

1.  **Chia lưới (Grid Tiling)**: Ảnh lớn được quét bằng cửa sổ kích thước $512 \times 512$px không chồng lấn. Tại các khu vực biên ảnh nơi kích thước cửa sổ vượt quá giới hạn của ảnh, cửa sổ sẽ tự động được dịch lùi lại để khớp đúng $512 \times 512$px.
2.  **Chuẩn hoá động và Xử lý Nodata**: 
    *   Với mỗi patch trích xuất ra, thuật toán quét tìm giá trị `nodata` (như $-10000.0$ hoặc $-9999.0$). Các pixel này cùng các giá trị cực âm vật lý được tạo thành một mặt nạ loại trừ (Nodata Mask).
    *   Phép chuẩn hoá Min-Max chỉ tính toán giá trị `min` và `max` dựa trên các pixel hợp lệ (không thuộc Nodata Mask). Điều này ngăn ngừa việc giá trị nhiễu $-10000.0$ nén dải động của cao độ thực xuống sát $0$, giữ nguyên độ sắc nét thông tin của địa hình.
3.  **Dự đoán Batch**: Các patch được gom thành các batch (kích thước $= 16$) chuyển vào GPU để dự đoán đồng thời, giúp tối ưu hiệu năng tính toán.
4.  **Tái cấu trúc Mask lớn**: Các patch nhãn dự đoán được ghi đè ngược lại lưới toạ độ ảnh gốc. Với các vùng biên bị trùng lặp do dịch chuyển cửa sổ, thuật toán tính toán toạ độ bù chính xác để chỉ ghi đè phần dữ liệu mới xuất hiện.

Quy trình lưới trượt này được hiện thực hóa trong hàm `predict_large_image` của file [run_raster_inference_evaluation.py](../../segmentation/run_raster_inference_evaluation.py).

---

## 5. Thuật toán Nội suy DTM và Trích xuất nDSM

Sau khi thu được mặt nạ dự đoán mặt đất (Ground Mask), cao độ địa hình thực tế DTM được tái tạo lại qua các bước nội suy toán học nghiêm ngặt:

### 5.1. Thuật toán nội suy `interpolate_ground_to_grid`
Thuật toán xử lý qua 4 bước:

1.  **Khởi tạo lưới**: Tạo lưới DTM trống kích thước bằng ảnh DSM gốc. Gán cao độ gốc tại các toạ độ được dự đoán là ground (`nhãn = 0` và không phải là pixel `nodata`). Các pixel bị phân loại là vật thể (non-ground) được gán giá trị `NaN` (vùng khuyết).
2.  **Lấp đầy bằng điểm gần nhất (Nearest-Neighbor Fill)**:
    *   Tính toán bản đồ khoảng cách địa lý bằng biến đổi khoảng cách Euclidean (`scipy.ndimage.distance_transform_edt`) trên mặt nạ các điểm `NaN`.
    *   Gán cao độ của pixel mặt đất thực tế gần nhất vào từng pixel khuyết tương ứng. Bước này đảm bảo toàn bộ lưới DTM được lấp đầy cao độ thô và không còn điểm trống.
3.  **Làm mịn bề mặt (Gaussian Smoothing)**:
    *   Chạy bộ lọc Gaussian Blur (`scipy.ndimage.gaussian_filter` với $\sigma = 5.0$) trên toàn bộ lưới cao độ thô thu được từ bước trước. Việc làm mịn này giúp loại bỏ các bậc thang sắc nhọn tạo ra bởi bước gán điểm gần nhất, mô phỏng xu hướng biến đổi tự nhiên của bề mặt địa hình.
4.  **Trộn cao độ (Blending)**:
    *   Tại các toạ độ gốc được dự đoán là ground: giữ nguyên cao độ gốc từ DSM để bảo toàn tối đa độ chính xác của địa vật thực.
    *   Tại các toạ độ bị che khuất (vùng trống ban đầu): lấy giá trị cao độ đã được làm mịn từ bộ lọc Gaussian.
    *   Trả về lưới DTM hoàn chỉnh.

### 5.2. Tính toán nDSM
Cao độ tương đối nDSM được tính toán trực tiếp:
$$\text{nDSM}_{\text{pred}} = \text{DSM} - \text{DTM}_{\text{pred}}$$
*   **Clip cao độ**: Các giá trị âm vật lý sinh ra do sai lệch mô hình (ví dụ $\text{DTM}_{\text{pred}} > \text{DSM}$) được gán về $0.0$.
*   **Khôi phục Nodata**: Tại các vị trí có giá trị `nodata` trên ảnh DSM gốc, cao độ nDSM dự đoán và DTM dự đoán cũng được gán trả về giá trị `nodata` tương ứng (ví dụ: $-10000.0$) để đảm bảo cấu trúc dữ liệu địa lý đồng bộ.

Mã nguồn thuật toán nội suy chi tiết xem tại [potsdam.py L255-304](../../src/data/potsdam.py#L255-L304).

---

## 6. Phương pháp Đánh giá số liệu (Evaluation Metrics)

Đánh giá mô hình Segmentation được thực hiện đồng bộ với công cụ đánh giá chính [evaluate.py](../../tools/evaluate.py) của dự án:

*   **Căn chỉnh Không gian (Geo-alignment)**: Do các tệp dự đoán và tệp nhãn gốc (Ground Truth) có thể có lệch nhẹ về toạ độ pixel hoặc kích thước hình học, công cụ tự động căn chỉnh và cắt hai mảng dữ liệu về vùng đè không gian trùng khớp dựa trên ma trận Affine Transform (`transform` và `crs` của rasterio).
*   **Mặt nạ hợp lệ (Valid Mask)**: Các phép tính metric chỉ được thực hiện trên tập hợp pixel có cao độ thực tế hợp lệ (nằm trong khoảng $(-10000.0, 10000.0)$ và không phải là `NaN`).
*   **Các chỉ số đánh giá tính toán**:
    *   **Mean Absolute Error (MAE)**: Sai số tuyệt đối trung bình.
    *   **Mean Squared Error (MSE)** & **Root Mean Squared Error (RMSE)**: Đánh giá độ lệch bình phương trung bình, cực kỳ nhạy cảm với các điểm dự đoán sai lệch lớn.
    *   **Mean Error / Median Error**: Xác định xu hướng lệch hệ thống (bias âm hay dương).
    *   **Percentile Abs Error (P95 / P99)**: Sai số tuyệt đối lớn nhất tại phân vị 95% và 99% để kiểm soát các vùng lỗi nặng.
    *   **Fraction Error (Thống kê tỷ lệ lỗi)**: Tính toán phần trăm số lượng pixel bị lỗi vượt ngưỡng cụ thể ($&gt;+2\text{m}$, $&lt;-2\text{m}$, $&gt;+5\text{m}$, $&lt;-5\text{m}$).

---

## 7. Kết quả Đánh giá Số liệu Thực nghiệm (Experimental Results)

Dưới đây là bảng thống kê chi tiết kết quả thử nghiệm mô hình Phân loại (Segmentation) kết hợp Nội suy địa hình trên 3 tập dữ liệu kiểm thử khác nhau:

### 7.1. Tập dữ liệu ISPRS Potsdam (14 ảnh lớn 6000x6000px)
*   **Tổng số pixel hợp lệ đánh giá**: 503,994,000 pixel
*   **Đơn vị tính**: mét (m)

| Metric | Giá trị thống kê | Nhận xét |
| :--- | :---: | :--- |
| **Average MAE** | 1.2141 m | Sai số tuyệt đối trung bình trên toàn tập |
| **Average MSE** | 10.5698 m² | Lệch bình phương trung bình |
| **Average RMSE** | 3.2511 m (±1.2541) | Sai số RMSE trung bình |
| **Mean Error (pred - gt)** | -1.2024 m | DTM dự đoán có xu hướng cao hơn địa hình thực tế (nDSM bị âm) |
| **Median Error (pred - gt)**| -0.0250 m | Sai số trung vị cực kỳ nhỏ, tiệm cận 0 |
| **P95 Abs Error** | 5.7950 m | 95% số pixel có sai số tuyệt đối dưới 5.79m |
| **P99 Abs Error** | 15.1250 m | 99% số pixel có sai số tuyệt đối dưới 15.12m |
| **Tỷ lệ lỗi > +2m** | 0.01% | Rất ít điểm dự đoán nDSM cao hơn thực tế quá 2m |
| **Tỷ lệ lỗi < -2m** | 16.11% | Khoảng 16.1% diện tích bị đánh giá DTM cao hơn thực tế trên 2m |
| **Tỷ lệ lỗi > +5m** | 0.00% | Gần như không có lỗi dương lớn hơn 5m |
| **Tỷ lệ lỗi < -5m** | 5.98% | Lỗi nghiêm trọng tập trung ở lõi các khu nhà công nghiệp lớn |

### 7.2. Tập dữ liệu Des Moines City (1 ảnh lớn 15000x15000px, 900MB)
*   **Tổng số pixel hợp lệ đánh giá**: 225,000,000 pixel
*   **Đơn vị tính**: mét (m)

| Metric | Giá trị thống kê | Nhận xét |
| :--- | :---: | :--- |
| **Average MAE** | 1.0955 m | Phản ánh độ chính xác địa hình đô thị tốt hơn tập Potsdam |
| **Average MSE** | 10.1817 m² | Lệch bình phương trung bình |
| **Average RMSE** | 3.1909 m (±0.0000) | Độ lệch chuẩn sai số |
| **Mean Error (pred - gt)** | -0.7903 m | Sai lệch hệ thống âm thấp hơn tập Potsdam |
| **Median Error (pred - gt)**| -0.0050 m | Sai số trung vị tiệm cận sát mức 0 tuyệt đối |
| **P95 Abs Error** | 6.1650 m | Sai số biên tại phân vị 95% |
| **P99 Abs Error** | 13.7650 m | Sai số biên tại phân vị 99% |
| **Tỷ lệ lỗi > +2m** | 2.52% | Tỷ lệ lỗi dương nhỏ |
| **Tỷ lệ lỗi < -2m** | 12.91% | Tỷ lệ lỗi âm khi DTM nội suy cao hơn thực tế |
| **Tỷ lệ lỗi > +5m** | 0.31% | Không đáng kể |
| **Tỷ lệ lỗi < -5m** | 6.39% | Lỗi âm nặng tập trung ở lõi một số công trình lớn |

### 7.3. Tập dữ liệu Kho Xăng (1 ảnh cỡ trung bình 6.1M pixel)
*   **Tổng số pixel hợp lệ đánh giá**: 6,110,151 pixel
*   **Đơn vị tính**: mét (m)

| Metric | Giá trị thống kê | Nhận xét |
| :--- | :---: | :--- |
| **Average MAE** | 0.6307 m | Sai số tuyệt đối rất nhỏ do mật độ địa hình phẳng chiếm ưu thế |
| **Average MSE** | 2.0431 m² | Lệch bình phương cực kỳ thấp |
| **Average RMSE** | 1.4294 m (±0.0000) | Độ lệch chuẩn sai số thấp |
| **Mean Error (pred - gt)** | -0.4614 m | DTM nội suy tương đối khớp với cao độ địa hình phẳng |
| **Median Error (pred - gt)**| -0.0750 m | Sai số trung vị âm nhỏ |
| **P95 Abs Error** | 2.7850 m | 95% diện tích bám sát bề mặt thực tế dưới 2.78m |
| **P99 Abs Error** | 7.2350 m | Sai số biên tại phân vị 99% tập trung ở rìa bồn chứa dầu |
| **Tỷ lệ lỗi > +2m** | 0.19% | Tỷ lệ lỗi dương thấp |
| **Tỷ lệ lỗi < -2m** | 7.36% | Một số điểm rìa bồn chứa dầu bị nhận diện nhầm làm DTM cao hơn thực tế |
| **Tỷ lệ lỗi > +5m** | 0.07% | Không đáng kể |
| **Tỷ lệ lỗi < -5m** | 1.85% | Rất ít điểm bị sai lệch lớn |
