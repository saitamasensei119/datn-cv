> **Frozen record — not maintained.**  
> Recorded 2026-06-02. This file documents the state of the project on that date. Commands, paths and metrics in it have *not* been re-verified against later code, so treat them as history rather than instructions.  
> For current usage see [README.md](../../README.md) and [AGENTS.md](../../AGENTS.md).

---

# Tổng Hợp Kết Quả Các Thử Nghiệm Trên Dữ Liệu Potsdam

Bảng dưới đây tổng hợp các mô hình, cấu hình nổi bật và các chỉ số đo lường hiệu suất nDSM từ thư mục `experiments/`. Phân loại được chia làm 3 nhóm chính dựa vào việc AI dự đoán trực tiếp chiều cao công trình (nDSM) hay dự đoán cao độ mặt đất (DTM) sau đó trừ ra nDSM.

> **Ghi chú**: Các thử nghiệm trên dữ liệu không phải Potsdam (như `us_new_data`) hoặc không chứa dữ liệu Inference/Eval đã được loại bỏ hoặc gom xuống nhóm Chưa hoàn thành.

## 1. Nhóm Dự Đoán DTM Mặt Đất (Hiệu suất Tốt Nhất)
Đây là hướng tiếp cận cho kết quả chính xác nhất, mô hình tái tạo DTM (mặt đất trơ trọi) từ ảnh DSM, sau đó gián tiếp tính được nDSM (nhà, cây).

| Tên Thử Nghiệm (Experiment) | Đặc Trưng Cấu Hình (Key Features) | RMSE (m) | MAE (m) | Mean Error (m) |
| :--- | :--- | :--- | :--- | :--- |
| **potsdam_dtm_pixel_loss**<br>*(Standard Tiled Inference)* | Mục tiêu: DTM<br>Loss: Pixel Loss cơ bản (MSE)<br>Đầu vào: Nhiễu trắng 100% | **1.148** | **0.422** | -0.388 |
| **potsdam_dtm_pixel_l1_l2** | Mục tiêu: DTM<br>Loss: L1 + L2 (hòa trộn) | 1.160 | 0.435 | -0.416 |
| **potsdam_dtm_msdag_loss** | Mục tiêu: DTM<br>Loss: Đa độ phân giải MSDAG (Latent) | 1.164 | 0.440 | -0.422 |
| **potsdam_dtm_pixel_l1_l2_grad** | Mục tiêu: DTM<br>Loss: L1 + L2 + Gradient Loss (giữ cạnh) | 1.167 | 0.442 | -0.425 |
| **potsdam_dtm_pixel_loss**<br>*(Img2Img Multires)* | Tái tạo từ ảnh vĩ mô (scale=0.25)<br>Tiêm nhiễu 75% (`strength=0.75`) | 6.008 | 3.314 | -3.305 |

*👉 Nhận xét: Việc dự đoán DTM gián tiếp cho RMSE ổn định ở mức ~1.15m. Lỗi cao của Img2Img là do lệch phân phối (ControlNet không quen với dữ liệu tiêm 75% nhiễu ở mức trung gian).*

---

## 2. Nhóm Dự Đoán Trực Tiếp nDSM (Nhà/Cây)
Nhóm mô hình này được yêu cầu đoán thẳng chiều cao của tòa nhà và cây cối (nDSM). Độ nhiễu của địa hình tự nhiên khiến hiệu suất thường kém hơn (RMSE ~3m).

| Tên Thử Nghiệm (Experiment) | Đặc Trưng Cấu Hình (Key Features) | RMSE (m) | MAE (m) | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| **potsdam_msdag_loss**<br>*(Shifted Median Fusion)* | Mục tiêu: nDSM, Loss: MSDAG.<br>Inference: Khử seam bằng 4 lớp Grid (Shifted Median) | 2.985 | 2.481 | Kết quả tốt nhất nhóm này. |
| **potsdam_msdag_loss**<br>*(Multires Isolated)* | Tương tự trên nhưng dùng hậu xử lý tiêm chi tiết từ phân giải thấp (Detail Injection) | 3.022 | 2.514 | Có cải thiện viền mái nhà |
| **potsdam_pixel_loss_fixed** | Mục tiêu: nDSM<br>Loss: Pixel cơ bản | 3.056 | 2.659 | Phiên bản base cho nDSM |
| **potsdam_msdag_loss**<br>*(Base Inference)* | Mục tiêu: nDSM<br>Loss: MSDAG (Standard inference, không fusion) | 3.184 | 2.574 | Có vết cắt gạch (seam) |
| **potsdam_noise_loss** | Loss: Tối ưu trực tiếp Epsilon (tiếng ồn) thay vì Sample (ảnh) | 38.557 | 38.334 | Thất bại hội tụ hoàn toàn. |

---

## 3. Nhóm Chưa Hoàn Thành / Chưa Inference
Các thử nghiệm dưới đây chưa có đủ dữ liệu (thiếu thư mục `inference/` hoặc bị hủy ở bước training đầu). Do đó, không thể tiến hành gọi lệnh `evaluate.py`.

- **potsdam_msdag_ground_gated**: Mới chạy đến checkpoint-1000, chưa train xong best_model.
- **potsdam_msdag_ground_gated_tau2_focal05_1k**: Tương tự, chưa train xong/chưa infer.
- Ngoài ra còn một số thí nghiệm không gắn mác `potsdam_` (như `msdag_decoded_loss`, `pixel_latent_loss_roughness_map` v.v) đã được lọc bỏ theo yêu cầu của bạn.
