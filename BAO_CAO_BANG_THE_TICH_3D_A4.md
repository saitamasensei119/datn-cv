# Bộ Bảng Báo Cáo Đánh Giá & Phân Rã Sai Số Thể Tích 3D Tòa Nhà (Chuẩn Trang A4 Dạng Dọc)

> **Hướng dẫn dán vào Word (A4 dọc, lề trái 3 cm, phải 2 cm, vùng in 16 cm):**
> - Toàn bộ **10 bảng** bên dưới đều được tối ưu chuẩn **8 cột gọn**, vừa khít trang A4 dọc với font **Times New Roman cỡ 9.5–10 pt** (*AutoFit to Window*).
> - Số liệu được trích xuất trực tiếp và đối chiếu 100% từ [`potsdam_volume_report.md`](file:///d:/datn%20cv/potsdam_volume_report.md) và [`flair_volume_report.md`](file:///d:/datn%20cv/flair_volume_report.md).
> - **Công thức tích phân cột 2.5D:** $V_{\text{Building}} = \sum_{(y,x)\in\widehat{\Omega}_{\text{Bld}}} H_{\text{nDSM}}(y,x)\cdot\Delta S$ (Potsdam: $\Delta S = 0.0025\text{ m}^2/\text{px}$; FLAIR-HUB: $\Delta S = 0.04\text{ m}^2/\text{px}$).
> - **Ý nghĩa `E_abs/GT`:** Tổng sai số thể tích tuyệt đối cấp pixel *(không bù trừ âm/dương giữa FP và FN)* chia cho $V_{\text{GT}}$. Các cột thành phần (`Biên`, `Ngoài biên/Lõi`, `Height-TP`) cộng lại bằng đúng `100%` của `E_abs`.

---

# PHẦN I. KẾT QUẢ THỂ TÍCH 3D TRÊN ISPRS POTSDAM (14 BÌNH ĐỒ TEST 6000 × 6000, 5 cm/px)

## Bảng V1A. Độ chính xác thể tích riêng khâu phân đoạn trên Potsdam (Pred Mask × GT nDSM)

| Kiến trúc | Đầu vào | Bld IoU | Global RVE | Tile MAPE | RMSE (m³) | Tile R² | E_abs/GT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 90.52% | 1.19% | 2.52% | 10,205.0 | 0.9873 | 5.73% |
| UNet-R34 | RGB+DSM | 92.86% | 0.40% | 2.31% | 7,287.6 | 0.9935 | 4.36% |
| UNet-R34 | RGB+GT nDSM | 93.19% | 1.09% | 1.88% | 5,111.0 | 0.9968 | 3.88% |
| UNet-R34 | GT→Pred | 93.06% | 0.21% | 2.11% | 7,505.9 | 0.9931 | 4.36% |
| UNet-R34 | Pred→Pred | 92.84% | 0.92% | 2.00% | 6,028.5 | 0.9956 | 4.12% |
| SegFormer-B2 | RGB | 91.21% | **0.13%** | 2.28% | 7,421.0 | 0.9933 | 4.81% |
| SegFormer-B2 | RGB+DSM | 92.83% | 0.99% | 2.01% | 5,779.9 | 0.9959 | 4.07% |
| SegFormer-B2 | RGB+GT nDSM | 93.07% | 0.94% | **1.67%** | **4,796.5** | **0.9972** | 3.78% |
| SegFormer-B2 | GT→Pred | 92.94% | 0.63% | 1.78% | 5,182.6 | 0.9967 | 3.95% |
| SegFormer-B2 | Pred→Pred | 92.76% | 1.31% | 1.74% | 5,074.2 | 0.9968 | 3.73% |
| ConvNeXtV2-T | RGB | 90.61% | 0.41% | 2.08% | 7,953.5 | 0.9923 | 4.82% |
| ConvNeXtV2-T | RGB+DSM | 92.64% | 1.19% | 2.09% | 5,668.4 | 0.9961 | 3.81% |
| ConvNeXtV2-T | RGB+GT nDSM | 93.04% | 1.22% | 1.97% | 5,790.9 | 0.9959 | 3.83% |
| ConvNeXtV2-T | GT→Pred | 93.18% | 1.00% | 1.84% | 5,383.4 | 0.9965 | 3.71% |
| ConvNeXtV2-T | Pred→Pred | 92.82% | 1.17% | 1.77% | 5,114.5 | 0.9968 | **3.53%** |
| CMX-B2 | RGB+DSM | 92.63% | 0.96% | 2.24% | 6,978.7 | 0.9940 | 4.26% |
| CMX-B2 | RGB+GT nDSM | **93.33%** | 0.80% | 1.98% | 5,838.6 | 0.9958 | 3.79% |
| CMX-B2 | GT→Pred | 93.30% | 0.46% | 2.06% | 6,639.3 | 0.9946 | 3.97% |
| CMX-B2 | Pred→Pred | 93.17% | 0.85% | 1.83% | 5,286.4 | 0.9966 | 3.73% |

*Ghi chú: Tích phân trên GT nDSM giúp cô lập riêng sai số do mô hình phân đoạn (loại trừ sai số chiều cao DSM2DTM).*

---

## Bảng V1B. Phân rã nguồn sai số thể tích riêng khâu phân đoạn trên Potsdam (Pred Mask × GT nDSM)

| Kiến trúc | Đầu vào | FP Biên 5px | FP Xa biên | FN Biên 5px | FN Lõi | Tổng Biên 5px | Tổng Biên 15px |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 21.6% | 18.0% | 9.9% | 50.5% | 31.5% | 49.4% |
| UNet-R34 | RGB+DSM | 28.7% | 25.9% | 11.0% | 34.4% | 39.7% | 59.0% |
| UNet-R34 | RGB+GT nDSM | 32.9% | 31.2% | 12.0% | 24.0% | 44.8% | 66.8% |
| UNet-R34 | GT→Pred | 28.3% | 24.1% | 11.3% | 36.3% | 39.6% | 58.6% |
| UNet-R34 | Pred→Pred | 31.7% | 29.5% | 10.7% | 28.2% | 42.3% | 63.0% |
| SegFormer-B2 | RGB | 28.5% | 22.8% | 9.4% | 39.3% | 38.0% | 57.4% |
| SegFormer-B2 | RGB+DSM | 32.8% | 29.4% | 10.8% | 27.1% | 43.5% | 64.3% |
| SegFormer-B2 | RGB+GT nDSM | 33.3% | 29.2% | 13.3% | 24.2% | 46.6% | 68.5% |
| SegFormer-B2 | GT→Pred | 31.4% | 26.5% | 13.1% | 29.0% | 44.5% | 65.3% |
| SegFormer-B2 | Pred→Pred | 35.9% | 31.7% | 12.0% | 20.5% | 47.8% | 70.8% |
| ConvNeXtV2-T | RGB | 25.6% | 20.1% | 10.5% | 43.7% | 36.2% | 54.7% |
| ConvNeXtV2-T | RGB+DSM | 34.5% | 31.1% | 10.8% | 23.6% | 45.3% | 67.6% |
| ConvNeXtV2-T | RGB+GT nDSM | 34.2% | 31.8% | 10.9% | 23.1% | 45.1% | 67.1% |
| ConvNeXtV2-T | GT→Pred | 34.6% | 28.8% | 11.8% | 24.8% | 46.4% | 68.5% |
| ConvNeXtV2-T | Pred→Pred | 36.7% | 29.9% | 12.5% | 20.9% | 49.2% | 73.0% |
| CMX-B2 | RGB+DSM | 32.5% | 28.8% | 9.2% | 29.5% | 41.8% | 61.4% |
| CMX-B2 | RGB+GT nDSM | 32.5% | 28.1% | 12.5% | 26.9% | 45.0% | 65.6% |
| CMX-B2 | GT→Pred | 30.7% | 25.1% | 12.2% | 31.9% | 42.9% | 62.3% |
| CMX-B2 | Pred→Pred | 33.4% | 28.0% | 12.9% | 25.6% | 46.4% | 67.4% |

*Ghi chú: 4 cột FP Biên 5px + FP Xa biên + FN Biên 5px + FN Lõi = 100% của E_abs. Riêng dải biên 5 px (25 cm) chiếm 45–49% và dải 15 px (75 cm) chiếm 66–73% tổng sai số phân đoạn thể tích.*

---

## Bảng V2A. Độ chính xác thể tích End-to-End trên Potsdam (Mask × Pred nDSM [DSM2DTM])

| Kiến trúc | Đầu vào | Bld IoU | Bias (%) | Tile MAPE | RMSE (m³) | Tile R² | E_abs/GT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GT Mask | Oracle (DSM2DTM) | 100.00% | -6.61% | 6.52% | 21,439.5 | 0.9437 | 6.95% |
| UNet-R34 | RGB | 90.52% | -7.43% | 6.88% | 27,530.5 | 0.9072 | 11.97% |
| UNet-R34 | RGB+DSM | 92.86% | -5.97% | 5.56% | 23,515.2 | 0.9323 | 10.65% |
| UNet-R34 | RGB+GT nDSM | 93.19% | -5.48% | 5.18% | 20,930.2 | 0.9464 | 10.29% |
| UNet-R34 | GT→Pred | 93.06% | -5.81% | 5.45% | 22,452.4 | 0.9383 | 10.41% |
| UNet-R34 | Pred→Pred | 92.84% | -5.33% | 5.08% | 20,641.9 | 0.9478 | 10.35% |
| SegFormer-B2 | RGB | 91.21% | -6.17% | 5.81% | 23,579.0 | 0.9319 | 11.07% |
| SegFormer-B2 | RGB+DSM | 92.83% | -5.49% | 5.20% | 21,180.9 | 0.9451 | 10.48% |
| SegFormer-B2 | RGB+GT nDSM | 93.07% | -5.62% | 5.39% | 20,843.8 | 0.9468 | 10.26% |
| SegFormer-B2 | GT→Pred | 92.94% | -5.72% | 5.49% | 21,218.8 | 0.9449 | 10.31% |
| SegFormer-B2 | Pred→Pred | 92.76% | **-5.20%** | **5.02%** | **19,422.5** | **0.9538** | 10.23% |
| ConvNeXtV2-T | RGB | 90.61% | -6.76% | 6.34% | 25,157.4 | 0.9225 | 11.17% |
| ConvNeXtV2-T | RGB+DSM | 92.64% | -5.39% | 5.10% | 20,803.8 | 0.9470 | 10.32% |
| ConvNeXtV2-T | RGB+GT nDSM | 93.04% | -5.44% | 5.16% | 21,322.4 | 0.9443 | 10.25% |
| ConvNeXtV2-T | GT→Pred | 93.18% | -5.40% | 5.16% | 20,634.4 | 0.9479 | **10.13%** |
| ConvNeXtV2-T | Pred→Pred | 92.82% | -5.42% | 5.19% | 20,716.0 | 0.9475 | **10.13%** |
| CMX-B2 | RGB+DSM | 92.63% | -5.43% | 5.07% | 21,302.9 | 0.9444 | 10.57% |
| CMX-B2 | RGB+GT nDSM | 93.33% | -5.69% | 5.37% | 21,947.9 | 0.9410 | 10.22% |
| CMX-B2 | GT→Pred | 93.30% | -5.75% | 5.43% | 22,146.8 | 0.9400 | 10.21% |
| CMX-B2 | Pred→Pred | 93.17% | -5.59% | 5.32% | 21,049.8 | 0.9458 | 10.19% |

*Ghi chú: Toàn bộ các cấu hình End-to-End trên Potsdam đều có xu hướng ước lượng thiếu nhẹ (Global RVE = |Bias|, từ -5.20% đến -7.43%), xuất phát chủ yếu từ sai số hệ thống -6.61% của Pred nDSM (Oracle).*

---

## Bảng V2B. Phân rã 100% nguồn sai số End-to-End và lớp gây rò rỉ FP trên Potsdam (× Pred nDSM)

| Kiến trúc | Đầu vào | Biên 5px | Lõi/Xa biên | Height-TP | FP Clutter | FP Imp | FP Tree |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GT Mask | Oracle (DSM2DTM) | 0.0% | 0.0% | 100.0% | — | — | — |
| UNet-R34 | RGB | 14.4% | 32.1% | 53.5% | 48.0% | 27.7% | 7.8% |
| UNet-R34 | RGB+DSM | 15.5% | 23.5% | 61.0% | 49.1% | 27.3% | 7.8% |
| UNet-R34 | RGB+GT nDSM | 16.1% | 19.2% | 64.7% | 47.1% | 29.6% | 8.1% |
| UNet-R34 | GT→Pred | 15.9% | 24.5% | 59.6% | 48.1% | 28.3% | 8.4% |
| UNet-R34 | Pred→Pred | 16.1% | 22.0% | 61.9% | 47.2% | 30.4% | 7.2% |
| SegFormer-B2 | RGB | 15.7% | 26.0% | 58.3% | 48.1% | 29.0% | 6.5% |
| SegFormer-B2 | RGB+DSM | 16.1% | 20.8% | 63.1% | 46.6% | 30.7% | 6.8% |
| SegFormer-B2 | RGB+GT nDSM | 16.4% | 18.5% | 65.2% | 47.8% | 30.1% | 6.4% |
| SegFormer-B2 | GT→Pred | 16.3% | 20.4% | 63.3% | 48.2% | 29.7% | 6.4% |
| SegFormer-B2 | Pred→Pred | 16.7% | 18.1% | 65.2% | 46.0% | 32.9% | 5.7% |
| ConvNeXtV2-T | RGB | 14.9% | 26.8% | 58.3% | 50.2% | 27.1% | 6.7% |
| ConvNeXtV2-T | RGB+DSM | 15.9% | 19.0% | 65.1% | 47.5% | 29.2% | 8.0% |
| ConvNeXtV2-T | RGB+GT nDSM | 16.0% | 18.5% | 65.5% | 48.6% | 29.2% | 7.0% |
| ConvNeXtV2-T | GT→Pred | 16.2% | 18.8% | 65.0% | 49.2% | 28.6% | 7.0% |
| ConvNeXtV2-T | Pred→Pred | 16.4% | 16.8% | 66.8% | 49.3% | 28.9% | 5.9% |
| CMX-B2 | RGB+DSM | 16.0% | 22.3% | 61.7% | 46.1% | 32.1% | 5.9% |
| CMX-B2 | RGB+GT nDSM | 15.9% | 19.2% | 64.9% | 50.1% | 26.9% | 7.2% |
| CMX-B2 | GT→Pred | 16.0% | 21.4% | 62.7% | 50.6% | 26.4% | 7.3% |
| CMX-B2 | Pred→Pred | 16.2% | 18.8% | 64.9% | 47.8% | 30.0% | 6.7% |

*Ghi chú: 3 cột Biên 5px + Lõi/Xa biên + Height-TP = 100% của E_abs. Ba cột cuối là tỷ trọng nguồn lớp GT gốc trong tổng thể tích cộng thừa FP (phần còn lại là LowVeg ~15% và Car <0.5%).*

---

## Bảng V3A. Sai số thể tích cấp khối công trình đơn lẻ trên Potsdam (534 khối ≥ 15 m², × GT nDSM)

| Kiến trúc | Đầu vào | Inst MAPE | Med APE | Inst R² | Thấp <8m | TB 8–15m | Cao >15m |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 7.22% | 1.23% | 0.9913 | 11.69% | 3.17% | 3.78% |
| UNet-R34 | RGB+DSM | 4.48% | 0.87% | 0.9961 | 7.2% | 2.21% | 1.55% |
| UNet-R34 | RGB+GT nDSM | 4.62% | 0.85% | 0.9981 | 7.72% | 2.06% | 1.15% |
| UNet-R34 | GT→Pred | 4.82% | 0.90% | 0.9952 | 7.9% | 2.23% | 1.62% |
| UNet-R34 | Pred→Pred | 4.67% | 0.82% | 0.9972 | 7.74% | 2.12% | 1.26% |
| SegFormer-B2 | RGB | 6.28% | 0.96% | 0.9960 | 10.36% | 2.69% | 2.64% |
| SegFormer-B2 | RGB+DSM | 4.35% | 0.80% | 0.9984 | 6.96% | 2.26% | 1.1% |
| SegFormer-B2 | RGB+GT nDSM | 5.60% | 0.97% | 0.9991 | 9.41% | 2.5% | 1.09% |
| SegFormer-B2 | GT→Pred | 5.80% | 0.99% | 0.9986 | 9.78% | 2.54% | 1.2% |
| SegFormer-B2 | Pred→Pred | 5.23% | 0.87% | **0.9993** | 8.91% | 2.26% | 0.82% |
| ConvNeXtV2-T | RGB | 6.08% | 1.11% | 0.9959 | 9.91% | 2.9% | 1.84% |
| ConvNeXtV2-T | RGB+DSM | 4.49% | 0.86% | 0.9992 | 7.5% | 2.07% | 0.8% |
| ConvNeXtV2-T | RGB+GT nDSM | 4.38% | 0.92% | 0.9987 | 7.9% | **1.35%** | 0.94% |
| ConvNeXtV2-T | GT→Pred | 5.19% | 0.97% | 0.9989 | 8.79% | 2.28% | 0.89% |
| ConvNeXtV2-T | Pred→Pred | 5.43% | 0.91% | 0.9992 | 9.28% | 2.34% | **0.73%** |
| CMX-B2 | RGB+DSM | 4.06% | **0.71%** | 0.9971 | 6.52% | 2.07% | 1.06% |
| CMX-B2 | RGB+GT nDSM | **3.85%** | 0.90% | 0.9980 | 6.01% | 2.12% | 1.15% |
| CMX-B2 | GT→Pred | 3.93% | 0.94% | 0.9967 | **5.91%** | 2.38% | 1.31% |
| CMX-B2 | Pred→Pred | 4.30% | 0.90% | 0.9987 | 6.84% | 2.26% | 1.09% |

---

## Bảng V3B. Sai số thể tích cấp khối công trình đơn lẻ trên Potsdam (534 khối ≥ 15 m², × Pred nDSM)

| Kiến trúc | Đầu vào | Inst MAPE | Med APE | Inst R² | Thấp <8m | TB 8–15m | Cao >15m |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GT Mask | Oracle (DSM2DTM) | 8.74% | 5.01% | 0.9821 | 11.96% | 5.97% | 5.63% |
| UNet-R34 | RGB | 14.31% | 6.90% | 0.9648 | 21.35% | 7.9% | 9.05% |
| UNet-R34 | RGB+DSM | 12.04% | 6.25% | 0.9705 | 17.73% | 7.06% | 6.87% |
| UNet-R34 | RGB+GT nDSM | 12.21% | 6.20% | 0.9763 | 18.21% | 7.01% | 6.57% |
| UNet-R34 | GT→Pred | 12.29% | 6.17% | 0.9735 | 18.33% | 7.03% | 6.76% |
| UNet-R34 | Pred→Pred | 12.13% | 6.06% | 0.9765 | 18.1% | **6.95%** | 6.55% |
| SegFormer-B2 | RGB | 13.44% | 6.39% | 0.9713 | 20.13% | 7.47% | 7.97% |
| SegFormer-B2 | RGB+DSM | 11.88% | 6.15% | 0.9745 | 17.39% | 7.15% | 6.52% |
| SegFormer-B2 | RGB+GT nDSM | 12.97% | 6.44% | 0.9773 | 19.51% | 7.36% | 6.56% |
| SegFormer-B2 | GT→Pred | 13.09% | 6.43% | 0.9767 | 19.75% | 7.36% | 6.58% |
| SegFormer-B2 | Pred→Pred | 12.58% | 6.23% | **0.9790** | 18.94% | 7.12% | 6.3% |
| ConvNeXtV2-T | RGB | 13.34% | 6.42% | 0.9700 | 19.87% | 7.68% | 7.18% |
| ConvNeXtV2-T | RGB+DSM | 12.02% | 6.02% | 0.9766 | 17.87% | 7.0% | 6.3% |
| ConvNeXtV2-T | RGB+GT nDSM | 12.22% | 6.15% | 0.9761 | 18.23% | 7.05% | 6.41% |
| ConvNeXtV2-T | GT→Pred | 12.55% | 6.20% | 0.9778 | 18.88% | 7.12% | 6.33% |
| ConvNeXtV2-T | Pred→Pred | 12.76% | 6.15% | 0.9782 | 19.27% | 7.19% | **6.26%** |
| CMX-B2 | RGB+DSM | 11.64% | **5.97%** | 0.9727 | 17.06% | 6.97% | 6.45% |
| CMX-B2 | RGB+GT nDSM | 11.53% | 6.27% | 0.9751 | 16.56% | 7.21% | 6.57% |
| CMX-B2 | GT→Pred | **11.49%** | 6.30% | 0.9749 | **16.48%** | 7.19% | 6.61% |
| CMX-B2 | Pred→Pred | 11.82% | 6.10% | 0.9767 | 17.23% | 7.18% | 6.52% |

*Ghi chú: Các khối công trình độc lập được tách bằng thuật toán 8-Connected Component Labeling trên GT Building Mask (lọc diện tích $\ge 15\text{ m}^2$). Sai số tập trung chủ yếu ở nhóm nhà thấp < 8 m.*

---

# PHẦN II. KẾT QUẢ THỂ TÍCH 3D TRÊN FLAIR-HUB CROSS-DOMAIN (1.231 MẢNH TEST, 20 cm/px)

## Bảng V4A. Độ chính xác thể tích riêng khâu phân đoạn trên FLAIR-HUB (Pred Mask × GT nDSM)

| Kiến trúc | Đầu vào | Bld IoU | Bias (%) | Patch MAPE | Med APE | Patch R² | E_abs/GT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 73.44% | -5.56% | 10.19% | 5.62% | 0.9742 | 17.83% |
| UNet-R34 | RGB+DSM | 77.02% | +1.64% | 8.78% | 4.59% | 0.9890 | 14.10% |
| UNet-R34 | RGB+GT nDSM | 76.22% | +9.11% | 8.58% | 4.65% | 0.2400 | 21.13% |
| UNet-R34 | GT→Pred | 59.48% | -18.80% | 23.55% | 16.45% | 0.9151 | 31.72% |
| UNet-R34 | Pred→Pred | 74.22% | -1.41% | 9.69% | 5.57% | 0.9800 | 16.77% |
| SegFormer-B2 | RGB | 74.68% | -2.79% | 8.73% | 5.19% | 0.9857 | 15.95% |
| SegFormer-B2 | RGB+DSM | 75.42% | +0.78% | 8.66% | 4.97% | 0.9806 | 15.17% |
| SegFormer-B2 | RGB+GT nDSM | 76.90% | +3.37% | 8.13% | **4.55%** | 0.9807 | 14.68% |
| SegFormer-B2 | GT→Pred | 68.52% | -7.44% | 13.65% | 7.97% | 0.9445 | 23.72% |
| SegFormer-B2 | Pred→Pred | 74.70% | -3.05% | 8.62% | 4.99% | 0.9830 | 16.31% |
| ConvNeXtV2-T | RGB | 74.71% | +2.83% | 8.82% | 4.94% | 0.6943 | 19.27% |
| ConvNeXtV2-T | RGB+DSM | 76.44% | -3.87% | 8.00% | 4.99% | **0.9915** | 13.91% |
| ConvNeXtV2-T | RGB+GT nDSM | 76.71% | +3.87% | 8.06% | 4.60% | 0.4630 | 18.80% |
| ConvNeXtV2-T | GT→Pred | 68.92% | -9.91% | 15.07% | 8.64% | 0.9606 | 22.80% |
| ConvNeXtV2-T | Pred→Pred | 75.25% | -1.01% | 8.80% | 4.99% | 0.8630 | 17.90% |
| CMX-B2 | RGB+DSM | **77.90%** | **+0.40%** | **7.60%** | 4.73% | 0.9902 | **13.33%** |
| CMX-B2 | RGB+GT nDSM | 77.87% | +3.35% | 8.24% | 4.63% | 0.9821 | 13.81% |
| CMX-B2 | GT→Pred | 68.01% | -8.92% | 15.00% | 8.78% | 0.9541 | 23.77% |
| CMX-B2 | Pred→Pred | 75.14% | -0.67% | 8.80% | 5.13% | 0.9840 | 15.40% |

*Ghi chú: `Patch MAPE` và `Med APE` tính trên các mảnh có $V_{\text{GT}} \ge 100\text{ m}^3$. Hai giá trị `Patch R²` giảm mạnh bất thường ở `UNet (0.2400)` và `ConvNeXtV2 (0.4630)` nhánh `GT nDSM` xuất phát từ hiện tượng outlier `FP Herbaceous` tại tỉnh `D012` (xem Bảng V4B).*

---

## Bảng V4B. Phân rã nguồn sai số, chênh lệch Cross-Domain (D012/D083) và lớp gây FP (× GT nDSM)

| Kiến trúc | Đầu vào | Biên 2px | Biên 6px | D012 E_abs | D083 E_abs | FP Imp | FP Herb |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 27.4% | 50.8% | 18.9% | 16.58% | 69.7% | 12.2% |
| UNet-R34 | RGB+DSM | 32.1% | 58.1% | 13.8% | 14.45% | 69.2% | 12.8% |
| UNet-R34 | RGB+GT nDSM | 22.1% | 39.4% | 26.64% | 14.72% | 35.4% | 53.9% |
| UNet-R34 | GT→Pred | 17.6% | 38.4% | 32.2% | 31.16% | 65.3% | 16.4% |
| UNet-R34 | Pred→Pred | 28.1% | 52.7% | 17.09% | 16.4% | 69.2% | 13.4% |
| SegFormer-B2 | RGB | 31.2% | 57.5% | 16.26% | 15.59% | 68.0% | 12.5% |
| SegFormer-B2 | RGB+DSM | 33.0% | 60.3% | 15.45% | 14.84% | 70.2% | 12.4% |
| SegFormer-B2 | RGB+GT nDSM | 33.9% | 61.3% | 14.75% | 14.6% | 65.4% | 18.2% |
| SegFormer-B2 | GT→Pred | 22.8% | 46.3% | 24.16% | 23.21% | 68.7% | 14.1% |
| SegFormer-B2 | Pred→Pred | 30.9% | 57.5% | 16.56% | 16.02% | 69.3% | 13.2% |
| ConvNeXtV2-T | RGB | 24.7% | 44.8% | 23.19% | 14.7% | 40.0% | 48.2% |
| ConvNeXtV2-T | RGB+DSM | 32.8% | 58.0% | 13.65% | 14.2% | 67.7% | 14.4% |
| ConvNeXtV2-T | RGB+GT nDSM | 24.3% | 42.8% | 23.37% | 13.49% | 34.9% | 56.0% |
| ConvNeXtV2-T | GT→Pred | 22.9% | 46.0% | 23.27% | 22.26% | 68.7% | 14.1% |
| ConvNeXtV2-T | Pred→Pred | 26.2% | 47.7% | 20.52% | 14.85% | 45.2% | 41.5% |
| CMX-B2 | RGB+DSM | 33.4% | 59.4% | 13.1% | 13.59% | 68.5% | 12.7% |
| CMX-B2 | RGB+GT nDSM | 33.6% | 60.1% | 13.79% | 13.84% | 63.8% | 19.1% |
| CMX-B2 | GT→Pred | 22.2% | 45.7% | 24.5% | 22.92% | 67.5% | 14.3% |
| CMX-B2 | Pred→Pred | 30.7% | 57.0% | 15.91% | 14.81% | 68.2% | 13.4% |

*Ghi chú: Dải biên 2 px = 40 cm (chuẩn BIoU FLAIR), 6 px = 1.2 m. Hai cột cuối là tỷ trọng Impervious và Herbaceous trong tổng thể tích FP (nhóm Tree chiếm 5.5–12.7%, Pervious 3.0–7.4%).*

---

## Bảng V5A. Độ chính xác thể tích End-to-End trên FLAIR-HUB (Mask × Pred nDSM [DSM2DTM Zero-Shot])

| Kiến trúc | Đầu vào | Bias (%) | Patch MAPE | Patch R² | E_abs/GT | D012 Bias | D083 Bias |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GT Mask | Oracle (DSM2DTM) | -67.04% | 78.88% | 0.3051 | 82.38% | -65.48% | -68.85% |
| UNet-R34 | RGB | -68.39% | 81.16% | 0.2673 | 86.49% | -67.66% | -69.25% |
| UNet-R34 | RGB+DSM | -66.17% | 79.60% | 0.3101 | 85.59% | -64.41% | -68.20% |
| UNet-R34 | RGB+GT nDSM | -66.75% | 79.24% | 0.3120 | 85.13% | -64.80% | -69.02% |
| UNet-R34 | GT→Pred | -63.70% | 86.03% | 0.2970 | 89.29% | -62.38% | -65.24% |
| UNet-R34 | Pred→Pred | -65.85% | 79.67% | 0.3145 | 86.04% | -64.57% | -67.34% |
| SegFormer-B2 | RGB | -67.74% | 80.30% | 0.2860 | 85.96% | -66.68% | -68.97% |
| SegFormer-B2 | RGB+DSM | -66.30% | 79.97% | 0.3098 | 85.90% | -64.92% | -67.90% |
| SegFormer-B2 | RGB+GT nDSM | -66.35% | 79.49% | 0.3169 | 85.49% | -64.52% | -68.48% |
| SegFormer-B2 | GT→Pred | -63.71% | 83.18% | 0.3158 | 88.39% | -62.30% | -65.35% |
| SegFormer-B2 | Pred→Pred | -67.28% | 80.73% | 0.2965 | 86.18% | -65.76% | -69.05% |
| ConvNeXtV2-T | RGB | -67.49% | 79.31% | 0.3021 | 85.58% | -66.40% | -68.76% |
| ConvNeXtV2-T | RGB+DSM | -68.08% | 79.14% | 0.2949 | 84.97% | -66.68% | -69.70% |
| ConvNeXtV2-T | RGB+GT nDSM | -68.00% | **78.87%** | 0.3024 | **84.60%** | -66.19% | -70.11% |
| ConvNeXtV2-T | GT→Pred | -65.52% | 81.24% | 0.3026 | 87.28% | -63.77% | -67.55% |
| ConvNeXtV2-T | Pred→Pred | -67.27% | 80.23% | 0.2980 | 85.83% | -65.97% | -68.79% |
| CMX-B2 | RGB+DSM | -66.74% | 79.27% | 0.3101 | 85.21% | -65.36% | -68.34% |
| CMX-B2 | RGB+GT nDSM | -66.35% | 78.96% | **0.3208** | 85.13% | -64.34% | -68.69% |
| CMX-B2 | GT→Pred | **-63.62%** | 81.91% | 0.3200 | 88.23% | -61.88% | -65.66% |
| CMX-B2 | Pred→Pred | -66.12% | 80.60% | 0.3094 | 86.23% | -64.77% | -67.69% |

*Ghi chú: Do DSM2DTM chạy zero-shot từ Potsdam (5 cm phẳng) sang FLAIR-HUB (20 cm núi dốc) bị thiếu hụt chiều cao nặng (MAE = 4.00 m, Bias = -2.65 m), ngay cả GT Mask (Oracle) đã hụt -67.04% thể tích thực.*

---

## Bảng V5B. Phân rã 100% nguồn sai số End-to-End và lớp gây FP trên FLAIR-HUB (× Pred nDSM)

| Kiến trúc | Đầu vào | Biên 2px | Ngoài biên | Height-TP | FP Imp | FP Tree | FP Herb |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GT Mask | Oracle (DSM2DTM) | 0.0% | 0.0% | 100.0% | — | — | — |
| UNet-R34 | RGB | 3.7% | 12.8% | 83.5% | 67.1% | 10.9% | 12.1% |
| UNet-R34 | RGB+DSM | 3.1% | 7.7% | 89.2% | 69.0% | 11.4% | 12.0% |
| UNet-R34 | RGB+GT nDSM | 3.1% | 7.1% | 89.8% | 63.9% | 12.7% | 14.1% |
| UNet-R34 | GT→Pred | 5.1% | 29.7% | 65.2% | 63.9% | 10.0% | 14.3% |
| UNet-R34 | Pred→Pred | 3.4% | 11.0% | 85.6% | 67.8% | 12.5% | 13.1% |
| SegFormer-B2 | RGB | 3.8% | 10.1% | 86.2% | 64.1% | 13.6% | 13.3% |
| SegFormer-B2 | RGB+DSM | 3.5% | 8.5% | 88.0% | 66.3% | 12.8% | 12.8% |
| SegFormer-B2 | RGB+GT nDSM | 3.3% | 6.7% | 90.0% | 66.0% | 14.1% | 14.0% |
| SegFormer-B2 | GT→Pred | 4.4% | 19.3% | 76.3% | 67.1% | 12.5% | 12.8% |
| SegFormer-B2 | Pred→Pred | 3.9% | 10.6% | 85.5% | 67.5% | 13.1% | 12.8% |
| ConvNeXtV2-T | RGB | 3.4% | 9.0% | 87.6% | 61.9% | 15.1% | 14.4% |
| ConvNeXtV2-T | RGB+DSM | 3.8% | 8.9% | 87.2% | 64.6% | 11.6% | 12.8% |
| ConvNeXtV2-T | RGB+GT nDSM | 3.6% | 7.5% | 88.9% | 66.7% | 13.2% | 13.3% |
| ConvNeXtV2-T | GT→Pred | 4.4% | 18.9% | 76.7% | 68.9% | 9.7% | 13.5% |
| ConvNeXtV2-T | Pred→Pred | 3.7% | 10.3% | 86.0% | 62.8% | 13.6% | 15.0% |
| CMX-B2 | RGB+DSM | 3.1% | 7.5% | 89.4% | 65.7% | 14.7% | 13.0% |
| CMX-B2 | RGB+GT nDSM | 3.1% | 6.3% | 90.6% | 64.4% | 14.0% | 14.1% |
| CMX-B2 | GT→Pred | 4.4% | 20.1% | 75.6% | 63.7% | 13.4% | 14.3% |
| CMX-B2 | Pred→Pred | 3.4% | 9.6% | 86.9% | 66.1% | 12.5% | 14.0% |

*Ghi chú: 3 cột Biên 2px + Ngoài biên + Height-TP = 100% của E_abs. Sai số độ cao thượng nguồn Height-TP chiếm tới 85.5–90.6% tổng sai số thể tích End-to-End trên địa hình núi dốc.*
