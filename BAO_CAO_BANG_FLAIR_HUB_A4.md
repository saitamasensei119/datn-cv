# Bộ Bảng Báo Cáo Phân Đoạn Ngữ Nghĩa Trên FLAIR-HUB (Chuẩn Trang A4 Dạng Dọc)

> **Hướng dẫn dán vào Word (A4 dọc, lề trái 3 cm, phải 2 cm, vùng in 16 cm):**
> - Toàn bộ các bảng dưới đây đã được tách gọn còn **6–8 cột**, tên đầu vào viết chuẩn gọn (`RGB`, `RGB+DSM`, `RGB+GT nDSM`, `GT→Pred`, `Pred→Pred`) để **không bị tràn lề hay vỡ dòng**.
> - Khuyến nghị font bảng trong Word: **Times New Roman cỡ 10 pt** (hoặc **9.5 pt** với các bảng 8 cột), căn giữa các cột số, bật *AutoFit to Window*.
> - Nguồn số liệu đối chiếu 100% từ [`flair_summary_report.md`](file:///d:/datn%20cv/flair_summary_report.md) (1.231 mảnh Test Cross-Domain `D012-2019` & `D083-2020`, checkpoint `best_miou12`, BIoU `d = 2 px = 40 cm`).
> - *Quy ước viết tắt:* `GT→Pred` = Train bằng GT nDSM, Test trên Pred nDSM (zero-shot); `Pred→Pred` = Train và Test đều bằng Pred nDSM; `CMX-B2` dùng chung baseline `RGB` của `SegFormer-B2` (cùng khung xương `nvidia/mit-b2`).

---

## Bảng 1A. Hiệu năng tổng thể và phân nhóm lớp trên tập Test Cross-Domain FLAIR-HUB (1.231 mảnh)

| Kiến trúc | Đầu vào | Val mIoU-12 | Test mIoU-12 | Gap | Height-4 | Ground-5 | Agri-3 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 53.18% | 43.56% | +9.62% | 44.61% | 44.86% | 40.00% |
| UNet-R34 | RGB+DSM | 55.81% | 46.24% | +9.57% | 46.26% | 49.51% | 40.75% |
| UNet-R34 | RGB+GT nDSM | 54.77% | 45.59% | +9.18% | 45.64% | 47.91% | 41.68% |
| UNet-R34 | GT→Pred | 54.77% | 39.41% | +15.36% | 36.39% | 41.16% | 40.53% |
| UNet-R34 | Pred→Pred | 53.95% | 45.09% | +8.86% | 44.02% | 47.97% | 41.70% |
| SegFormer-B2 | RGB | 57.25% | 46.21% | +11.04% | 46.61% | 48.94% | 41.12% |
| SegFormer-B2 | RGB+DSM | 56.27% | 47.39% | +8.88% | 46.15% | 52.03% | 41.30% |
| SegFormer-B2 | RGB+GT nDSM | 56.97% | 47.92% | +9.05% | 46.81% | 52.47% | 41.82% |
| SegFormer-B2 | GT→Pred | 56.97% | 44.64% | +12.33% | 40.73% | 50.64% | 39.84% |
| SegFormer-B2 | Pred→Pred | 56.63% | 47.52% | +9.11% | 45.78% | 50.87% | 44.25% |
| ConvNeXtV2-T | RGB | 55.70% | 47.18% | +8.52% | 44.10% | 51.19% | **44.59%** |
| ConvNeXtV2-T | RGB+DSM | 55.03% | **48.36%** | **+6.67%** | 47.33% | 52.06% | 43.58% |
| ConvNeXtV2-T | RGB+GT nDSM | 55.77% | 47.92% | +7.85% | 46.04% | 51.83% | 43.90% |
| ConvNeXtV2-T | GT→Pred | 55.77% | 44.27% | +11.50% | 39.31% | 49.38% | 42.36% |
| ConvNeXtV2-T | Pred→Pred | 56.02% | 46.15% | +9.87% | 43.73% | 49.09% | 44.49% |
| CMX-B2 | RGB+DSM | 56.75% | 47.86% | +8.89% | 46.73% | **54.09%** | 38.99% |
| CMX-B2 | RGB+GT nDSM | **58.60%** | 48.09% | +10.51% | **47.66%** | 52.01% | 42.13% |
| CMX-B2 | GT→Pred | 58.60% | 45.68% | +12.92% | 42.17% | 50.48% | 42.35% |
| CMX-B2 | Pred→Pred | 56.71% | 45.63% | +11.08% | 45.98% | 50.24% | 37.48% |

*Ghi chú: `Gap = Val mIoU-12 − Test mIoU-12` (càng nhỏ càng tổng quát Cross-Domain tốt). `Height-4`: Building, Deciduous, Coniferous, Brushwood; `Ground-5`: Impervious, Pervious, Bare soil, Water, Herbaceous; `Agri-3`: Agricultural, Plowed, Vineyard.*

---

## Bảng 1B. Chỉ số lớp Tòa nhà (Building), độ sắc nét đường viền (BIoU, d = 2 px) và chỉ số toàn cục

| Kiến trúc | Đầu vào | Best Ep | Bld IoU | Bld BIoU | mBIoU-12 | mF1-12 | OA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 72 | 73.44% | 22.28% | 8.33% | 58.38% | 61.63% |
| UNet-R34 | RGB+DSM | 83 | 77.02% | **25.94%** | 9.79% | 60.80% | 63.91% |
| UNet-R34 | RGB+GT nDSM | 65 | 76.22% | 24.34% | 9.46% | 60.29% | 63.58% |
| UNet-R34 | GT→Pred | 65 | 59.48% | 17.25% | 7.21% | 54.76% | 56.83% |
| UNet-R34 | Pred→Pred | 83 | 74.23% | 23.99% | 9.40% | 59.90% | 62.45% |
| SegFormer-B2 | RGB | 64 | 74.68% | 21.62% | 9.24% | 61.71% | 64.60% |
| SegFormer-B2 | RGB+DSM | 75 | 75.42% | 21.66% | 9.39% | 62.35% | 64.03% |
| SegFormer-B2 | RGB+GT nDSM | 75 | 76.90% | 22.35% | 9.61% | 62.99% | 64.53% |
| SegFormer-B2 | GT→Pred | 75 | 68.52% | 18.93% | 8.78% | 59.97% | 60.33% |
| SegFormer-B2 | Pred→Pred | 50 | 74.70% | 21.43% | 9.23% | 62.71% | 64.08% |
| ConvNeXtV2-T | RGB | 49 | 74.71% | 23.36% | 10.20% | 61.80% | 63.51% |
| ConvNeXtV2-T | RGB+DSM | 37 | 76.44% | 24.59% | 10.16% | 63.01% | 64.74% |
| ConvNeXtV2-T | RGB+GT nDSM | 39 | 76.71% | 24.51% | 10.02% | 62.49% | 64.43% |
| ConvNeXtV2-T | GT→Pred | 39 | 68.92% | 20.47% | 9.10% | 59.18% | 59.84% |
| ConvNeXtV2-T | Pred→Pred | 42 | 75.25% | 23.93% | 9.91% | 61.02% | 63.49% |
| CMX-B2 | RGB+DSM | 58 | **77.90%** | 25.87% | **10.97%** | 62.80% | 64.60% |
| CMX-B2 | RGB+GT nDSM | 42 | 77.87% | 24.79% | 10.60% | **63.05%** | **65.47%** |
| CMX-B2 | GT→Pred | 42 | 68.01% | 19.57% | 9.70% | 61.02% | 62.33% |
| CMX-B2 | Pred→Pred | 45 | 75.14% | 23.41% | 10.51% | 60.97% | 63.88% |

---

## Bảng 2. Mức tăng/giảm (Δ) do dữ liệu độ cao và độ phục hồi khi huấn luyện lại trên Pred nDSM

| Kiến trúc | Đầu vào | Test mIoU | ΔmIoU vs RGB | ΔBld vs RGB | ΔmIoU vs DSM | ΔmIoU vs GT | Phục hồi* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB+DSM | 46.24% | +2.68% | +3.58% | — | — | — |
| UNet-R34 | RGB+GT nDSM | 45.59% | +2.03% | +2.78% | -0.65% | — | — |
| UNet-R34 | GT→Pred | 39.41% | -4.15% | -13.96% | -6.83% | -6.18% | — |
| UNet-R34 | Pred→Pred | 45.09% | +1.53% | +0.79% | -1.15% | -0.50% | **+5.68%** |
| SegFormer-B2 | RGB+DSM | 47.39% | +1.18% | +0.74% | — | — | — |
| SegFormer-B2 | RGB+GT nDSM | 47.92% | +1.71% | +2.22% | **+0.53%** | — | — |
| SegFormer-B2 | GT→Pred | 44.64% | -1.57% | -6.16% | -2.75% | -3.28% | — |
| SegFormer-B2 | Pred→Pred | 47.52% | +1.31% | +0.02% | +0.13% | -0.40% | +2.88% |
| ConvNeXtV2-T | RGB+DSM | 48.36% | +1.18% | +1.73% | — | — | — |
| ConvNeXtV2-T | RGB+GT nDSM | 47.92% | +0.74% | +2.00% | -0.44% | — | — |
| ConvNeXtV2-T | GT→Pred | 44.27% | -2.91% | -5.79% | -4.09% | -3.65% | — |
| ConvNeXtV2-T | Pred→Pred | 46.15% | -1.03% | +0.54% | -2.21% | -1.77% | +1.88% |
| CMX-B2 | RGB+DSM | 47.86% | +1.65% | +3.22% | — | — | — |
| CMX-B2 | RGB+GT nDSM | 48.09% | +1.88% | +3.19% | +0.23% | — | — |
| CMX-B2 | GT→Pred | 45.68% | -0.53% | -6.67% | -2.18% | -2.41% | — |
| CMX-B2 | Pred→Pred | 45.63% | -0.58% | +0.46% | -2.23% | -2.46% | -0.05% |

*Ghi chú: `Phục hồi* = Test mIoU(Pred→Pred) − Test mIoU(GT→Pred)`. `CMX-B2` đối chiếu `vs RGB` với baseline `SegFormer-B2 (RGB)` (`46.21%`, `Bld 74.68%`).*

---

## Bảng 3. Phân tích tổng quát hóa Cross-Domain theo từng tỉnh Test (`D012-2019` và `D083-2020`)

| Kiến trúc | Đầu vào | Test chung | Gap | D012 mIoU | D012 Bld | D083 mIoU | D083 Bld |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 43.56% | +9.62% | 41.19% | 74.39% | 39.40% | 72.72% |
| UNet-R34 | RGB+DSM | 46.24% | +9.57% | 44.69% | 79.59% | 40.76% | 75.07% |
| UNet-R34 | RGB+GT nDSM | 45.59% | +9.18% | 44.14% | 77.99% | 40.69% | 74.83% |
| UNet-R34 | GT→Pred | 39.41% | +15.36% | 38.20% | 60.29% | 34.50% | 58.86% |
| UNet-R34 | Pred→Pred | 45.09% | +8.86% | 43.17% | 76.21% | 40.31% | 72.75% |
| SegFormer-B2 | RGB | 46.21% | +11.04% | 44.33% | 76.41% | 43.33% | 73.41% |
| SegFormer-B2 | RGB+DSM | 47.39% | +8.88% | 47.25% | 77.64% | 42.07% | 73.77% |
| SegFormer-B2 | RGB+GT nDSM | 47.92% | +9.05% | 47.50% | 79.48% | 42.69% | 74.93% |
| SegFormer-B2 | GT→Pred | 44.64% | +12.33% | 44.53% | 69.33% | 39.69% | 67.91% |
| SegFormer-B2 | Pred→Pred | 47.52% | +9.11% | 46.31% | 76.19% | 42.94% | 73.57% |
| ConvNeXtV2-T | RGB | 47.18% | +8.52% | 44.06% | 76.54% | 43.06% | 73.34% |
| ConvNeXtV2-T | RGB+DSM | **48.36%** | **+6.67%** | 43.85% | 78.80% | **44.57%** | 74.65% |
| ConvNeXtV2-T | RGB+GT nDSM | 47.92% | +7.85% | **48.83%** | 78.58% | 43.56% | 75.25% |
| ConvNeXtV2-T | GT→Pred | 44.27% | +11.50% | 40.73% | 69.20% | 40.83% | 68.69% |
| ConvNeXtV2-T | Pred→Pred | 46.15% | +9.87% | 43.16% | 76.58% | 42.56% | 74.25% |
| CMX-B2 | RGB+DSM | 47.86% | +8.89% | 46.59% | 80.72% | 43.64% | **75.81%** |
| CMX-B2 | RGB+GT nDSM | 48.09% | +10.51% | 46.43% | **80.82%** | 43.89% | 75.61% |
| CMX-B2 | GT→Pred | 45.68% | +12.92% | 43.36% | 68.11% | 41.55% | 67.94% |
| CMX-B2 | Pred→Pred | 45.63% | +11.08% | 43.83% | 77.10% | 42.40% | 73.70% |

*Ghi chú: `D012-2019` gồm 501 mảnh, `D083-2020` gồm 730 mảnh (cả hai đều chưa từng xuất hiện trong tập Train/Val).*

---

## Bảng 4A. Chi tiết IoU (%) nhóm 4 lớp Nhạy độ cao (`Height-4`) trên FLAIR-HUB

| Kiến trúc | Đầu vào | Building | Deciduous | Coniferous | Brushwood | TB Height-4 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 73.44 | 48.27 | 32.98 | 23.74 | 44.61 |
| UNet-R34 | RGB+DSM | 77.02 | **51.65** | 30.32 | 26.05 | 46.26 |
| UNet-R34 | RGB+GT nDSM | 76.22 | 50.38 | 31.94 | 24.00 | 45.64 |
| UNet-R34 | GT→Pred | 59.48 | 42.16 | 24.79 | 19.16 | 36.39 |
| UNet-R34 | Pred→Pred | 74.23 | 49.59 | 27.48 | 24.79 | 44.02 |
| SegFormer-B2 | RGB | 74.68 | 51.05 | 33.35 | 27.38 | 46.61 |
| SegFormer-B2 | RGB+DSM | 75.42 | 50.54 | 31.81 | 26.84 | 46.15 |
| SegFormer-B2 | RGB+GT nDSM | 76.90 | 49.94 | 32.76 | **27.64** | 46.81 |
| SegFormer-B2 | GT→Pred | 68.52 | 43.17 | 27.07 | 24.16 | 40.73 |
| SegFormer-B2 | Pred→Pred | 74.70 | 51.04 | 30.55 | 26.82 | 45.78 |
| ConvNeXtV2-T | RGB | 74.71 | 50.26 | 26.44 | 25.00 | 44.10 |
| ConvNeXtV2-T | RGB+DSM | 76.44 | 50.21 | **37.91** | 24.76 | 47.33 |
| ConvNeXtV2-T | RGB+GT nDSM | 76.71 | 51.26 | 29.82 | 26.38 | 46.04 |
| ConvNeXtV2-T | GT→Pred | 68.92 | 44.33 | 21.47 | 22.52 | 39.31 |
| ConvNeXtV2-T | Pred→Pred | 75.25 | 50.25 | 25.15 | 24.25 | 43.73 |
| CMX-B2 | RGB+DSM | **77.90** | 50.76 | 31.78 | 26.45 | 46.73 |
| CMX-B2 | RGB+GT nDSM | 77.87 | 51.60 | 34.62 | 26.55 | **47.66** |
| CMX-B2 | GT→Pred | 68.01 | 48.09 | 29.64 | 22.93 | 42.17 |
| CMX-B2 | Pred→Pred | 75.14 | 50.71 | 32.62 | 25.46 | 45.98 |

---

## Bảng 4B. Chi tiết IoU (%) nhóm 5 lớp Bề mặt nền (`Ground-5`) trên FLAIR-HUB

| Kiến trúc | Đầu vào | Impervious | Pervious | Bare soil | Water | Herbaceous | TB Ground-5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 59.78 | 29.00 | 20.52 | 68.69 | 46.29 | 44.86 |
| UNet-R34 | RGB+DSM | 61.21 | 31.26 | 25.97 | 80.32 | 48.81 | 49.51 |
| UNet-R34 | RGB+GT nDSM | 62.37 | 29.46 | 27.13 | 72.11 | 48.48 | 47.91 |
| UNet-R34 | GT→Pred | 54.78 | 29.78 | 21.24 | 55.57 | 44.44 | 41.16 |
| UNet-R34 | Pred→Pred | 60.15 | 31.81 | 25.59 | 74.33 | 47.98 | 47.97 |
| SegFormer-B2 | RGB | 61.66 | 36.25 | 36.31 | 60.05 | 50.44 | 48.94 |
| SegFormer-B2 | RGB+DSM | 62.42 | 34.74 | 35.07 | 78.50 | 49.44 | 52.03 |
| SegFormer-B2 | RGB+GT nDSM | 63.07 | 35.81 | 37.26 | 75.76 | 50.46 | 52.47 |
| SegFormer-B2 | GT→Pred | 59.94 | 35.14 | 35.49 | 73.18 | 49.45 | 50.64 |
| SegFormer-B2 | Pred→Pred | 62.05 | 35.95 | 36.82 | 70.60 | 48.92 | 50.87 |
| ConvNeXtV2-T | RGB | 62.84 | 32.24 | 32.28 | 78.43 | 50.15 | 51.19 |
| ConvNeXtV2-T | RGB+DSM | 63.81 | 30.57 | 35.25 | 79.87 | 50.79 | 52.06 |
| ConvNeXtV2-T | RGB+GT nDSM | 63.33 | 34.31 | 31.02 | **80.71** | 49.78 | 51.83 |
| ConvNeXtV2-T | GT→Pred | 60.10 | 34.18 | 31.48 | 72.26 | 48.88 | 49.38 |
| ConvNeXtV2-T | Pred→Pred | 63.19 | 32.39 | 31.76 | 68.50 | 49.61 | 49.09 |
| CMX-B2 | RGB+DSM | 63.73 | **37.09** | **42.69** | 77.12 | 49.80 | **54.09** |
| CMX-B2 | RGB+GT nDSM | **64.66** | 36.06 | 36.84 | 71.71 | **50.80** | 52.01 |
| CMX-B2 | GT→Pred | 60.30 | 36.31 | 37.61 | 68.38 | 49.79 | 50.48 |
| CMX-B2 | Pred→Pred | 62.40 | 34.50 | 37.23 | 67.71 | 49.38 | 50.24 |

---

## Bảng 4C. Chi tiết IoU (%) nhóm 3 lớp Nông nghiệp / Hiếm (`Agri-3`) và tổng `mIoU-12`

| Kiến trúc | Đầu vào | Agricultural | Plowed | Vineyard | TB Agri-3 | mIoU-12 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 16.61 | 44.78 | 58.60 | 40.00 | 43.56 |
| UNet-R34 | RGB+DSM | 18.72 | 43.22 | 60.32 | 40.75 | 46.24 |
| UNet-R34 | RGB+GT nDSM | 16.26 | 50.74 | 58.03 | 41.68 | 45.59 |
| UNet-R34 | GT→Pred | 17.54 | 48.97 | 55.07 | 40.53 | 39.41 |
| UNet-R34 | Pred→Pred | 19.21 | 46.10 | 59.79 | 41.70 | 45.09 |
| SegFormer-B2 | RGB | 21.25 | 43.14 | 58.97 | 41.12 | 46.21 |
| SegFormer-B2 | RGB+DSM | 19.78 | **52.19** | 51.93 | 41.30 | 47.39 |
| SegFormer-B2 | RGB+GT nDSM | 21.30 | 49.57 | 54.59 | 41.82 | 47.92 |
| SegFormer-B2 | GT→Pred | 20.51 | 47.02 | 51.99 | 39.84 | 44.64 |
| SegFormer-B2 | Pred→Pred | 22.25 | 51.53 | 58.96 | 44.25 | 47.52 |
| ConvNeXtV2-T | RGB | 20.77 | 47.39 | 65.60 | **44.59** | 47.18 |
| ConvNeXtV2-T | RGB+DSM | 19.94 | 46.03 | 64.77 | 43.58 | **48.36** |
| ConvNeXtV2-T | RGB+GT nDSM | 19.55 | 48.64 | 63.50 | 43.90 | 47.92 |
| ConvNeXtV2-T | GT→Pred | 19.30 | 45.07 | 62.71 | 42.36 | 44.27 |
| ConvNeXtV2-T | Pred→Pred | **23.46** | 41.68 | **68.33** | 44.49 | 46.15 |
| CMX-B2 | RGB+DSM | 20.41 | 39.50 | 57.06 | 38.99 | 47.86 |
| CMX-B2 | RGB+GT nDSM | 18.75 | 49.78 | 57.85 | 42.13 | 48.09 |
| CMX-B2 | GT→Pred | 19.71 | 48.81 | 58.54 | 42.35 | 45.68 |
| CMX-B2 | Pred→Pred | 21.62 | 36.73 | 54.09 | 37.48 | 45.63 |

---

## Bảng 5. Đối chiếu chiến lược chọn Checkpoint `best_miou12` và `best_building_iou`

| Kiến trúc | Đầu vào | Ep (M12) | mIoU-12 (M12) | Ep (Bld) | mIoU-12 (Bld) | ΔmIoU-12 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 72 | 43.56% | 70 | 44.18% | +0.62% |
| UNet-R34 | RGB+DSM | 83 | 46.24% | 58 | 47.39% | +1.15% |
| UNet-R34 | RGB+GT nDSM | 65 | 45.59% | 89 | 47.02% | +1.43% |
| UNet-R34 | GT→Pred | 65 | 39.41% | 89 | 40.17% | +0.76% |
| UNet-R34 | Pred→Pred | 83 | 45.09% | 93 | 45.28% | +0.19% |
| SegFormer-B2 | RGB | 64 | 46.21% | 45 | 46.07% | -0.14% |
| SegFormer-B2 | RGB+DSM | 75 | 47.39% | 77 | 48.54% | +1.15% |
| SegFormer-B2 | RGB+GT nDSM | 75 | 47.92% | 76 | 47.96% | +0.04% |
| SegFormer-B2 | GT→Pred | 75 | 44.64% | 76 | 44.69% | +0.05% |
| SegFormer-B2 | Pred→Pred | 50 | 47.52% | 63 | 47.09% | -0.43% |
| ConvNeXtV2-T | RGB | 49 | 47.18% | 76 | 47.49% | +0.31% |
| ConvNeXtV2-T | RGB+DSM | 37 | 48.36% | 68 | **49.18%** | +0.82% |
| ConvNeXtV2-T | RGB+GT nDSM | 39 | 47.92% | 58 | 48.75% | +0.83% |
| ConvNeXtV2-T | GT→Pred | 39 | 44.27% | 58 | 44.88% | +0.61% |
| ConvNeXtV2-T | Pred→Pred | 42 | 46.15% | 68 | 46.91% | +0.76% |
| CMX-B2 | RGB+DSM | 58 | 47.86% | 54 | 48.55% | +0.69% |
| CMX-B2 | RGB+GT nDSM | 42 | 48.09% | 54 | 47.10% | -0.99% |
| CMX-B2 | GT→Pred | 42 | 45.68% | 54 | 44.23% | -1.45% |
| CMX-B2 | Pred→Pred | 45 | 45.63% | 58 | 47.01% | +1.38% |

*Ghi chú: `ΔmIoU-12 = mIoU-12(best_building_iou) − mIoU-12(best_miou12)`. 15/19 cấu hình đạt Test mIoU-12 cao hơn khi chọn checkpoint theo `Val Building IoU` (ít chịu nhiễu bởi các lớp siêu hiếm trên tập Val).*

---

## Bảng 6. Chi phí tính toán và hiệu quả huấn luyện 100 Epochs trên GPU NVIDIA RTX 5070 Ti (16 GB)

| Kiến trúc | Đầu vào | Params (M) | VRAM Train (GB) | VRAM Infer (GB) | Train 100ep (phút) | Tới Best (giờ) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| UNet-R34 | RGB | 29.24 | **4.50** | **2.47** | **46.6** | 0.56 |
| UNet-R34 | RGB+DSM | 54.50 | 5.87 | 2.79 | 66.4 | 0.92 |
| UNet-R34 | RGB+GT nDSM | 54.50 | 5.87 | 2.79 | 68.2 | 0.74 |
| UNet-R34 | Pred→Pred | 54.50 | 5.87 | 2.79 | 68.1 | 0.94 |
| SegFormer-B2 | RGB | **27.36** | 7.82 | 4.76 | 62.8 | 0.67 |
| SegFormer-B2 | RGB+DSM | **27.36** | 7.86 | 4.79 | 64.5 | 0.81 |
| SegFormer-B2 | RGB+GT nDSM | **27.36** | 7.86 | 4.79 | 64.6 | 0.81 |
| SegFormer-B2 | Pred→Pred | **27.36** | 7.86 | 4.79 | 64.5 | **0.54** |
| ConvNeXtV2-T | RGB | 37.54 | 9.56 | 4.27 | 98.2 | 0.80 |
| ConvNeXtV2-T | RGB+DSM | 37.54 | 9.60 | 4.31 | 98.8 | 0.61 |
| ConvNeXtV2-T | RGB+GT nDSM | 37.54 | 9.60 | 4.31 | 99.9 | 0.65 |
| ConvNeXtV2-T | Pred→Pred | 37.54 | 9.60 | 4.31 | 99.9 | 0.70 |
| CMX-B2 | RGB+DSM | 65.46 | 12.07 | 4.97 | 112.5 | 1.09 |
| CMX-B2 | RGB+GT nDSM | 65.46 | 12.07 | 4.97 | 112.8 | 0.79 |
| CMX-B2 | Pred→Pred | 65.46 | 12.07 | 4.97 | 113.4 | 0.85 |

---

## Bảng 7. Chất lượng thượng nguồn của `Predicted nDSM` (DSM2DTM Zero-Shot so với GT nDSM IGN)

| Tập / Tỉnh | Số mảnh | MAE (m) | RMSE (m) | Bias (m) | P95 Abs (m) | Pearson r |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TRAIN (Tổng)** | 2.196 | 4.875 | 8.150 | -2.282 | 17.486 | 0.1903 |
| ↳ train / D004-2021 | 557 | 4.710 | 7.884 | -2.042 | 16.553 | 0.2045 |
| ↳ train / D006-2020 | 724 | 5.139 | 8.162 | -2.436 | 16.915 | 0.2386 |
| ↳ train / D020-2019 | 574 | 4.221 | 7.884 | -0.816 | 16.035 | 0.1296 |
| ↳ train / D063-2019 | 341 | 5.685 | 8.951 | -4.816 | 20.430 | 0.2925 |
| **VAL (Tổng)** | 596 | 4.650 | 7.345 | -2.559 | 15.878 | 0.2226 |
| ↳ val / D004-2021 | 126 | 3.976 | 6.477 | -1.491 | 12.725 | 0.2239 |
| ↳ val / D006-2020 | 133 | 4.447 | 7.044 | -1.796 | 13.706 | 0.1684 |
| ↳ val / D020-2019 | 235 | 4.810 | 7.611 | -3.162 | 17.670 | 0.2369 |
| ↳ val / D063-2019 | 102 | 5.381 | 8.075 | -3.486 | 17.199 | 0.2853 |
| **TEST (Tổng)** | 1.231 | 4.000 | 7.014 | -2.652 | 13.772 | 0.2497 |
| ↳ test / D012-2019 | 501 | 4.946 | 8.960 | -3.498 | 16.575 | 0.2263 |
| ↳ test / D083-2020 | 730 | 3.351 | 5.279 | -2.071 | 11.420 | 0.2918 |
