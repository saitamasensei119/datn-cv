# Bảng Tổng Hợp Hội Tụ Huấn Luyện Các Mô Hình (100 Epochs)

> Tự động trích xuất từ `training_history.json` và `test_metrics_best_miou*.json`.

## ISPRS Potsdam (In-Domain, 5 cm/px)

| Kiến trúc | Đầu vào | Ep | Best Ep | Val mIoU* | Test mIoU* | Val Bld IoU | Val Bld BIoU | Loss Gap (Val−Tr) | Time (m) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| U-Net / Dual-UNet (R34) | Chỉ RGB | 100 | 77 | 81.30% | 80.52% | 91.21% | 31.31% | +0.238 | 54.2 |
| U-Net / Dual-UNet (R34) | RGB + DSM | 100 | 87 | 82.30% | 81.61% | 92.82% | 33.33% | +0.243 | 77.8 |
| U-Net / Dual-UNet (R34) | RGB + GT nDSM | 100 | 94 | 82.98% | 81.65% | 94.35% | 34.24% | +0.217 | 78.3 |
| U-Net / Dual-UNet (R34) | RGB + Pred nDSM | 100 | 61 | 82.36% | 81.50% | 93.35% | 32.51% | +0.237 | 78.1 |
| SegFormer (MiT-B2) | Chỉ RGB | 100 | 42 | 82.28% | 81.69% | 92.51% | 30.38% | +0.283 | 74.8 |
| SegFormer (MiT-B2) | RGB + DSM | 100 | 76 | 82.41% | 81.90% | 93.17% | 32.88% | +0.289 | 76.7 |
| SegFormer (MiT-B2) | RGB + GT nDSM | 100 | 74 | 82.53% | 82.22% | 93.24% | 32.76% | +0.282 | 75.1 |
| SegFormer (MiT-B2) | RGB + Pred nDSM | 100 | 55 | 82.61% | 82.05% | 93.15% | 32.37% | +0.278 | 75.5 |
| ConvNeXt V2-Tiny | Chỉ RGB | 100 | 34 | 82.59% | 81.49% | 92.64% | 32.66% | +0.312 | 111.4 |
| ConvNeXt V2-Tiny | RGB + DSM | 100 | 54 | 82.86% | 82.16% | 93.14% | 34.45% | +0.314 | 112.5 |
| ConvNeXt V2-Tiny | RGB + GT nDSM | 100 | 54 | 83.33% | 82.41% | 93.62% | 34.41% | +0.281 | 112.0 |
| ConvNeXt V2-Tiny | RGB + Pred nDSM | 100 | 25 | 82.91% | 82.13% | 93.18% | 33.75% | +0.312 | 111.9 |
| CMX (MiT-B2 Dual) | RGB + DSM | 100 | 21 | 83.16% | 82.28% | 93.50% | 33.19% | +0.400 | 132.9 |
| CMX (MiT-B2 Dual) | RGB + GT nDSM | 100 | 47 | 83.29% | 82.43% | 94.50% | 34.45% | +0.366 | 133.0 |
| CMX (MiT-B2 Dual) | RGB + Pred nDSM | 100 | 21 | 82.91% | 82.36% | 93.16% | 33.34% | +0.392 | 132.8 |

## FLAIR-HUB (Cross-Domain, 20 cm/px)

| Kiến trúc | Đầu vào | Ep | Best Ep | Val mIoU* | Test mIoU* | Val Bld IoU | Val Bld BIoU | Loss Gap (Val−Tr) | Time (m) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| U-Net / Dual-UNet (R34) | Chỉ RGB | 100 | 72 | 53.18% | 43.56% | 78.06% | 24.66% | +0.460 | 46.6 |
| U-Net / Dual-UNet (R34) | RGB + DSM | 100 | 83 | 55.81% | 46.24% | 81.08% | 27.37% | +0.542 | 66.4 |
| U-Net / Dual-UNet (R34) | RGB + GT nDSM | 100 | 65 | 54.77% | 45.59% | 81.47% | 26.58% | +0.535 | 68.2 |
| U-Net / Dual-UNet (R34) | RGB + Pred nDSM | 100 | 83 | 53.95% | 45.09% | 78.74% | 25.89% | +0.532 | 68.1 |
| SegFormer (MiT-B2) | Chỉ RGB | 100 | 64 | 57.25% | 46.21% | 78.53% | 24.35% | +0.690 | 62.8 |
| SegFormer (MiT-B2) | RGB + DSM | 100 | 75 | 56.27% | 47.39% | 79.27% | 24.41% | +0.703 | 64.5 |
| SegFormer (MiT-B2) | RGB + GT nDSM | 100 | 75 | 56.97% | 47.92% | 81.46% | 25.28% | +0.686 | 64.6 |
| SegFormer (MiT-B2) | RGB + Pred nDSM | 100 | 50 | 56.63% | 47.52% | 78.55% | 24.18% | +0.704 | 64.5 |
| ConvNeXt V2-Tiny | Chỉ RGB | 100 | 49 | 55.70% | 47.18% | 80.18% | 25.44% | +0.680 | 98.2 |
| ConvNeXt V2-Tiny | RGB + DSM | 100 | 37 | 55.03% | 48.36% | 80.90% | 26.53% | +0.697 | 98.8 |
| ConvNeXt V2-Tiny | RGB + GT nDSM | 100 | 39 | 55.77% | 47.92% | 81.52% | 26.76% | +0.701 | 99.9 |
| ConvNeXt V2-Tiny | RGB + Pred nDSM | 100 | 42 | 56.02% | 46.15% | 80.30% | 26.18% | +0.691 | 99.9 |
| CMX (MiT-B2 Dual) | RGB + DSM | 100 | 58 | 56.75% | 47.86% | 81.87% | 28.41% | +0.891 | 112.5 |
| CMX (MiT-B2 Dual) | RGB + GT nDSM | 100 | 42 | 58.60% | 48.09% | 82.46% | 27.82% | +0.889 | 112.8 |
| CMX (MiT-B2 Dual) | RGB + Pred nDSM | 100 | 45 | 56.71% | 45.63% | 78.60% | 26.13% | +0.914 | 113.4 |
