# Báo Cáo Kiểm Toán Chất Lượng Dữ Liệu & Tiền Xử Lý FLAIR-HUB (4.023 Mảnh)

- **Tổng số mảnh kiểm toán:** `4023` mảnh `512 × 512` (GSD `20 cm/px`).
- **Phân loại nguồn lỗi cấp mảnh:** Sạch hoàn toàn: **1901** (47.3%) | Có cờ lỗi **Dữ liệu gốc IGN**: **2016** (50.1%) | Có cờ **Bão hòa tiền xử lý (`DSM >= 30m` trên Building)**: **356** (8.8%).

## 1. Kiểm Toán Theo Từng Tỉnh (Domain) — Xác Định Miền Nào Chuẩn vs Miền Nào Nhiều Lỗi

| Tỉnh (Domain) | Split | Số mảnh | TB DSM_range (m) | Bld <1m (số mảnh) | Herb >10m xa (mảnh) | Ground >10m xa (mảnh) | Spike >50m (mảnh) | DSM clip 30m trên Bld (mảnh) | TB Grad≥3 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **D004-2021** | train/val | 683 | 52.3 | 14 | **161** | **236** | 12 | **64** | 0.12% |
| **D006-2020** | train/val | 857 | 57.9 | 18 | **307** | **404** | 11 | **115** | 0.19% |
| **D012-2019** | test | 501 | 38.8 | 3 | **204** | **258** | 8 | **36** | 0.13% |
| **D020-2019** | train/val | 809 | 49.0 | 17 | **103** | **230** | 13 | **95** | 0.13% |
| **D063-2019** | train/val | 443 | 37.2 | 1 | **157** | **181** | 2 | **21** | 0.12% |
| **D083-2020** | test | 730 | 34.8 | 34 | **108** | **150** | 3 | **25** | 0.13% |

## 2. Thống Kê Độ Cao `GT nDSM` Theo 12 Lớp Nhãn (Phát Hiện Nghịch Lý Nhãn ↔ Độ Cao)

| ID | Tên lớp | Tổng px (M) | Mean nDSM (m) | Max nDSM (m) | % px < 1m | % px > 3m | % px > 5m | % px > 10m |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | Building | 87.28 | 9.11 | 81.2 | 4.63% | 84.92% | 68.78% | **35.29%** |
| 1 | Impervious surface | 114.90 | 2.24 | 74.1 | 57.53% | 21.87% | 13.70% | **5.11%** |
| 2 | Pervious surface | 47.27 | 1.26 | 67.6 | 71.83% | 11.55% | 6.05% | **1.97%** |
| 3 | Bare soil | 66.27 | 1.57 | 71.2 | 65.70% | 15.19% | 8.50% | **2.79%** |
| 4 | Water | 13.92 | 3.78 | 88.2 | 59.10% | 25.98% | 18.94% | **11.67%** |
| 5 | Herbaceous | 204.72 | 1.66 | 73.1 | 63.81% | 15.89% | 8.62% | **2.46%** |
| 6 | Agricultural land | 25.78 | 0.76 | 30.6 | 83.28% | 6.48% | 3.29% | **0.93%** |
| 7 | Plowed land | 5.66 | 0.43 | 21.9 | 90.38% | 2.56% | 1.56% | **0.50%** |
| 8 | Vineyard | 5.88 | 0.46 | 20.0 | 82.34% | 1.06% | 0.32% | **0.01%** |
| 9 | Deciduous | 243.24 | 7.46 | 86.7 | 10.65% | 73.45% | 57.06% | **27.01%** |
| 10 | Coniferous | 119.99 | 9.45 | 58.3 | 10.12% | 79.61% | 69.12% | **42.12%** |
| 11 | Brushwood | 112.19 | 1.89 | 66.4 | 46.99% | 20.87% | 8.68% | **1.56%** |

## 3. Phân Rã Nguyên Nhân Pixel Lớp Nền Có `GT nDSM > 5 m` (Lỗi Biên Nội Suy vs Lỗi Vùng Rộng)

- Tổng pixel lớp nền (`Imp/Perv/Bare/Water/Herb/Agri/Plowed`) có `GT nDSM > 5 m`: **`45,452,052` px** (`1,818,082 m²`).
  - **Sát biên Building/Tree (`<= 3 px = 60 cm`)** *(lệch độ phân giải DSM 20cm vs DTM 1m / biên nhãn)*: **`12,118,616` px (`26.7%`)**.
  - **Xa biên Building/Tree (`> 3 px`)** *(vách núi dốc / lệch thời điểm DSM–DTM / sai nhãn CoSIA)*: **`33,333,436` px (`73.3%`)**.

## 4. Truy Vết Nguyên Nhân Sai Số `Pred nDSM (DSM2DTM)` Theo Đặc Trưng Mảnh

- Hệ số tương quan Pearson `r(MAE_Pred_nDSM, DSM_range [độ dốc mảnh])` = **`+0.3161`**
- Hệ số tương quan Pearson `r(MAE_Pred_nDSM, Tree% [độ che phủ rừng])` = **`+0.3344`**
- Hệ số tương quan Pearson `r(MAE_Pred_nDSM, Building%)` = **`+0.0498`**

## 5. Top-15 Mảnh Bị Lỗi Nặng Nhất: `Herbaceous` Có `GT nDSM > 10 m` Ở Xa Nhà/Cây (`> 3 px`)

| # | Patch ID | Split | Herb >10m xa (px) | Diện tích (m²) | Max H trên Herb (m) | DSM_range (m) | Cờ lỗi |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `D012-2019_UF-S1-10_7-3` | test | **166,965** | 6,679 | **64.0** | 24.5 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR;SRC_EXTREME_SPIKE_GT50M` |
| 2 | `D012-2019_UF-S1-10_8-3` | test | **149,160** | 5,966 | **69.1** | 27.9 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR;SRC_EXTREME_SPIKE_GT50M` |
| 3 | `D012-2019_UF-S1-10_5-3` | test | **113,445** | 4,538 | **28.9** | 26.6 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR` |
| 4 | `D012-2019_UF-S1-10_4-2` | test | **93,181** | 3,727 | **33.8** | 24.8 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR;SRC_RAW_DSM_LT_DTM_3M` |
| 5 | `D004-2021_NU-S1-23_10-5` | train | **85,873** | 3,435 | **29.8** | 56.6 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR` |
| 6 | `D004-2021_FN-S1-11_7-2` | train | **68,044** | 2,722 | **26.9** | 36.3 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR` |
| 7 | `D006-2020_NV-S1-8_20-2` | train | **35,331** | 1,413 | **30.9** | 49.4 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR` |
| 8 | `D006-2020_NN-S1-5_2-18` | train | **35,173** | 1,407 | **29.1** | 119.2 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR;SRC_RAW_DSM_LT_DTM_3M` |
| 9 | `D012-2019_UF-S1-10_8-4` | test | **34,384** | 1,375 | **69.3** | 24.1 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR;SRC_EXTREME_SPIKE_GT50M` |
| 10 | `D012-2019_AF-S1-27_2-8` | test | **29,205** | 1,168 | **26.1** | 53.5 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR` |
| 11 | `D006-2020_NN-S1-5_10-19` | train | **28,622** | 1,145 | **36.1** | 143.3 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR;SRC_RAW_DSM_LT_DTM_3M` |
| 12 | `D004-2021_NU-S1-21_6-4` | train | **27,985** | 1,119 | **50.8** | 94.3 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR;SRC_WATER_GT3M_FAR;SRC_EXTREME_SPIKE_GT50M;SRC_RAW_DSM_LT_DTM_3M` |
| 13 | `D063-2019_NF-S1-3_2-6` | train | **27,933** | 1,117 | **30.8** | 113.7 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR` |
| 14 | `D012-2019_FF-S1-13_6-3` | test | **26,586** | 1,063 | **21.7** | 56.1 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR` |
| 15 | `D012-2019_UA-S1-23_2-1` | test | **22,307** | 892 | **27.7** | 36.4 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR` |

## 6. Top-15 Mảnh `Building` Bị Phẳng Lì (`GT nDSM < 1.0 m`, Trong Các Mảnh Có `Building >= 2%`)

| # | Patch ID | Split | Building (%) | % Bld < 1m | Mean H Bld (m) | Med H Bld (m) | Cờ lỗi |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `D006-2020_FU-S2-12_2-1` | train | 2.6% | **100.0%** | 0.04 | 0.00 | `SRC_BLD_ZERO_HEIGHT;SRC_RAW_DSM_LT_DTM_3M` |
| 2 | `D083-2020_UA-S1-14_2-6` | test | 2.2% | **98.5%** | 0.40 | 0.42 | `SRC_BLD_ZERO_HEIGHT` |
| 3 | `D004-2021_UN-S1-10_8-10` | train | 2.4% | **83.8%** | 0.37 | 0.00 | `SRC_BLD_ZERO_HEIGHT;SRC_RAW_DSM_LT_DTM_3M` |
| 4 | `D006-2020_FU-S2-12_4-2` | train | 2.9% | **82.7%** | 0.40 | 0.00 | `SRC_BLD_ZERO_HEIGHT;SRC_RAW_DSM_LT_DTM_3M` |
| 5 | `D020-2019_FN-S1-22_5-5` | train | 4.3% | **75.0%** | 1.23 | 0.10 | `SRC_GROUND_GT10M_FAR;SRC_WATER_GT3M_FAR;SRC_BLD_ZERO_HEIGHT` |
| 6 | `D006-2020_FU-S2-12_2-9` | train | 9.5% | **71.7%** | 0.90 | 0.00 | `SRC_WATER_GT3M_FAR;SRC_BLD_ZERO_HEIGHT;SRC_RAW_DSM_LT_DTM_3M` |
| 7 | `D004-2021_FN-S1-17_3-1` | val | 4.7% | **69.4%** | 0.86 | 0.00 | `SRC_BLD_ZERO_HEIGHT;PREP_DSM_CLIP30M_ON_BLD;SRC_RAW_DSM_LT_DTM_3M` |
| 8 | `D006-2020_FU-S2-12_2-3` | train | 2.2% | **64.8%** | 0.93 | 0.00 | `SRC_BLD_ZERO_HEIGHT;SRC_RAW_DSM_LT_DTM_3M` |
| 9 | `D020-2019_UF-S1-24_4-2` | train | 6.9% | **61.3%** | 2.82 | 0.34 | `SRC_GROUND_GT10M_FAR;SRC_BLD_ZERO_HEIGHT;SRC_RAW_DSM_LT_DTM_3M` |
| 10 | `D083-2020_UU-S1-1_11-7` | test | 78.5% | **61.3%** | 4.44 | 0.00 | `SRC_HERB_GT10M_FAR;SRC_GROUND_GT10M_FAR;SRC_BLD_ZERO_HEIGHT` |
| 11 | `D004-2021_NU-S1-1_10-7` | train | 2.0% | **58.7%** | 1.28 | 0.79 | `SRC_BLD_ZERO_HEIGHT;SRC_RAW_DSM_LT_DTM_3M` |
| 12 | `D083-2020_UU-S1-37_6-15` | test | 4.7% | **58.5%** | 1.00 | 0.75 | `SRC_BLD_ZERO_HEIGHT` |
| 13 | `D006-2020_UU-S1-12_1-15` | train | 21.1% | **53.6%** | 1.99 | 0.81 | `SRC_GROUND_GT10M_FAR;SRC_WATER_GT3M_FAR;SRC_BLD_ZERO_HEIGHT;SRC_EXTREME_SPIKE_GT50M;SRC_RAW_DSM_LT_DTM_3M` |
| 14 | `D006-2020_FU-S2-12_9-6` | train | 2.4% | **53.0%** | 1.42 | 0.92 | `SRC_BLD_ZERO_HEIGHT;PREP_DSM_CLIP30M_ON_BLD` |
| 15 | `D006-2020_FU-S2-12_5-9` | train | 3.3% | **51.8%** | 2.81 | 0.00 | `SRC_WATER_GT3M_FAR;SRC_BLD_ZERO_HEIGHT;SRC_RAW_DSM_LT_DTM_3M` |

## 7. Phân Bố Thời Gian / Mùa Chụp Theo Tỉnh (Từ `GLOBAL_ALL_MTD/*.gpkg`)

### Nguồn: `GLOBAL_AERIAL-RLT_MTD_DATES.gpkg:date`
| Tỉnh (Domain) | Phân bố năm-tháng chụp (số mảnh) |
| :--- | :--- |
| **D004-2021** | `1948062`: 31, `1948081`: 213, `1948082`: 227, `1953062`: 29, `1953070`: 53, `1953072`: 30, `1956050`: 16, `1956070`: 11, `1958071`: 17, `1958080`: 48, `1958083`: 8 |
| **D006-2020** | `1948082`: 68, `1955070`: 347, `1955071`: 130, `1955080`: 28, `1956062`: 19, `1956070`: 106, `1958070`: 48, `1958071`: 111 |
| **D012-2019** | `1956050`: 117, `1956051`: 251, `1956052`: 33, `1956070`: 26, `1956071`: 16, `1957062`: 58 |
| **D020-2019** | `1959061`: 809 |
| **D063-2019** | `1954052`: 181, `1954061`: 98, `1954062`: 32, `1955042`: 16, `1955052`: 40, `1956050`: 16, `1956063`: 60 |
| **D083-2020** | `1953062`: 4, `1953072`: 26, `1955080`: 340, `1958070`: 104, `1958071`: 129, `1958080`: 8, `1958090`: 17, `1960052`: 102 |

### Nguồn: `GLOBAL_AERIAL_MTD_DATES.gpkg:date`
| Tỉnh (Domain) | Phân bố năm-tháng chụp (số mảnh) |
| :--- | :--- |
| **D004-2021** | `2021052`: 104, `2021062`: 89, `2021070`: 188, `2021071`: 302 |
| **D006-2020** | `2020062`: 210, `2020070`: 382, `2020080`: 265 |
| **D012-2019** | `2019081`: 184, `2019092`: 201, `2019101`: 116 |
| **D020-2019** | `2019062`: 809 |
| **D063-2019** | `2019071`: 18, `2019080`: 213, `2019082`: 129, `2019083`: 61, `2019091`: 22 |
| **D083-2020** | `2020050`: 388, `2020061`: 321, `2020070`: 21 |
