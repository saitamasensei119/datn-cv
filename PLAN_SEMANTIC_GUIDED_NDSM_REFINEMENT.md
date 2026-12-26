# Kế Hoạch Thực Nghiệm Kiểm Chứng: Hiệu Chỉnh & Khôi Phục `nDSM` Dẫn Đường Ngữ Nghĩa (`Semantic-Guided nDSM Refinement`) Cho Bài Toán Ước Lượng Thể Tích 3D Tòa Nhà

*(Tài liệu thiết kế thực nghiệm đối chứng hai chiều trên **ISPRS Potsdam [14 bình đồ `6000 × 6000`]** và **FLAIR-HUB Cross-Domain [1.231 mảnh `512 × 512`]**, nhằm kiểm chứng khách quan liệu mặt nạ phân đoạn dự đoán — vốn chưa chính xác `100%` — có thực sự cải thiện được `Pred nDSM` và Thể tích 3D tòa nhà, hay gây rủi ro lan truyền ngược sai số.)*

---

## 1. Động Lực Thực Nghiệm Từ Kết Quả Phân Rã Sai Số Thể Tích 3D

Hai báo cáo phân rã sai số thể tích vừa hoàn tất ([`potsdam_volume_report.md`](file:///d:/datn%20cv/potsdam_volume_report.md) và [`flair_volume_report.md`](file:///d:/datn%20cv/flair_volume_report.md)) chỉ ra cùng một nút thắt cổ chai lớn nhất trong pipeline End-to-End 1 chiều (`DSM → DSM2DTM → Pred nDSM → Volume`):

| Bộ dữ liệu | Chất lượng `Pred nDSM` gốc (`M0`) | Sai số thể tích `Oracle` (`GT Mask × Pred nDSM`) | Tỷ trọng sai số độ cao **`Height-TP`** trong End-to-End (`E_abs`) |
| :--- | :--- | :--- | :---: |
| **ISPRS Potsdam** *(In-Domain, 5 cm)* | Tốt (`MAE ≈ 0.40 m`, `Bias ≈ -0.40 m`) | `Global Bias = -6.61%`, `E_abs/GT = 6.95%`, `Inst MAPE = 8.74%` | **`61.0% – 66.8%`** *(~2/3 tổng sai số)* |
| **FLAIR-HUB** *(Zero-Shot Cross-Domain, 20 cm núi dốc)* | Kém (`MAE = 4.00 m`, `Bias = -2.65 m`, `r = 0.25`) | **`Global Bias = -67.04%`**, `E_abs/GT = 82.38%`, `R² = 0.305` | **`85.5% – 90.6%`** *(áp đảo tuyệt đối)* |

**Nhận định cốt lõi:**
* Trong pipeline 1 chiều hiện tại, thông tin **ngữ nghĩa phân đoạn** (mô hình đã phân biệt khá tốt đâu là `Ground` — đường, sân, thảm cỏ, đất trống — với độ chính xác rất cao) **hoàn toàn bị bỏ phí** ở bước ước lượng cao độ mặt đất `DTM`!
* Về mặt vật lý, tại mọi điểm ảnh thực sự là mặt đất trần (`Ground`), ta biết chắc chắn:
  $$H_{\text{thật}}(y, x) = 0 \implies \text{DTM}_{\text{thật}}(y, x) = \text{DSM}(y, x)$$
* Do đó, một câu hỏi nghiên cứu trực tiếp và có tính mới cao được đặt ra:
  > **Liệu có thể dùng mặt nạ phân đoạn dự đoán ($\widehat{M}$) kết hợp với `DSM` gốc để hiệu chỉnh ngược lại `pred_dtm` / tái tạo `nDSM` nhằm giảm sai số chiều cao và sai số Thể tích 3D — và rủi ro từ các pixel phân đoạn sai (`False Ground`) ảnh hưởng lớn đến đâu?**

---

## 2. Xác Nhận Dữ Liệu & Tính Chất Vật Lý Của File `pred_dtm.tif`

> **Xác nhận quan trọng về `pred_dtm.tif` của `hailm`:**  
> File `pred_dtm.tif` xuất từ `tools/infer.py` (repo `DSM2DTM`) **KHÔNG tự động lấy `max(..., 0)`**. Đây là cao độ địa hình tuyệt đối tính theo mực nước biển (`~35–45 m` ở Potsdam; `-7 m → 2.948 m` ở FLAIR-HUB). Phép kẹp `max(DSM - pred_dtm, 0)` chỉ diễn ra về sau khi tính `pred_ndsm.tif`.  
> Nhờ giữ nguyên `pred_dtm.tif`, ta tính được **độ lệch có dấu (signed residual)** $r(y, x) = \text{DSM}(y, x) - \widehat{\text{DTM}}_{\text{DSM2DTM}}(y, x)$ trên vùng mặt đất mà **không bị mất dấu ở các vùng `pred_dtm > DSM`** (chính là nguyên nhân gây hụt `-6.61%` thể tích ở Potsdam và `-67.04%` ở FLAIR-HUB!).

### Đường dẫn dữ liệu trên Server (không dùng GT DTM trong pha suy luận)

| Thành phần | ISPRS Potsdam (`14` bình đồ Test `6000×6000`) | FLAIR-HUB (`1.231` mảnh Test `512×512`) |
| :--- | :--- | :--- |
| **DSM gốc (Input)** | `/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/dsm/` | `data/flair_hub_512/test/dsm/*.npy` |
| **Pred DTM chưa clip (Input)** | `/home/work2/datct/datasets/potsdam_dataset/potsdam_eval_test_dtm/dsm_potsdam_*/pred_dtm.tif` | `/home/work2/datct/data/flair_pred_dtm/test/<patch_id>/pred_dtm.tif` *(hoặc quét tự động cấu trúc con)* |
| **Pred nDSM gốc `M0` (Baseline)** | `/home/work2/datct/datasets/potsdam_dataset/potsdam_pred_ndsm/test/ndsm/` | `data/flair_hub_512_pred_ndsm/test/ndsm/*.npy` |
| **Pred Mask đầu vào ($\widehat{M}$)** | `experiments/<exp>/Mask_*/stitched_6000x6000/` *(chọn các model **không dùng GT nDSM**: `Chỉ RGB`, `RGB+DSM`, `Pred→Pred`)* | Infer 1 lượt từ `checkpoints/best_miou12.pt` của các model **không dùng GT nDSM** (`Chỉ RGB`, `RGB+DSM`, `Pred→Pred`) |
| **GT đối chiếu (Chỉ dùng để chấm điểm)** | `data/potsdam_512/test/masks` + `rasters/test/ndsm` | `data/flair_hub_512/test/{masks,ndsm}` |

> **Nguyên tắc chống rò rỉ dữ liệu (Zero-GT Leakage):** Toàn bộ các cấu hình thực tế đều lấy mặt nạ phân đoạn $\widehat{M}$ từ mô hình **chỉ dùng `RGB` hoặc `RGB + DSM` (hoặc `RGB + Pred nDSM`)**, tuyệt đối không dùng mô hình được huấn luyện với `GT nDSM`! Song song đó, ta chạy riêng nhánh **Oracle (`GT Mask`)** để đo chính xác độ lớn của *rủi ro phân đoạn sai*.

---

## 3. Phân Tích Rủi Ro Phân Đoạn Sai & 3 Lớp Bảo Vệ Kháng Nhiễu

### 3.1. Rủi ro cốt lõi: `False Ground` (Mái nhà / Cây cao bị nhận nhầm là Mặt đất)
* Nếu một cụm pixel thuộc `Building` (cao `10–20 m`) hoặc `Tree` bị phân đoạn nhầm là `Ground` (`Impervious`, `LowVeg`, `Herbaceous`), việc gán `DTM = DSM` tại cụm đó sẽ tạo ra "đỉnh núi giả" trên bề mặt `DTM`, khiến `nDSM = DSM - DTM` tụt về `0` xung quanh đó và **làm hỏng ngược lại `nDSM`**!
* Ngoài ra, ngay tại **mép tường nhà và mép tán cây** (dải biên `2–5 px`), giá trị `DSM` thường bị kéo cao do hiệu ứng nghiêng/nội suy biên, dù nhãn mặt đất có thể nằm sát ngay đó.

### 3.2. Định nghĩa tập nhãn `Ground` an toàn & 3 lớp lọc kháng nhiễu
1. **Chọn tập nhãn `Ground` bảo thủ (Conservative Ground Set):**
   * **ISPRS Potsdam (6 lớp):** `Ground = {0: Impervious, 2: LowVeg}` *(loại bỏ `1: Building`, `3: Tree`, `4: Car`, `5: Clutter` — nhớ rằng `Clutter` có độ cao nên tuyệt đối không đưa vào Ground!)*.
   * **FLAIR-HUB (12 lớp):** `Ground = {1: Impervious, 2: Pervious, 3: Bare soil, 4: Water, 5: Herbaceous, 6: Agricultural, 7: Plowed}` *(loại bỏ 4 lớp cao `0: Building, 9: Deciduous, 10: Coniferous, 11: Brushwood` và `8: Vineyard` do giàn nho có độ cao cục bộ)*.
2. **Lớp bảo vệ 1 — Co biên an toàn (`Safety Erosion`):**
   * Co hình thái học vùng `Ground` vào trong `r_safe` pixel (`r_safe = 5 px = 25 cm` trên Potsdam; `r_safe = 2 px = 40 cm` trên FLAIR-HUB) để xóa sạch mọi điểm nằm sát chân tường nhà và tán cây:
     $$\widehat{\Omega}_{\text{Ground, safe}} = \text{Erode}(\widehat{\Omega}_{\text{Ground}}, r_{\text{safe}})$$
3. **Lớp bảo vệ 2 — Lọc ngoại lai cao độ cục bộ (`Local Elevation Outlier Rejection`):**
   * **Trong `M1` (Bias Correction):** Dùng thống kê bền vững (`median` và cắt ngoại lai theo khoảng IQR / `[P10, P90]`) trên trường độ lệch $r = \text{DSM} - \widehat{\text{DTM}}$, nên kể cả `10–20%` pixel `Ground` bị phân đoạn sai cũng không làm lệch ước lượng.
   * **Trong `M2` (Ground-Anchored DTM):** Lọc bỏ các điểm `Ground` bị nhô cao bất thường so với mặt đất cục bộ xung quanh bằng lọc hình thái học đáy (`gray_opening` / `percentile_filter` bán kính `R_filter`, giữ điểm thỏa $\text{DSM} - \text{DSM}_{\text{local\_low}} \le \tau_{\text{out}}$, ví dụ $\tau_{\text{out}} = 2.0\text{–}3.0\text{ m}$ trên vùng bằng/đô thị, có tính theo độ dốc địa phương trên FLAIR) nhằm chặn triệt để trường hợp một mảnh mái nhà bị gán nhầm là đường/cỏ.
4. **Lớp bảo vệ 3 — Ngưỡng mật độ Ground tối thiểu (`Coverage Fallback`):**
   * Nếu một mảnh/vùng có tỷ lệ pixel $\widehat{\Omega}_{\text{Ground, clean}} < 5\%$ (ví dụ mảnh rừng đặc hoặc mái nhà phủ kín ảnh), tự động hạ trọng số hiệu chỉnh về `0` (giữ nguyên `M0` của `DSM2DTM`) để tránh ngoại suy bừa.

---

## 4. Thiết Kế 4 Phương Pháp Đối Chứng (`M0` → `M3`)

Toàn bộ các phương pháp đều xuất ra bản đồ chiều cao cuối cùng $\widehat{H} = \max(\text{DSM} - \widehat{\text{DTM}}, 0.0)$ để so sánh công bằng tuyệt đối:

### `M0` — Baseline (`DSM2DTM` gốc, không dùng phân đoạn)
$$\widehat{H}_{\text{M0}} = \max(\text{DSM} - \widehat{\text{DTM}}_{\text{DSM2DTM}},\, 0)$$

### `M1` — Semantic Ground-Residual Bias Correction *(An toàn nhất — bảo toàn cấu trúc bề mặt của `DSM2DTM`)*
Tính trường độ lệch có dấu giữa `DSM` thật và `pred_dtm` trên vùng mặt đất an toàn:
$$r(y, x) = \text{DSM}(y, x) - \widehat{\text{DTM}}_{\text{DSM2DTM}}(y, x), \qquad (y, x) \in \widehat{\Omega}_{\text{Ground, safe}}$$
Thử nghiệm **2 biến thể**:
* **`M1a` (Tile/Patch Median Bias Correction):**
  $$\tilde{r} = \text{median}_{(y,x) \in \widehat{\Omega}_{\text{Ground, safe}}} r(y, x), \qquad \widehat{\text{DTM}}_{\text{M1a}} = \widehat{\text{DTM}}_{\text{DSM2DTM}} + \tilde{r}$$
  *(Cực kỳ đơn giản, gần như miễn nhiễm với lỗi phân đoạn, nhắm thẳng vào bias hệ thống `-0.40 m` của `DSM2DTM` trên Potsdam!)*
* **`M1b` (Spatially-Varying Smooth Residual Field):**
  Chia bình đồ/mảnh thành lưới ô thô (ví dụ ô `256 × 256` trên Potsdam `6000×6000`, hoặc `64 × 64` trên FLAIR `512×512`), tính trung vị bền vững của $r$ tại mỗi ô có đủ pixel `Ground`, nội suy mượt (Linear/Gaussian) toàn ảnh thành trường $\tilde{r}(y, x)$:
  $$\widehat{\text{DTM}}_{\text{M1b}}(y, x) = \widehat{\text{DTM}}_{\text{DSM2DTM}}(y, x) + \tilde{r}(y, x)$$
  *(Xử lý được trường hợp `DSM2DTM` bị lệch độ cao không đồng đều giữa các khu vực hoặc trên sườn dốc dài!)*

### `M2` — Semantic Ground-Anchored DTM Reconstruction *(Khôi phục trực tiếp `DTM` từ `DSM[Pred_Ground]`)*
* Tại $\widehat{\Omega}_{\text{Ground, clean}}$: neo trực tiếp $\widehat{\text{DTM}}_{\text{M2}} = \text{DSM}$.
* Tại vùng $\neg \widehat{\Omega}_{\text{Ground, clean}}$ (`Building`, `Tree`, `Clutter`, vùng biên): giải bài toán **nội suy bề mặt điều hòa mượt (Harmonic / Laplace PDE hoặc Multi-scale Pyramid Interpolation + Gaussian blend)** từ các điểm neo `Ground` xung quanh.
  * *Lý do chọn Harmonic/Linear thay vì Nearest-Neighbor:* Trên địa hình dốc FLAIR-HUB, Nearest-Neighbor tạo vách bậc thang giữa chân dốc trên và chân dốc dưới của tòa nhà; ngược lại, Harmonic/Linear nội suy mặt nghiêng mượt xuyên qua đáy tòa nhà khớp đúng hình học sườn núi.
* Tính $\widehat{H}_{\text{M2}} = \max(\text{DSM} - \widehat{\text{DTM}}_{\text{M2}},\, 0)$.

### `M3` — Ground-Consistency Adaptive Hybrid (`M1b` + `M2`, Không Cần GT!)
* **Ý tưởng cốt lõi:** Chính độ phân tán của độ lệch $r = \text{DSM} - \widehat{\text{DTM}}_{\text{DSM2DTM}}$ trên vùng mặt đất dự đoán $\widehat{\Omega}_{\text{Ground, safe}}$ là **chỉ báo không cần nhãn thật (self-diagnostic indicator)** cho biết `DSM2DTM` đang hoạt động tốt hay đang bị gãy do domain shift!
  * Tính độ lệch chuẩn bền vững $\sigma_{\text{ground}} = 1.4826 \cdot \text{MAD}(r)$ (Median Absolute Deviation) trên $\widehat{\Omega}_{\text{Ground, safe}}$.
  * Định nghĩa trọng số thích nghi tự động $\alpha \in [0, 1]$ cho `M1b`:
    $$\alpha = \exp\!\left(-\frac{\sigma_{\text{ground}}^2}{2 \tau_\sigma^2}\right) \qquad (\text{ví dụ } \tau_\sigma = 1.0\text{ m})$$
    $$\widehat{\text{DTM}}_{\text{M3}} = \alpha \cdot \widehat{\text{DTM}}_{\text{M1b}} + (1 - \alpha) \cdot \widehat{\text{DTM}}_{\text{M2}}$$
  * **Hành vi tự nhiên:**
    * Trên **Potsdam** (`DSM2DTM` chính xác, $\sigma_{\text{ground}}$ nhỏ ~`0.3–0.5 m` → $\alpha$ cao `~0.85–0.95`): ưu tiên giữ bề mặt mượt của `M1b` (tận dụng ưu thế Diffusion nội suy dưới khối nhà lớn) và chỉ bổ trợ nhẹ bởi `M2`.
    * Trên **FLAIR-HUB** (`DSM2DTM` zero-shot sai nặng, $\sigma_{\text{ground}}$ rất lớn `~3–6 m` → $\alpha \to 0$): **tự động chuyển sang `M2`** bám sát địa hình sườn núi thật từ `DSM[Pred_Ground]`!

*(Tùy chọn Ablation phụ trên tất cả `M1/M2/M3`: so sánh thêm việc bật/tắt hậu xử lý `Zero-Out Ground` — đặt $\widehat{H} = 0$ trên $\widehat{\Omega}_{\text{Ground, safe}}$ — để xem mức giảm thêm `All-pixel MAE` là bao nhiêu.)*

---

## 5. Ma Trận Kiểm Chứng Rủi Ro & Bộ Chỉ Số Đánh Giá

### 5.1. Ma trận kiểm chứng độ nhạy theo chất lượng phân đoạn (Risk Sensitivity Matrix)
Trên mỗi bộ dữ liệu, chạy đủ **4 mức chất lượng mặt nạ đầu vào** cho `M1a`, `M1b`, `M2`, `M3`:
1. **`Mask_weak` (`UNet-R34 Chỉ RGB`)** — mặt nạ yếu nhất (kiểm tra trường hợp xấu nhất: phân đoạn nhiều lỗi có làm hỏng `nDSM` không?).
2. **`Mask_mid` (`SegFormer-B2 RGB+DSM` hoặc `ConvNeXtV2-T RGB+DSM`)** — mặt nạ thực tế mạnh, thuần `RGB + DSM` (không dùng GT nDSM).
3. **`Mask_strong` (`CMX-B2 RGB+DSM`)** — mặt nạ 3D/Building mạnh nhất, thuần `RGB + DSM`.
4. **`Mask_oracle` (`GT Mask`)** — trần lý tưởng (`0%` lỗi phân đoạn), dùng để đo chính xác **cái giá của rủi ro phân đoạn sai**:
   $$\Delta_{\text{risk}} = \text{Error}(\text{Pred Mask}) - \text{Error}(\text{GT Mask})$$

### 5.2. Hai nhóm chỉ số định lượng (Thượng nguồn + Hạ nguồn)

| Nhóm đánh giá | Chỉ số cụ thể | Mục đích trả lời |
| :--- | :--- | :--- |
| **1. Chất lượng `nDSM` (Thượng nguồn)** | • **All-pixel:** `MAE (m)`, `RMSE (m)`, `Bias (m)`, `P95 Abs (m)`, `Pearson r`<br>• **Riêng trên mái nhà thật (`GT Building`):** `Bld-MAE`, `Bld-RMSE`, `Bld-Bias`<br>• **Riêng trên mặt đất thật (`GT Ground`):** `Gnd-MAE`, `% pixel > 1.0 m` | Phân đoạn có thực sự làm **`nDSM` chính xác hơn `M0`** (nhất là trên mái nhà!), hay làm tệ đi? |
| **2. Thể tích 3D Tòa nhà (Hạ nguồn End-to-End)** | • `Global RVE (%)`, `Global Bias (%)`, `Tile/Patch MAPE (%)`, `R²`<br>• **`E_abs / GT (%)`** & tỷ trọng `Height-TP (%)`<br>• *(Potsdam)* `Inst MAPE` (534 tòa nhà) & 3 nhóm chiều cao `<8m / 8–15m / >15m` | Kéo giảm thực tế được bao nhiêu `%` sai số thể tích 3D từ `-6.61%` (Potsdam) và `-67.04%` (FLAIR)? |
| **3. Phân tích rủi ro (`Risk Audit`)** | • Tỷ lệ `False Ground` (%) trong $\widehat{\Omega}_{\text{Ground, safe}}$ trước và sau 3 lớp lọc<br>• Số bình đồ / mảnh bị **xấu đi** so với `M0` (tỷ lệ Win / Loss %) | Đánh giá trung thực độ an toàn: bao nhiêu `%` trường hợp được cải thiện và bao nhiêu `%` bị tệ hơn `M0`? |

### 5.3. Thực nghiệm mở rộng tùy chọn (Vòng lặp 2 chiều `Iterative Loop` — chỉ chạy nếu `M1/M2/M3` thắng rõ `M0`)
Nếu `M3` (hoặc `M1b` / `M2`) cải thiện đáng kể chất lượng `nDSM` trên FLAIR-HUB (ví dụ kéo `MAE` từ `4.0 m` xuống `< 1.5 m` và `r` từ `0.25` lên `> 0.75`), ta có thể chạy `--eval_only` đúng 1 lượt (~1 phút GPU) đưa `nDSM_refined` quay ngược lại vào mô hình `RGB + nDSM` để kiểm chứng **vòng lặp khép kín `RGB+DSM → Mask_1 → nDSM_refined → Mask_2 → Volume_2`**.

---

## 6. Tiêu Chí Kết Luận Khách Quan (Decision Gate)

Sau khi chạy xong thực nghiệm trên cả 2 bộ dữ liệu, ta kết luận hoàn toàn theo dữ liệu thật (không thiên vị):

1. **Kịch bản A — Cải thiện rõ rệt trên cả 2 bộ dữ liệu:**
   * `M1/M3` giảm sâu `Bld-Bias` & `Volume E_abs` trên **Potsdam** (từ `-6.61%` xuống sát `~0–2%`) VÀ `M2/M3` cứu ngoạn mục **FLAIR-HUB** (từ `-67%` xuống dưới `~15–20%`), với tỷ lệ Win-rate áp đảo kể cả khi dùng `Pred Mask` chưa hoàn hảo.
   * → Đóng gói thành **đóng góp phương pháp trung tâm của đồ án**: *Closed-Loop Semantic-Guided Height Refinement cho Ước lượng Thể tích 3D Tòa nhà*, sau đó thiết kế thêm Tầng 1 (mô hình phân đoạn cải tiến) để tối ưu đồng bộ cả hai đầu!
2. **Kịch bản B — Hiệu quả có điều kiện (Phân hóa theo chất lượng `M0` & độ chính xác phân đoạn):**
   * Ví dụ: Trên **FLAIR-HUB** (nơi `M0` rất xấu), `Pred Mask` cải thiện `nDSM` cực mạnh bất chấp lỗi phân đoạn; nhưng trên **Potsdam** (nơi `M0` đã rất tốt `0.40 m`), chỉ `M1a` (khử bias an toàn) thắng `M0`, còn `M2` có thể kém hơn `M0` dưới các khối nhà lớn hoặc khi phân đoạn yếu.
   * → Chứng minh giá trị của **`M3` (Adaptive Hybrid)** và viết thành phân tích ranh giới ứng dụng rất sâu sắc trong luận văn.
3. **Kịch bản C — Rủi ro phân đoạn lấn át lợi ích (Negative Result):**
   * Nếu `Pred Mask` làm xấu đi `nDSM` so với `M0`, ta ghi nhận thẳng thắn bằng số liệu đối chiếu `Pred Mask vs Oracle GT Mask` để chỉ rõ ngưỡng chất lượng phân đoạn tối thiểu cần đạt trước khi áp dụng phản hồi ngược.

---

## 7. Kế Hoạch Triển Khai Mã Nguồn & Chạy Trên Server

| Bước | Script dự kiến | Môi trường chạy | Thời gian ước tính | Đầu ra chính |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `scripts/eval_semantic_guided_ndsm_potsdam.py` | CPU (RAM `< 2 GB`, đọc trực tiếp `stitched_6000x6000` + `pred_dtm.tif` + `dsm.tif`) | **~3–5 phút** (14 bình đồ × 4 mask × 5 phương pháp) | `potsdam_refined_ndsm_report.md`, `.csv`, `.json`, biểu đồ đối chiếu `M0..M3` + ảnh bản đồ sai số |
| **2** | `scripts/eval_semantic_guided_ndsm_flair.py` | GPU infer 3 model (`UNet RGB`, `ConvNeXtV2 DSM`, `CMX DSM`) + CPU đa luồng nội suy `512×512` | **~3–4 phút** (1.231 mảnh × 4 mask × 5 phương pháp) | `flair_refined_ndsm_report.md`, `.csv`, `.json`, biểu đồ đối chiếu + ảnh so sánh địa hình dốc |
| **3** | Tổng hợp kết quả & chốt hướng kiến trúc Tầng 1 | Phân tích đối chứng 2 báo cáo | — | Chốt thiết kế mô hình đề xuất (dựa trên phần sai số còn lại sau hiệu chỉnh) |
