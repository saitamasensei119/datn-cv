> **Frozen record — not maintained.**  
> Recorded 2026-07-10. This file documents the state of the project on that date. Commands, paths and metrics in it have *not* been re-verified against later code, so treat them as history rather than instructions.  
> For current usage see [README.md](../../README.md) and [AGENTS.md](../../AGENTS.md).

---

# Phân tích lựa chọn normalization cho nDSM, DTM và DSM trên Potsdam

## 1. Vấn đề cần làm rõ

Câu hỏi chính là: **vì sao không ưu tiên `log_global` khi dự đoán DTM, trong khi phương pháp này có vẻ phù hợp với dữ liệu độ cao?**

Câu trả lời ngắn gọn:

> `log_global` không sai đối với DTM, nhưng DTM Potsdam có cao độ tuyệt đối tương đối lớn trong khi biến thiên địa hình cục bộ trong mỗi patch lại nhỏ. Phép log nén mạnh phần biến thiên nhỏ này, làm mô hình khó học độ dốc và chi tiết mặt đất. `percentile` thể hiện chi tiết cục bộ tốt hơn, nhưng làm mất cao độ tuyệt đối nếu không có thêm một mốc cao độ (anchor).

Do đó cần phân biệt ba loại dữ liệu:

| Loại dữ liệu | Ý nghĩa | Khoảng giá trị điển hình |
|---|---|---:|
| nDSM | Chiều cao vật thể so với mặt đất | Thấp, thường từ 0 m đến vài chục mét |
| DTM | Cao độ tuyệt đối của mặt đất | Có thể cao, nhưng relief trong một patch thường nhỏ |
| DSM | Cao độ tuyệt đối của bề mặt, gồm đất, cây và công trình | Cao và có cả baseline lẫn chi tiết vật thể |

## 2. Hai phương pháp normalization

### 2.1. Log-global

Trong repository, `log_global` thực hiện ba bước: clip theo global bounds, lấy `ln(h + 1)`, sau đó scale về `[-1, 1]`:

$$
N_{log}(h) = 2\frac{\ln(\operatorname{clip}(h,g_{min},g_{max})+1)-\ln(g_{min}+1)}
{\ln(g_{max}+1)-\ln(g_{min}+1)}-1
$$

Ưu điểm:

- Một giá trị mét luôn có cùng normalized value ở mọi patch.
- Có thể khôi phục cao độ tuyệt đối mà không cần lưu bounds của từng patch.
- Phân giải tốt ở vùng độ cao thấp.

Nhược điểm:

- Độ phân giải normalized giảm dần khi cao độ tăng.
- Cao độ lớn và relief nhỏ chỉ chiếm một đoạn rất hẹp trong `[-1, 1]`.
- Các giá trị vượt global maximum bị clip và không thể phân biệt.

Triển khai tham khảo: [`src/data/normalization.py`](../../src/data/normalization.py#L50-L120).

### 2.2. Percentile theo từng patch

`percentile` lấy P1 và P99 của từng patch, clip dữ liệu vào khoảng này, rồi scale tuyến tính về `[-1, 1]`:

$$
N_{pct}(h) = 2\frac{\operatorname{clip}(h,P_1,P_{99})-P_1}{P_{99}-P_1}-1
$$

Ưu điểm:

- Luôn sử dụng gần như toàn bộ `[-1, 1]` để thể hiện biến thiên chính trong patch.
- Thể hiện tốt relief nhỏ, độ dốc và chi tiết bề mặt.
- Ít phụ thuộc vào cao độ tuyệt đối của khu vực.

Nhược điểm:

- Cùng một giá trị mét có thể nhận normalized value khác nhau ở các patch.
- Giá trị dưới P1 hoặc trên P99 bị clip.
- Không thể khôi phục cao độ tuyệt đối nếu không biết bounds hoặc một anchor tương ứng.

Triển khai tham khảo: [`src/data/normalization.py`](../../src/data/normalization.py#L123-L203).

## 3. Global bounds đang dùng cho Potsdam

Các bounds hiện có hoặc được suy ra từ tập train Potsdam:

| Dữ liệu | Global minimum | Global maximum |
|---|---:|---:|
| nDSM target | 0 m | 73 m |
| DTM target | 0 m | 51 m |
| DSM input | 0 m | 107 m |

Bounds DSM/nDSM được cấu hình trong [`configs/datasets/potsdam_ndsm.yaml`](../../configs/datasets/potsdam_ndsm.yaml#L7-L10). Với DTM, global maximum tính từ các patch train là khoảng 50.60 m và được làm tròn lên 51 m.

Thống kê trực tiếp các patch DTM cho thấy:

| Split | P50 toàn tập | P99 toàn tập | Maximum |
|---|---:|---:|---:|
| Train | khoảng 32.28 m | khoảng 46.93 m | 50.60 m |
| Validation | khoảng 32.58 m | khoảng 42.73 m | 43.96 m |
| Test | khoảng 32.18 m | khoảng 39.33 m | 40.27 m |

Như vậy các mức 60–100 m không xuất hiện trong DTM Potsdam của split hiện tại. Chúng phù hợp hơn khi phân tích DSM hoặc các bộ dữ liệu có cao độ tuyệt đối lớn hơn.

## 4. Bảng tính `log_global` theo độ cao

Bảng dưới sử dụng đúng global bounds của từng loại dữ liệu. Giá trị bằng `1.0000` sau khi vượt maximum là giá trị đã bị clip.

| Độ cao đầu vào | Log nDSM `[0,73]` | Log DTM `[0,51]` | Log DSM `[0,107]` |
|---:|---:|---:|---:|
| 0 m | -1.0000 | -1.0000 | -1.0000 |
| 2 m | -0.4895 | -0.4439 | -0.5307 |
| 4 m | -0.2521 | -0.1854 | -0.3125 |
| 10 m | 0.1142 | 0.2137 | 0.0243 |
| 15 m | 0.2884 | 0.4034 | 0.1843 |
| 20 m | 0.4147 | 0.5410 | 0.3005 |
| 30 m | 0.5957 | 0.7382 | 0.4668 |
| 40 m | 0.7256 | 0.8797 | 0.5863 |
| 44 m | 0.7689 | 0.9268 | 0.6260 |
| 45 m | 0.7791 | 0.9379 | 0.6354 |
| 46 m | 0.7891 | 0.9488 | 0.6446 |
| 50 m | 0.8270 | 0.9902 | 0.6795 |
| 60 m | 0.9102 | 1.0000 (clip) | 0.7560 |
| 70 m | 0.9808 | 1.0000 (clip) | 0.8208 |
| 80 m | 1.0000 (clip) | 1.0000 (clip) | 0.8771 |
| 90 m | 1.0000 (clip) | 1.0000 (clip) | 0.9268 |
| 100 m | 1.0000 (clip) | 1.0000 (clip) | 0.9714 |

### Độ nhạy của log-global giảm theo độ cao

Với DTM bounds `[0, 51]`, cùng một thay đổi 1 m tạo ra độ lệch normalized rất khác nhau:

| Thay đổi cao độ | Chênh lệch normalized |
|---:|---:|
| 10 → 11 m | 0.0440 |
| 30 → 31 m | 0.0161 |
| 40 → 41 m | 0.0122 |
| 45 → 46 m | 0.0109 |
| 50 → 51 m | 0.0098 |

Hệ quả:

- Với normalized L1, lỗi 1 m ở 45 m có trọng số nhỏ hơn khoảng 4 lần so với lỗi 1 m ở 10 m.
- Với normalized MSE, tỷ lệ này được bình phương và chênh lệch trọng số lên khoảng 16 lần.
- Vì thế mô hình có xu hướng quan tâm nhiều hơn đến sai số ở vùng thấp và ít quan tâm hơn đến cùng một sai số mét ở vùng cao.

## 5. Ví dụ percentile trên patch Potsdam thật

Sử dụng patch `potsdam_02_10_r00_c00`, thống kê P1/P99 là:

| Dữ liệu | P1 | P99 | Khoảng P1–P99 |
|---|---:|---:|---:|
| nDSM | 0.0000 m | 13.3759 m | 13.3759 m |
| DTM | 44.0335 m | 46.1004 m | 2.0669 m |
| DSM | 44.7600 m | 59.0000 m | 14.2400 m |

Bảng dưới chỉ đúng cho patch ví dụ này. Với patch khác, P1/P99 và toàn bộ ánh xạ percentile sẽ thay đổi.

| Độ cao đầu vào | Percentile nDSM | Percentile DTM | Percentile DSM |
|---:|---:|---:|---:|
| 0 m | -1.0000 | -1.0000 (clip) | -1.0000 (clip) |
| 2 m | -0.7010 | -1.0000 (clip) | -1.0000 (clip) |
| 4 m | -0.4019 | -1.0000 (clip) | -1.0000 (clip) |
| 10 m | 0.4952 | -1.0000 (clip) | -1.0000 (clip) |
| 15 m | 1.0000 (clip) | -1.0000 (clip) | -1.0000 (clip) |
| 20 m | 1.0000 (clip) | -1.0000 (clip) | -1.0000 (clip) |
| 30 m | 1.0000 (clip) | -1.0000 (clip) | -1.0000 (clip) |
| 40 m | 1.0000 (clip) | -1.0000 (clip) | -1.0000 (clip) |
| 44 m | 1.0000 (clip) | -1.0000 (clip) | -1.0000 (clip) |
| 45 m | 1.0000 (clip) | -0.0648 | -0.9663 |
| 46 m | 1.0000 (clip) | 0.9028 | -0.8258 |
| 50 m | 1.0000 (clip) | 1.0000 (clip) | -0.2640 |
| 60 m | 1.0000 (clip) | 1.0000 (clip) | 1.0000 (clip) |
| 70 m | 1.0000 (clip) | 1.0000 (clip) | 1.0000 (clip) |
| 80 m | 1.0000 (clip) | 1.0000 (clip) | 1.0000 (clip) |
| 90 m | 1.0000 (clip) | 1.0000 (clip) | 1.0000 (clip) |
| 100 m | 1.0000 (clip) | 1.0000 (clip) | 1.0000 (clip) |

## 6. Phân tích theo từng loại dữ liệu

### 6.1. nDSM: độ cao tương đối thấp

Trong patch ví dụ, nDSM P1–P99 là `0–13.3759 m`:

- `log_global [0,73]` biến khoảng này thành `-1.0000 → 0.2386`.
- Khoảng nDSM phổ biến đã chiếm khoảng 61.9% toàn dải normalized.
- `percentile` biến cùng khoảng thành đầy đủ `-1 → +1`, tăng tương phản thêm khoảng 1.6 lần.

Vì log đã khuếch đại tốt vùng thấp, lợi ích bổ sung của percentile đối với nDSM không quá lớn. Ngược lại, percentile làm mất ý nghĩa tuyệt đối giữa các patch và clip mọi vật thể cao hơn P99.

**Kết luận cho nDSM:** nếu mục tiêu là dự đoán chiều cao tuyệt đối theo mét và cần so sánh nhất quán giữa các patch, `log_global` thường hợp lý hơn. Chỉ nên ưu tiên percentile khi tương phản cục bộ quan trọng hơn việc giữ chiều cao tuyệt đối và chấp nhận clip các vật thể hiếm, rất cao.

### 6.2. DSM: cao độ tuyệt đối cao và có chi tiết bề mặt

Trong patch ví dụ, DSM P1–P99 là `44.76–59.00 m`:

- `log_global [0,107]` chỉ biến khoảng này thành `0.6332 → 0.7489`.
- Khoảng DSM chính chỉ sử dụng khoảng 5.8% toàn dải normalized.
- `percentile` sử dụng đầy đủ `-1 → +1`, tạo tương phản normalized lớn hơn khoảng 17 lần.

**Kết luận cho DSM:** nếu DSM được dùng làm condition để mô hình nhận diện mái nhà, cây, biên công trình và độ gồ ghề, percentile/local affine hợp lý hơn. Tuy nhiên nên truyền thêm cao độ nền tuyệt đối dưới dạng scalar, channel hoặc anchor; nếu không, hai patch ở cao độ rất khác nhau có thể trở nên gần như giống nhau sau normalization.

### 6.3. DTM: cao độ tuyệt đối cao nhưng relief cục bộ nhỏ

Trong patch ví dụ, DTM P1–P99 chỉ là `44.0335–46.1004 m`:

- `log_global [0,51]` biến khoảng này thành `0.9272 → 0.9499`.
- Độ rộng normalized chỉ là `0.0227`, tương đương 1.14% toàn dải.
- `percentile` biến khoảng thành đầy đủ `-1 → +1`.

Tỷ lệ tăng độ phân giải normalized của percentile so với log là:

$$
\frac{2}{0.0227} \approx 88
$$

Đây là lý do chính không nên ưu tiên pure `log_global` cho DTM Potsdam: mô hình rất khó nhìn thấy relief nhỏ khi toàn bộ patch DTM bị dồn gần `+1`.

Tuy nhiên pure percentile cũng chưa đủ vì normalized DTM không còn chứa cao độ tuyệt đối. Cần một anchor để đưa kết quả trở lại đúng hệ cao độ.

## 7. Vấn đề với cách denormalize DTM percentile hiện tại

Trong tiled inference, pipeline hiện dùng:

$$
DTM_{min}=P_5(DSM)
$$

$$
DTM_{max}=DTM_{min}+1.2\text{ m}
$$

Tham khảo [`src/models/pipeline.py`](../../src/models/pipeline.py#L326-L338) và giá trị mặc định trong [`src/utils/config.py`](../../src/utils/config.py#L113).

Với patch ví dụ:

- DTM P1–P99 thật: `44.0335–46.1004 m`, rộng `2.0669 m`.
- DSM P5: `45.16 m`.
- Khoảng inference hiện dùng: `45.16–46.36 m`, rộng `1.2 m`.

Khoảng inference:

- Hẹp hơn khoảng 42% so với relief P1–P99 thật.
- Cận dưới cao hơn DTM P1 khoảng 1.13 m.
- Có nguy cơ làm phẳng địa hình và đẩy các vùng DTM thấp lên cao.

Như vậy percentile giải quyết tốt độ phân giải trong normalized space, nhưng cách xác định anchor và scale ở inference vẫn cần được cải thiện.

## 8. Khuyến nghị

| Trường hợp sử dụng | Phương pháp phù hợp |
|---|---|
| nDSM thấp, cần đúng chiều cao tuyệt đối | `log_global` |
| nDSM chỉ cần tương phản vật thể cục bộ | `percentile`, chấp nhận clip và mất scale tuyệt đối |
| DSM làm condition, ưu tiên cấu trúc cục bộ | `percentile` hoặc local affine, kèm absolute-elevation anchor |
| DTM tuyệt đối với relief nhỏ | Percentile/residual kèm anchor; không dùng pure `log_global` |
| DTM cần cả cao độ tuyệt đối và chi tiết | Dự đoán residual quanh một anchor, dùng fixed linear scale cho residual |

Phương án phù hợp nhất cho DTM là tách cao độ thành hai thành phần:

$$
DTM = anchor + residual
$$

Trong đó:

- `anchor` có thể lấy từ P5/P10 của DSM, một DTM thô hoặc một nhánh dự đoán low-frequency.
- `residual = DTM - anchor` có khoảng nhỏ quanh 0 và nên được normalize bằng fixed linear range đối xứng.
- Anchor được giữ riêng để bảo toàn cao độ tuyệt đối.
- Mô hình tập trung học residual để bảo toàn độ dốc và chi tiết địa hình.

## 9. Kết luận cuối cùng

- Ở vùng thấp kiểu nDSM, `log_global` đã dành nhiều normalized range cho các giá trị 0–15 m và vẫn giữ được ý nghĩa tuyệt đối giữa các patch. Đây thường là lựa chọn tốt hơn cho target nDSM theo mét.
- Ở vùng cao kiểu DSM, `log_global` nén mạnh chi tiết bề mặt. Percentile phù hợp hơn để làm condition, nhưng cần kèm thông tin cao độ nền.
- Đối với DTM Potsdam, vấn đề không chỉ là cao độ cao mà là **cao độ nền cao kết hợp với relief rất nhỏ**. Đây là trường hợp bất lợi nhất cho log-global.
- Giải pháp cân bằng không phải pure log-global hoặc pure percentile, mà là **local/residual normalization có absolute anchor**.
