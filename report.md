# Báo cáo Day 17 — Neural Network Architectures

Nguyễn Lê Trọng Mạnh · 2A202603857

Các mô hình phân loại chữ số MNIST đều chạy trên CPU với PyTorch 2.15.0+cpu. Mỗi lượt dùng 55.000 ảnh để huấn luyện, 5.000 ảnh để chọn cấu hình (val) và 10.000 ảnh để đánh giá cuối cùng (test). Khi đổi seed, cả trọng số ban đầu lẫn cách chia tập train và val đều thay đổi. Các kết quả dạng trung bình ± độ lệch chuẩn mẫu được tính từ ba seed 0, 1 và 2 trong `results.csv`.

## 1. MLP và CNN

Trên tập val, CNN gốc đạt 98,09 ± 0,12% với 9.098 tham số. MLP đạt 95,23 ± 0,41% dù có tới 50.890 tham số, gấp 5,59 lần CNN. Trong MLP, mỗi pixel trong số 784 pixel đầu vào có một trọng số riêng cho từng nút ở lớp ẩn. CNN dùng cùng một bộ lọc ở nhiều vị trí, nên có thể nhận ra một đoạn nét ở những chỗ khác nhau trên ảnh mà vẫn tiết kiệm trọng số.

Phần MLP dùng tensor và autograd, tính loss bằng `logsumexp` rồi cập nhật trọng số bằng SGD viết tay. Phép tích chập dùng `unfold` để lấy các ô ảnh trước khi nhân ma trận.

## 2. Xáo pixel và dịch ảnh

Ở seed 0, khi áp dụng cùng một cách xáo pixel cho cả ba tập dữ liệu, độ chính xác val của MLP nhích từ 94,82% lên 95,28%. Một lượt chạy chưa đủ để kết luận việc xáo pixel có lợi. Với MLP, mỗi vị trí sau khi xáo vẫn luôn ứng với cùng một pixel ban đầu. CNN phụ thuộc nhiều hơn vào các pixel nằm cạnh nhau để nhận ra nét chữ. Khi các nét bị xáo rời, độ chính xác của CNN giảm từ 98,18% xuống 94,56%.

Chỉ cần dịch ảnh sang phải 4 pixel, độ chính xác val của CNN gốc đã giảm từ 98,18% xuống 61,40%. Pooling giúp mô hình chịu được dịch chuyển nhỏ, nhưng sau bước flatten, lớp phân loại vẫn phân biệt đặc trưng theo vị trí. Kết quả này là lý do để thử dịch ảnh ngay trong lúc huấn luyện.

## 3. Thí nghiệm và chọn cấu hình trên validation

Các lượt dưới đây dùng seed 0. CNN gốc có hai tầng tích chập với lần lượt 8 và 16 kênh, dùng flatten trước lớp phân loại và học trong 2 epoch. Với aug2 hoặc aug4, mỗi ảnh huấn luyện được dịch ngẫu nhiên tối đa 2 hoặc 4 pixel theo mỗi trục. Phần trống lấy màu nền sau chuẩn hóa.

| Cấu hình | Tham số | Val % | Val dịch 4 % | p95 ms | Train s |
|---|---:|---:|---:|---:|---:|
| CNN gốc | 9.098 | 98.18 | 61.40 | 1.807 | 92.1 |
| CNN + aug2 | 9.098 | 97.96 | 90.64 | 1.113 | 69.6 |
| CNN + BatchNorm | 9.146 | 98.16 | 64.16 | 1.277 | 74.5 |
| LSTM | 24.714 | 96.98 | 49.82 | 1.442 | 22.0 |
| CNN 1 conv, 8 kênh | 4.010 | 96.84 | 44.68 | 0.627 | 19.6 |
| CNN 1 conv, 8 kênh + aug2 | 4.010 | 96.60 | 78.58 | 0.520 | 23.1 |
| CNN 1 conv, 8 kênh + BN + aug4, 8 epoch | 4.026 | 94.30 | 89.58 | 2.215 | 117.9 |
| CNN 1 conv, 12 kênh + aug2, 8 epoch | 6.010 | 97.68 | 87.20 | 0.556 | 109.7 |

Ba lượt thử riêng lần lượt thêm aug2, thêm BatchNorm và thay CNN bằng LSTM. LSTM đọc từng hàng của ảnh qua 28 bước. Dù chỉ mất 22 giây huấn luyện, nó cần nhiều tham số hơn CNN gốc và đạt 96,98% trên val. Các lượt kết hợp nhiều thay đổi được xét riêng. Thời gian train và độ trễ có dao động theo tải CPU.

Theo tiêu chí của bài, mức val thấp nhất có thể chấp nhận là 97,68%, thấp hơn CNN gốc 0,50 điểm phần trăm. Trong các cấu hình đạt mức này, `cnn / w8-flatten-aug2` nhận đúng nhiều ảnh dịch 4 pixel nhất (90,64%), nên đây là cấu hình được chọn. Bản 4.010 và 4.026 tham số đều dưới ngưỡng. Riêng bản dùng aug4 nhận đúng 89,58% ảnh dịch nhưng chỉ đạt 94,30% trên ảnh gốc. Chỉ số `test_acc` được dùng sau khi đã chọn xong.

## 4. Kết quả ba seed và phương án nhỏ nhẹ

Mỗi ô ghi ba tỷ lệ theo thứ tự: val, test và test khi dịch phải 4 pixel (%).

| Model / config | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| CNN gốc `w8-flatten` | 98.18 / 98.48 / 62.90 | 97.96 / 98.36 / 61.34 | 98.14 / 98.57 / 64.23 |
| Chọn theo rubric `w8-flatten-aug2` | 97.96 / 98.49 / 92.39 | 98.06 / 98.48 / 91.47 | 97.92 / 98.56 / 89.65 |
| Bản nhẹ `w12-flatten-d1-aug2-ep8` | 97.68 / 98.12 / 88.67 | 97.68 / 98.19 / 87.72 | 97.76 / 98.11 / 88.43 |

| Cấu hình | Val % (TB ± SD) | Test % (TB ± SD) | Test dịch 4 % (TB ± SD) | Trung vị p95 ms |
|---|---:|---:|---:|---:|
| CNN gốc | 98.09 ± 0.12 | 98.47 ± 0.11 | 62.82 ± 1.45 | 1.807 |
| Chọn theo rubric | 97.98 ± 0.07 | 98.51 ± 0.04 | 91.17 ± 1.39 | 1.113 |
| Bản nhẹ | 97.71 ± 0.05 | 98.14 ± 0.04 | 88.27 ± 0.49 | 0.687 |

Nếu cần mô hình nhẹ, bản `w12-flatten-d1-aug2-ep8` dùng 6.010 tham số, giảm 33,9% so với CNN gốc. Bản này có một tầng tích chập 3×3, tiếp theo là ReLU và max pooling 4×4. Sau khi trải phẳng, lớp Linear nhận 588 giá trị và trả về điểm cho 10 chữ số. Như vậy chỉ còn hai lớp có trọng số, so với ba lớp của CNN gốc. Huấn luyện 8 epoch giúp bản nhẹ đạt vừa đủ 97,68% val ở seed 0. Số epoch chỉ ảnh hưởng lúc huấn luyện.

Trên ba seed, bản nhẹ đạt 98,14% test, khá gần mức 98,51% của cấu hình đã chọn. Khi chữ số lệch 4 pixel, khoảng cách rõ hơn (88,27% so với 91,17%). Có thể chạy lại bản nhẹ bằng lệnh sau.

```bash
python train.py --model cnn --width 12 --depth 1 --augment 2 --epochs 8 --seed 0
```

Phép thử dịch ảnh chưa cho biết mô hình sẽ đọc tốt đến đâu khi chữ bị xoay, bị cắt mất nét hoặc có kiểu viết khác MNIST. Thời gian huấn luyện của bản nhẹ cũng cần đọc riêng theo từng lượt. Ở seed 2, máy bị gián đoạn nên CSV ghi `train_s = 17787.6` s. Hai lượt chạy liền mạch mất 109.7 và 115.8 giây.

## Thử giảm tiếp số tham số

Bốn mô hình dưới đây cùng học trên 55.000 ảnh trong 8 epoch, với seed 0 và mức dịch ảnh huấn luyện ±2 pixel. Phần định nghĩa nằm trong [tinyarch/models.py](tinyarch/models.py). Các số đo gốc nằm trong [compact_results.csv](compact_results.csv).

| Mô hình | Tham số học được | Val (%) | Val dịch 4 pixel (%) | Test (%) | p95 CPU (ms) |
|---|---:|---:|---:|---:|---:|
| `compact_cnn` | 3.370 | 98.12 | 92.14 | 98.67 | 0.640 |
| `cnn_1k` | 990 | 95.86 | 84.62 | 96.48 | 0.463 |
| `single_conv` | 820 | 91.24 | 87.34 | 91.70 | 1.873 |
| `one_weight` | 1 | 16.66 | 16.70 | 17.80 | 1.185 |

Trong bốn bản, chỉ `compact_cnn` vượt ngưỡng val 97,68% của bài. Ở cùng seed 0, nó cũng nhận đúng 92,14% ảnh val dịch 4 pixel, cao hơn mức 90,64% của cấu hình đã chọn ở mục 3. Đây là ứng viên đáng thử tiếp ở seed 1 và 2 trước khi so sánh kết quả trung bình.

Nếu giới hạn là 1.000 tham số, `cnn_1k` đạt độ chính xác test cao nhất trong ba bản đủ nhỏ. Bỏ lớp Linear ở `single_conv` giúp giảm thêm 170 tham số, nhưng độ chính xác test giảm 4,78 điểm phần trăm. Ở cực hạn, `one_weight` chỉ học một hệ số điều chỉnh độ đậm của nét và dùng 10 mẫu chữ số bảy đoạn cố định để phân loại. Kết quả 17,80% test cho thấy giới hạn của cách đọc chữ viết tay này.

## Phụ lục bonus diffusion

Phần sinh ảnh dùng U-Net có 349.633 tham số. Với cấu hình CPU trong README, mô hình học 3 epoch trên 20.000 ảnh, dùng seed 0 và T=200. Lượt huấn luyện mất 749.2 giây, loss cuối là 0.0445. Để so thời gian sinh ảnh, cả ba lượt đều dùng DDIM với eta=1, cùng seed khởi đầu và mỗi lần sinh 64 ảnh. Số đo chi tiết nằm trong `diffusion.csv`.

| Số lần gọi mạng | Thời gian / 64 ảnh (s) | ms / lần gọi cho batch 64 | Ảnh |
|---|---:|---:|---|
| 200 | 56.84 | 284.2 | [samples_200.png](samples_200.png) |
| 20 | 4.51 | 225.7 | [samples_20.png](samples_20.png) |
| 5 | 1.15 | 230.8 | [samples_5.png](samples_5.png) |

Ở 20 bước, U-Net sinh 64 ảnh trong 4,51 giây, so với 56,84 giây ở 200 bước. Trong cả hai bộ ảnh đều thấy hình chữ số, dù một số nét méo đến mức khó đọc. Rút xuống 5 bước chỉ mất 1,15 giây, nhưng nền lấm tấm hơn và nhiều nét bị đứt. Đây là nhận xét khi xem ảnh của một seed. Thời gian mỗi lần gọi mạng cũng dao động theo tải CPU nên tổng thời gian chỉ giảm gần theo số bước.

Có thể tạo lại ba bộ ảnh bằng lệnh `python diffuse.py --epochs 3 --n-train 20000 --device cpu`.

Bài có sử dụng Codex để viết và kiểm thử mã, chạy thí nghiệm và tổng hợp báo cáo từ kết quả đo.
