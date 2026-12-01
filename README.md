# Day 17 · Viết và kiểm thử MLP, CNN

**K5 L3 · Track 4 · Day 17 · Bài nộp cá nhân.** Xem [checkpoint](CHECKPOINTS.md), [quy tắc làm bài](RULES.md), [hướng dẫn nộp](SUBMISSION.md) và [rubric](RUBRIC.md).

Bạn sẽ tự viết perceptron nhiều lớp (MLP) và mạng tích chập (CNN) để phân loại chữ số viết tay trong MNIST. So sánh các cấu hình trên tập validation (val), chạy lại cấu hình đã chọn qua ba seed rồi nộp mã, CSV và báo cáo.

![Luồng làm bài từ MLP và CNN đến cải tiến, kèm bước diffusion tùy chọn](docs/img/path.png)

Bạn có thể chạy luồng bắt buộc trên CPU. Trong lần kiểm thử Windows với 55.000 ảnh train và hai epoch, phần huấn luyện mất khoảng 3 giây mỗi lượt MLP và 27 giây mỗi lượt CNN gốc.

Mở [hướng dẫn tương tác](guide/index.html) trong trình duyệt để xem hình và sao chép lệnh, kể cả khi offline.

## Bước 0 · Cài đặt (10 phút)

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tests/test_todos.py
```

Nếu PowerShell chặn `Activate.ps1`, sau khi tạo `.venv`, dùng `.\.venv\Scripts\python.exe` thay cho `python` trong các lệnh cài đặt, test và chạy lab.

### Bash trên macOS hoặc Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/test_todos.py
```

Trên starter, `tests/test_todos.py` báo 6 FAIL vì các TODO còn trống.

Lần chạy `train.py` đầu tiên tự tải MNIST vào `data/`.

## Bước 1 · Mạng nơ-ron thô (25 phút)

File `tinyarch/raw.py`. Không `nn.Linear`, không optimizer: chỉ tensor và autograd.

| TODO | Bạn viết | Test |
|---|---|---|
| 1a `forward` | duỗi ảnh thành 784 số → `relu(x·W1 + b1)·W2 + b2` | đúng shape (B, 10) và đúng công thức |
| 1b `cross_entropy` | trung bình của −log p(nhãn đúng), dùng `logsumexp` | khớp `F.cross_entropy`; không ra `inf` khi logits lớn |
| 1c `sgd_step` | `w ← w − lr·grad`, rồi xoá grad | một bước trên ví dụ tính tay |

```bash
python tests/test_todos.py                 # 3 test test_1* phải PASS
python train.py --model raw_mlp            # 2 epoch, vài giây
python train.py --model raw_mlp --seed 1   # rồi --seed 2: ba seed để có trung bình ± độ lệch chuẩn
```

Đọc `train_raw` trong `train.py`. Xem cách tính logits và loss, gọi `backward()` để tính gradient rồi cập nhật trọng số bằng `sgd_step`.

## Bước 2 · CNN và kiểm tra nó (30 phút)

![conv = unfold + nhân ma trận: một ô 3×3 thành một cột, cùng một kernel nhân với mọi cột](docs/img/conv_unfold.png)

File `tinyarch/conv.py`. TODO-2 `conv2d`: dùng `F.unfold` cắt ảnh thành các ô 3×3, rồi nhân **cùng một**
kernel với mọi ô (đó là weight sharing). Cẩn thận: bias có shape (C_out,), phải thành (C_out, 1) để cộng vào
(B, C_out, L). Class `CNN` đã ráp sẵn từ conv của bạn:
conv 3×3 → ReLU → pool → conv 3×3 → ReLU → pool → flatten → 10 lớp. 9,098 tham số, ít hơn mạng thô (50,890)
khoảng 5.6 lần.

```bash
python tests/test_todos.py                 # test_2_* PASS
python train.py --model cnn --seed 0       # rồi --seed 1, --seed 2
python train.py --model raw_mlp --permute  # shuffle test
python train.py --model cnn --permute
python summary.py                          # bảng tóm tắt
```

Mỗi lượt chạy thêm một dòng vào `results.csv`. Các cột accuracy dùng tỉ lệ từ 0 đến 1.

- `val_acc` là độ chính xác trên ảnh validation gốc. `val_shift4` đo trên ảnh validation đã dịch phải 4 pixel.
- `test_acc`, `shift2_acc` và `shift4_acc` dùng tập test, lần lượt với ảnh gốc, ảnh dịch phải 2 pixel và ảnh dịch phải 4 pixel.
- `params` là số tham số. `train_s` là số giây huấn luyện. `p50_ms` và `p95_ms` là trung vị và phân vị 95 của thời gian dự đoán một ảnh trên CPU.

![Cùng một chữ số: ảnh gốc, dịch phải 4 pixel, và xáo pixel theo một hoán vị cố định](docs/img/tests.png)

Kiểm tra CNN bằng ba câu hỏi:
1. So `val_acc` và `params` của MLP và CNN.
2. Với `--permute`, cả train, val và test dùng cùng một hoán vị pixel. So các lượt ảnh gốc và ảnh xáo ở seed 0 để đo tác động lên từng model.
3. So `val_acc` và `val_shift4` của CNN gốc để đo ảnh hưởng của việc dịch ảnh.

## Bước 3 · Cải tiến CNN hoặc thử kiến trúc khác (45 phút)

Mục tiêu là tăng độ chính xác khi chữ số lệch khỏi giữa khung hình. So các lượt thử ở seed 0 với CNN gốc cùng seed. Giữ cấu hình có `val_acc` giảm tối đa 0,5 điểm phần trăm, rồi chọn `val_shift4` cao nhất. Dùng số đo trên test cho báo cáo cuối.

Ví dụ, nếu CNN gốc có `val_acc = 0.982`, ngưỡng là `0.977`. Nếu cả ba lượt đầu đều dưới ngưỡng, thử thêm một thay đổi ở seed 0 rồi lọc lại. Có thể thử `--augment 2` với CNN nếu chưa chạy cấu hình đó.

Hoàn thành `random_shift` trong `tinyarch/data.py` để dịch ngẫu nhiên ảnh huấn luyện. Dùng `--augment` cho các model ở Bước 3. Chạy lượt xáo pixel (`--permute`) riêng.

![random_shift: mỗi ảnh train dịch một khoảng ngẫu nhiên, phần lộ ra tô màu nền](docs/img/augment.png)

**Hướng A · đổi một thiết lập của CNN gốc `w8-flatten`**

| Thay đổi | Lệnh | Tác động |
|---|---|---|
| augmentation | `--augment 2` | cho model thấy chữ số lệch ngay lúc train (TODO-3); dùng cho CNN và các kiến trúc thử ở Bước 3 |
| head | `--head gap` | lấy trung bình theo chiều cao và chiều rộng của mỗi bản đồ đặc trưng trước lớp phân loại |
| BatchNorm | `--bn` | chuẩn hoá sau mỗi conv |
| rộng hơn | `--width 16` | gấp đôi số kênh (đếm lại tham số!) |
| train lâu hơn | `--epochs 4` | gấp đôi thời gian train |
| dropout | `--dropout 0.2` | tắt ngẫu nhiên một phần đặc trưng lúc train |

**Hướng B · đổi kiến trúc** (các họ của bài giảng, cùng cỡ 13k–25k tham số):

![Cùng một ảnh, bốn cách đọc: MLP duỗi thành hàng, CNN trượt ô 3×3, RNN/LSTM/Mamba đọc từng hàng, ViT chia patch 4×4](docs/img/how_models_read.png)


| Model | Đọc ảnh thế nào | Cần viết | Phần bài giảng |
|---|---|---|---|
| `rnn`, `lstm`, `gru` | 28 hàng, mỗi bước một hàng 28 pixel; trả lời sau hàng cuối | không | 03 |
| `cnn_attn` | conv stem → 7×7 = 49 vị trí → 1 block self-attention | TODO-A `attention()` | 04 |
| `vit` | chiếu 49 patch 4×4 thành token, rồi qua 2 block attention. Mã dùng `Conv2d` với stride 4 để chiếu patch | TODO-A `attention()` | 05 |
| `mamba` | 28 hàng, 2 block selective scan; chậm (vòng lặp Python), thử ở seed 0 trước | TODO-M `selective_scan()` | 06 |

TODO-A nằm ở `tinyarch/attention.py`, TODO-M ở `tinyarch/mamba.py`; kiểm tra bằng `python tests/test_extra.py`. Khi làm xong TODO-M, thử Mamba bằng `python train.py --model mamba --seed 0`.

`train.py --seed` nhận một seed cho mỗi lượt chạy. `run_all.py --seeds` nhận một hoặc nhiều seed.

Thử ít nhất ba thay đổi riêng lẻ ở seed 0, gồm một kiến trúc khác CNN. Ví dụ, chạy ba lệnh sau rồi xem bảng kết quả.

```bash
python train.py --model cnn --augment 2 --seed 0
python train.py --model cnn --bn --seed 0
python train.py --model lstm --seed 0
python summary.py
```

Sau khi đo riêng LSTM và augmentation, bạn có thể thử ghép bằng `python train.py --model lstm --augment 2 --seed 0`. Lượt ghép không tính vào ba thay đổi bắt buộc.

Chạy lại cấu hình đã chọn ở seed 1 và 2. So kết quả qua ba seed với CNN gốc, ghi trung bình và độ lệch chuẩn. Khi giải thích kết quả, xem cả số tham số, độ trễ dự đoán và thời gian huấn luyện.

### Biến thể CNN nhỏ với một tầng convolution

`--depth 1` dùng một conv 3×3 với 8 kênh, ReLU, max pooling 4×4 rồi lớp phân loại
`392 → 10`. Mô hình có 4.010 tham số, giảm 55,9% so với CNN gốc hai tầng conv
(9.098 tham số). Mặc định `--depth 2` giữ cấu hình baseline của bài lab.

```bash
python train.py --model cnn --depth 1 --seed 0
python train.py --model cnn --depth 1 --augment 2 --seed 0
```

So `val_acc`, `val_shift4` và `p95_ms` trước khi chọn bản nhỏ. Tên cấu hình có hậu tố
`-d1`; `verify.py` nhận diện hậu tố này để train lại đúng kiến trúc.

Bản nhỏ cân bằng hơn đã được thử với 12 kênh, augmentation ±2 pixel và 8 epoch:

```bash
python train.py --model cnn --width 12 --depth 1 --augment 2 --epochs 8 --seed 0
```

Cấu hình `w12-flatten-d1-aug2-ep8` có 6.010 tham số, giảm 33,9% so với CNN gốc;
số tầng có trọng số giảm từ hai conv và một Linear xuống một conv và một Linear.
Thời gian train có thể dài hơn vì tăng số epoch. Xem `report.md` để so độ chính xác,
khả năng chịu dịch ảnh và độ trễ qua ba seed trước khi quyết định sử dụng.

## Bước 4 · Diffusion (tùy chọn, điểm cộng)

U-Net dùng self-attention, nên hoàn thành TODO-A `attention()` trong `tinyarch/attention.py` trước. Sau đó làm TODO-D1 `q_sample()` và TODO-D2 `diffusion_loss()` trong `tinyarch/diffusion.py`.

Chạy `python tests/test_extra.py` và kiểm tra ba test attention và hai test diffusion đều PASS. Hai test Mamba có thể báo FAIL nếu bạn chưa làm TODO-M. Sau đó chạy diffusion.

```bash
python diffuse.py --epochs 3      # GPU laptop ~2 phút; CPU ~9 phút (hoặc --n-train 20000) → samples_200/20/5.png, diffusion.csv
```

![Ảnh sinh bởi U-Net tí hon ở 200, 20 và 5 lần gọi mạng](docs/img/diffusion.png)

So ảnh và thời gian ở 200 / 20 / 5 lần gọi mạng: thời gian sinh ảnh tỉ lệ với số lần gọi. Ảnh trên là một lần chạy mẫu;
ảnh của bạn sẽ khác.

## Nộp bài

Chạy `python verify.py --rerun 2` rồi làm theo [hướng dẫn nộp bài](SUBMISSION.md). Giữ một dòng do chương trình ghi cho mỗi tổ hợp `(model, config, seed, permute)`.

Viết báo cáo một trang dựa trên số liệu của bạn.

1. So số tham số và `val_acc` của MLP và CNN. Giải thích vai trò của việc dùng chung kernel.
2. So độ chính xác ở seed 0 trước và sau khi xáo pixel cho mỗi model. Giải thích ảnh hưởng của vị trí tương đối giữa các pixel.
3. Lập bảng các thay đổi ở seed 0 với `val_acc`, `val_shift4`, `params`, `p95_ms` và `train_s`. So ít nhất một kiến trúc khác với CNN gốc và giải thích sự đánh đổi.
4. Ghi model và config đã chọn, lý do chọn, số đo qua ba seed và một rủi ro khi dùng thực tế.

## Chấm điểm

Xem [RUBRIC.md](RUBRIC.md) để biết tiêu chí, bằng chứng và điểm bonus.

## Quy tắc

- Chọn bằng `val_shift4` trong số các cấu hình đạt ngưỡng `val_acc` ở Bước 3. Dùng số đo test cho báo cáo cuối.
- `results.csv` phải do chính code của bạn sinh ra (giảng viên chạy lại một dòng bất kỳ).
- Mọi lần chạy cùng `--n-train` (mặc định: toàn bộ 55,000 ảnh). Máy chậm: cả lớp dùng `--n-train 20000`.

## Góp ý bài lab (30 giây)

Mở [form góp ý bài lab](https://docs.google.com/forms/d/e/1FAIpQLSd8Mh7YkGEn-hnaePgbli4KqJ8-rkzCrFOIjr3YyCcrDs1UHA/viewform), chọn **Track 4** và **L3 · Day17**.
