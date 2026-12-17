# Conditional WGAN-GP cho MNIST

Mục tiêu: học và kiểm tra conditional WGAN-GP sinh chữ số 0–9, sau đó
tái sử dụng phần lõi huấn luyện cho bài toán functional connectivity.

Hiện đã có môi trường CPU, hai mạng G/C có điều kiện nhãn, loss, GP và
bộ đọc MNIST với các tập train–validation–test được lưu cố định. Vòng
huấn luyện đã chạy thử 100 cập nhật G / 500 cập nhật Critic trên MNIST.
Kiểm tra số học, cập nhật trọng số và lưu/tải trạng thái đều đạt; ảnh
sinh hiện vẫn mờ và chưa phân biệt rõ các nhãn 0–9.

## Bước 1: môi trường CPU

Môi trường Anaconda riêng: `wgan-gp-mnist`.

Các thư viện được cài bằng Conda từ channel `conda-forge`. Môi trường này
dùng PyTorch và torchvision bản CPU; cấu hình GPU sẽ được xem xét riêng
khi cần chạy trên máy khác.

### Kích hoạt trên máy hiện tại

```bash
source /home/anh-kiet-nguyen/anaconda3/etc/profile.d/conda.sh
conda activate wgan-gp-mnist
```

### Tái tạo môi trường

Đặc tả các thư viện chính nằm trong `environment.yml`.

```bash
conda env create --file environment.yml
conda activate wgan-gp-mnist
```

File `environment-linux-64.lock.txt` ghi lại toàn bộ 131 gói Conda, gồm
đúng phiên bản, build và mã MD5 của từng gói đã cài trên Linux x86-64:

```bash
conda create --name wgan-gp-mnist --file environment-linux-64.lock.txt
```

Chọn một cách tạo môi trường; không chạy cả hai cho cùng một tên đã tồn tại.
Môi trường CPU này chưa phải cấu hình GPU dành cho máy lab.

### Kiểm tra môi trường

Tại thư mục gốc dự án, sau khi kích hoạt môi trường:

```bash
python -B scripts/check_environment.py
```

Script kiểm tra NumPy/PyTorch trên CPU, chuyển đổi và chuẩn hóa ảnh nhỏ,
một toán tử native của torchvision, khả năng lấy đạo hàm tiếp qua gradient
đầu vào, và xuất PNG không cần giao diện đồ họa.

Ví dụ đạo hàm dùng hàm tuyến tính có đáp án tính tay. Đây là kiểm tra
backend tính toán, chưa phải kiểm tra một mô hình WGAN-GP đã triển khai.

Mỗi lần chạy thành công tạo một báo cáo JSON mới trong `reports/`.
Script không tải MNIST, không train mô hình và không ghi đè báo cáo cũ.

Kết quả bước 1: cả 5 kiểm tra runtime đều thành công, được lưu trong
`reports/environment-check-step1.json`. Việc kích hoạt môi trường bằng
tên `wgan-gp-mnist` cũng đã được chạy và xác nhận đúng đường dẫn.

Đây là kết quả kiểm tra môi trường CPU, không phải kết quả huấn luyện.

## Bước 2: hai mạng có điều kiện

Đây là MLP nhỏ được thiết kế để đọc hiểu và kiểm tra từng thành phần;
không phải tái lập nguyên kiến trúc thí nghiệm ảnh trong bài WGAN-GP.

| Mạng | Luồng xử lý |
| --- | --- |
| Generator | 100 số ngẫu nhiên + one-hot 10 phần tử → Linear 128 → ReLU → Linear 256 → ReLU → Linear 784 → Tanh → ảnh `1 × 28 × 28` |
| Critic | 784 pixel + one-hot 10 phần tử → Linear 256 → LeakyReLU 0.2 → Linear 128 → LeakyReLU 0.2 → Linear 1 → một điểm thực |

One-hot là vector có một phần tử bằng 1 ứng với nhãn và các phần tử còn
lại bằng 0. Người gọi chỉ cần truyền nhãn nguyên; mạng tự mã hóa one-hot.

G dùng Tanh để tạo giá trị trong `[-1, 1]`, phù hợp với cách chuẩn hóa
MNIST đã chọn. Critic không có sigmoid, BatchNorm hoặc Dropout: điểm
không bị ép về xác suất và mỗi mẫu được xử lý độc lập với các mẫu khác.
Không có bước weight clipping trong hai lớp mô hình.

Các lớp Linear dùng khởi tạo mặc định của PyTorch. Seed được đặt bên
ngoài khi tạo mô hình; cấu hình hiện tại dùng seed 42 và `float32` trên CPU.

### File và giao diện

| File | Trách nhiệm hiện tại |
| --- | --- |
| `wgan_gp/models.py` | Hai lớp `ConditionalGenerator`, `ConditionalCritic` và hàm `build_models` |
| `configs/mnist_wgan_gp.json` | Kiến trúc, seed, cấu hình CPU, huấn luyện và xuất ảnh; lượt chạy thử được ghi ở bước 5 |
| `scripts/check_models.py` | Dựng mạng từ JSON và kiểm tra offline các kích thước, miền giá trị và đường đạo hàm |
| `tests/test_models.py` | Kiểm tra nhãn bằng trọng số được kiểm soát, batch size 1, đạo hàm, lưu/tải, seed và đầu vào không hợp lệ |

Với batch có B mẫu:

```text
G(noise, labels): (B, 100), (B,) → (B, 1, 28, 28)
C(images, labels): (B, 1, 28, 28), (B,) → (B,)
```

Nhãn có dtype `torch.int64` (`torch.long`), giá trị 0–9, và nằm cùng
thiết bị với dữ liệu. Dữ liệu phải là số thực hữu hạn. Các lớp kiểm tra
kích thước, nhãn và batch trước khi tính đầu ra.

### Chạy kiểm tra

Sau khi kích hoạt môi trường, tại thư mục gốc dự án:

```bash
python -B -m scripts.check_models
python -B -m pytest -q -W error
```

Script kiểm tra tạo báo cáo JSON mới; không tải dữ liệu và không cập nhật
trọng số. Nó chỉ dùng nhiễu ngẫu nhiên và nhãn 0–9.

Kết quả đã chạy cho bước 2:

- `24 passed in 1.37s`, chạy trên CPU với `OMP_NUM_THREADS=1` và `MKL_NUM_THREADS=1`.
- G tạo đúng tensor `(10, 1, 28, 28)`; C trả về `(10,)`.
- Số tham số: G **248720**, C **236545**.
- Gradient truyền được về G qua critic có tham số giữ cố định.
- Gradient theo đầu vào critic có thể tiếp tục được lấy đạo hàm theo
  tham số critic, là khả năng cần cho GP ở bước sau.
- Các ví dụ có trọng số được đặt trước xác nhận nhãn đi vào cả G và C.
- Lưu/tải `state_dict` giữ nguyên đầu ra trên CPU trong điều kiện kiểm tra.

Báo cáo: `reports/model-check-step2.json` và `reports/step2-model-tests.xml`.

### Giới hạn của kết quả

Các kiểm tra trên xác nhận kiến trúc và đường tính toán. Chưa có kết quả
về độ giống chữ số, độ chính xác theo nhãn hay độ đa dạng của ảnh đã học.
Kết quả kiểm tra loss và GP được ghi riêng trong bước 3 bên dưới.

Hai lớp hỗ trợ kích thước khác để kiểm tra việc không viết cứng 784 pixel.
Điều này chưa bảo đảm ma trận FC sinh ra sẽ hợp lệ; cách biểu diễn, các
ràng buộc FC và phép đánh giá naming game cần được thiết kế riêng sau MNIST.

### Tài liệu phương pháp

- [Conditional GAN](https://arxiv.org/abs/1411.1784): cung cấp điều kiện cho cả G và mạng đánh giá.
- [WGAN-GP](https://arxiv.org/abs/1704.00028): nguồn mục tiêu critic và gradient penalty.

## Bước 3: loss và gradient penalty

Cả hai mục tiêu được viết để dùng gradient descent, tức giảm loss:

```text
L_G = -mean(C(fake, y))
gap = mean(C(real, y)) - mean(C(fake, y))
L_C = -gap + lambda * GP
GP = mean((norm(dC(x_hat, y)/dx_hat) - 1)^2)
x_hat = epsilon * real + (1 - epsilon) * fake
```

`gap` chỉ là chênh lệch điểm của critic hiện tại, không phải phép đo
khoảng cách Wasserstein chính xác. `gradient_penalty` trả về GP chưa nhân
lambda; `critic_loss` nhân hệ số này đúng một lần.

| File | Trách nhiệm |
| --- | --- |
| `wgan_gp/losses.py` | `generator_loss`, `critic_loss`, `critic_score_gap`; đầu vào là tensor điểm `(B,)`, đầu ra là scalar Tensor còn đường đạo hàm |
| `wgan_gp/gradient_penalty.py` | Trộn từng cặp mẫu, giữ nhãn cố định, đo gradient theo dữ liệu rồi lấy trung bình khoản phạt từng mẫu |
| `tests/test_losses.py` | Kiểm tra giá trị, dấu và hệ số đạo hàm của các loss |
| `tests/test_gradient_penalty.py` | So GP và gradient tham số với đáp án giải tích; kiểm tra nhãn, batch, hình dạng, nội suy và tình huống số học |
| `tests/test_objective_updates.py` | Một bước Adam cho từng mạng trên dữ liệu giả lập; xác nhận đúng mạng thay đổi |
| `scripts/check_objectives.py` | Các ví dụ tham chiếu có báo cáo JSON, tiện đọc và đối chiếu bằng tay |

### Quy ước khi gọi GP

- `real` và `fake` cùng shape `(B, *sample_shape)`, cùng dtype/device.
  Có thể dùng vector hoặc ảnh; không viết cứng số pixel.
- Mỗi cặp thật/giả phải có cùng điều kiện. Truyền một tensor nhãn
  `torch.long` có shape `(B,)`, cùng thiết bị với dữ liệu.
- Khi không truyền `epsilon`, mỗi cặp nhận một hệ số ngẫu nhiên đều
  trong `[0, 1]`. Để kiểm tra tính toán, có thể truyền `epsilon` shape
  `(B,)` cùng dtype/device với dữ liệu; một hệ số được dùng cho toàn bộ
  thành phần của một mẫu, không lấy một hệ số cho từng pixel.
- GP tự ngắt đường đạo hàm về các mẫu thật/giả và epsilon, nhưng giữ
  đường từ gradient đầu vào đến tham số critic bằng `create_graph=True`.
- GP phải được gọi ngoài `torch.no_grad()`. Có thể tạo ảnh giả bên trong
  `no_grad`, rồi gọi GP sau khi ra khỏi khối đó.
- Critic phải trả điểm `(B,)` và xử lý từng mẫu độc lập. Không gộp các
  mẫu của batch khi tính độ lớn gradient.

`critic_loss` không tự ngắt đường đạo hàm của các điểm được truyền vào.
Trong lượt critic, người gọi phải tính điểm giả từ `fake.detach()` hoặc
tạo fake bằng `no_grad`, để phần chênh lệch điểm cũng không cập nhật G.
Trong lượt G, dùng ảnh giả còn đường đạo hàm và giữ tham số C cố định.
Vòng huấn luyện sẽ quản lý các thao tác này ở mốc sau.

### Kiểm tra đã thực hiện

Lệnh chạy trong môi trường Anaconda `wgan-gp-mnist`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m pytest -q -W error
python -B -m scripts.check_objectives
```

Kết quả bộ kiểm tra đầy đủ: **57 passed in 1.63s**, gồm cả 24 trường hợp
của bước 2. Báo cáo lần chạy cuối: `reports/step3-objective-tests-final.xml`.

Các ví dụ tính tay đã khớp:

| Ví dụ | Giá trị kiểm tra | Đạo hàm kiểm tra |
| --- | --- | --- |
| Điểm thật `[3,5]`, giả `[1,1]`, GP cho trước `0.2`, lambda `10` | gap `3`, loss critic `-1`, loss G `-1` | Theo điểm thật `[-0.5,-0.5]`, điểm giả `[0.5,0.5]`, GP `10`; loss G theo điểm giả `[-0.5,-0.5]` |
| Critic tuyến tính có trọng số `[3,4]` | Norm đầu vào `5`, GP `16` | GP theo trọng số `[4.8,6.4]`, trong sai số float32 |
| Critic `C(x,y) = a*x[0]^2 + 100*y`, `a=1`; thật `[2,4]`, giả `[0,2]`, epsilon `[0.25,0.75]` | Nội suy mong đợi `[0.5,3.5]`, GP `18` | GP theo `a` bằng `42` |
| Critic dùng độ dốc `1` cho nhãn 0, `3` cho nhãn 1 | GP trung bình `2` | Theo hai độ dốc `[0,2]` |

Báo cáo ví dụ giải tích: `reports/objective-check-step3.json`.

Các kiểm tra cũng xác nhận GP không đổi khi chỉ lặp lại cùng các mẫu
trong batch; cùng dữ liệu ở dạng vector/ảnh cho cùng kết quả; gradient
không quay về fake từ nhánh GP; gradient tại norm bằng 0 vẫn hữu hạn;
và seed tái lập được hệ số nội suy ngẫu nhiên trên CPU.

Hai phép kiểm tra tích hợp thực hiện một bước Adam với cấu hình
`lr=1e-4, betas=(0.0, 0.9)` trên dữ liệu giả lập: lượt critic giữ G
nguyên vẹn; lượt G giữ C nguyên vẹn và vẫn truyền gradient qua C.
Đây chưa phải huấn luyện MNIST hay kiểm chứng chất lượng ảnh sinh.

Nguồn phương pháp: [Gulrajani et al., Algorithm 1 và Section 4](https://papers.neurips.cc/paper/2017/file/892c3b1c6dccd52936e27cbd0ff683d6-Paper.pdf).

## Bước 4: dữ liệu MNIST

Tải dữ liệu bằng `torchvision.datasets.MNIST`. Đây là cách chia tập được
chọn cho dự án học tập này, không phải tuyên bố tái lập cách chia của bài báo:

| Tập | Số ảnh | Nguồn và mục đích dự kiến |
| --- | ---: | --- |
| Train | 55.000 | Phần còn lại của 60.000 ảnh train chính thức; dùng cập nhật trọng số |
| Validation | 5.000 | Chọn ngẫu nhiên 500 ảnh mỗi nhãn từ tập train chính thức; dành cho đánh giá trong phát triển |
| Test | 10.000 | Giữ tập test chính thức; dành cho đánh giá cuối |

Validation là tập để theo dõi mô hình trong quá trình phát triển; test
dành cho đánh giá sau khi chốt mô hình. Ở bước này chỉ kiểm tra dữ liệu,
chưa chọn mô hình hay dùng tập nào để cập nhật trọng số.

Seed 42 điều khiển phép chọn ảnh. Tập train giữ số lượng tự nhiên sau
khi lấy validation, không lấy lặp ảnh để cân bằng các nhãn. Việc chọn
500 ảnh mỗi nhãn giúp validation có số lượng bằng nhau giữa các chữ số.

### Tiền xử lý và batch

```text
Ảnh uint8 (28,28), pixel 0–255
    → ToTensor và ép float32: (1,28,28)
    → Normalize(mean=0.5, std=0.5)
    → pixel trong [-1,1], tương đương raw / 127.5 - 1

DataLoader → images (B,1,28,28), labels (B,) kiểu int64
```

Đây là phép đổi thang cố định, không ước lượng thống kê từ dữ liệu.
Không áp dụng tăng cường dữ liệu như xoay hay dịch ảnh ở bước này.
Chỉ train được xáo trộn thứ tự; validation/test giữ thứ tự. Mỗi loader
có bộ sinh số ngẫu nhiên riêng để việc đọc dữ liệu không làm thay đổi
chuỗi ngẫu nhiên toàn cục dùng cho mô hình. Batch size hiện tại là 64,
`num_workers=0` trên CPU và giữ cả batch cuối nhỏ hơn 64 (`drop_last=False`).

### File và cách chạy

| File | Trách nhiệm |
| --- | --- |
| `wgan_gp/data.py` | Tiền xử lý, kiểm tra nguồn, tạo/đọc chỉ số chia tập, tạo ba DataLoader |
| `configs/mnist_wgan_gp.json` | Seed, số ảnh validation mỗi nhãn, số worker và đường dẫn dữ liệu |
| `scripts/prepare_mnist.py` | Tải khi có `--download`, kiểm tra dữ liệu thật, xuất báo cáo và ảnh mẫu |
| `tests/test_data.py` | Kiểm tra thang pixel, chia tập, lưu/đọc chỉ số, seed và thứ tự batch trên dữ liệu nhỏ |
| `.gitignore` | Bỏ qua thư mục dữ liệu tải về và kết quả huấn luyện `runs/` |

Sau khi kích hoạt môi trường, chạy từ thư mục gốc dự án:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m scripts.prepare_mnist --download
```

Khi dữ liệu đã có, bỏ `--download` để chỉ đọc và kiểm tra tại máy:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m scripts.prepare_mnist
```

Mỗi lần chạy mặc định tạo thư mục báo cáo mới theo thời gian. Có thể
chỉ định `--output-dir`, nhưng thư mục đó phải chưa tồn tại để tránh
ghi đè kết quả cũ. Script không dựng G/C hoặc cập nhật trọng số.

Dữ liệu gốc nằm trong `data/MNIST/raw/`. Chỉ số train/validation được
lưu trong `data/MNIST/splits/seed-42-val-500-per-class.json`, cùng seed,
phiên bản PyTorch lúc tạo và SHA256 nguồn. Lần sau đọc lại đúng các chỉ
số đã lưu, thay vì chạy lại thuật toán ngẫu nhiên. Nếu nguồn hoặc cấu
hình không khớp, chương trình báo lỗi và giữ nguyên file. Khi chuyển
máy, cần mang theo file chỉ số này để giữ đúng cách chia đã dùng.

Việc kiểm tra nguồn yêu cầu giữ cả file `.gz` và file IDX đã giải nén.
MD5 được đối chiếu với metadata của torchvision; SHA256 được ghi vào
báo cáo và dùng đối chiếu nội dung IDX với nội dung giải nén từ `.gz`.
Cache cũ dạng `processed/*.pt` được từ chối để tránh đọc một bản dữ liệu
khác với các file IDX đã kiểm tra.

### Kết quả đã chạy

Lệnh tải và kiểm tra dữ liệu thật đã chạy thành công:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m scripts.prepare_mnist --download --output-dir reports/mnist-data-step4
```

- Cả bốn archive khớp MD5; cả bốn file IDX khớp nội dung archive theo SHA256.
- Train và validation không trùng chỉ số, hợp lại đủ 60.000 ảnh train chính thức.
- Đọc lại file chia tập không thay đổi nội dung hoặc SHA256 của file.
- Kiểm tra kích thước/kiểu ảnh và nhãn của toàn bộ dữ liệu gốc; nhãn nằm trong 0–9.
- Kiểm tra một batch 64 ảnh của mỗi tập: ảnh `float32 (64,1,28,28)`,
  nhãn `int64 (64,)`, pixel hữu hạn và trong `[-1,1]`.
- Xuất và xem 20 ảnh train thật, hai ảnh mỗi nhãn; các ảnh mẫu nhìn được và khớp nhãn.

Số ảnh theo thứ tự nhãn 0–9:

```text
train:      [5423, 6242, 5458, 5631, 5342, 4921, 5418, 5765, 5351, 5449]
validation: [500, 500, 500, 500, 500, 500, 500, 500, 500, 500]
test:       [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]
```

Báo cáo: `reports/mnist-data-step4/report.json`.
Ảnh mẫu: `reports/mnist-data-step4/real-training-samples.png`.

Bộ kiểm tra đầy đủ đã chạy với lệnh:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m pytest -q -W error --junitxml=reports/step4-data-tests.xml
```

Kết quả: **68 passed**, gồm 11 trường hợp dữ liệu mới và 57 trường hợp
của các bước trước. Báo cáo JUnit ghi thời gian 1.748 giây.

Giới hạn: chỉ số ảnh tách biệt không chứng minh nội dung ảnh không trùng
hoặc người viết tách biệt giữa các tập; chưa thực hiện các kiểm tra đó.
Kiểm tra batch không phải kiểm tra chất lượng mô hình. Tại thời điểm
kết thúc bước 4 chưa huấn luyện MNIST; kết quả chạy thử nằm ở bước 5.

## Bước 5: vòng huấn luyện và lượt chạy thử

Đây là kiểm tra tích hợp trên dữ liệu thật: nối các thành phần đã kiểm
tra riêng ở những bước trước. Giữ nguyên kiến trúc MLP, công thức loss
và GP. Đây là một bản triển khai phục vụ học tập, không tái lập nguyên
kiến trúc và toàn bộ thí nghiệm trong bài WGAN-GP.

### Một chu kỳ huấn luyện

```text
Lặp 5 lần cập nhật Critic:
  batch train mới (ảnh thật, nhãn) + noise mới
    → G(noise, cùng nhãn), trong no_grad
    → điểm thật / giả từ C + GP trên các mẫu nội suy
    → L_C = điểm giả trung bình - điểm thật trung bình + 10 * GP
    → backward → Adam cập nhật C; G không đổi

Sau đó cập nhật G một lần:
  noise mới + các nhãn của batch Critic cuối
    → G → C, giữ nguyên trọng số C
    → L_G = -điểm giả trung bình
    → backward đi qua C về G → Adam cập nhật G; C không đổi
```

Trong lượt G, không đặt phép tính qua C trong `no_grad` và không detach
ảnh giả. Chỉ tắt `requires_grad` của tham số C tạm thời; sau lượt cập
nhật khôi phục đúng các cờ trước đó. Hàm cũng khôi phục cờ khi có lỗi.

Mỗi lần cập nhật C đọc một batch thật mới. Khi hết dữ liệu, tạo iterator
mới thay vì giữ cache các batch. Noise và epsilon của GP được lấy mới
mỗi lượt. Nhãn G được lấy từ phân bố nhãn của train, không áp dụng lấy
mẫu cân bằng nhãn hoặc thêm một loss phân loại chưa được thống nhất.

### Cấu hình thực tế

| Tham số | Giá trị |
| --- | --- |
| Thiết bị, kiểu số | CPU, float32, 1 luồng tính toán PyTorch |
| Seed | 42; đặt seed Python, NumPy và PyTorch |
| Batch | 64, giữ batch cuối nếu nhỏ hơn 64 |
| Optimizer cho cả hai mạng | Adam, learning rate `0.0001`, betas `(0.0, 0.9)` |
| Tỷ lệ cập nhật C:G | 5:1 |
| Hệ số GP | 10 |
| Giới hạn chạy thử | 100 cập nhật G hoặc khoảng 600 giây |
| Xuất ảnh | Trước train và mỗi 25 cập nhật G; 5 ảnh mỗi nhãn |

Ngân sách thời gian được kiểm tra giữa các chu kỳ C:G hoàn chỉnh, sau
ít nhất một chu kỳ; không phải giới hạn thời gian cứng ở giữa một phép
tính. Bật `torch.use_deterministic_algorithms(True)`. Tính tái lập được
nhắm tới môi trường CPU hiện tại; không bảo đảm kết quả trùng từng bit
giữa phiên bản thư viện hoặc phần cứng khác nhau.

Ảnh theo dõi dùng một bộ noise cố định và nhãn 0–9. Trong cùng một hàng,
noise giống nhau giữa các cột, chỉ đổi nhãn; các hàng dùng noise khác
nhau. Bộ noise này có generator riêng, không làm đổi RNG của train.

### Các file mới và trách nhiệm

| File | Trách nhiệm |
| --- | --- |
| `wgan_gp/training.py` | `critic_step`, `generator_step`, `train_steps`; kiểm tra gradient hữu hạn trước Adam, tham số hữu hạn sau Adam |
| `wgan_gp/checkpoint.py` | Lưu/tải hai mạng, hai optimizer, cấu hình, số bước, noise/nhãn cố định, RNG và SHA256 của file chia tập |
| `scripts/train_mnist.py` | Đọc cấu hình/dữ liệu, đặt seed, chạy có giới hạn, ghi CSV, xuất PNG và báo cáo, kiểm tra checkpoint |
| `tests/test_training.py` | Kiểm tra chính các hàm cập nhật, ranh giới gradient, batch mới, đọc lại dữ liệu, batch nhỏ, seed, thời gian và lỗi số học |
| `tests/test_checkpoint.py` | Kiểm tra đầu ra và bước Adam tiếp theo sau tải lại; từ chối ghi đè |

`training.py` không phụ thuộc MNIST hoặc matplotlib; nhận một DataLoader
cung cấp cặp `(dữ liệu, nhãn)`. Có thể tái sử dụng bộ khung này cho FC
sau khi chốt biểu diễn, chuẩn hóa, điều kiện và ràng buộc dữ liệu FC.
Runner MNIST hiện kiểm tra và giới hạn ở CPU/float32/ảnh 28×28; chuyển
sang GPU hoặc FC cần cấu hình và kiểm tra riêng.

### Cách chạy

Sau khi kích hoạt `wgan-gp-mnist`, từ thư mục gốc dự án:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m scripts.train_mnist
```

Script đọc MNIST đã có, kiểm tra lại nguồn và cách chia; không tải dữ
liệu. Chỉ iterator train được dùng để huấn luyện; không đọc batch
validation/test để đánh giá hay chọn mô hình ở bước này. Kết quả mặc
định nằm trong thư mục `runs/mnist-<thời gian>` mới và báo cáo JSON mới
trong `reports/`. Mỗi lần chạy bắt đầu một mô hình mới từ seed đã cấu
hình, không tự tiếp tục checkpoint trước.

Thư mục kết quả gồm `config.json`, `metrics.csv`, ảnh ở các mốc,
`training-curves.png`, `checkpoint.pt`. File cấu hình gốc và mã nguồn
của các module liên quan được ghi SHA256 trong báo cáo. Các đường dẫn
đã tồn tại bị từ chối để giữ các kết quả cũ.

Checkpoint dùng `state_dict` cho cả hai mạng và Adam; đọc bằng
`torch.load(..., map_location="cpu", weights_only=True)`. Có lưu trạng
thái RNG PyTorch/loader để truy vết, nhưng **chưa hỗ trợ resume từ đúng
minibatch giữa epoch**: chưa khôi phục vị trí permutation và iterator.
Không coi việc tải được trọng số/Adam là đã xác nhận resume toàn bộ
quá trình train một cách liên tục. Lưu trạng thái không thay thế việc
mang theo file chỉ số chia tập khi chuyển máy.

### Cách đọc log

Mỗi hàng CSV ứng với một cập nhật G. Các giá trị C là trung bình trên
5 cập nhật C của chu kỳ đó; các giá trị G được đo ở lượt G sau đó.
Vì đo tại các thời điểm khác nhau, `generator_loss` không cần bằng số
đối của cột `fake_score` trung bình từ các lượt C.

Đẳng thức được kiểm tra trên từng hàng:

```text
critic_loss = -score_gap + weighted_gradient_penalty
weighted_gradient_penalty = 10 * gradient_penalty
```

`gradient_penalty` là GP chưa nhân 10. `*_parameter_grad_norm` đo độ
lớn gradient **theo trọng số mạng**, giúp phát hiện gradient bị mất hoặc
không hữu hạn; đây là đại lượng khác với gradient **theo pixel** dùng
trong công thức GP. Không dùng loss âm, loss gần 0 hoặc GP nhỏ làm
chứng cứ duy nhất rằng ảnh đã tốt. Critic thay đổi trong khi G học nên
loss không bắt buộc giảm đều.

### Kết quả đã thực hiện

Kiểm tra toàn bộ dự án:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m pytest -q -W error --junitxml=reports/step5-training-tests.xml
```

**76 passed in 1.81s**, gồm 8 trường hợp mới. Các kiểm tra mới dùng mạng
nhỏ/dữ liệu giả lập và gọi chính các hàm train đã triển khai. Cùng seed
cho cùng tham số và metric trên CPU trong ví dụ kiểm thử. Checkpoint
khôi phục Adam cho kết quả trùng chính xác sau một cập nhật C/G tiếp
theo khi cấp cùng noise, epsilon và dữ liệu.

Lượt chạy thật:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m scripts.train_mnist --run-dir runs/step5-smoke --report reports/training-check-step5.json
```

- Hoàn tất **100 cập nhật G / 500 cập nhật C**, dừng vì đủ số bước.
- Đã dùng 32.000 ảnh train trong các lượt C, chưa đọc hết một epoch
  (một lượt qua toàn bộ 55.000 ảnh train).
- Vòng train mất khoảng **5,29 giây** trong lượt chạy này, gồm xuất ảnh
  định kỳ; chưa tính đọc/kiểm tra nguồn, xuất biểu đồ cuối và checkpoint.
  Đây là thời gian một lượt chạy thử, không phải benchmark.
- Loss, GP và các norm gradient được ghi đều hữu hạn; cả G và C thay
  đổi tham số. Lượt chạy thử không ghi đè dữ liệu hoặc báo cáo trước.
- Nạp checkpoint vào hai mạng mới cho đầu ra G và C trùng chính xác
  trên bộ đầu vào kiểm tra; tỷ lệ bước và đẳng thức loss đều đạt.

| Metric của chu kỳ | Đầu (G=1) | Cuối (G=100) |
| --- | ---: | ---: |
| Loss C | 7.8971 | -6.2666 |
| Loss G | 0.0101 | -18.1609 |
| Score gap | 0.2701 | 7.0489 |
| GP chưa nhân hệ số | 0.8167 | 0.0782 |

Đã xem ảnh và biểu đồ sau khi chạy. Ảnh ban đầu là nhiễu; ở bước 100
đã xuất hiện vùng sáng mờ giữa ảnh. Các cột nhãn vẫn rất giống nhau,
chưa nhìn thấy sự phân biệt rõ chữ số 0–9. Kết quả này xác nhận luồng
huấn luyện hoạt động trong phạm vi kiểm tra, **chưa chứng minh sinh ảnh
đúng nhãn, đa dạng hoặc đã hội tụ**. Không kết luận mode collapse chỉ
từ lượt thử ngắn này; cần theo dõi và đánh giá thêm.

Báo cáo: `reports/training-check-step5.json`.
Ảnh và biểu đồ: `runs/step5-smoke/`.
Validation/test chưa được dùng để đo chất lượng. Chưa chạy huấn luyện
dài hơn hoặc chuyển sang dữ liệu FC ở bước này.
