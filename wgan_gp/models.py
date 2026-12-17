# CÁCH ĐỌC: mỗi dòng lệnh bên dưới có chú thích ngay trước nó về đầu vào/kết quả.
# B = số mẫu/batch; VD = ví dụ minh họa, không phải kết quả đo của lượt train.
# Shape (64,1,28,28) nghĩa là 64 ảnh, 1 kênh xám, cao 28 và rộng 28 pixel.
# None nghĩa là không có giá trị trả về hữu ích; hàm vẫn có thể sửa đối tượng/ghi file.
"""Conditional MLPs; loss functions and training belong in later modules.

Labels enter both networks as one-hot vectors. The critic maps each sample to
one unrestricted scalar and uses no batch-dependent normalization.
"""

# B là số mẫu trong batch. Tensor là mảng số nhiều chiều của PyTorch.
# File này chỉ định nghĩa phép tính của G/C; chưa cập nhật trọng số ở đây.
# G: (noise, nhãn) -> ảnh. C: (ảnh, nhãn) -> một điểm số thực cho mỗi ảnh.
# Trì hoãn diễn giải type hint; không tạo hoặc tính đầu ra mạng.
from __future__ import annotations

# Nạp Sequence để mô tả dãy như list/tuple kích thước; không tạo dãy mới.
from collections.abc import Sequence
# Nạp math, dùng prod nhân các chiều và isfinite kiểm tra một số thực.
import math

# Nạp torch để thao tác Tensor và kiểu int64/float32.
import torch
# Tensor là lớp mảng nhiều chiều; nn là module chứa Module, Linear, ReLU...
from torch import Tensor, nn
# Đặt tên ngắn F cho torch.nn.functional, dùng F.one_hot để mã hóa nhãn.
from torch.nn import functional as F


# Định nghĩa hàm: nhận số nguyên và tên tham số, trả lại số đó nếu hợp lệ.
def _positive_integer(value: int, name: str) -> int:
    # isinstance trả bool; loại True/False, số không nguyên và số <=0.
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        # Ném ValueError kèm tên/giá trị sai; !r dùng biểu diễn repr để nhìn rõ loại giá trị.
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    # VD value=100 -> trả int 100, không tạo Tensor hoặc thay đổi tham số mạng.
    return value


# Định nghĩa hàm nhận dãy số và tên, trả tuple[int,...] kích thước hợp lệ.
def _positive_dimensions(values: Sequence[int], name: str) -> tuple[int, ...]:
    # Bắt đầu khối thử chuyển kiểu; lỗi TypeError sẽ được bắt ở except.
    try:
        # tuple(values) tạo tuple; VD [1,28,28] -> (1,28,28), lưu vào dimensions.
        dimensions = tuple(values)
    # Nếu tuple(values) thất bại vì không phải dãy có thể lặp, xử lý tại nhánh này.
    except TypeError:
        # Ném ValueError dễ hiểu hơn; from None ẩn chuỗi nguyên nhân cũ trong traceback.
        raise ValueError(f"{name} must be a nonempty sequence of positive integers") from None
    # Tuple rỗng () có giá trị bool False, nên not dimensions là True khi rỗng.
    if not dimensions:
        # Dừng vì không có kích thước nào để tạo lớp/ảnh.
        raise ValueError(f"{name} must not be empty")
    # Lần lượt gán từng kích thước vào value; VD 1 rồi 28 rồi 28.
    for value in dimensions:
        # Kiểm tra từng số >0; kết quả int không dùng lại vì chỉ cần phát hiện lỗi.
        _positive_integer(value, name)
    # Trả tuple đã kiểm tra, VD (1,28,28).
    return dimensions


# Định nghĩa hàm kiểm tra Tensor; thành công trả None, không biến đổi dữ liệu.
def _check_data(data: Tensor, sample_shape: tuple[int, ...], name: str) -> None:
    # Kiểm tra data có phải đối tượng Tensor của PyTorch không.
    if not isinstance(data, Tensor):
        # Ném TypeError nếu caller truyền list/NumPy/... thay vì Tensor.
        raise TypeError(f"{name} must be a torch.Tensor")
    # So số chiều và shape sau chiều batch; VD (64,1,28,28) khớp sample_shape=(1,28,28).
    if data.ndim != len(sample_shape) + 1 or tuple(data.shape[1:]) != sample_shape:
        # Ném ValueError in cả kích thước yêu cầu và kích thước nhận được.
        raise ValueError(f"{name} must have shape (batch, {sample_shape}), got {tuple(data.shape)}")
    # shape[0] trả số mẫu B dạng int; kiểm tra B=0 là batch rỗng.
    if data.shape[0] == 0:
        # Dừng khi batch không có mẫu.
        raise ValueError(f"{name} batch must not be empty")
    # is_floating_point() trả bool: ảnh/noise ở đây phải float, không phải uint8/int64.
    if not data.is_floating_point():
        # Ném TypeError nếu kiểu số ảnh/noise không đúng.
        raise TypeError(f"{name} must contain floating-point values")
    # isfinite -> Tensor bool cùng shape; all -> scalar bool Tensor; item -> bool Python.
    if not torch.isfinite(data).all().item():
        # Ném ValueError nếu bất kỳ phần tử nào là NaN/Inf.
        raise ValueError(f"{name} must contain only finite values")


# Định nghĩa hàm nhận nhãn, Tensor tham chiếu và số lớp; trả one-hot Tensor (B,K).
# data cung cấp B/device/dtype; num_classes cung cấp chiều K, không phải tuple đầu ra.
def _condition_vector(labels: Tensor, data: Tensor, num_classes: int) -> Tensor:
    """Validate integer class IDs and preserve the data device and dtype."""
    # Kiểm tra nhãn là Tensor, VD tensor([2,7], dtype=int64).
    if not isinstance(labels, Tensor):
        # Ném TypeError nếu nhãn còn là list Python hoặc loại khác.
        raise TypeError("labels must be a torch.Tensor")
    # ndim phải bằng 1 và B nhãn phải bằng B mẫu; không chấp nhận labels=(B,1).
    if labels.ndim != 1 or labels.shape[0] != data.shape[0]:
        # Ném ValueError khi số chiều/số nhãn sai.
        raise ValueError("labels must have shape (batch,) and match the data batch")
    # torch.long là tên khác của int64, dùng nhãn số nguyên 0..9.
    if labels.dtype != torch.long:
        # Ném TypeError khi nhãn đang là float hoặc kiểu nguyên khác.
        raise TypeError("labels must have dtype torch.int64 (torch.long)")
    # So thuộc tính device; cả nhãn và data phải nằm trên cùng CPU/GPU.
    if labels.device != data.device:
        # Dừng nếu nhãn khác thiết bị với noise/ảnh.
        raise ValueError("labels and data must be on the same device")
    # min/max trả scalar Tensor, item lấy int; yêu cầu 0<=mọi nhãn<num_classes.
    if labels.min().item() < 0 or labels.max().item() >= num_classes:
        # Dừng khi nhãn ngoài miền, VD nhãn 10 trong bài toán 10 lớp.
        raise ValueError(f"labels must be between 0 and {num_classes - 1}")
    # VD labels=[2,0], K=3 -> [[0,0,1],[1,0,0]]; to(dtype=...) đổi thành float phù hợp data.
    return F.one_hot(labels, num_classes=num_classes).to(dtype=data.dtype)


# Khai báo lớp G kế thừa nn.Module; dòng này chưa tạo một generator cụ thể.
class ConditionalGenerator(nn.Module):
    """Map noise (B, noise_dim) and labels (B,) to samples (B, *image_shape).

    Tanh restricts outputs to [-1, 1]. This is an MNIST output convention,
    not a guarantee that arbitrary generated FC matrices would be valid.
    """

    # Khai báo hàm khởi tạo, được gọi khi tạo ConditionalGenerator(...).
    def __init__(
        # self là đối tượng G đang được khởi tạo; Python tự truyền nó.
        self,
        # Mỗi ảnh nhận noise_dim số ngẫu nhiên; mặc định 100.
        noise_dim: int = 100,
        # Số lớp nhãn, mặc định K=10 cho chữ số 0..9.
        num_classes: int = 10,
        # Shape một ảnh là tuple (kênh,cao,rộng), mặc định (1,28,28).
        image_shape: Sequence[int] = (1, 28, 28),
        # Dãy độ rộng lớp ẩn mặc định 128 rồi 256; không phải batch size.
        hidden_dims: Sequence[int] = (128, 256),
    # Kết thúc chữ ký __init__; hàm thiết lập đối tượng và trả None.
    ) -> None:
        # Khởi tạo phần nền nn.Module để gán các lớp vào self và quản lý tham số.
        super().__init__()
        # Kiểm tra rồi lưu int noise_dim, VD self.noise_dim=100.
        self.noise_dim = _positive_integer(noise_dim, "noise_dim")
        # Kiểm tra rồi lưu int số lớp, VD self.num_classes=10.
        self.num_classes = _positive_integer(num_classes, "num_classes")
        # Lưu tuple kích thước ảnh hợp lệ, VD self.image_shape=(1,28,28).
        self.image_shape = _positive_dimensions(image_shape, "image_shape")
        # widths là tuple số neuron lớp ẩn, VD (128,256).
        widths = _positive_dimensions(hidden_dims, "hidden_dims")

        # Tạo list Python rỗng chứa các lớp; MLP là mạng các lớp Linear nối với hàm kích hoạt.
        layers: list[nn.Module] = []
        # input_width là int 110 trong cấu hình hiện tại: 100 noise + 10 one-hot.
        input_width = self.noise_dim + self.num_classes
        # Lặp qua widths: lần đầu output_width=128, lần sau =256.
        for output_width in widths:
            # extend thêm Linear và ReLU vào list, trả None. Linear giữ W/b học được, ReLU không có trọng số.
            # Khi forward: Linear (B,input_width)->(B,output_width); ReLU giữ shape, đưa số âm về 0.
            layers.extend([nn.Linear(input_width, output_width), nn.ReLU()])
            # Cập nhật int kích thước đầu vào lớp kế tiếp bằng đầu ra lớp vừa thêm.
            input_width = output_width
        # math.prod((1,28,28))=784; thêm Linear cuối và Tanh. Khi chạy, nhận (B,256)->(B,784) trong [-1,1].
        layers.extend([nn.Linear(input_width, math.prod(self.image_shape)), nn.Tanh()])
        # Sequential(*layers) trả đối tượng mạng nối tiếp; đăng ký vào self.network để theo dõi W/b.
        self.network = nn.Sequential(*layers)

    # Định nghĩa forward: nhận noise (B,100), nhãn (B,), trả ảnh Tensor (B,1,28,28).
    def forward(self, noise: Tensor, labels: Tensor) -> Tensor:
        # Kiểm tra noise, trả None khi đúng; noise giữ nguyên (64,100).
        _check_data(noise, (self.noise_dim,), "noise")
        # condition nhận Tensor one-hot float (64,10), mỗi hàng ứng với một nhãn.
        condition = _condition_vector(labels, noise, self.num_classes)
        # cat(...,dim=1) -> (64,110); self.network(...) -> flat_images (64,784).
        # Mỗi hàng qua cùng W/b; không nối 64 ảnh thành một mẫu chung.
        flat_images = self.network(torch.cat((noise, condition), dim=1))
        # reshape đổi cách nhìn 64x784 số thành (64,1,28,28); trả batch ảnh có đồ thị về G.
        return flat_images.reshape(noise.shape[0], *self.image_shape)


# Khai báo lớp C, không tạo trọng số cho đến khi gọi ConditionalCritic(...).
class ConditionalCritic(nn.Module):
    """Map samples (B, *image_shape) and labels (B,) to scores (B,).

    There is no sigmoid, BatchNorm or Dropout. Each score depends only on
    its own sample and label, as needed for the later per-sample GP.
    """

    # Bắt đầu hàm khởi tạo C và các tham số cấu hình của nó.
    def __init__(
        # self là đối tượng Critic mà Python đang tạo.
        self,
        # K=10 nhãn cho chữ số 0..9; C cũng cần biết nhãn yêu cầu của từng ảnh.
        num_classes: int = 10,
        # Shape một mẫu C nhận là (1,28,28), chưa gồm chiều batch.
        image_shape: Sequence[int] = (1, 28, 28),
        # Lớp ẩn C mặc định rộng 256 rồi 128 neuron.
        hidden_dims: Sequence[int] = (256, 128),
        # Độ dốc nhánh âm LeakyReLU, mặc định 0.2: VD -3 -> -0.6.
        negative_slope: float = 0.2,
    # Kết thúc chữ ký __init__; trả None sau khi thiết lập mạng C.
    ) -> None:
        # Khởi tạo phần nền nn.Module để PyTorch đăng ký các lớp của C.
        super().__init__()
        # Lưu int num_classes đã kiểm tra, VD 10.
        self.num_classes = _positive_integer(num_classes, "num_classes")
        # Lưu tuple image_shape đã kiểm tra, VD (1,28,28).
        self.image_shape = _positive_dimensions(image_shape, "image_shape")
        # widths nhận tuple độ rộng lớp ẩn, VD (256,128).
        widths = _positive_dimensions(hidden_dims, "hidden_dims")
        # Bắt đầu điều kiện OR để loại hệ số LeakyReLU không hợp lệ.
        if (
            # isinstance(..., bool) trả bool; không nhận True như hệ số 1.
            isinstance(negative_slope, bool)
            # Yêu cầu negative_slope là int/float Python.
            or not isinstance(negative_slope, (int, float))
            # math.isfinite trả bool, loại NaN/Inf.
            or not math.isfinite(negative_slope)
            # Yêu cầu hệ số thuộc [0,1), không dùng giá trị âm hoặc >=1.
            or not 0 <= negative_slope < 1
        # Kết thúc điều kiện nhiều dòng; sai một tiêu chí thì chạy nhánh lỗi.
        ):
            # Ném ValueError vì hệ số nhánh âm không hợp lệ.
            raise ValueError("negative_slope must be a finite number in [0, 1)")

        # Tạo list Python rỗng chứa các lớp C, chưa chấm ảnh nào.
        layers: list[nn.Module] = []
        # input_width là int 794 = 784 pixel + 10 one-hot.
        input_width = math.prod(self.image_shape) + self.num_classes
        # Lặp output_width lần lượt 256,128 để dựng các lớp ẩn.
        for output_width in widths:
            # Bắt đầu extend thêm hai lớp; phương thức thay đổi list và trả None.
            layers.extend(
                # Tạo Linear chuyển số feature và LeakyReLU giữ shape; VD nhánh đầu (B,794)->(B,256).
                [nn.Linear(input_width, output_width), nn.LeakyReLU(negative_slope)]
            # Kết thúc extend; list layers đã có thêm hai đối tượng lớp.
            )
            # Đầu ra lớp ẩn vừa tạo trở thành số feature đầu vào lớp kế tiếp.
            input_width = output_width
        # append thêm Linear(128,1), trả None; khi chạy mỗi ảnh nhận một điểm không chặn miền.
        layers.append(nn.Linear(input_width, 1))
        # Tạo đối tượng Sequential và gán vào self.network; chưa tính điểm ảnh.
        self.network = nn.Sequential(*layers)

    # Định nghĩa forward C: nhận ảnh (B,1,28,28), nhãn (B,), trả điểm (B,).
    def forward(self, images: Tensor, labels: Tensor) -> Tensor:
        # Kiểm tra batch ảnh đúng kiểu/shape và hữu hạn; thành công trả None.
        _check_data(images, self.image_shape, "images")
        # condition là Tensor float one-hot (B,10), VD (64,10).
        condition = _condition_vector(labels, images, self.num_classes)
        # flatten(start_dim=1) gộp chiều ảnh, không gộp batch: (64,1,28,28)->(64,784).
        flat_images = images.flatten(start_dim=1)
        # Nối ảnh và nhãn -> (64,794), qua mạng -> scores Tensor (64,1).
        scores = self.network(torch.cat((flat_images, condition), dim=1))
        # squeeze(-1) bỏ chiều cuối bằng 1: (64,1)->(64,); B=1 vẫn trả (1,), không thành scalar.
        return scores.squeeze(-1)


# Định nghĩa hàm tiện ích dựng hai mạng từ cấu hình; chưa có đối tượng nào được tạo tại đây.
def build_models(
    # Các tham số đều keyword-only: phải ghi tên khi gọi, ví dụ noise_dim=100.
    *,
    # Nhận int số feature noise cho G.
    noise_dim: int,
    # Nhận int số lớp nhãn dùng chung cho G/C.
    num_classes: int,
    # Nhận dãy kích thước một ảnh dùng chung cho G/C.
    image_shape: Sequence[int],
    # Nhận dãy số neuron các lớp ẩn của G, VD [128,256].
    generator_hidden_dims: Sequence[int],
    # Nhận dãy số neuron các lớp ẩn của C, VD [256,128].
    critic_hidden_dims: Sequence[int],
    # Nhận hệ số LeakyReLU cho C, VD 0.2.
    critic_negative_slope: float,
# Kiểu trả về là tuple chứa hai đối tượng (ConditionalGenerator, ConditionalCritic).
) -> tuple[ConditionalGenerator, ConditionalCritic]:
    """Build both networks from the JSON configuration's model section."""
    # Gọi constructor để tạo G và khởi tạo các W/b mặc định của PyTorch.
    generator = ConditionalGenerator(
        # Truyền int noise_dim vào G, không truyền một batch noise tại đây.
        noise_dim=noise_dim,
        # Truyền số lớp vào G để xác định chiều one-hot.
        num_classes=num_classes,
        # Truyền shape ảnh G cần xuất ra.
        image_shape=image_shape,
        # Truyền các độ rộng lớp ẩn của G.
        hidden_dims=generator_hidden_dims,
    # Kết thúc tạo G; biến generator giữ đối tượng nn.Module, chưa phải ảnh.
    )
    # Gọi constructor để tạo C cùng W/b của mạng chấm điểm.
    critic = ConditionalCritic(
        # Truyền số nhãn C cần nhận cùng mỗi ảnh.
        num_classes=num_classes,
        # Truyền kích thước ảnh đầu vào C.
        image_shape=image_shape,
        # Truyền độ rộng lớp ẩn C.
        hidden_dims=critic_hidden_dims,
        # Truyền độ dốc LeakyReLU cho C.
        negative_slope=critic_negative_slope,
    # Kết thúc tạo C; biến critic giữ đối tượng mạng, chưa phải vector điểm.
    )
    # Trả tuple (generator, critic); caller có thể giải nén thành hai biến G và C.
    return generator, critic
