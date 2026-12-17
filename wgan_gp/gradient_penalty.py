# CÁCH ĐỌC: mỗi dòng lệnh bên dưới có chú thích ngay trước nó về đầu vào/kết quả.
# B = số mẫu/batch; VD = ví dụ minh họa, không phải kết quả đo của lượt train.
# Shape (64,1,28,28) nghĩa là 64 ảnh, 1 kênh xám, cao 28 và rộng 28 pixel.
# None nghĩa là không có giá trị trả về hữu ích; hàm vẫn có thể sửa đối tượng/ghi file.
"""Two-sided, per-sample gradient penalty for a conditional critic."""

# GP đo độ nhạy của ĐIỂM C theo ĐẦU VÀO, không phải theo trọng số mạng.
# Với MNIST, đầu vào một ảnh có 784 giá trị pixel; đây là 784 feature dùng cho GP.
# Sau khi có GP, loss.backward() ở training.py mới lấy đạo hàm loss theo trọng số C.
# Trì hoãn đánh giá type hint; không tạo dữ liệu hay đạo hàm.
from __future__ import annotations

# Nạp Callable để mô tả một đối tượng có thể gọi như critic(ảnh, nhãn).
from collections.abc import Callable

# Nạp thư viện torch chứa phép tạo Tensor và autograd.
import torch
# Nạp lớp Tensor để mô tả/kiểm tra kiểu dữ liệu; chưa tạo ảnh.
from torch import Tensor


# Bắt đầu định nghĩa GP: trả một Tensor scalar, không cập nhật mạng trong hàm này.
def gradient_penalty(
    # critic phải nhận hai Tensor (ảnh, nhãn), trả Tensor điểm (B,).
    critic: Callable[[Tensor, Tensor], Tensor],
    # real là batch ảnh thật, VD float32 (64,1,28,28).
    real: Tensor,
    # fake là batch ảnh giả cùng shape/dtype/device với real.
    fake: Tensor,
    # labels là Tensor int64 (64,), dùng chung nhãn cho từng cặp thật/giả.
    labels: Tensor,
    # Dấu *: đối số epsilon sau đây chỉ được truyền theo tên.
    *,
    # epsilon có thể là Tensor (64,) do người gọi đưa vào, hoặc None để tự lấy ngẫu nhiên.
    epsilon: Tensor | None = None,
# Kết thúc chữ ký; -> Tensor chỉ khai báo kiểu đầu ra của hàm.
) -> Tensor:
    """Return mean((||d C(x_hat, y)/d x_hat||_2 - 1)^2), without lambda.

    real/fake have the same shape (B, *sample_shape), with at least one feature
    per sample. The critic returns shape (B,) and must process samples
    independently. Both endpoints of each pair must have the same condition;
    labels is a single fixed vector of integer class IDs for those pairs.

    x_hat = epsilon * real + (1 - epsilon) * fake. By default each pair receives
    its own uniform epsilon in [0, 1]. Supply a floating tensor of shape (B,)
    to control interpolation in reference checks. Its dtype/device must match
    the samples. The label range is validated by the critic when applicable.

    Endpoints and epsilon are detached, preventing this critic-only penalty
    from backpropagating to the generator. The input gradient itself is NOT
    detached: create_graph=True keeps the path to critic parameters. Compute
    this function outside torch.no_grad(); creating fake under no_grad is fine.
    """
    # isinstance trả bool; yêu cầu cả hai batch ảnh đều là Tensor.
    if not isinstance(real, Tensor) or not isinstance(fake, Tensor):
        # Ném TypeError, dừng GP khi nhận sai loại đối tượng.
        raise TypeError("real and fake must be torch.Tensor objects")
    # ndim>=2, shape giống nhau, mọi chiều khác 0; any(...) trả bool kiểm tra chiều rỗng.
    if real.ndim < 2 or real.shape != fake.shape or any(size == 0 for size in real.shape):
        # Ném ValueError nếu ảnh không ghép được thành các cặp cùng kích thước.
        raise ValueError("real and fake must share a nonempty shape (batch, *sample_shape)")
    # Kiểm tra cả hai tensor có kiểu số float, không phải int/uint8.
    if not real.is_floating_point() or not fake.is_floating_point():
        # Ném TypeError nếu ảnh chưa được chuyển sang số thực.
        raise TypeError("real and fake must contain floating-point values")
    # Kiểm tra cùng thiết bị và kiểu số trước khi nội suy.
    if real.device != fake.device or real.dtype != fake.dtype:
        # Ném ValueError nếu hai batch có dtype/device khác nhau.
        raise ValueError("real and fake must have the same device and dtype")
    # Mỗi isfinite(...).all().item() trả bool: mọi pixel đều hữu hạn hay không.
    if not torch.isfinite(real).all().item() or not torch.isfinite(fake).all().item():
        # Dừng nếu một trong hai batch chứa NaN/Inf.
        raise ValueError("real and fake must contain only finite values")
    # Kiểm tra labels là Tensor, không phải list Python [0,1,...].
    if not isinstance(labels, Tensor):
        # Ném TypeError nếu loại đối tượng nhãn sai.
        raise TypeError("labels must be a torch.Tensor")
    # real.shape[0] là B; tuple (B,) yêu cầu đúng một nhãn cho mỗi ảnh.
    if labels.shape != (real.shape[0],):
        # Dừng vì số nhãn hoặc số chiều nhãn không khớp batch.
        raise ValueError("labels must have shape (batch,) matching the samples")
    # torch.long tương đương int64: kiểu số nguyên dùng mã hóa nhãn lớp.
    if labels.dtype != torch.long:
        # Dừng nếu labels không có dtype int64.
        raise TypeError("labels must have dtype torch.int64 (torch.long)")
    # Kiểm tra nhãn và ảnh cùng CPU/GPU; không tự chuyển thiết bị ở đây.
    if labels.device != real.device:
        # Ném ValueError nếu thiết bị nhãn sai.
        raise ValueError("labels and samples must have the same device")
    # torch.is_grad_enabled() trả bool: hiện có cho phép ghi đồ thị đạo hàm không?
    if not torch.is_grad_enabled():
        # Ném RuntimeError nếu GP bị gọi bên trong no_grad.
        raise RuntimeError("gradient_penalty requires autograd; call it outside torch.no_grad()")

    # Lấy B từ shape; VD batch_size là int Python 64, không phải Tensor.
    batch_size = real.shape[0]
    # Nếu chưa cung cấp epsilon, đi vào nhánh tự lấy hệ số trộn.
    if epsilon is None:
        # rand trả Tensor float (64,) với mỗi số trong [0,1), VD [0.2,0.8,...].
        epsilon = torch.rand(batch_size, device=real.device, dtype=real.dtype)
    # Nhánh này dùng epsilon có sẵn, thường để kiểm tra với ví dụ tính tay.
    else:
        # Kiểm tra epsilon được cung cấp có phải Tensor không.
        if not isinstance(epsilon, Tensor):
            # Ném TypeError nếu epsilon là loại đối tượng khác.
            raise TypeError("epsilon must be a torch.Tensor")
        # Yêu cầu epsilon có một hệ số mỗi ảnh: (64,), không phải (64,784).
        if epsilon.shape != (batch_size,):
            # Dừng nếu số hệ số nội suy không đúng.
            raise ValueError("epsilon must have shape (batch,), one scalar per pair")
        # Đảm bảo epsilon và ảnh cùng dtype/device để nhân từng cặp ảnh.
        if epsilon.device != real.device or epsilon.dtype != real.dtype:
            # Ném ValueError nếu kiểu số hoặc thiết bị hệ số không khớp.
            raise ValueError("epsilon and samples must have the same device and dtype")
        # Bắt đầu kiểm tra nhiều điều kiện OR cho giá trị của epsilon.
        if (
            # Tensor bool scalar -> bool Python: phát hiện epsilon chứa NaN/Inf.
            not torch.isfinite(epsilon).all().item()
            # min().item() trả số nhỏ nhất; loại epsilon âm.
            or epsilon.min().item() < 0
            # max().item() trả số lớn nhất; loại epsilon lớn hơn 1.
            or epsilon.max().item() > 1
        # Kết thúc điều kiện; đi vào nhánh lỗi nếu có hệ số không hợp lệ.
        ):
            # Ném ValueError khi hệ số không thuộc [0,1] hữu hạn.
            raise ValueError("epsilon must be finite and in [0, 1]")

    # detach ngắt đạo hàm của epsilon; reshape (64,) -> (64,1,1,1), không đổi các giá trị.
    # real.ndim=4 nên [1]*(4-1) là [1,1,1]; dấu * mở nó thành ba đối số chiều cho reshape.
    coefficients = epsilon.detach().reshape(batch_size, *([1] * (real.ndim - 1)))
    # Broadcast hệ số trên mọi pixel của từng ảnh; kết quả x_hat float (64,1,28,28).
    # VD pixel thật=1, giả=-1, epsilon=0.25 -> pixel nội suy=-0.5.
    interpolated = coefficients * real.detach() + (1 - coefficients) * fake.detach()
    # Bật theo dõi đạo hàm cho x_hat; trả lại chính Tensor đó, không cập nhật pixel.
    interpolated.requires_grad_(True)
    # C chấm từng x_hat; scores là Tensor (64,), VD [0.4,-0.2,...], có đồ thị đạo hàm.
    scores = critic(interpolated, labels)
    # Kiểm tra C trả đúng loại Tensor và một điểm cho mỗi ảnh.
    if not isinstance(scores, Tensor) or scores.shape != (batch_size,):
        # Ném ValueError nếu C trả (64,1), scalar chung, hoặc kiểu dữ liệu khác.
        raise ValueError("critic must return a tensor of shape (batch,)")
    # Kiểm tra điểm và ảnh cùng thiết bị/kiểu số.
    if scores.device != real.device or scores.dtype != real.dtype:
        # Dừng nếu output C không tương thích với input.
        raise ValueError("critic scores and samples must have the same device and dtype")
    # Kiểm tra mọi điểm C hữu hạn; kết quả điều kiện là bool.
    if not torch.isfinite(scores).all().item():
        # Ném ValueError khi C tạo điểm NaN/Inf.
        raise ValueError("critic scores must be finite")

    # autograd.grad trả tuple chứa gradient theo từng input; dấu phẩy giải nén tuple một phần tử.
    (input_gradients,) = torch.autograd.grad(
        # scores.sum() là scalar; input cần đạo hàm là x_hat; create_graph giữ đường từ gradient về w_C.
        # C xử lý từng ảnh độc lập nên đạo hàm tổng điểm theo ảnh i là dC_i/dx_i; mean sẽ chia sai norm cho B.
        scores.sum(), interpolated, create_graph=True
    # Kết thúc lời gọi: input_gradients có shape (64,1,28,28), là dC/dpixel, KHÔNG phải dLoss/dw.
    )
    # Kiểm tra mọi đạo hàm theo pixel hữu hạn.
    if not torch.isfinite(input_gradients).all().item():
        # Ném ValueError nếu đạo hàm input NaN/Inf.
        raise ValueError("critic input gradients must be finite")
    # flatten -> (64,784); vector_norm(...,dim=1) -> 64 norm L2, shape (64,).
    # VD vector gradient [0.6,0.8] có norm sqrt(0.36+0.64)=1.
    norms = torch.linalg.vector_norm(input_gradients.flatten(start_dim=1), ord=2, dim=1)
    # Trừ 1 rồi square giữ (64,); mean gom thành Tensor scalar. VD norm=2 -> phạt=1.
    penalty = (norms - 1).square().mean()
    # Kiểm tra GP scalar hữu hạn trước khi trả cho caller.
    if not torch.isfinite(penalty).item():
        # Ném ValueError nếu GP bị NaN/Inf.
        raise ValueError("gradient penalty must be finite")
    # Trả Tensor GP shape (), CHƯA nhân lambda; người gọi còn dùng nó để lấy đạo hàm theo C.
    return penalty
