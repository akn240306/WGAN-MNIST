# CÁCH ĐỌC: mỗi dòng lệnh bên dưới có chú thích ngay trước nó về đầu vào/kết quả.
# B = số mẫu/batch; VD = ví dụ minh họa, không phải kết quả đo của lượt train.
# Shape (64,1,28,28) nghĩa là 64 ảnh, 1 kênh xám, cao 28 và rộng 28 pixel.
# None nghĩa là không có giá trị trả về hữu ích; hàm vẫn có thể sửa đối tượng/ghi file.
"""WGAN-GP objectives using gradient descent for both networks.

Inputs are per-sample critic scores, not probabilities. All returned values are
scalar tensors retaining their derivative paths. The GP weight is applied only
in critic_loss; gradient_penalty returns the unweighted penalty.
"""

# C là Critic, G là Generator. Các hàm ở đây tính LOSS, không tự gọi optimizer.
# Tensor shape (B,) chứa B điểm C chấm, không phải B ảnh hay trung bình pixel.
# Giữ type hint dưới dạng biểu diễn trì hoãn; không sinh tensor hoặc chạy loss.
from __future__ import annotations

# Nạp module math để kiểm tra số hữu hạn bằng math.isfinite(...), kết quả bool.
import math
# Nạp kiểu Real để isinstance kiểm tra một giá trị có thuộc nhóm số thực hay không.
from numbers import Real

# Nạp PyTorch dưới tên torch để thao tác Tensor và kiểm tra NaN/Inf.
import torch
# Nạp tên lớp Tensor để ghi type hint và dùng isinstance; chưa tạo tensor.
from torch import Tensor


# Định nghĩa hàm kiểm tra điểm (B,); thành công trả None, sai đầu vào thì báo lỗi.
def _check_scores(scores: Tensor, name: str) -> None:
    # isinstance(scores, Tensor) trả bool; vào nhánh lỗi nếu scores không phải Tensor.
    if not isinstance(scores, Tensor):
        # Tạo và ném TypeError; dừng hàm, không trả một số loss.
        raise TypeError(f"{name} must be a torch.Tensor")
    # ndim là số chiều; numel() trả số phần tử. VD (64,) hợp lệ, (64,1) bị loại.
    if scores.ndim != 1 or scores.numel() == 0:
        # Ném ValueError vì vector điểm rỗng hoặc không có shape (B,).
        raise ValueError(f"{name} must have nonempty shape (batch,)")
    # is_floating_point() trả bool: True với float32/float64, False với số nguyên.
    if not scores.is_floating_point():
        # Ném TypeError nếu điểm không phải số thực dấu phẩy động.
        raise TypeError(f"{name} must contain floating-point values")
    # isfinite -> tensor bool; all -> tensor bool scalar; item -> bool Python.
    if not torch.isfinite(scores).all().item():
        # Ném ValueError nếu có ít nhất một điểm NaN hoặc vô cực.
        raise ValueError(f"{name} must contain only finite values")


# Định nghĩa loss G: nhận điểm ảnh giả (B,), trả Tensor scalar shape ().
def generator_loss(fake_scores: Tensor) -> Tensor:
    """Return -mean(C(G(z, y), y)); do not detach fake_scores here."""
    # Gọi kiểm tra điểm; trả None khi hợp lệ, fake_scores vẫn là tensor cũ.
    _check_scores(fake_scores, "fake_scores")
    # VD điểm [1,3] -> mean là tensor(2.) -> trả tensor(-2.); còn đường đạo hàm về G.
    return -fake_scores.mean()


# Định nghĩa hàm chênh lệch điểm thật - giả, trả Tensor scalar.
def critic_score_gap(real_scores: Tensor, fake_scores: Tensor) -> Tensor:
    """Return mean(C(real, y)) - mean(C(fake, y)) for diagnostics.

    This finite-model score gap is not an exact Wasserstein distance.
    """
    # Kiểm tra real_scores là vector điểm hữu hạn; không thay đổi điểm.
    _check_scores(real_scores, "real_scores")
    # Kiểm tra fake_scores tương tự; không thay đổi điểm.
    _check_scores(fake_scores, "fake_scores")
    # So sánh hai torch.Size; VD (64,) và (32,) cho True, nghĩa là bị lệch batch.
    if real_scores.shape != fake_scores.shape:
        # Dừng vì không có cùng số ảnh thật/giả để đối chiếu.
        raise ValueError("real_scores and fake_scores must have the same batch shape")
    # device là CPU/GPU; dtype là float32/...; kiểm tra chúng khớp giữa hai vector.
    if real_scores.device != fake_scores.device or real_scores.dtype != fake_scores.dtype:
        # Dừng nếu phép trừ điểm có thiết bị hoặc kiểu số không phù hợp.
        raise ValueError("real_scores and fake_scores must have the same device and dtype")
    # VD thật [3,5], giả [1,1] -> tensor(4.) - tensor(1.) = tensor(3.).
    return real_scores.mean() - fake_scores.mean()


# Bắt đầu định nghĩa hàm loss C; các dòng tiếp theo là tham số, chưa tính toán.
def critic_loss(
    # real_scores: tensor điểm thật shape (B,), VD B=64.
    real_scores: Tensor,
    # fake_scores: tensor điểm giả shape (B,), phải khớp batch thật.
    fake_scores: Tensor,
    # penalty: Tensor scalar GP chưa nhân lambda, không phải một mảng ảnh.
    penalty: Tensor,
    # Dấu * buộc đối số phía sau được truyền theo tên, VD gp_weight=10.
    *,
    # gp_weight là hệ số số thực, mặc định 10.0 nếu người gọi bỏ qua.
    gp_weight: float = 10.0,
# Kết thúc chữ ký; -> Tensor mô tả kiểu trả về, không phải câu lệnh return.
) -> Tensor:
    """Return mean(fake) - mean(real) + gp_weight * unweighted_GP.

    During a critic update, the caller computes fake_scores from detached fake
    samples. Detaching scores here would also remove the critic's gradients.
    A zero GP weight is accepted for explicit ablation experiments.
    """
    # Tính gap Tensor scalar; VD mean thật=4, mean giả=1 -> gap=tensor(3.).
    gap = critic_score_gap(real_scores, fake_scores)
    # Kiểm tra GP có phải Tensor; không nhận float Python để thay thế đường đạo hàm.
    if not isinstance(penalty, Tensor):
        # Ném TypeError nếu GP không phải Tensor.
        raise TypeError("penalty must be a scalar torch.Tensor")
    # Tensor scalar có ndim=0; (1,) có ndim=1 và không được coi là scalar tại đây.
    if penalty.ndim != 0:
        # Ném ValueError nếu GP chưa được tổng hợp thành một scalar.
        raise ValueError("penalty must be a scalar tensor")
    # Kiểm tra kiểu số GP có phải float, trả bool.
    if not penalty.is_floating_point():
        # Ném TypeError nếu GP không phải kiểu float.
        raise TypeError("penalty must contain a floating-point value")
    # So device/dtype của GP với điểm thật để phép cộng loss tương thích.
    if penalty.device != real_scores.device or penalty.dtype != real_scores.dtype:
        # Ném ValueError nếu GP và điểm khác thiết bị hoặc kiểu số.
        raise ValueError("penalty and scores must have the same device and dtype")
    # Kiểm tra GP hữu hạn và không âm; item() lấy số Python chỉ để kiểm tra.
    if not torch.isfinite(penalty).item() or penalty.item() < 0:
        # Ném ValueError khi GP âm, NaN hoặc Inf.
        raise ValueError("penalty must be finite and nonnegative")
    # Bắt đầu một điều kiện nhiều dòng: chỉ cần một tiêu chí sai thì loại gp_weight.
    if (
        # Loại bool vì True/False không phải hệ số có ý nghĩa ở đây.
        isinstance(gp_weight, bool)
        # isinstance(..., Real) kiểm tra hệ số thuộc kiểu số thực được hỗ trợ.
        or not isinstance(gp_weight, Real)
        # math.isfinite trả bool; loại các hệ số NaN hoặc Inf.
        or not math.isfinite(gp_weight)
        # Hệ số âm sẽ thưởng cho GP lớn thay vì phạt nên bị loại.
        or gp_weight < 0
    # Kết thúc điều kiện OR; vào nhánh bên dưới khi một tiêu chí vừa rồi đúng.
    ):
        # Ném ValueError nếu hệ số GP không hợp lệ.
        raise ValueError("gp_weight must be a finite nonnegative number")
    # VD gap=3, GP=0.2, lambda=10 -> -3+2 = tensor(-1.); đây là Tensor dùng backward.
    return -gap + float(gp_weight) * penalty
