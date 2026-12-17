# CÁCH ĐỌC: mỗi dòng lệnh bên dưới có chú thích ngay trước nó về đầu vào/kết quả.
# B = số mẫu/batch; VD = ví dụ minh họa, không phải kết quả đo của lượt train.
# Shape (64,1,28,28) nghĩa là 64 ảnh, 1 kênh xám, cao 28 và rộng 28 pixel.
# None nghĩa là không có giá trị trả về hữu ích; hàm vẫn có thể sửa đối tượng/ghi file.
"""Alternating WGAN-GP updates, independent of the MNIST dataset/plotting."""

# Luồng: train_steps -> n_critic lần critic_step -> 1 lần generator_step.
# Module này nhận batch qua DataLoader, không tải MNIST hoặc tự vẽ ảnh.
# G là Generator, C là Critic, B là số mẫu trong batch.
# Trì hoãn type hint; chưa khởi tạo hoặc chạy một lượt train.
from __future__ import annotations

# Nạp Callable để mô tả callback có thể gọi on_cycle(dictionary).
from collections.abc import Callable
# Nạp math.isfinite để kiểm tra giới hạn thời gian là số hữu hạn.
import math
# Nạp monotonic(): mỗi lần gọi trả float số giây của đồng hồ đo khoảng thời gian.
from time import monotonic

# Nạp torch để tạo noise, tính norm và quản lý autograd.
import torch
# Nạp lớp Tensor và module nn; đây là tên kiểu/lớp, chưa phải dữ liệu hoặc mạng cụ thể.
from torch import Tensor, nn
# Nạp kiểu Optimizer để mô tả Adam được script truyền vào.
from torch.optim import Optimizer
# Nạp lớp DataLoader để mô tả đối tượng cung cấp batch, không tạo loader ở đây.
from torch.utils.data import DataLoader

# Import hàm GP của dự án: (C,real,fake,labels) -> scalar Tensor.
from .gradient_penalty import gradient_penalty
# Import ba hàm loss/gap từ module cùng package; chưa tính loss tại lúc import.
from .losses import critic_loss, critic_score_gap, generator_loss


# Định nghĩa hàm đọc gradient tham số của mạng và trả norm L2 dạng float Python.
def _finite_gradient_norm(model: nn.Module) -> float:
    # parameters() là iterator W/b; lấy p.grad đã có, detach và gom vào list Tensor.
    # VD một Linear có gradient W shape (128,110), gradient b shape (128,); không phải gradient pixel.
    gradients = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    # not gradients phát hiện list rỗng; any(...) trả True nếu ít nhất một tensor chứa NaN/Inf.
    if not gradients or any(not torch.isfinite(grad).all().item() for grad in gradients):
        # Ném FloatingPointError; caller chưa optimizer.step nên không thực hiện bước cập nhật này.
        raise FloatingPointError("missing or nonfinite parameter gradients; update cancelled")
    # Norm mỗi tensor -> scalar; stack thành vector; norm lần nữa -> Tensor scalar của toàn bộ gradient.
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients]))
    # Kiểm tra norm scalar có hữu hạn, item() cho bool Python.
    if not torch.isfinite(norm).item():
        # Ném lỗi nếu tổng hợp norm bị NaN/Inf.
        raise FloatingPointError("nonfinite parameter gradient norm; update cancelled")
    # Trả float Python, VD 8.3; số log này không được dùng để tính gradient tiếp.
    return norm.item()


# Định nghĩa hàm kiểm tra tham số mạng, thành công trả None.
def _check_parameters(model: nn.Module) -> None:
    # Duyệt từng W/b; any trả True nếu tìm được một tham số chứa giá trị không hữu hạn.
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):
        # Dừng bằng FloatingPointError; đây là báo lỗi sau cập nhật, không tự hoàn tác bước Adam.
        raise FloatingPointError("nonfinite parameters after optimizer update")


# Định nghĩa hàm lấy noise mới dựa theo B của labels và cấu hình G; trả Tensor.
def _noise(generator: nn.Module, labels: Tensor) -> Tensor:
    # parameters() trả iterator; next lấy W đầu tiên, không lấy một phần tử số đơn lẻ của W.
    parameter = next(generator.parameters())
    # Bắt đầu torch.randn để tạo Tensor ngẫu nhiên chuẩn N(0,1).
    return torch.randn(
        # VD len(labels)=64, noise_dim=100 -> shape (64,100); dùng dtype/device của W đầu tiên.
        len(labels), generator.noise_dim, device=parameter.device, dtype=parameter.dtype
    # Kết thúc randn và trả Tensor noise mới; không đặt lại seed mỗi lần gọi.
    )


# Định nghĩa một bước cập nhật C; đầu ra là dictionary tên metric -> float.
def critic_step(
    # Nhận đối tượng G, C và optimizer đã gắn với tham số C, không nhận tên lớp.
    generator: nn.Module, critic: nn.Module, optimizer: Optimizer,
    # real=(B,1,28,28), labels=(B,); gp_weight chỉ truyền theo tên sau dấu *.
    real: Tensor, labels: Tensor, *, gp_weight: float,
    # noise/epsilon=None thì tự lấy mới; truyền Tensor có sẵn khi kiểm tra có kiểm soát.
    noise: Tensor | None = None, epsilon: Tensor | None = None,
# Kết thúc chữ ký hàm; kết quả dict được tạo ở cuối sau một cập nhật C.
) -> dict[str, float]:
    """One critic update; create fake with matching labels and no G graph."""
    # Đặt .grad của các tham số G thành None; trả None, không đổi W/b của G.
    generator.zero_grad(set_to_none=True)
    # Xóa gradient cũ của tham số C do optimizer quản lý; trả None.
    optimizer.zero_grad(set_to_none=True)
    # Vào ngữ cảnh tắt ghi đồ thị đạo hàm cho phần sinh ảnh G bên trong.
    with torch.no_grad():
        # Chọn noise được cung cấp hoặc noise mới, G trả fake float (64,1,28,28), không có graph về G.
        fake = generator(_noise(generator, labels) if noise is None else noise, labels)
    # C(real,labels) trả Tensor điểm thật (64,), có đồ thị về C.
    real_scores = critic(real, labels)
    # C(fake,labels) trả Tensor điểm giả (64,), có đồ thị về C nhưng không về G.
    fake_scores = critic(fake, labels)
    # gradient_penalty trả scalar Tensor GP; vẫn giữ đường đạo hàm GP về W/b của C.
    penalty = gradient_penalty(critic, real, fake, labels, epsilon=epsilon)
    # critic_loss trả Tensor scalar giả-thật+lambda*GP, VD tensor(7.9); số chỉ minh họa.
    loss = critic_loss(real_scores, fake_scores, penalty, gp_weight=gp_weight)
    # Kiểm tra loss scalar hữu hạn trước backward.
    if not torch.isfinite(loss).item():
        # Dừng bước cập nhật nếu loss NaN/Inf, chưa gọi Adam.
        raise FloatingPointError("nonfinite critic loss; update cancelled")
    # backward trả None; điền .grad=dL_C/dw_C, không tự thay đổi giá trị W/b.
    loss.backward()
    # Đọc gradient C thành float norm để log; phát hiện bất thường trước step.
    parameter_grad_norm = _finite_gradient_norm(critic)
    # Adam.step() trả None ở cách gọi này; thay đổi W/b của C và bộ nhớ Adam.
    optimizer.step()
    # Kiểm tra C sau cập nhật; trả None nếu hợp lệ, ném lỗi nếu NaN/Inf.
    _check_parameters(critic)
    # Bắt đầu dictionary trả về; tất cả giá trị bên dưới là số Python, không giữ graph.
    return {
        # loss.item() đổi Tensor scalar của loss C thành float Python.
        "critic_loss": loss.item(),
        # Tính mean thật - mean giả từ điểm vừa đo, item -> float score_gap.
        "score_gap": critic_score_gap(real_scores, fake_scores).item(),
        # penalty.item() là GP chưa nhân lambda, VD 0.08.
        "gradient_penalty": penalty.item(),
        # Nhân hệ số với GP để có khoản phạt đi vào loss, VD 10*0.08=0.8.
        "weighted_gradient_penalty": gp_weight * penalty.item(),
        # detach -> bỏ graph; mean -> scalar Tensor; item -> float điểm thật trung bình.
        "real_score": real_scores.detach().mean().item(),
        # Lấy float điểm giả trung bình; đây là điểm trước bước Adam C vừa thực hiện.
        "fake_score": fake_scores.detach().mean().item(),
        # Lưu float norm gradient theo trọng số, khác norm theo pixel trong GP.
        "critic_parameter_grad_norm": parameter_grad_norm,
    # Đóng dictionary và trả nó cho train_steps; không trả batch ảnh.
    }


# Định nghĩa một bước cập nhật G; C được giữ nguyên trọng số trong bước này.
def generator_step(
    # Nhận G/C và optimizer chỉ quản lý tham số G.
    generator: nn.Module, critic: nn.Module, optimizer: Optimizer,
    # Nhận labels int64 (B,), có thể cung cấp noise Tensor hoặc tự tạo khi None.
    labels: Tensor, *, noise: Tensor | None = None,
# Đầu ra dự kiến là dict có generator_loss và generator_parameter_grad_norm.
) -> dict[str, float]:
    """One G update: freeze C weights but retain dC/dfake and dfake/dG."""
    # Xóa .grad cũ của tham số G, trả None; chưa thay đổi W/b.
    optimizer.zero_grad(set_to_none=True)
    # Xóa .grad còn lại của C để tránh nhầm với đạo hàm của lượt G.
    critic.zero_grad(set_to_none=True)
    # Tạo list bool ghi cờ requires_grad của từng W/b C, VD [True,True,...].
    previous_flags = [parameter.requires_grad for parameter in critic.parameters()]
    # Tạm đặt mọi tham số C requires_grad=False; trả chính đối tượng C, không đổi giá trị W/b.
    critic.requires_grad_(False)
    # Bắt đầu try để bảo đảm cuối cùng khôi phục cờ C, kể cả khi gặp lỗi.
    try:
        # G trả fake Tensor (64,1,28,28) có graph về G, vì lần này không nằm trong no_grad.
        fake = generator(_noise(generator, labels) if noise is None else noise, labels)
        # C trả điểm (64,), generator_loss trả scalar -mean(điểm); graph đi qua C về G.
        loss = generator_loss(critic(fake, labels))
        # Kiểm tra loss G scalar hữu hạn.
        if not torch.isfinite(loss).item():
            # Ném lỗi và dừng cập nhật nếu loss G NaN/Inf; finally vẫn sẽ chạy.
            raise FloatingPointError("nonfinite generator loss; update cancelled")
        # backward trả None; tạo .grad của G qua dC/dfake, không tạo .grad cho W/b C đang khóa.
        loss.backward()
        # Lấy norm gradient trọng số G dạng float Python.
        parameter_grad_norm = _finite_gradient_norm(generator)
        # Adam G cập nhật W/b và bộ nhớ optimizer G; trả None, không cập nhật C.
        optimizer.step()
        # Kiểm tra tham số G sau step; trả None hoặc báo lỗi số học.
        _check_parameters(generator)
    # Khối finally luôn được thực hiện khi ra khỏi try, dù thành công hay có lỗi.
    finally:
        # zip ghép từng tham số C với cờ cũ; strict=True yêu cầu hai dãy có cùng độ dài.
        for parameter, flag in zip(critic.parameters(), previous_flags, strict=True):
            # Khôi phục cờ requires_grad của Tensor tham số đó; trả lại chính Tensor, không sửa giá trị số.
            parameter.requires_grad_(flag)
    # Trả dict hai float; loss.item() tách số log ra khỏi đồ thị đạo hàm.
    return {"generator_loss": loss.item(), "generator_parameter_grad_norm": parameter_grad_norm}


# Định nghĩa vòng train; đây mới là chỗ gọi luân phiên các bước C/G.
def train_steps(
    # Nhận G/C và loader trả các cặp batch (ảnh,nhãn).
    generator: nn.Module, critic: nn.Module, loader: DataLoader,
    # Nhận hai optimizer riêng; dấu * yêu cầu những tham số sau được ghi tên.
    optimizer_g: Optimizer, optimizer_c: Optimizer, *,
    # Nhận tỷ lệ C:G, hệ số GP, số bước G tối đa và ngân sách giây.
    n_critic: int, gp_weight: float, max_generator_steps: int, max_train_seconds: float,
    # on_cycle=None hoặc hàm nhận một dict metric và trả None, để ghi CSV/vẽ ảnh.
    on_cycle: Callable[[dict], None] | None = None,
# Kết thúc chữ ký; hàm trả dictionary gồm lịch sử và các bộ đếm thực tế.
) -> dict:
    """Run complete n_critic:1 cycles with fresh batches and fresh noise.

    Only the supplied training loader is accessed. The time budget is checked
    between complete cycles (at least one cycle), not a hard process timeout.
    Each history row averages the critic metrics over that cycle's updates.
    """
    # Lặp hai cặp (tên,giá trị): n_critic và max_generator_steps để kiểm tra chung.
    for name, value in (("n_critic", n_critic), ("max_generator_steps", max_generator_steps)):
        # Kiểm tra bool/không nguyên/<1; điều kiện trả bool Python.
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            # Ném ValueError nếu tỷ lệ hoặc số bước không hợp lệ.
            raise ValueError(f"{name} must be a positive integer")
    # math.isfinite trả bool; ngân sách thời gian phải hữu hạn và >0.
    if not math.isfinite(max_train_seconds) or max_train_seconds <= 0:
        # Ném ValueError khi thời gian không hợp lệ.
        raise ValueError("max_train_seconds must be finite and positive")
    # len(loader) trả SỐ BATCH mỗi epoch; VD ceil(55000/64)=860, không phải 55000.
    if not len(loader):
        # Dừng nếu loader không có batch nào.
        raise ValueError("training loader must have at least one batch")
    # any(...) trả True nếu có ít nhất một tham số C bị khóa trước khi vào vòng train.
    if any(not p.requires_grad for p in critic.parameters()):
        # Dừng để tránh chạy lượt C với các trọng số không được phép lấy gradient.
        raise ValueError("critic parameters must be trainable before training")
    # generator.train() bật training=True và trả chính G; không tự train một bước.
    generator.train()
    # critic.train() bật training=True và trả chính C; không gọi backward/Adam tại đây.
    critic.train()
    # Lấy Tensor tham số đầu của G để tham chiếu device/dtype.
    parameter = next(generator.parameters())
    # iter(loader) trả iterator đọc lần lượt các batch; chưa đọc hết toàn bộ dataset.
    iterator = iter(loader)
    # history là list rỗng, sẽ chứa một dict cho mỗi cập nhật G.
    history = []
    # Tạo bốn biến đếm int, ban đầu đều 0; không phải Tensor có gradient.
    critic_updates = real_samples_seen = completed_epochs = batches_in_epoch = 0
    # started là float thời điểm bắt đầu; sau này lấy thời điểm mới trừ nó để ra giây đã chạy.
    started = monotonic()
    # Mặc định lý do dừng là đủ bước; có thể đổi thành hết thời gian ở nhánh dưới.
    stop_reason = "max_generator_steps"
    # range tạo các chỉ số bước G: 1,2,...,max_generator_steps; không tạo cả list mẫu ảnh.
    for generator_step_index in range(1, max_generator_steps + 1):
        # history không rỗng nghĩa là đã xong ít nhất một chu kỳ; kiểm tra thời gian giữa hai chu kỳ.
        if history and monotonic() - started >= max_train_seconds:
            # Đổi chuỗi lý do dừng khi đã hết ngân sách giây.
            stop_reason = "max_train_seconds"
            # Thoát vòng for G, không ngắt giữa backward hoặc giữa các lượt C của một chu kỳ.
            break
        # Tạo list metric C rỗng cho chu kỳ hiện tại.
        cycle = []
        # Lặp n_critic lần, VD 5; _ là biến đếm không cần sử dụng trong thân vòng lặp.
        for _ in range(n_critic):
            # Thử lấy batch tiếp theo; nếu iterator hết sẽ ném StopIteration.
            try:
                # next trả cặp ảnh và nhãn; giải nén thành real=(64,1,28,28), labels=(64,) ở batch đầy.
                real, labels = next(iterator)
            # Bắt tín hiệu đã đọc hết epoch, không phải lỗi dữ liệu.
            except StopIteration:
                # Tạo iterator mới cho epoch tiếp theo; loader train sẽ xáo trộn thứ tự mới.
                iterator = iter(loader)
                # Đặt lại số batch đã đọc trong epoch hiện tại thành int 0.
                batches_in_epoch = 0
                # Đọc batch đầu của iterator mới và giải nén như trên.
                real, labels = next(iterator)
            # to(...) trả Tensor ảnh trên thiết bị/kiểu số của G, VD CPU float32; có thể dùng lại tensor nếu đã khớp.
            real = real.to(device=parameter.device, dtype=parameter.dtype)
            # to(device=...) trả Tensor nhãn cùng thiết bị, vẫn int64 vì không đổi dtype.
            labels = labels.to(device=parameter.device)
            # Chạy 1 bước Adam C; nhận dict float và append vào cycle. append trả None, cycle dài thêm 1.
            cycle.append(critic_step(generator, critic, optimizer_c, real, labels, gp_weight=gp_weight))
            # Tăng số bước C int thêm 1, VD 4 -> 5.
            critic_updates += 1
            # len(real)=B thực tế; cộng vào số lượt ảnh thật đã dùng, kể cả gặp lại ảnh ở epoch sau.
            real_samples_seen += len(real)
            # Tăng số batch đã đọc của epoch hiện tại thêm 1.
            batches_in_epoch += 1
            # So bộ đếm với len(loader); True khi vừa đọc batch cuối epoch.
            if batches_in_epoch == len(loader):
                # Tăng số epoch đã đọc hết thêm 1; chưa tự reset iterator tại dòng này.
                completed_epochs += 1
        # Chạy 1 bước Adam G với nhãn batch C cuối và noise mới; nhận dict hai float g_metrics.
        g_metrics = generator_step(generator, critic, optimizer_g, labels)
        # Với mỗi tên metric, lấy mean trên 5 dict C; metrics là dict tên->float của chu kỳ.
        metrics = {key: sum(row[key] for row in cycle) / n_critic for key in cycle[0]}
        # Bắt đầu ghép dictionary row, đại diện cho một chu kỳ 5C:1G.
        row = {
            # Ghi số bước G hiện tại và tổng số bước C đã cập nhật, VD 100 và 500.
            "generator_step": generator_step_index, "critic_steps": critic_updates,
            # Ghi số lượt ảnh thật đã dùng và số epoch đọc hết, đều là int.
            "real_samples_seen": real_samples_seen, "completed_epochs": completed_epochs,
            # Ghi số batch đã đọc trong epoch đang xét.
            "batches_in_epoch": batches_in_epoch,
            # ** mở hai dictionary metric; thêm float giây đã chạy, không giữ Tensor/graph trong row.
            **metrics, **g_metrics, "elapsed_seconds": monotonic() - started,
        # Đóng dict; row chứa toàn số Python để ghi CSV/JSON thuận tiện.
        }
        # append thêm row vào history, trả None; history dài thêm 1.
        history.append(row)
        # Nếu có callback được cung cấp, chạy nhánh ghi log/vẽ ở dòng sau.
        if on_cycle is not None:
            # Gọi callback(row); callback của runner trả None và ghi CSV, có thể xuất PNG.
            on_cycle(row)
    # Sau khi thoát vòng lặp, tạo dictionary kết quả cuối của lượt train.
    return {
        # Lưu history list và các số cập nhật thực tế; len(history) là số cập nhật G đã xong.
        "history": history, "generator_updates": len(history), "critic_updates": critic_updates,
        # Lưu lượt ảnh thật đã đọc và số epoch hoàn tất.
        "real_samples_seen": real_samples_seen, "completed_epochs": completed_epochs,
        # Lưu vị trí batch trong epoch và lý do dừng dạng chuỗi.
        "batches_in_epoch": batches_in_epoch, "stop_reason": stop_reason,
        # Gọi đồng hồ lần cuối rồi trừ started -> float tổng giây, có tính thời gian callback.
        "elapsed_seconds": monotonic() - started,
    # Đóng dictionary và trả về script; không tự lưu checkpoint bên trong module này.
    }
