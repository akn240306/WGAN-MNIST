# CÁCH ĐỌC: mỗi dòng lệnh bên dưới có chú thích ngay trước nó về đầu vào/kết quả.
# B = số mẫu/batch; VD = ví dụ minh họa, không phải kết quả đo của lượt train.
# Shape (64,1,28,28) nghĩa là 64 ảnh, 1 kênh xám, cao 28 và rộng 28 pixel.
# None nghĩa là không có giá trị trả về hữu ích; hàm vẫn có thể sửa đối tượng/ghi file.
"""Save/load model and optimizer states; exact data-iterator resume is deferred."""

# Checkpoint là file lưu trạng thái tại một thời điểm, không phải ảnh sinh ra.
# Adam có bộ nhớ về gradient/số bước, nên phải lưu cả optimizer cùng với trọng số.
# Trì hoãn type hint; không đọc hoặc ghi checkpoint ở bước import.
from __future__ import annotations

# Nạp lớp Path để biểu diễn đường dẫn và mở file.
from pathlib import Path

# Nạp torch với các hàm save/load và đọc RNG state.
import torch
# Nạp Tensor và nn để mô tả tensor và lớp mạng nn.Module trong type hint.
from torch import Tensor, nn
# Nạp kiểu Optimizer để mô tả optimizer G/C; chưa tạo Adam.
from torch.optim import Optimizer


# Định nghĩa hàm lưu; nhận các đối tượng đã train và ghi một file .pt.
def save_checkpoint(
    # path là str/Path; generator và critic là hai đối tượng mạng đang có trạng thái.
    path: str | Path, *, generator: nn.Module, critic: nn.Module,
    # Nhận hai optimizer cùng config và dictionary counters chứa số bước/thời gian.
    optimizer_g: Optimizer, optimizer_c: Optimizer, config: dict, counters: dict,
    # Nhận noise/nhãn dùng vẽ ảnh, cùng chuỗi SHA256 nhận diện file chia tập.
    fixed_noise: Tensor, fixed_labels: Tensor, split_sha256: str,
    # loader_rng_state là Tensor uint8 mô tả trạng thái RNG của loader, không phải ảnh.
    loader_rng_state: Tensor,
# Hàm trả None khi lưu xong; kết quả hữu ích nằm trong file trên ổ đĩa.
) -> None:
    """Create a new checkpoint; never overwrite an earlier research artifact."""
    # Tạo dictionary payload; các dòng bên dưới lần lượt tạo khóa và giá trị của nó.
    payload = {
        # Lưu số phiên bản cấu trúc file và phiên bản torch dạng chuỗi, VD '2.15.0'.
        "schema_version": 1, "torch_version": str(torch.__version__),
        # state_dict() trả dictionary tên -> Tensor trọng số/bias cho G và C; chưa ghi file.
        "generator": generator.state_dict(), "critic": critic.state_dict(),
        # state_dict() của Adam trả dict chứa state và param_groups: moment, số bước, lr, betas...
        "optimizer_g": optimizer_g.state_dict(), "optimizer_c": optimizer_c.state_dict(),
        # Lưu lại hai dictionary config và counters, VD counters['generator_updates']=50000.
        "config": config, "counters": counters,
        # detach().cpu() trả Tensor tách đồ thị ở CPU; giữ noise (50,100), nhãn (50,) để tái tạo ảnh.
        "fixed_noise": fixed_noise.detach().cpu(), "fixed_labels": fixed_labels.detach().cpu(),
        # Lưu hash chuỗi; torch.get_rng_state() trả Tensor uint8 trạng thái RNG CPU hiện tại.
        "split_sha256": split_sha256, "torch_rng_state": torch.get_rng_state(),
        # Lưu Tensor RNG của DataLoader được người gọi cung cấp.
        "loader_rng_state": loader_rng_state,
        # Lưu chuỗi giải thích giới hạn: chưa hỗ trợ tiếp tục chính xác giữa một epoch.
        "resume_semantics": "model/optimizer restoration; exact mid-epoch iterator resume not implemented",
    # Kết thúc dictionary; payload lúc này chứa các trạng thái cần serialize.
    }
    # open('xb') trả file nhị phân stream mới; nếu đã tồn tại sẽ ném FileExistsError.
    with Path(path).open("xb") as stream:
        # torch.save ghi payload vào stream, trả None; rời with sẽ tự đóng file.
        torch.save(payload, stream)


# Định nghĩa hàm nạp; cần mạng và optimizer đã được khởi tạo để nhận các trạng thái.
def load_checkpoint(
    # path xác định file .pt; generator/critic là đối tượng đích, không phải tên lớp.
    path: str | Path, *, generator: nn.Module, critic: nn.Module,
    # Hai optimizer đích phải gắn với tham số của chính hai mạng đích.
    optimizer_g: Optimizer, optimizer_c: Optimizer,
# Hàm trả dictionary payload để caller đọc thêm counters/config/noise/RNG.
) -> dict:
    """Restore strict state dictionaries on CPU; return metadata and RNG states.

    Does not mutate global RNG or restart the data iterator. This first runner
    intentionally has no automatic resume command.
    """
    # torch.load giải mã file thành dict; map_location đưa tensor về CPU, weights_only giới hạn kiểu nạp.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    # dict.get trả phiên bản hoặc None nếu thiếu khóa; so với 1 để kiểm tra định dạng.
    if payload.get("schema_version") != 1:
        # Ném ValueError nếu chưa biết cách đọc cấu trúc file này.
        raise ValueError("unsupported checkpoint schema")
    # Nạp tensor vào G đích; trả _IncompatibleKeys (thường hai list rỗng), không tạo G mới.
    generator.load_state_dict(payload["generator"], strict=True)
    # Nạp tensor vào C đích; strict=True báo lỗi nếu tên/kích thước trạng thái không khớp.
    critic.load_state_dict(payload["critic"], strict=True)
    # Nạp bộ nhớ Adam G/lr/betas vào optimizer_g; trả None.
    optimizer_g.load_state_dict(payload["optimizer_g"])
    # Nạp trạng thái Adam C vào optimizer_c; trả None.
    optimizer_c.load_state_dict(payload["optimizer_c"])
    # Trả dictionary đã đọc; không tự gán RNG toàn cục hoặc chạy thêm bước train.
    return payload
