# CÁCH ĐỌC: mỗi dòng lệnh bên dưới có chú thích ngay trước nó về đầu vào/kết quả.
# B = số mẫu/batch; VD = ví dụ minh họa, không phải kết quả đo của lượt train.
# Shape (64,1,28,28) nghĩa là 64 ảnh, 1 kênh xám, cao 28 và rộng 28 pixel.
# None nghĩa là không có giá trị trả về hữu ích; hàm vẫn có thể sửa đối tượng/ghi file.
"""MNIST loading, fixed preprocessing, persisted splits and CPU data loaders."""

# Dataset trả về một cặp (ảnh, nhãn); DataLoader gom nhiều cặp thành một batch.
# File này lo dữ liệu và cách chia tập, không định nghĩa hoặc huấn luyện G/C.
# Trì hoãn type hint; không tải hoặc chia dữ liệu khi đọc dòng import này.
from __future__ import annotations

# Nạp decorator dataclass để tạo lớp chứa dữ liệu mà không phải tự viết __init__.
from dataclasses import dataclass
# Nạp datetime và timezone để ghi thời điểm UTC dạng chuỗi vào manifest.
from datetime import datetime, timezone
# Nạp gzip để đọc nội dung đã giải nén của file .gz qua luồng đọc.
import gzip
# Nạp hashlib để tính MD5/SHA256 nhận diện nội dung file, không mã hóa ảnh.
import hashlib
# Nạp json để chuyển dictionary <-> văn bản JSON.
import json
# Nạp Path để tạo đối tượng đường dẫn; thao tác / nối đường dẫn, không phải phép chia số.
from pathlib import Path

# Nạp PyTorch để tạo/kiểm tra Tensor và lấy chỉ số ngẫu nhiên.
import torch
# Nạp lớp Tensor, dùng type hint/isinstance; chưa tạo tensor nào.
from torch import Tensor
# Nạp Dataset (đọc từng mẫu), Subset (chọn chỉ số), DataLoader (gom mẫu thành batch).
from torch.utils.data import DataLoader, Dataset, Subset
# Nạp transforms chứa các lớp biến đổi ảnh; chưa biến đổi ảnh tại lúc import.
from torchvision import transforms
# Nạp lớp MNIST của torchvision; riêng import không tải dataset về máy.
from torchvision.datasets import MNIST
# Nạp check_integrity(path,md5): hàm trả bool cho biết file có tồn tại và khớp MD5 không.
from torchvision.datasets.utils import check_integrity


# Decorator bổ sung __init__ cho lớp sắp định nghĩa; frozen=True ngăn gán lại các trường.
@dataclass(frozen=True)
# Định nghĩa kiểu hộp chứa ba tập dữ liệu và metadata; chưa có ảnh bên trong tới khi tạo đối tượng.
class MNISTData:
    """Keep the three datasets together with their split and source records."""

    # Khai báo trường train kiểu Dataset; được gán một Subset khi tạo MNISTData(...).
    train: Dataset
    # Khai báo validation kiểu Dataset; khác chỉ số với train, không tự đánh giá mô hình.
    validation: Dataset
    # Khai báo test kiểu Dataset để giữ tập test chính thức.
    test: Dataset
    # Khai báo split_path kiểu Path, trỏ đến file JSON chỉ số.
    split_path: Path
    # Khai báo manifest kiểu dict chứa nội dung file chia tập đã đọc.
    manifest: dict
    # Khai báo source_files kiểu list các dict checksum; không chứa toàn bộ pixel ảnh.
    source_files: list[dict]


# Định nghĩa hàm tạo quy trình biến đổi; trả đối tượng Compose, chưa nhận ảnh cụ thể.
def mnist_transform() -> transforms.Compose:
    """Convert grayscale pixels to float32 (1,28,28), then scale to [-1,1]."""
    # Compose(...) sẽ gom các phép biến đổi thành một đối tượng có thể gọi transform(ảnh).
    return transforms.Compose(
        # Bắt đầu list có thứ tự: ảnh phải đi qua từng phép biến đổi theo thứ tự này.
        [
            # Tạo ToTensor: khi gọi lên ảnh MNIST PIL uint8, trả Tensor (1,28,28) giá trị [0,1].
            transforms.ToTensor(),
            # Tạo ConvertImageDtype: khi áp dụng lên Tensor float, trả Tensor cùng shape, dtype float32.
            transforms.ConvertImageDtype(torch.float32),
            # Tạo Normalize: khi áp dụng tính (x-0.5)/0.5 theo kênh; VD 0->-1, 0.5->0, 1->1.
            transforms.Normalize((0.5,), (0.5,)),
        # Kết thúc list ba đối tượng transform; chưa chạy chúng lên một ảnh nào.
        ]
    # Kết thúc Compose và trả đối tượng transform cho caller.
    )


# Định nghĩa hàm kiểm tra int >= minimum; hợp lệ trả None, không đổi value.
def _integer_at_least(value: int, minimum: int, name: str) -> None:
    # isinstance trả bool; loại bool, số không nguyên hoặc bé hơn minimum.
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        # Ném ValueError với tên giới hạn; dừng hàm gọi hiện tại nếu đầu vào sai.
        raise ValueError(f"{name} must be an integer >= {minimum}")


# Định nghĩa hàm chia chỉ số theo lớp, không sao chép ảnh ra các thư mục khác.
def stratified_split_indices(
    # targets là vector nhãn; seed và số validation/lớp cần truyền theo tên; K mặc định 10.
    targets: Tensor, *, seed: int, validation_per_class: int, num_classes: int = 10
# Trả tuple hai list[int]: chỉ số train và chỉ số validation.
) -> tuple[list[int], list[int]]:
    """Select the same validation count per class from training targets only.

    A local CPU generator avoids changing the global RNG used by the networks.
    At least one training observation of each class must remain.
    """
    # Kiểm tra seed là int >=0; kết quả None khi hợp lệ.
    _integer_at_least(seed, 0, "seed")
    # Kiểm tra số ảnh validation mỗi lớp là int >=1.
    _integer_at_least(validation_per_class, 1, "validation_per_class")
    # Kiểm tra số lớp là int >=1.
    _integer_at_least(num_classes, 1, "num_classes")
    # Kiểm tra targets là Tensor 1 chiều không rỗng; numel() là số nhãn.
    if not isinstance(targets, Tensor) or targets.ndim != 1 or targets.numel() == 0:
        # Ném ValueError nếu cấu trúc vector nhãn sai.
        raise ValueError("targets must be a nonempty 1D tensor")
    # targets.device.type là chuỗi như 'cpu'; ở đây chỉ nhận CPU int64.
    if targets.dtype != torch.long or targets.device.type != "cpu":
        # Dừng nếu vector nhãn khác kiểu/thiết bị yêu cầu.
        raise ValueError("targets must be a CPU torch.int64 tensor")
    # min/max -> scalar Tensor -> item thành int; mọi nhãn phải thuộc 0..K-1.
    if targets.min().item() < 0 or targets.max().item() >= num_classes:
        # Ném lỗi khi phát hiện nhãn ngoài các lớp cấu hình.
        raise ValueError("targets contain labels outside the configured classes")
    # torch.Generator(...).manual_seed(seed) trả đối tượng RNG riêng ở CPU, không phải mạng G.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # Tạo hai list Python rỗng; mỗi list sẽ chứa K Tensor chỉ số theo từng lớp.
    train_parts, validation_parts = [], []
    # range(K) cho label=0,1,...,K-1; label là int Python.
    for label in range(num_classes):
        # targets==label -> Tensor bool; where trả tuple một Tensor chỉ số. [0] lấy Tensor đó.
        # VD targets=[0,1,0], label=0 -> indices=tensor([0,2]).
        indices = torch.where(targets == label)[0]
        # numel() trả số ảnh lớp đó; cần nhiều hơn validation_per_class để train còn ít nhất 1 ảnh.
        if indices.numel() <= validation_per_class:
            # Dừng nếu yêu cầu validation lấy hết hoặc vượt số ảnh của một lớp.
            raise ValueError(f"class {label} needs more than {validation_per_class} samples")
        # randperm(N) -> hoán vị int64 (N,); dùng nó sắp indices, VD [9,2,5] thành [5,9,2].
        shuffled = indices[torch.randperm(indices.numel(), generator=rng)]
        # Lát cắt đầu là Tensor chỉ số validation lớp này; append thêm nó vào list, trả None.
        validation_parts.append(shuffled[:validation_per_class])
        # Lát cắt còn lại vào list train_parts; không còn trùng các chỉ số vừa lấy validation.
        train_parts.append(shuffled[validation_per_class:])
    # cat nối các Tensor theo chiều 0 -> train_indices int64 (55000,) với cấu hình hiện tại.
    train_indices = torch.cat(train_parts)
    # cat nối Tensor validation -> int64 (5000,), gồm 500 chỉ số mỗi nhãn.
    validation_indices = torch.cat(validation_parts)
    # Hoán vị toàn bộ chỉ số train; shape vẫn (55000,), chỉ thay đổi thứ tự.
    train_indices = train_indices[torch.randperm(len(train_indices), generator=rng)]
    # Hoán vị toàn bộ chỉ số validation; shape vẫn (5000,).
    validation_indices = validation_indices[torch.randperm(len(validation_indices), generator=rng)]
    # tolist đổi hai Tensor thành hai list int Python, rồi trả tuple (train_list,val_list).
    return train_indices.tolist(), validation_indices.tolist()


# Định nghĩa hàm kiểm tra phép chia; trả None nếu hợp lệ, không đổi chỉ số.
def _validate_partition(manifest: dict, targets: Tensor, num_classes: int, count: int) -> None:
    # dict.get lấy train_indices; nếu thiếu khóa sẽ trả None thay vì lỗi KeyError.
    train = manifest.get("train_indices")
    # Lấy validation_indices theo cách tương tự, thường là list 5000 int.
    validation = manifest.get("validation_indices")
    # Kiểm tra cả hai danh sách thật sự là list trước khi nối/chọn nhãn.
    if not isinstance(train, list) or not isinstance(validation, list):
        # Dừng nếu manifest thiếu chỉ số hoặc lưu sai cấu trúc.
        raise ValueError("split indices must be lists")
    # Dấu + nối hai list Python -> combined, dự kiến 60000 chỉ số.
    combined = train + validation
    # any trả bool; mỗi index phải là int và không phải bool.
    if any(isinstance(index, bool) or not isinstance(index, int) for index in combined):
        # Ném lỗi nếu trong chỉ số có chuỗi, float, bool hoặc kiểu không phù hợp.
        raise ValueError("split indices must be integers")
    # Bắt đầu kiểm tra OR: chỉ cần sai một điều kiện là phép chia bị loại.
    if (
        # Yêu cầu tổng số chỉ số bằng số nhãn nguồn N.
        len(combined) != len(targets)
        # set bỏ phần tử trùng; yêu cầu số phần tử khác nhau cũng bằng N.
        or len(set(combined)) != len(targets)
        # Kiểm tra mọi chỉ số nằm từ 0 đến N-1; không đọc vượt mảng.
        or any(index < 0 or index >= len(targets) for index in combined)
        # Số ảnh validation phải là count*K, VD 500*10=5000.
        or len(validation) != count * num_classes
    # Kết thúc điều kiện nhiều dòng; nhánh dưới chỉ chạy khi phép chia không hợp lệ.
    ):
        # Ném ValueError khi thiếu ảnh, lặp chỉ số, vượt miền hoặc sai số validation.
        raise ValueError("split must be a complete, disjoint partition of training indices")
    # targets[validation] lấy nhãn đã chọn; bincount trả Tensor đếm từng lớp shape (K,).
    counts = torch.bincount(targets[validation], minlength=num_classes)
    # counts.tolist() là list số đếm; [count]*K tạo list [500,...,500] để so sánh.
    if counts.tolist() != [count] * num_classes:
        # Dừng nếu validation không có đúng số ảnh yêu cầu ở từng lớp.
        raise ValueError("validation class counts do not match the split configuration")
    # bincount nhãn train -> vector; >0 rồi all().item() kiểm tra mọi lớp còn ảnh train.
    if not (torch.bincount(targets[train], minlength=num_classes) > 0).all().item():
        # Dừng nếu train thiếu toàn bộ ảnh của một lớp.
        raise ValueError("each class must retain training samples")


# Định nghĩa hàm đọc chỉ số đã lưu hoặc tạo file mới nếu chưa có; trả dictionary manifest.
def load_or_create_split(
    # targets: Tensor int64 chứa nhãn nguồn, thường (60000,).
    targets: Tensor,
    # path: chuỗi hoặc Path của file JSON chia tập.
    path: str | Path,
    # Dấu * buộc các đối số còn lại được ghi theo tên khi gọi.
    *,
    # seed: int điều khiển RNG chỉ khi cần tạo cách chia mới.
    seed: int,
    # validation_per_class: int số ảnh validation mỗi nhãn.
    validation_per_class: int,
    # num_classes: int số nhãn, mặc định 10.
    num_classes: int = 10,
    # source_sha256: dict tên file -> chuỗi hash; None nếu caller không cung cấp.
    source_sha256: dict[str, str] | None = None,
# Kiểu trả về là dict chứa metadata và hai list chỉ số.
) -> dict:
    """Reuse saved indices after metadata/partition checks; never overwrite.

    Saved indices are authoritative on reload, rather than rerunning a possibly
    different RNG implementation after a library upgrade.
    """
    # Kiểm tra seed kể cả khi file manifest đã tồn tại; hợp lệ trả None.
    _integer_at_least(seed, 0, "seed")
    # Kiểm tra số validation/lớp là số nguyên dương.
    _integer_at_least(validation_per_class, 1, "validation_per_class")
    # Kiểm tra số lớp là số nguyên dương.
    _integer_at_least(num_classes, 1, "num_classes")
    # Kiểm tra targets đúng Tensor 1 chiều, có ít nhất một nhãn.
    if not isinstance(targets, Tensor) or targets.ndim != 1 or targets.numel() == 0:
        # Dừng nếu vector nhãn sai cấu trúc.
        raise ValueError("targets must be a nonempty 1D tensor")
    # Yêu cầu nhãn là CPU int64 để chọn chỉ số và lưu JSON nhất quán.
    if targets.dtype != torch.long or targets.device.type != "cpu":
        # Dừng nếu thiết bị/kiểu số của nhãn sai.
        raise ValueError("targets must be a CPU torch.int64 tensor")
    # Kiểm tra min/max của nhãn thuộc miền 0..K-1.
    if targets.min().item() < 0 or targets.max().item() >= num_classes:
        # Ném ValueError nếu nhãn ngoài miền cấu hình.
        raise ValueError("targets contain labels outside the configured classes")
    # tolist -> list int; dumps -> chuỗi JSON gọn; encode('ascii') -> bytes để tính hash.
    target_bytes = json.dumps(targets.tolist(), separators=(",", ":")).encode("ascii")
    # Bắt đầu dict expected chứa metadata mà file chia tập cần phải khớp.
    expected = {
        # schema_version=1 là số phiên bản định dạng manifest.
        "schema_version": 1,
        # kind là chuỗi mô tả thuật toán chia theo từng lớp.
        "kind": "stratified_per_class_training_split",
        # Lưu int seed yêu cầu, VD 42.
        "seed": seed,
        # Lưu int số validation mỗi lớp, VD 500.
        "validation_per_class": validation_per_class,
        # Lưu int số lớp, VD 10.
        "num_classes": num_classes,
        # len(targets) -> int N nhãn nguồn, VD 60000.
        "source_size": len(targets),
        # sha256(bytes) trả hash object; hexdigest() trả chuỗi 64 ký tự nhận diện vector nhãn.
        "targets_sha256": hashlib.sha256(target_bytes).hexdigest(),
        # Lưu dict hash nguồn được cung cấp; dùng {} khi None hoặc dict rỗng.
        "source_sha256": source_sha256 or {},
    # Kết thúc dict expected; chưa tạo list chỉ số tại đây.
    }
    # Chuyển str/Path đầu vào thành đối tượng Path để exists/read_text/open.
    path = Path(path)
    # exists() trả bool; True thì tái sử dụng file cũ ở nhánh bên trong.
    if path.exists():
        # read_text -> chuỗi; json.loads -> dict manifest chứa metadata và chỉ số.
        manifest = json.loads(path.read_text(encoding="utf-8"))
        # expected.items() cung cấp các cặp (key,value) để kiểm tra từng mục.
        for key, value in expected.items():
            # Lấy mục tương ứng trong manifest và so với yêu cầu hiện tại.
            if manifest.get(key) != value:
                # Dừng khi nguồn/cấu hình khác; không ghi đè hoặc tự sửa cách chia đã lưu.
                raise ValueError(f"saved split metadata mismatch: {key}; existing file was not changed")
        # Kiểm tra đầy đủ/rời nhau/cân lớp của chỉ số đã đọc; trả None khi đạt.
        _validate_partition(manifest, targets, num_classes, validation_per_class)
        # Trả manifest cũ, kết thúc hàm sớm; không bốc thăm lại các chỉ số.
        return manifest

    # Chỉ đến đây nếu file chưa có: gọi hàm tạo hai list train/validation mới.
    train, validation = stratified_split_indices(
        # Truyền targets và các tham số chia; không truyền ảnh test vào phép chia này.
        targets, seed=seed, validation_per_class=validation_per_class, num_classes=num_classes
    # Kết thúc lời gọi và giải nén tuple kết quả vào hai list train, validation.
    )
    # Bắt đầu dict manifest mới, sẽ chứa metadata và các chỉ số thật sự đã chọn.
    manifest = {
        # **expected chép các cặp key/value từ dict expected vào dict mới.
        **expected,
        # now(timezone.utc) -> datetime UTC; isoformat() -> chuỗi thời gian có múi giờ.
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        # Lưu phiên bản PyTorch lúc tạo phép chia, để truy vết RNG/thư viện.
        "torch_version_at_creation": torch.__version__,
        # Đưa list train dài 55000 vào key train_indices.
        "train_indices": train,
        # Đưa list validation dài 5000 vào key validation_indices.
        "validation_indices": validation,
    # Kết thúc tạo dict manifest trong bộ nhớ.
    }
    # Kiểm tra cách chia mới trước khi ghi file; trả None hoặc ném lỗi.
    _validate_partition(manifest, targets, num_classes, validation_per_class)
    # path.parent là thư mục chứa JSON; mkdir tạo cả thư mục cha nếu cần, trả None.
    path.parent.mkdir(parents=True, exist_ok=True)
    # open('x') tạo file text mới và trả stream; tồn tại rồi thì báo FileExistsError.
    with path.open("x", encoding="utf-8") as stream:
        # json.dump ghi dict ra stream với thụt lề 2 khoảng trắng; trả None, không phải chuỗi JSON.
        json.dump(manifest, stream, indent=2)
        # write thêm ký tự xuống dòng, trả số ký tự đã ghi (ở đây 1); kết quả không được dùng.
        stream.write("\n")
    # Trả dictionary manifest; rời with đã đóng file JSON.
    return manifest


# Định nghĩa kiểm tra file nguồn; trả list 4 dictionary, không trả mảng ảnh.
def audit_mnist_sources(root: str | Path) -> list[dict]:
    """Check published archive MD5s and that raw IDX files match the archives."""
    # Nối Path(root)/'MNIST'/'raw' -> đường dẫn thư mục nguồn.
    raw_dir = Path(root) / "MNIST" / "raw"
    # Tạo list records rỗng để tích lũy kết quả của từng file nguồn.
    records = []
    # MNIST.resources chứa các cặp (tên .gz, MD5 chuẩn); lặp qua 4 loại file ảnh/nhãn.
    for filename, expected_md5 in MNIST.resources:
        # archive là Path trỏ đến bản nén, VD raw/train-images-idx3-ubyte.gz.
        archive = raw_dir / filename
        # removesuffix trả tên không đuôi .gz; raw là Path của bản IDX giải nén.
        raw = raw_dir / filename.removesuffix(".gz")
        # check_integrity trả bool; False khi file thiếu hoặc MD5 nội dung không khớp.
        if not check_integrity(archive, expected_md5):
            # Ném ValueError nếu bản nén không xác nhận được tính toàn vẹn.
            raise ValueError(f"MNIST archive missing or checksum mismatch: {archive}")
        # open('rb') trả stream đọc bytes của file nén; with tự đóng sau khối.
        with archive.open("rb") as stream:
            # file_digest đọc stream, trả hash object; hexdigest -> chuỗi SHA256 bản nén.
            archive_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        # gzip.open('rb') trả stream bytes đã giải nén, không ghi lại dữ liệu lên ổ đĩa.
        with gzip.open(archive, "rb") as stream:
            # Băm nội dung GIẢI NÉN -> chuỗi decoded_sha256 64 ký tự.
            decoded_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        # Mở bản IDX hiện có để đọc bytes, không thay đổi file.
        with raw.open("rb") as stream:
            # Băm IDX đang dùng -> chuỗi raw_sha256 để so với nội dung gzip giải nén.
            raw_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        # So hai chuỗi; khác nhau nghĩa là bản IDX không trùng nội dung nguồn đã kiểm tra.
        if decoded_sha256 != raw_sha256:
            # Ném lỗi và dừng kiểm tra khi bản IDX không khớp archive.
            raise ValueError(f"raw IDX file differs from the verified archive: {raw}")
        # Bắt đầu append một bản ghi dict vào records; append trả None.
        records.append(
            # Bắt đầu dict metadata cho file nguồn vừa kiểm tra.
            {
                # Lưu tên file .gz dạng chuỗi, không lưu toàn bộ bytes file.
                "archive": filename,
                # Lưu chuỗi MD5 chuẩn để truy vết phép kiểm tra.
                "expected_md5": expected_md5,
                # Đánh dấu bool True vì kiểm tra MD5 ở trên đã thành công.
                "md5_verified": True,
                # Lưu chuỗi SHA256 của file nén.
                "archive_sha256": archive_sha256,
                # archive.stat() trả thông tin file; .st_size là số byte dung lượng dạng int.
                "archive_bytes": archive.stat().st_size,
                # raw.name lấy tên file IDX dạng chuỗi, không kèm các thư mục cha.
                "raw_file": raw.name,
                # Lưu chuỗi SHA256 của IDX đang được dùng.
                "raw_sha256": raw_sha256,
                # Đánh dấu True vì nội dung IDX và gzip giải nén đã khớp hash.
                "raw_matches_archive": True,
            # Kết thúc dict bản ghi của file nguồn.
            }
        # Kết thúc append; records dài thêm 1.
        )
    # Trả list bản ghi bốn nguồn sau khi kiểm tra đủ các file.
    return records


# Định nghĩa hàm tải/đọc MNIST và tạo ba tập; trả đối tượng MNISTData.
def load_mnist_splits(
    # Nhận đường dẫn root, seed=42, 500 val/lớp, download=False theo mặc định.
    root: str | Path, *, seed: int = 42, validation_per_class: int = 500, download: bool = False
# Kết thúc chữ ký; MNISTData là kiểu trả về, không phải Tensor batch.
) -> MNISTData:
    """Load official train/test, splitting validation only from official train."""
    # expanduser xử lý ~; resolve chuyển đường dẫn về Path tuyệt đối.
    root = Path(root).expanduser().resolve()
    # Tạo đường dẫn cache cũ processed/ để kiểm tra torchvision có ưu tiên đọc nó không.
    legacy = root / "MNIST" / "processed"
    # exists trả bool cho hai file .pt cũ; chỉ vào nhánh khi cả hai cùng có.
    if (legacy / MNIST.training_file).exists() and (legacy / MNIST.test_file).exists():
        # Dừng để tránh đọc cache .pt thay vì các file IDX đang xác minh nguồn.
        raise ValueError("legacy processed cache detected; use a raw IDX dataset directory")
    # Gọi mnist_transform() -> đối tượng Compose gồm 3 phép biến đổi, chưa đổi ảnh cụ thể.
    transform = mnist_transform()
    # Tạo Dataset MNIST train chính thức 60000 ảnh; .data là uint8 (60000,28,28).
    # Khi source_train[i] được gọi, mới áp transform và trả (Tensor (1,28,28), nhãn int).
    source_train = MNIST(root, train=True, transform=transform, download=download)
    # Tạo Dataset test chính thức 10000 ảnh; download chỉ cho phép tải khi được đặt True.
    source_test = MNIST(root, train=False, transform=transform, download=download)
    # Lặp hai cặp (Dataset, số ảnh chuẩn) để kiểm tra nguồn train và test.
    for dataset, expected_size in ((source_train, 60_000), (source_test, 10_000)):
        # Kiểm tra ảnh gốc có shape (N,28,28) và dtype uint8, trước khi transform khi lấy mẫu.
        if dataset.data.shape != (expected_size, 28, 28) or dataset.data.dtype != torch.uint8:
            # Dừng nếu dữ liệu ảnh không đúng schema MNIST dự kiến.
            raise ValueError("unexpected MNIST raw image shape or dtype")
        # Kiểm tra nhãn gốc là Tensor int64 shape (N,), cùng số mẫu với ảnh.
        if dataset.targets.shape != (expected_size,) or dataset.targets.dtype != torch.long:
            # Ném lỗi khi số nhãn hoặc kiểu nhãn không đúng.
            raise ValueError("unexpected MNIST label shape or dtype")
        # min/max -> scalar Tensor -> số Python, bảo đảm nhãn chỉ nằm từ 0 tới 9.
        if dataset.targets.min().item() < 0 or dataset.targets.max().item() > 9:
            # Dừng nếu nguồn có nhãn ngoài bài toán chữ số.
            raise ValueError("MNIST labels must be between 0 and 9")
    # audit_mnist_sources trả list 4 dict checksum; không train hoặc biến đổi ảnh.
    files = audit_mnist_sources(root)
    # Bắt đầu dictionary comprehension để giữ hash chỉ của dữ liệu train.
    training_hashes = {
        # Mỗi key là tên file IDX train, mỗi value là chuỗi SHA256 tương ứng.
        record["raw_file"]: record["raw_sha256"]
        # Duyệt records và giữ những tên bắt đầu bằng 'train-', loại hai nguồn test.
        for record in files if record["raw_file"].startswith("train-")
    # Kết thúc dict training_hashes, có hai mục: ảnh train và nhãn train.
    }
    # Tạo Path JSON chứa seed và số val/lớp trong tên; VD seed-42-val-500-per-class.json.
    split_path = root / "MNIST" / "splits" / f"seed-{seed}-val-{validation_per_class}-per-class.json"
    # Gọi đọc/tạo manifest; có file thì giữ chỉ số cũ, không xáo lại cách chia tập.
    manifest = load_or_create_split(
        # Truyền nhãn TRAIN chính thức, đường dẫn manifest và seed yêu cầu.
        source_train.targets, split_path, seed=seed,
        # Truyền số validation/lớp và hash nguồn train để xác nhận nguồn chưa đổi.
        validation_per_class=validation_per_class, source_sha256=training_hashes,
    # Nhận dict manifest có hai list train_indices và validation_indices.
    )
    # Tạo hộp MNISTData để trả ba Dataset và thông tin nguồn cùng nhau.
    return MNISTData(
        # Subset(...) trả Dataset tham chiếu nguồn với list 55000 chỉ số, không sao chép cả ảnh.
        train=Subset(source_train, manifest["train_indices"]),
        # Subset validation tham chiếu 5000 chỉ số khác trong cùng source_train.
        validation=Subset(source_train, manifest["validation_indices"]),
        # Giữ nguyên source_test làm test, không tách test từ 60000 ảnh train.
        test=source_test,
        # Lưu Path file chỉ số vào hộp dữ liệu.
        split_path=split_path,
        # Lưu dictionary manifest đã đọc/tạo vào hộp dữ liệu.
        manifest=manifest,
        # Lưu list các bản ghi kiểm tra nguồn vào hộp dữ liệu.
        source_files=files,
    # Kết thúc tạo và trả đối tượng MNISTData; chưa gom các ảnh thành batch.
    )


# Định nghĩa hàm tạo các loader; trả dict tên tập -> đối tượng DataLoader.
def make_mnist_loaders(
    # Nhận hộp data, batch_size int, seed int và num_workers mặc định 0.
    data: MNISTData, *, batch_size: int, seed: int, num_workers: int = 0
# Kết thúc chữ ký; kiểu kết quả là dictionary chứ không phải batch ảnh trực tiếp.
) -> dict[str, DataLoader]:
    """Shuffle training only, using an independent, seeded CPU generator."""
    # Kiểm tra batch_size>=1, hợp lệ trả None.
    _integer_at_least(batch_size, 1, "batch_size")
    # Kiểm tra seed>=0, hợp lệ trả None.
    _integer_at_least(seed, 0, "seed")
    # Kiểm tra num_workers>=0; 0 nghĩa là đọc mẫu trong tiến trình hiện tại.
    _integer_at_least(num_workers, 0, "num_workers")
    # Tạo dict rỗng, sẽ thêm ba key train, validation, test.
    loaders = {}
    # enumerate cung cấp offset=0,1,2 và từng cặp (name,dataset) tương ứng.
    for offset, (name, dataset) in enumerate(
        # Ba cặp dùng data.train, data.validation, data.test, không lấy ảnh mới từ nguồn khác.
        (("train", data.train), ("validation", data.validation), ("test", data.test))
    # Kết thúc biểu thức vòng lặp; thân chạy một lần cho mỗi tập.
    ):
        # Tạo RNG riêng và đặt seed+offset; trả torch.Generator, không phải G sinh ảnh.
        rng = torch.Generator(device="cpu").manual_seed(seed + offset)
        # Khởi tạo DataLoader rồi gán nó vào loaders[name]; chưa duyệt batch tại đây.
        loaders[name] = DataLoader(
            # Chọn Dataset, số mẫu/batch; shuffle chỉ True khi name=='train'.
            dataset, batch_size=batch_size, shuffle=(name == "train"),
            # Truyền RNG riêng để thứ tự đọc/seed iterator không tiêu hao RNG noise toàn cục.
            generator=rng,
            # Chọn worker CPU, không pin RAM, giữ batch cuối nhỏ hơn batch_size.
            num_workers=num_workers, pin_memory=False, drop_last=False,
        # Kết thúc khởi tạo loader; VD iter(loader) rồi next(...) mới trả (ảnh,nhãn) thành batch.
        )
    # Trả dict 3 loader; mỗi batch đầy có ảnh float32 (64,1,28,28), nhãn int64 (64,).
    return loaders
