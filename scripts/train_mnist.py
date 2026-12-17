# CÁCH ĐỌC: mỗi dòng lệnh bên dưới có chú thích ngay trước nó về đầu vào/kết quả.
# B = số mẫu/batch; VD = ví dụ minh họa, không phải kết quả đo của lượt train.
# Shape (64,1,28,28) nghĩa là 64 ảnh, 1 kênh xám, cao 28 và rộng 28 pixel.
# None nghĩa là không có giá trị trả về hữu ích; hàm vẫn có thể sửa đối tượng/ghi file.
"""Run a bounded CPU training check; no downloads or validation/test updates."""

# Đây là điểm điều phối của chương trình. Đọc lần lượt main(), rồi xem:
# data.py (dữ liệu) -> models.py (G/C) -> training.py (vòng train)
# -> losses.py/gradient_penalty.py (mục tiêu học) -> checkpoint.py (lưu/tải).
# Chạy từ thư mục gốc dự án: python -B -m scripts.train_mnist
# File này khởi tạo lượt train MỚI; hiện chưa tự resume checkpoint cũ.
# Trì hoãn type hint; không khởi chạy main hoặc train tại dòng import này.
from __future__ import annotations

# Nạp argparse: cung cấp parser đọc các đối số gõ trong terminal.
import argparse
# Nạp csv: cung cấp DictWriter ghi từng dictionary metric thành một dòng bảng.
import csv
# Nạp datetime/timezone để tạo thời điểm UTC và tên lượt chạy có timestamp.
from datetime import datetime, timezone
# Nạp hashlib: tính SHA256 để nhận diện nội dung cấu hình/source/file chia tập.
import hashlib
# Nạp json: loads chuyển văn bản JSON thành dict, dump ghi dict thành JSON.
import json
# Nạp os: dùng os.environ để đặt thư mục cache matplotlib qua biến môi trường.
import os
# Nạp Path: tạo đối tượng đường dẫn, ghép đường dẫn bằng /, đọc/ghi file.
from pathlib import Path
# Nạp random: đặt seed RNG chuẩn của Python, khác RNG NumPy/PyTorch.
import random

# Nạp NumPy dưới tên np: kiểm tra số hữu hạn và so số gần bằng nhau.
import numpy as np
# Nạp PyTorch: tạo mạng, Adam, Tensor, noise và các kiểm tra đầu ra.
import torch
# Nạp torchvision để báo phiên bản thư viện; dòng import này không tải MNIST.
import torchvision

# Import hai hàm lưu/nạp checkpoint của dự án, chưa đọc hoặc ghi file .pt.
from wgan_gp.checkpoint import load_checkpoint, save_checkpoint
# Import hàm đọc ba Dataset và hàm tạo ba loader, chưa lấy ảnh thực tế ở đây.
from wgan_gp.data import load_mnist_splits, make_mnist_loaders
# Import hàm tạo tuple (G,C) từ dictionary cấu hình kiến trúc.
from wgan_gp.models import build_models
# Import hàm train_steps thực hiện các cập nhật; chưa gọi nó tại lúc import.
from wgan_gp.training import train_steps


# Định nghĩa helper: Path -> chuỗi SHA256 64 ký tự; chưa đọc file khi chỉ định nghĩa.
def _sha256(path: Path) -> str:
    # open('rb') trả stream đọc bytes; with tự đóng stream sau khi ra khỏi khối.
    with path.open("rb") as stream:
        # file_digest đọc bytes -> hash object; hexdigest trả chuỗi hex SHA256 cho caller.
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Định nghĩa helper ghi một dictionary ra JSON, trả None khi ghi thành công.
def _write_json(path: Path, value: dict) -> None:
    # open('x') tạo file text mới; trả stream và báo lỗi nếu tên file đã tồn tại.
    with path.open("x", encoding="utf-8") as stream:
        # dump ghi value vào stream, trả None; indent làm dễ đọc, allow_nan=False từ chối NaN/Inf.
        json.dump(value, stream, indent=2, allow_nan=False)
        # Ghi một ký tự xuống dòng; write trả int 1 nhưng kết quả không được dùng.
        stream.write("\n")


# Định nghĩa helper sinh ảnh để xem: nhận G, noise, nhãn và trả Tensor ảnh ở CPU.
def _generate(generator, noise, labels):
    # generator.training là bool; lưu trạng thái cũ, VD True nếu đang ở chế độ train.
    previous_mode = generator.training
    # eval() đặt training=False, trả chính G; riêng eval không tắt ghi đồ thị đạo hàm.
    generator.eval()
    # Bắt đầu try để luôn trả G về chế độ cũ trong finally.
    try:
        # no_grad tạo ngữ cảnh tắt ghi đồ thị cho phép sinh ảnh trong khối này.
        with torch.no_grad():
            # G(noise,labels) -> ảnh; detach bỏ graph, cpu đưa về CPU; VD trả float Tensor (50,1,28,28).
            return generator(noise, labels).detach().cpu()
    # Khối finally chạy trước khi hoàn tất return, hoặc trước khi lỗi được truyền ra ngoài.
    finally:
        # train(previous_mode) khôi phục bool chế độ, trả chính G; không làm thêm bước huấn luyện.
        generator.train(previous_mode)


# Định nghĩa helper vẽ bảng PNG: nhận ảnh, nhãn, đường dẫn và số bước; trả None.
def _sample_grid(images, labels, path: Path, step: int) -> None:
    # Nạp lớp FigureCanvasAgg để render PNG không cần màn hình/GUI.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    # Nạp lớp Figure để tạo đối tượng khung hình, chưa có ảnh cụ thể.
    from matplotlib.figure import Figure

    # len(images)=số ảnh; chia nguyên cho 10 -> số hàng int, VD 50//10=5.
    rows = len(images) // 10
    # Figure(...) trả đối tượng Figure cỡ 10 x 5.6 inch khi rows=5; dpi=110 xác định độ phân giải.
    figure = Figure(figsize=(10, rows + 0.6), dpi=110)
    # subplots trả NumPy ndarray shape (5,10) chứa đối tượng Axes; mỗi Axes là một ô vẽ.
    axes = figure.subplots(rows, 10, squeeze=False)
    # axes.flat duyệt 50 Axes; enumerate cung cấp index=0..49 và đối tượng axis tương ứng.
    for index, axis in enumerate(axes.flat):
        # images[index,0] -> Tensor (28,28); đổi [-1,1] sang [0,1], numpy -> ndarray; imshow trả AxesImage.
        axis.imshow(((images[index, 0] + 1) / 2).numpy(), cmap="gray", vmin=0, vmax=1)
        # Ẩn trục/ticks của ô ảnh, trả None; không xóa dữ liệu pixel.
        axis.set_axis_off()
        # Chỉ 10 ô hàng đầu nhận tiêu đề nhãn, không lặp lại tiêu đề ở 4 hàng sau.
        if index < 10:
            # labels[index].item() lấy int yêu cầu, VD 7; set_title đặt chữ và trả đối tượng Text.
            axis.set_title(f"requested y = {labels[index].item()}", fontsize=8)
    # suptitle đặt tiêu đề chung có số cập nhật G, trả Text; chưa ghi PNG.
    figure.suptitle(f"Generated samples | G updates = {step} | fixed noise")
    # tight_layout điều chỉnh khoảng cách các ô để bớt chồng nhau, trả None.
    figure.tight_layout()
    # Tạo canvas gắn Figure rồi print_png ghi file path, trả None; không hiện cửa sổ.
    FigureCanvasAgg(figure).print_png(str(path))


# Định nghĩa hàm vẽ đường cong từ list history; kết quả là file PNG, trả None.
def _training_curves(history: list[dict], path: Path, n_critic: int) -> None:
    # Import lớp canvas Agg ngay lúc hàm được gọi, phục vụ render không GUI.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    # Import lớp Figure để dựng khung biểu đồ riêng với bảng ảnh.
    from matplotlib.figure import Figure

    # Tạo Figure cỡ 10x7 inch, dpi=120; biến figure giữ đối tượng chứ không phải mảng pixel.
    figure = Figure(figsize=(10, 7), dpi=120)
    # subplots(2,2) trả ndarray (2,2) chứa 4 Axes cho 4 nhóm metric.
    axes = figure.subplots(2, 2)
    # List comprehension lấy một int generator_step mỗi hàng log; VD steps=[1,2,3,...].
    steps = [row["generator_step"] for row in history]
    # Bắt đầu tuple cấu hình các ô biểu đồ, không tính hoặc sửa metric.
    panels = (
        # Ô trên trái: hai khóa critic_loss/generator_loss và chuỗi tiêu đề, gói thành tuple.
        (axes[0, 0], ("critic_loss", "generator_loss"), "Training objectives"),
        # Ô trên phải: một khóa score_gap; dấu phẩy tạo tuple một phần tử ('score_gap',).
        (axes[0, 1], ("score_gap",), "Critic score gap (not an exact distance)"),
        # Ô dưới trái: khóa gradient_penalty, là GP chưa nhân lambda.
        (axes[1, 0], ("gradient_penalty",), "Unweighted gradient penalty"),
        # Ô dưới phải: hai norm gradient theo TRỌNG SỐ, không phải norm pixel trong GP.
        (axes[1, 1], ("critic_parameter_grad_norm", "generator_parameter_grad_norm"), "Parameter gradient norms"),
    # Đóng tuple panels gồm 4 tuple (Axes, các khóa, tiêu đề).
    )
    # Giải nén từng cấu hình vào axis, keys, title để vẽ lần lượt 4 ô.
    for axis, keys, title in panels:
        # Lặp từng tên metric trong tuple keys của ô hiện tại.
        for key in keys:
            # Lấy list giá trị metric rồi plot theo steps; trả list đối tượng Line2D, đồng thời thêm đường vào Axes.
            axis.plot(steps, [row[key] for row in history], label=key, linewidth=1)
        # Đặt title/xlabel cho ô hiện tại; set trả list kết quả các thuộc tính được đặt.
        axis.set(title=title, xlabel="Generator updates")
        # Bật lưới mờ với alpha=0.25, trả None.
        axis.grid(alpha=0.25)
        # legend tạo chú giải từ label của các đường và trả đối tượng Legend.
        axis.legend(fontsize=7)
    # Tiêu đề chung nhắc metric C là mean trên n_critic lượt mỗi chu kỳ; trả Text.
    figure.suptitle(f"Critic metrics: mean over {n_critic} updates per cycle")
    # Căn khoảng cách các ô biểu đồ; trả None.
    figure.tight_layout()
    # Render Figure ra PNG tại path, trả None; không thay đổi trọng số hoặc metric.
    FigureCanvasAgg(figure).print_png(str(path))


# Định nghĩa main: nơi thực sự điều phối một lượt train; kết thúc thường trả None.
def main() -> None:
    # __file__ là đường dẫn script; resolve -> tuyệt đối; parents[1] -> gốc Virtual_lab, kiểu Path.
    root = Path(__file__).resolve().parents[1]
    # ArgumentParser(...) trả đối tượng parser; __doc__ là chuỗi mô tả đầu file.
    parser = argparse.ArgumentParser(description=__doc__)
    # Đăng ký --config kiểu Path, có mặc định root/configs/mnist_wgan_gp.json; trả Action parser không dùng lại.
    parser.add_argument("--config", type=Path, default=root / "configs" / "mnist_wgan_gp.json")
    # Đăng ký --run-dir kiểu Path; không truyền thì args.run_dir=None.
    parser.add_argument("--run-dir", type=Path, help="New directory; existing outputs are refused.")
    # Đăng ký --report kiểu Path; không truyền thì args.report=None.
    parser.add_argument("--report", type=Path, help="New JSON report path.")
    # parse_args() đọc terminal -> Namespace, VD args.config là Path, args.run_dir là None.
    args = parser.parse_args()
    # now UTC -> datetime; strftime -> chuỗi như '20261208T040000000000Z', chỉ là VD tên.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    # read_text -> chuỗi JSON; loads -> dict config; VD config['training']['batch_size']=64.
    config = json.loads(args.config.read_text(encoding="utf-8"))
    # Lấy 'runs' từ dict -> Path; expanduser xử lý ~ nếu có; chưa tạo thư mục.
    configured_runs = Path(config["paths"]["runs_dir"]).expanduser()
    # is_absolute() trả bool; nếu đường dẫn tương đối thì vào nhánh ghép root.
    if not configured_runs.is_absolute():
        # Dấu / ghép hai Path -> đường dẫn tuyệt đối thư mục runs, chưa ghi ổ đĩa.
        configured_runs = root / configured_runs
    # Chọn args.run_dir khi có, nếu không tạo tên theo timestamp; resolve -> Path tuyệt đối.
    run_dir = (args.run_dir or configured_runs / f"mnist-{timestamp}").resolve()
    # Tương tự tạo Path report JSON mới trong reports/ hoặc dùng --report.
    report_path = (args.report or root / "reports" / f"mnist-training-{timestamp}.json").resolve()
    # exists() trả bool; True nếu thư mục run hoặc file báo cáo đã có trên ổ đĩa.
    if run_dir.exists() or report_path.exists():
        # Ném FileExistsError để giữ kết quả cũ; bước này chưa tạo mạng hoặc train.
        raise FileExistsError("run directory and report must be new; nothing was overwritten")
    # Kiểm tra hai chuỗi cấu hình; runner hiện chỉ hỗ trợ 'cpu' và 'float32'.
    if config["device"] != "cpu" or config["dtype"] != "float32":
        # Ném ValueError nếu cấu hình thiết bị/kiểu số nằm ngoài runner đã triển khai.
        raise ValueError("this first training runner supports CPU float32 only")
    # Kiểm tra số lớp 10 và image_shape list [1,28,28]; không nhận FC ở runner này.
    if config["model"]["num_classes"] != 10 or config["model"]["image_shape"] != [1, 28, 28]:
        # Dừng nếu cấu hình không phải bài toán ảnh MNIST đang hỗ trợ.
        raise ValueError("this runner expects the MNIST configuration")
    # Lặp một tên khóa cpu_threads; dấu phẩy làm ('cpu_threads',) thành tuple.
    for key in ("cpu_threads",):
        # type(... ) is int loại bool; yêu cầu số luồng là số nguyên dương.
        if type(config[key]) is not int or config[key] < 1:
            # Ném ValueError với tên khóa cấu hình sai.
            raise ValueError(f"{key} must be a positive integer")
    # Lặp hai tên khóa logging để kiểm tra tần suất lưu ảnh và số ảnh mỗi nhãn.
    for key in ("sample_every_generator_steps", "samples_per_class"):
        # Kiểm tra giá trị từng khóa là int>0, không nhận True hay số âm/0.
        if type(config["logging"][key]) is not int or config["logging"][key] < 1:
            # Dừng nếu cấu hình vẽ không hợp lệ, tránh chia dư cho 0 trong callback.
            raise ValueError(f"logging.{key} must be a positive integer")
    # Đặt số luồng tính toán nội bộ của PyTorch, trả None; không phải số worker DataLoader.
    torch.set_num_threads(config["cpu_threads"])
    # Bật yêu cầu thuật toán xác định; trả None, có thể báo lỗi nếu gặp toán tử không hỗ trợ.
    torch.use_deterministic_algorithms(True)
    # Đặt mặc định Tensor số thực thành float32, trả None; Tensor nhãn vẫn được tạo int64 riêng.
    torch.set_default_dtype(torch.float32)
    # Đặt seed cho random Python, trả None; không tạo batch noise.
    random.seed(config["seed"])
    # Đặt seed cho RNG NumPy, trả None; không sửa dữ liệu ảnh nguồn.
    np.random.seed(config["seed"])
    # Đặt seed PyTorch và trả đối tượng torch.Generator mặc định; kết quả trả về không dùng ở dòng này.
    torch.manual_seed(config["seed"])
    # Lấy đường dẫn data từ config rồi đổi thành Path, xử lý ~; chưa đọc MNIST.
    data_root = Path(config["paths"]["data_dir"]).expanduser()
    # Kiểm tra data_root có phải đường dẫn tuyệt đối, trả bool.
    if not data_root.is_absolute():
        # Nếu tương đối, ghép với gốc dự án để luôn đọc cùng thư mục data.
        data_root = root / data_root
    # Bắt đầu gọi loader dữ liệu dự án; sẽ trả hộp MNISTData, không phải batch Tensor.
    data = load_mnist_splits(
        # Truyền Path dữ liệu và seed int, VD 42.
        data_root, seed=config["seed"],
        # Truyền 500 validation/lớp; download=False yêu cầu MNIST đã tải, không tự tải ở runner train.
        validation_per_class=config["data"]["validation_per_class"], download=False,
    # Kết thúc lời gọi: data.train dài 55000, data.validation 5000, data.test 10000 ở cấu hình hiện tại.
    )
    # Bắt đầu tạo dict 3 DataLoader từ hộp data.
    loader = make_mnist_loaders(
        # Truyền data, batch_size=64 và seed dùng xáo trộn thứ tự train.
        data, batch_size=config["training"]["batch_size"], seed=config["seed"],
        # Truyền num_workers=0: đọc dữ liệu ở tiến trình hiện tại.
        num_workers=config["data"]["num_workers"],
    # Hàm trả dict, ['train'] lấy ra một DataLoader; next(iter(loader)) mới trả ảnh/nhãn.
    )["train"]
    # **config['model'] mở dict thành keyword arguments; hàm trả tuple được giải nén thành hai mạng G/C mới.
    generator, critic = build_models(**config["model"])
    # training giữ dict cấu hình optimizer/số bước, không phải cờ bool hay lịch sử train.
    training = config["training"]
    # Bắt đầu tạo đối tượng Adam dành riêng cho G; chưa cập nhật trọng số.
    optimizer_g = torch.optim.Adam(
        # parameters() cung cấp W/b của G; lr=0.0001; tuple([0.0,0.9]) -> (0.0,0.9) cho betas.
        generator.parameters(), lr=training["learning_rate"], betas=tuple(training["adam_betas"])
    # Hoàn tất constructor: optimizer_g là đối tượng Adam giữ tham chiếu tham số G.
    )
    # Tạo một đối tượng Adam KHÁC dành cho C, có bộ nhớ gradient riêng.
    optimizer_c = torch.optim.Adam(
        # Truyền W/b của C và cùng lr/betas; không đưa tham số G vào Adam này.
        critic.parameters(), lr=training["learning_rate"], betas=tuple(training["adam_betas"])
    # Hoàn tất constructor: optimizer_c là Adam, không phải một số loss.
    )
    # List comprehension tạo bản sao các Tensor W/b ban đầu của G; detach().clone() không giữ graph.
    initial_g = [parameter.detach().clone() for parameter in generator.parameters()]
    # Tương tự lưu list bản sao tham số C, dùng so sánh cuối lượt chứ không dùng cập nhật mạng.
    initial_c = [parameter.detach().clone() for parameter in critic.parameters()]
    # Tạo RNG CPU riêng với seed=43 khi seed train=42; preview_rng là torch.Generator, không phải G.
    preview_rng = torch.Generator().manual_seed(config["seed"] + 1)
    # rows lấy int samples_per_class từ config, hiện là 5, không phải số lớp.
    rows = config["logging"]["samples_per_class"]
    # randn -> (5,100); repeat_interleave(10,dim=0) -> (50,100), mỗi z lặp 10 hàng liên tiếp.
    fixed_noise = torch.randn(rows, generator.noise_dim, generator=preview_rng).repeat_interleave(10, dim=0)
    # arange(10) -> int64 [0..9]; repeat(5) -> labels (50,) gồm dãy 0..9 lặp 5 lần.
    fixed_labels = torch.arange(10).repeat(rows)
    # mkdir tạo run_dir mới cùng thư mục cha nếu thiếu, trả None; đã có run_dir thì báo lỗi.
    run_dir.mkdir(parents=True, exist_ok=False)
    # Tạo thư mục cha chứa báo cáo nếu thiếu; exist_ok=True cho phép thư mục đã có, trả None.
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # Gán chuỗi Path cache vào dictionary os.environ; đặt biến môi trường trước khi import matplotlib.
    os.environ["MPLCONFIGDIR"] = str(run_dir / "matplotlib-cache")
    # Nạp matplotlib sau khi đã chọn thư mục cache có quyền ghi.
    import matplotlib

    # Chọn backend Agg không cần màn hình; matplotlib.use(...) trả None.
    matplotlib.use("Agg")
    # Helper ghi config.json vào run_dir, trả None; nội dung là cấu hình thực tế của lượt này.
    _write_json(run_dir / "config.json", config)
    # _generate trả Tensor ảnh CPU (50,1,28,28) của G chưa train, với cùng bộ đầu vào theo dõi.
    initial_images = _generate(generator, fixed_noise, fixed_labels)
    # Helper ghi bảng ảnh bước 0 ra PNG, trả None; chưa làm bước Adam nào.
    _sample_grid(initial_images, fixed_labels, run_dir / "samples-step-0000.png", 0)

    # Ghép Path run_dir/'metrics.csv'; đây chỉ là đường dẫn, chưa tạo CSV.
    history_path = run_dir / "metrics.csv"
    # sample_interval là int 25 hiện tại: lưu ảnh/log mỗi 25 cập nhật G.
    sample_interval = config["logging"]["sample_every_generator_steps"]
    # open tạo file CSV text mới -> stream; newline='' để csv quản lý ký tự xuống dòng.
    with history_path.open("x", encoding="utf-8", newline="") as stream:
        # writer ban đầu là None vì chưa biết tên cột tới khi nhận hàng metric đầu tiên.
        writer = None

        # Định nghĩa callback lồng trong main; nhận dict row từ train_steps, trả None.
        def on_cycle(row: dict) -> None:
            # nonlocal dùng lại biến writer của main, không tạo biến writer cục bộ mới.
            nonlocal writer
            # Nếu writer chưa được tạo, tạo nó và ghi header đúng một lần.
            if writer is None:
                # list(row) lấy list các khóa dict; DictWriter trả đối tượng writer gắn với stream.
                writer = csv.DictWriter(stream, fieldnames=list(row))
                # writeheader ghi một dòng tên cột; trả số ký tự của dòng ghi, nhưng caller không dùng số đó.
                writer.writeheader()
            # writerow ghi các giá trị theo thứ tự fieldnames; trả số ký tự ghi, không trả dict mới.
            writer.writerow(row)
            # flush đẩy đệm Python ra stream/file, trả None; không tương đương cam kết fsync chống mất điện.
            stream.flush()
            # Lấy int số cập nhật G vừa hoàn thành từ row.
            step = row["generator_step"]
            # Chỉ in ở bước 1 hoặc bội số interval; VD 25%25=0 nên được in.
            if step == 1 or step % sample_interval == 0:
                # Bắt đầu print nhiều dòng; print trả None và hiển thị text trên terminal.
                print(
                    # f-string tạo phần đầu, format :.4f làm tròn loss C còn 4 chữ số sau dấu thập phân.
                    f"G={step} C={row['critic_steps']} L_C={row['critic_loss']:.4f} "
                    # f-string nối phần G/GP; flush=True yêu cầu đẩy output terminal ngay.
                    f"L_G={row['generator_loss']:.4f} GP={row['gradient_penalty']:.4f}", flush=True
                # Kết thúc print; không ghi một Tensor hay PNG nào từ chính lệnh print này.
                )
            # Kiểm tra đến mốc lưu ảnh; khác nhánh in đầu tiên ở chỗ không đặc cách step=1.
            if step % sample_interval == 0:
                # Sinh Tensor 50 ảnh từ G hiện tại với cùng fixed_noise/fixed_labels để so giữa các mốc.
                images = _generate(generator, fixed_noise, fixed_labels)
                # Ghi PNG; :04d điền ít nhất 4 chữ số, VD bước 25 -> 'samples-step-0025.png'; trả None.
                _sample_grid(images, fixed_labels, run_dir / f"samples-step-{step:04d}.png", step)

        # Gọi vòng train thật: cập nhật nhiều bước C/G rồi trả dict kết quả.
        result = train_steps(
            # Truyền hai mạng, loader TRAIN và hai optimizer; không truyền batch validation/test.
            generator, critic, loader, optimizer_g, optimizer_c,
            # Truyền n_critic=5 và hệ số GP=10 từ config.
            n_critic=training["n_critic"], gp_weight=training["gradient_penalty_weight"],
            # Truyền số cập nhật G tối đa và ngân sách giây; không diễn giải chúng thành số epoch.
            max_generator_steps=training["max_generator_steps"], max_train_seconds=training["max_train_seconds"],
            # Truyền đối tượng hàm on_cycle, không gọi on_cycle ngay tại dòng này.
            on_cycle=on_cycle,
        # Sau khi train_steps chạy xong, result là dict history/counters/time/stop_reason; rời with đóng CSV.
        )
    # pop trả list history đồng thời XÓA key 'history' khỏi result, tránh nhét cả lịch sử vào counters.
    history = result.pop("history")
    # Lấy int số cập nhật G thực tế; có thể ít hơn max nếu đã hết thời gian.
    final_step = result["generator_updates"]
    # Sinh Tensor ảnh cuối (50,1,28,28), vẫn cùng bộ noise để so trực tiếp với bước 0.
    final_images = _generate(generator, fixed_noise, fixed_labels)
    # Tạo Path PNG cuối theo số bước thực tế; chưa ghi file ở dòng này.
    final_preview = run_dir / f"samples-step-{final_step:04d}.png"
    # exists trả bool; nếu callback đã lưu đúng mốc cuối thì không ghi lại.
    if not final_preview.exists():
        # Ghi PNG cuối nếu chưa có, VD dừng vì thời gian ở một bước không chia hết interval.
        _sample_grid(final_images, fixed_labels, final_preview, final_step)
    # Tạo Path cho biểu đồ các metric toàn lượt train.
    curves_path = run_dir / "training-curves.png"
    # Helper đọc list history rồi ghi 4 ô biểu đồ PNG; trả None, không train thêm.
    _training_curves(history, curves_path, training["n_critic"])
    # _sha256 đọc file chỉ số chia tập và trả chuỗi hash 64 ký tự để ghi vào checkpoint/báo cáo.
    split_hash = _sha256(data.split_path)
    # Tạo Path run_dir/'checkpoint.pt', chưa ghi .pt ở dòng này.
    checkpoint_path = run_dir / "checkpoint.pt"
    # Gọi helper lưu mạng, Adam và metadata; không chọn checkpoint tốt nhất bằng validation.
    save_checkpoint(
        # Truyền Path đích và hai đối tượng mạng đã train xong.
        checkpoint_path, generator=generator, critic=critic,
        # Truyền hai Adam, config dict và counters=result đã bỏ history.
        optimizer_g=optimizer_g, optimizer_c=optimizer_c, config=config, counters=result,
        # Truyền bộ noise/nhãn cố định và hash file chia tập.
        fixed_noise=fixed_noise, fixed_labels=fixed_labels, split_sha256=split_hash,
        # loader.generator.get_state() trả Tensor uint8 trạng thái RNG dùng thứ tự đọc batch.
        loader_rng_state=loader.generator.get_state(),
    # Kết thúc save_checkpoint; trả None, file .pt đã được ghi.
    )
    # Dựng hai mạng mới để kiểm tra file .pt; chúng ban đầu có trọng số khởi tạo khác mạng đã train.
    restored_g, restored_c = build_models(**config["model"])
    # Tạo Adam gắn với restored_g; betas chưa truyền nên dùng mặc định tới khi load_state_dict nạp lại.
    restored_og = torch.optim.Adam(restored_g.parameters(), lr=training["learning_rate"])
    # Tạo Adam gắn với restored_c; trạng thái của Adam này cũng sẽ bị thay bằng dữ liệu checkpoint.
    restored_oc = torch.optim.Adam(restored_c.parameters(), lr=training["learning_rate"])
    # Gọi hàm nạp checkpoint vào các mạng/Adam kiểm tra, đồng thời lấy dict metadata.
    restored = load_checkpoint(
        # Chọn file vừa lưu và hai mạng ĐÍCH để nhận W/b.
        checkpoint_path, generator=restored_g, critic=restored_c,
        # Truyền optimizer đích đang gắn với chính tham số hai mạng đích.
        optimizer_g=restored_og, optimizer_c=restored_oc,
    # Kết thúc load_checkpoint; restored là dict, còn restored_g/c đã được thay W/b đúng file.
    )
    # So ảnh từ G tải lại với ảnh cuối; assert_close trả None nếu trùng, ném AssertionError nếu sai.
    torch.testing.assert_close(_generate(restored_g, fixed_noise, fixed_labels), final_images, rtol=0, atol=0)
    # Tắt ghi đồ thị vì chỉ kiểm tra đầu ra C, không cần cập nhật trọng số.
    with torch.no_grad():
        # C cũ/mới chấm cùng ảnh và nhãn -> hai Tensor (50,); kiểm tra trùng chính xác với rtol=atol=0.
        torch.testing.assert_close(restored_c(final_images, fixed_labels), critic(final_images, fixed_labels), rtol=0, atol=0)
    # assert kiểm tra chuỗi hash dữ liệu đã lưu; sai thì ném AssertionError.
    assert restored["split_sha256"] == split_hash
    # assert so hai dictionary counters; đúng thì tiếp tục, không trả một giá trị.
    assert restored["counters"] == result
    # Tạo dict changes rỗng để lưu norm thay đổi trọng số của G và C.
    changes = {}
    # Lặp hai bộ (tên mạng,list bản sao ban đầu,mạng hiện tại); giải nén vào name,before,model.
    for name, before, model in (("generator", initial_g, generator), ("critic", initial_c, critic)):
        # Bắt đầu tính norm L2 của toàn bộ chênh lệch W/b; stack sẽ ghép các norm scalar.
        norm = torch.linalg.vector_norm(torch.stack([
            # previous-current.detach() -> Tensor độ thay đổi mỗi tham số; vector_norm -> scalar Tensor.
            torch.linalg.vector_norm(previous - current.detach())
            # zip ghép bản sao và tham số theo thứ tự; strict=True kiểm tra hai dãy dài bằng nhau.
            for previous, current in zip(before, model.parameters(), strict=True)
        # Đóng list, stack -> vector norm từng tham số; norm tổng -> scalar; item -> float Python.
        ])).item()
        # np.isfinite trả bool kiểm tra norm hữu hạn; >0 xác nhận mạng có đổi, không chứng minh ảnh tốt.
        assert np.isfinite(norm) and norm > 0
        # Thêm key như 'generator_parameter_change_l2' với giá trị float vào changes.
        changes[name + "_parameter_change_l2"] = norm
    # assert xác nhận tổng số bước C đúng n_critic lần tổng số bước G.
    assert result["critic_updates"] == training["n_critic"] * result["generator_updates"]
    # Lặp từng dictionary row trong history để kiểm tra log sau train.
    for row in history:
        # row.values() là các số; np.isfinite từng số rồi all -> bool; assert loại log chứa NaN/Inf.
        assert all(np.isfinite(value) for value in row.values())
        # np.isclose trả bool với sai số cho phép; kiểm tra loss C = -gap + lambda*GP trên từng chu kỳ.
        assert np.isclose(row["critic_loss"], -row["score_gap"] + row["weighted_gradient_penalty"], atol=1e-5)
    # Bắt đầu tuple tên file source cần ghi hash để truy vết thí nghiệm.
    source_names = (
        # Ba chuỗi đầu là module mô hình, loss và GP; không import/chạy lại chúng ở dòng này.
        "wgan_gp/models.py", "wgan_gp/losses.py", "wgan_gp/gradient_penalty.py",
        # Bốn chuỗi tiếp là dữ liệu, train, checkpoint và script điều phối.
        "wgan_gp/data.py", "wgan_gp/training.py", "wgan_gp/checkpoint.py", "scripts/train_mnist.py",
    # Kết thúc tuple source_names gồm 7 đường dẫn tương đối.
    )
    # Tạo dict report cuối; các dòng sau gom dữ liệu có sẵn, không đánh giá chất lượng ảnh tự động.
    report = {
        # Lưu status 'passed' của kiểm tra kỹ thuật và timestamp ISO UTC dạng chuỗi.
        "status": "passed", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        # Lưu chuỗi phạm vi: kiểm tra tích hợp train, không phải kết quả đúng nhãn/đa dạng.
        "scope": "Bounded CPU training integration check, not a digit-quality or conditional-accuracy evaluation.",
        # Lưu đường dẫn run dạng str, config dict và SHA256 nội dung JSON cấu hình.
        "run_dir": str(run_dir), "config": config, "config_sha256": _sha256(args.config),
        # Tạo dict chuỗi phiên bản torch/torchvision/numpy/matplotlib để tái lập môi trường.
        "versions": {"torch": str(torch.__version__), "torchvision": torchvision.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        # Tạo dict runtime: CPU, float32, số luồng int và cờ deterministic bool từ torch.
        "runtime": {"device": "cpu", "dtype": "float32", "cpu_threads": torch.get_num_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
        # Bắt đầu dict dữ liệu: len(data.train)=55000; hai bool False ghi chưa đánh giá validation/test.
        "data": {"train_size": len(data.train), "validation_used": False, "test_used": False,
                 # Thêm Path chia tập dạng str, hash và list checksum nguồn; kết thúc dict dữ liệu.
                 "split_path": str(data.split_path), "split_sha256": split_hash, "source_files": data.source_files},
        # Dict comprehension: mỗi tên source -> chuỗi SHA256 của root/name, đọc file chứ không chạy lại code.
        "source_sha256": {name: _sha256(root / name) for name in source_names},
        # Lưu counters result và hai dict metric chu kỳ đầu/cuối từ history[0]/history[-1].
        "training": result, "first_cycle": history[0], "last_cycle": history[-1],
        # Bắt đầu dict các kiểm tra đã qua: số log hữu hạn và đúng tỷ lệ C:G.
        "checks": {"all_logged_values_finite": True, "critic_to_generator_ratio_correct": True,
                   # Ghi hai bool cho đẳng thức loss và đầu ra G tải lại trùng khớp.
                   "critic_loss_identity_checked": True, "checkpoint_generator_output_exact": True,
                   # Thêm bool đầu ra C trùng và mở **changes để ghi norm thay đổi hai mạng.
                   "checkpoint_critic_output_exact": True, **changes},
        # Bắt đầu dict artifacts: chuỗi đường dẫn CSV và checkpoint, không lưu lại nội dung file vào JSON.
        "artifacts": {"metrics": str(history_path), "checkpoint": str(checkpoint_path),
                      # Ghi chuỗi đường dẫn PNG ảnh trước train.
                      "initial_samples": str(run_dir / "samples-step-0000.png"),
                      # Ghi đường dẫn ảnh cuối/biểu đồ rồi đóng dict artifacts.
                      "final_samples": str(final_preview), "curves": str(curves_path)},
        # Bắt đầu list chuỗi limitations giải thích phạm vi và điều chưa kiểm tra.
        "limitations": [
            # Chuỗi mô tả 100 bước là ghi chú cũ của cấu hình ban đầu, không điều khiển số bước thực tế.
            "100 G updates by default; no claim of convergence, readable digits, label fidelity or diversity.",
            # Chuỗi nhắc gap không phải khoảng cách Wasserstein chính xác và loss không buộc về 0.
            "Critic gap is not an exact Wasserstein distance; losses need not decrease monotonically or approach zero.",
            # Chuỗi giới hạn tái lập theo môi trường, không cam kết trùng bit giữa mọi máy/phiên bản.
            "Reproducibility is targeted on this CPU environment; cross-version/hardware bitwise equality is not guaranteed.",
            # Lấy chuỗi resume_semantics từ checkpoint: chưa hỗ trợ tiếp tục chính xác giữa epoch.
            restored["resume_semantics"],
        # Kết thúc list giới hạn, mỗi mục là str Python.
        ],
    # Kết thúc dict report; vẫn đang ở bộ nhớ, chưa ghi JSON tới khi gọi helper.
    }
    # Ghi report JSON mới, trả None; lỗi ghi file sẽ ngăn dòng thông báo PASS phía sau.
    _write_json(report_path, report)
    # print trả None; hiện đường dẫn báo cáo trên terminal và đẩy output ngay bằng flush=True.
    print(f"PASS training and checkpoint checks; report: {report_path}", flush=True)


# __name__=='__main__' chỉ True khi chạy script/module trực tiếp, False khi chỉ import các hàm.
if __name__ == "__main__":
    # Gọi main() để bắt đầu toàn bộ quy trình; thành công trả None sau khi lưu báo cáo.
    main()
