"""Check CPU dependencies before implementing the conditional MNIST model.

The analytical derivative example checks the installed autograd backend. It does
not test a production WGAN-GP implementation or train on MNIST.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory


def check_environment() -> dict:
    import numpy as np
    import PIL
    from PIL import Image
    import pytest
    import torch
    import torchvision
    from torchvision import transforms
    from torchvision.ops import nms

    checks: list[dict] = []

    # Check that NumPy arrays and PyTorch CPU tensors interoperate.
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    tensor = torch.from_numpy(array)
    assert tensor.device.type == "cpu"
    torch.testing.assert_close(
        tensor @ tensor.T,
        torch.tensor([[5.0, 14.0], [14.0, 50.0]]),
    )
    np.testing.assert_array_equal(tensor.numpy(), array)
    checks.append({"name": "numpy_torch_cpu", "status": "passed"})

    # Exercise the image conversion and scaling APIs without downloading data.
    image = Image.fromarray(np.array([[0, 255], [127, 128]], dtype=np.uint8))
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
    )
    normalized = transform(image)
    assert normalized.shape == (1, 2, 2)
    assert normalized.dtype == torch.float32
    assert normalized[0, 0, 0].item() == -1.0
    assert normalized[0, 0, 1].item() == 1.0
    assert torch.isfinite(normalized).all().item()
    checks.append({"name": "image_conversion_and_scaling", "status": "passed"})

    # Exercise a native torchvision operator to detect binary incompatibility.
    boxes = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]]
    )
    kept = nms(boxes, torch.tensor([0.9, 0.8, 0.7]), iou_threshold=0.5)
    assert kept.tolist() == [0, 2]
    checks.append({"name": "torchvision_native_cpu_operator", "status": "passed"})

    # C_w(x) = w.x: input gradient is w, so ||gradient|| = 5,
    # penalty = (5 - 1)^2 = 16 and d(penalty)/dw = [4.8, 6.4].
    weights = torch.tensor([3.0, 4.0], dtype=torch.float32, requires_grad=True)
    inputs = torch.tensor(
        [[0.2, -0.3], [0.7, 0.5]], dtype=torch.float32, requires_grad=True
    )
    scores = (inputs * weights).sum(dim=1)
    (input_gradients,) = torch.autograd.grad(scores.sum(), inputs, create_graph=True)
    norms = input_gradients.norm(p=2, dim=1)
    penalty = (norms - 1.0).square().mean()
    (weight_gradients,) = torch.autograd.grad(penalty, weights)
    torch.testing.assert_close(norms, torch.tensor([5.0, 5.0]))
    torch.testing.assert_close(penalty, torch.tensor(16.0))
    torch.testing.assert_close(weight_gradients, torch.tensor([4.8, 6.4]))
    checks.append(
        {
            "name": "gradient_through_input_gradient_float32",
            "status": "passed",
            "gradient_norms": norms.detach().tolist(),
            "penalty": penalty.detach().item(),
            "weight_gradients": weight_gradients.detach().tolist(),
        }
    )

    # Save a plot to memory with Agg; no desktop GUI or persistent cache needed.
    with TemporaryDirectory(prefix="wgan-gp-mpl-") as cache_dir:
        os.environ.setdefault("MPLCONFIGDIR", cache_dir)
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(4, 3), dpi=100)
        figure.add_subplot().plot([0, 1], [0, 1])
        buffer = BytesIO()
        FigureCanvasAgg(figure).print_png(buffer)
        buffer.seek(0)
        with Image.open(buffer) as plot:
            assert plot.format == "PNG"
            assert plot.size == (400, 300)
            plot.verify()
        checks.append({"name": "headless_png_output", "status": "passed"})

    return {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "CPU environment smoke checks only. No MNIST download or training; "
            "no production WGAN-GP implementation validated."
        ),
        "environment": {
            "prefix": sys.prefix,
            "executable": sys.executable,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
                "pillow": PIL.__version__,
                "pytest": pytest.__version__,
            },
            "torch_cuda_build": torch.version.cuda,
            "torch_hip_build": torch.version.hip,
            "torch_cuda_available": torch.cuda.is_available(),
            "torch_cpu_threads": torch.get_num_threads(),
        },
        "checks": checks,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="New JSON report path; never overwritten.")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = args.report or project_root / "reports" / f"environment-check-{timestamp}.json"
    if report_path.exists():
        raise FileExistsError(f"Report already exists: {report_path}")
    report = check_environment()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for check in report["checks"]:
        print(f"PASS {check['name']}")
    print(f"Report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
