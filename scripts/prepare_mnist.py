"""Prepare and audit MNIST; never train models or overwrite a report directory."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torchvision
from torchvision.datasets import MNIST

from wgan_gp.data import MNISTData, load_mnist_splits, load_or_create_split, make_mnist_loaders


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _preview_training_samples(data: MNISTData, path: Path) -> list[dict]:
    """Plot two transformed training samples per digit and record source IDs."""
    with TemporaryDirectory(prefix="mnist-preview-mpl-") as cache_dir:
        os.environ.setdefault("MPLCONFIGDIR", cache_dir)
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(10, 3), dpi=120)
        axes = figure.subplots(2, 10)
        train_targets = data.train.dataset.targets[data.train.indices]
        selected = []
        for label in range(10):
            positions = torch.where(train_targets == label)[0][:2].tolist()
            if len(positions) != 2:
                raise ValueError(f"not enough training samples for preview label {label}")
            for row, position in enumerate(positions):
                image, observed_label = data.train[position]
                assert observed_label == label
                axes[row, label].imshow(
                    ((image.squeeze(0) + 1) / 2).numpy(), cmap="gray", vmin=0, vmax=1
                )
                axes[row, label].set_axis_off()
                if row == 0:
                    axes[row, label].set_title(f"y = {label}")
                selected.append(
                    {"label": label, "official_train_index": data.train.indices[position]}
                )
        figure.suptitle("MNIST real training samples (2 per label)")
        figure.tight_layout()
        FigureCanvasAgg(figure).print_png(str(path))
        return selected


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=project_root / "configs" / "mnist_wgan_gp.json"
    )
    parser.add_argument("--download", action="store_true", help="Allow torchvision to download MNIST.")
    parser.add_argument("--output-dir", type=Path, help="New directory for report and preview.")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or project_root / "reports" / f"mnist-data-check-{timestamp}"
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["model"]["num_classes"] != 10 or config["model"]["image_shape"] != [1, 28, 28]:
        raise ValueError("MNIST preparation expects 10 labels and image_shape [1,28,28]")
    root = Path(config["paths"]["data_dir"]).expanduser()
    if not root.is_absolute():
        root = project_root / root
    root = root.resolve()
    data = load_mnist_splits(
        root, seed=config["seed"], validation_per_class=config["data"]["validation_per_class"],
        download=args.download,
    )
    loaders = make_mnist_loaders(
        data, batch_size=config["training"]["batch_size"], seed=config["seed"],
        num_workers=config["data"]["num_workers"],
    )

    # Check the persisted real-data split is reusable without changing the file.
    split_hash = _sha256(data.split_path)
    reloaded = load_or_create_split(
        data.train.dataset.targets, data.split_path, seed=config["seed"],
        validation_per_class=config["data"]["validation_per_class"],
        source_sha256=data.manifest["source_sha256"],
    )
    assert reloaded == data.manifest
    assert _sha256(data.split_path) == split_hash
    train_ids = set(data.train.indices)
    validation_ids = set(data.validation.indices)
    assert not train_ids & validation_ids
    assert train_ids | validation_ids == set(range(60_000))

    target_sets = {
        "train": data.train.dataset.targets[data.train.indices],
        "validation": data.validation.dataset.targets[data.validation.indices],
        "test": data.test.targets,
    }
    split_reports = {}
    for name, loader in loaders.items():
        images, labels = next(iter(loader))
        assert tuple(images.shape[1:]) == (1, 28, 28)
        assert images.dtype == torch.float32 and labels.dtype == torch.long
        assert images.shape[0] == labels.shape[0]
        assert torch.isfinite(images).all().item()
        assert images.min().item() >= -1 and images.max().item() <= 1
        assert labels.min().item() >= 0 and labels.max().item() <= 9
        split_reports[name] = {
            "size": len(loader.dataset),
            "class_counts": torch.bincount(target_sets[name], minlength=10).tolist(),
            "transformed_samples_checked": len(images),
            "checked_batch_shape": list(images.shape),
            "image_dtype": str(images.dtype),
            "label_dtype": str(labels.dtype),
            "checked_batch_pixel_range": [images.min().item(), images.max().item()],
            "shuffled": name == "train",
            "drop_last": loader.drop_last,
        }

    output_dir.mkdir(parents=True, exist_ok=False)
    preview_path = output_dir / "real-training-samples.png"
    selected = _preview_training_samples(data, preview_path)
    report = {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "MNIST source integrity, raw schema, split-index isolation and transformed batch checks. "
            "No model training or quality evaluation. All raw samples were checked for schema/labels; "
            "one transformed batch per split was inspected. Content-level duplicate-image auditing "
            "and writer-disjoint evaluation are not part of these checks."
        ),
        "dataset": "MNIST",
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "data_root": str(root),
        "available_source_mirrors": MNIST.mirrors,
        "source_files": data.source_files,
        "official_raw_partitions": {
            "train": {
                "shape": list(data.train.dataset.data.shape),
                "dtype": str(data.train.dataset.data.dtype),
                "pixel_range": [data.train.dataset.data.min().item(), data.train.dataset.data.max().item()],
            },
            "test": {
                "shape": list(data.test.data.shape),
                "dtype": str(data.test.data.dtype),
                "pixel_range": [data.test.data.min().item(), data.test.data.max().item()],
            },
        },
        "preprocessing": {
            "image_shape": [1, 28, 28],
            "dtype": "float32",
            "pixel_mapping": "raw_uint8 / 127.5 - 1",
            "learned_statistics": False,
            "augmentation": None,
        },
        "split": {
            "seed": config["seed"],
            "validation_per_class": config["data"]["validation_per_class"],
            "manifest_path": str(data.split_path),
            "manifest_sha256": split_hash,
            "manifest_reload_unchanged": True,
            "train_validation_indices_disjoint": True,
            "train_validation_cover_official_train": True,
            "test_source": "official MNIST test partition, not split from training",
        },
        "partitions": split_reports,
        "preview": {"path": str(preview_path), "selected_samples": selected},
    }
    report_path = output_dir / "report.json"
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for name, result in split_reports.items():
        print(f"PASS {name}: {result['size']} samples, class counts {result['class_counts']}")
    print("PASS source archive checksums, raw-file identity and persisted split indices")
    print(f"Report: {report_path}")
    print(f"Preview: {preview_path}")


if __name__ == "__main__":
    main()
