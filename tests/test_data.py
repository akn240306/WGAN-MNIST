"""Offline checks of transforms, persisted partitions and batch ordering."""

import json

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import TensorDataset

from wgan_gp.data import MNISTData, load_or_create_split, make_mnist_loaders
from wgan_gp.data import mnist_transform, stratified_split_indices


def test_transform_scales_all_uint8_intensities_and_forces_float32() -> None:
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        image = mnist_transform()(Image.fromarray(pixels))
    finally:
        torch.set_default_dtype(previous_dtype)
    expected = torch.from_numpy(pixels.astype(np.float32) / 127.5 - 1.0).unsqueeze(0)
    assert image.shape == (1, 16, 16)
    assert image.dtype == torch.float32
    torch.testing.assert_close(image, expected)
    assert image.min().item() == -1 and image.max().item() == 1


def test_stratified_partition_is_complete_disjoint_and_balanced() -> None:
    targets = torch.tensor([0] * 10 + [1] * 12)
    train, validation = stratified_split_indices(
        targets, seed=42, validation_per_class=3, num_classes=2
    )
    assert len(train) == 16 and len(validation) == 6
    assert not set(train) & set(validation)
    assert sorted(train + validation) == list(range(22))
    assert torch.bincount(targets[validation]).tolist() == [3, 3]


def test_split_is_reproducible_without_changing_global_rng() -> None:
    targets = torch.arange(3).repeat_interleave(10)
    torch.manual_seed(17)
    before = torch.get_rng_state().clone()
    first = stratified_split_indices(targets, seed=42, validation_per_class=2, num_classes=3)
    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
    second = stratified_split_indices(targets, seed=42, validation_per_class=2, num_classes=3)
    assert first == second


def test_saved_split_is_reused_without_overwriting(tmp_path) -> None:
    targets = torch.tensor([0] * 10 + [1] * 10)
    path = tmp_path / "split.json"
    kwargs = dict(seed=42, validation_per_class=2, num_classes=2, source_sha256={"images": "test-source"})
    first = load_or_create_split(targets, path, **kwargs)
    original_bytes = path.read_bytes()
    second = load_or_create_split(targets, path, **kwargs)
    assert first == second
    assert path.read_bytes() == original_bytes


def test_saved_split_rejects_source_change_without_modifying_file(tmp_path) -> None:
    targets = torch.tensor([0] * 10 + [1] * 10)
    path = tmp_path / "split.json"
    load_or_create_split(targets, path, seed=42, validation_per_class=2, num_classes=2,
                         source_sha256={"images": "first"})
    original_bytes = path.read_bytes()
    with pytest.raises(ValueError, match="source_sha256"):
        load_or_create_split(targets, path, seed=42, validation_per_class=2, num_classes=2,
                             source_sha256={"images": "changed"})
    assert path.read_bytes() == original_bytes


def test_corrupted_overlapping_partition_is_rejected(tmp_path) -> None:
    targets = torch.tensor([0] * 10 + [1] * 10)
    path = tmp_path / "split.json"
    manifest = load_or_create_split(targets, path, seed=42, validation_per_class=2, num_classes=2)
    # Deliberately corrupt only a temporary test artifact, not project data.
    manifest["train_indices"][0] = manifest["validation_indices"][0]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="disjoint partition"):
        load_or_create_split(targets, path, seed=42, validation_per_class=2, num_classes=2)


@pytest.mark.parametrize("count", [0, 10])
def test_rejects_invalid_validation_size(count) -> None:
    with pytest.raises(ValueError):
        stratified_split_indices(torch.zeros(10, dtype=torch.long), seed=42,
                                 validation_per_class=count, num_classes=1)


def _synthetic_data(tmp_path) -> MNISTData:
    values = torch.arange(17, dtype=torch.float32).reshape(17, 1)
    labels = torch.arange(17, dtype=torch.long) % 2
    dataset = TensorDataset(values, labels)
    return MNISTData(dataset, dataset, dataset, tmp_path / "unused.json", {}, [])


def test_train_shuffle_is_reproducible_and_keeps_final_small_batch(tmp_path) -> None:
    data = _synthetic_data(tmp_path)
    first = make_mnist_loaders(data, batch_size=8, seed=42)["train"]
    second = make_mnist_loaders(data, batch_size=8, seed=42)["train"]
    first_batches = list(first)
    second_batches = list(second)
    assert [len(images) for images, _ in first_batches] == [8, 8, 1]
    for (images_a, labels_a), (images_b, labels_b) in zip(first_batches, second_batches, strict=True):
        torch.testing.assert_close(images_a, images_b, rtol=0, atol=0)
        torch.testing.assert_close(labels_a, labels_b, rtol=0, atol=0)
        assert labels_a.dtype == torch.long
    assert sorted(torch.cat([images[:, 0] for images, _ in first_batches]).tolist()) == list(range(17))


def test_validation_and_test_preserve_dataset_order(tmp_path) -> None:
    loaders = make_mnist_loaders(_synthetic_data(tmp_path), batch_size=8, seed=42)
    for name in ("validation", "test"):
        observed = torch.cat([images[:, 0] for images, _ in loaders[name]])
        torch.testing.assert_close(observed, torch.arange(17, dtype=torch.float32))


def test_loader_iteration_does_not_advance_global_rng(tmp_path) -> None:
    loaders = make_mnist_loaders(_synthetic_data(tmp_path), batch_size=8, seed=42)
    before = torch.get_rng_state().clone()
    for loader in loaders.values():
        next(iter(loader))
    torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
