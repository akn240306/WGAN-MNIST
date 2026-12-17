"""Offline checks of the conditional architecture, not a GAN training test."""

from io import BytesIO
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from wgan_gp.models import ConditionalCritic, ConditionalGenerator, build_models


@pytest.fixture(autouse=True)
def seed_torch() -> None:
    torch.manual_seed(42)


@pytest.mark.parametrize("batch_size", [1, 4, 10])
def test_default_shapes_and_generator_range(batch_size: int) -> None:
    generator, critic = ConditionalGenerator(), ConditionalCritic()
    labels = torch.arange(batch_size, dtype=torch.long) % 10
    images = generator(torch.randn(batch_size, 100), labels)
    scores = critic(images, labels)
    assert images.shape == (batch_size, 1, 28, 28)
    assert scores.shape == (batch_size,)
    assert images.dtype == scores.dtype == torch.float32
    assert torch.isfinite(images).all()
    assert torch.isfinite(scores).all()
    assert ((images >= -1) & (images <= 1)).all()


@pytest.mark.parametrize("sample_shape", [(4,), (1, 2, 2)])
def test_small_non_mnist_shapes_and_float64(sample_shape: tuple[int, ...]) -> None:
    generator = ConditionalGenerator(3, 2, sample_shape, (5,)).double()
    critic = ConditionalCritic(2, sample_shape, (5,)).double()
    labels = torch.tensor([0, 1])
    images = generator(torch.randn(2, 3, dtype=torch.float64), labels)
    assert images.shape == (2, *sample_shape)
    assert images.dtype == torch.float64
    assert critic(images, labels).shape == (2,)


def test_generator_uses_label_with_controlled_weights() -> None:
    generator = ConditionalGenerator(1, 2, (1,), (1,))
    linears = [layer for layer in generator.modules() if isinstance(layer, nn.Linear)]
    with torch.no_grad():
        for parameter in generator.parameters():
            parameter.zero_()
        # Input order is [noise, one_hot_class_0, one_hot_class_1].
        linears[0].weight[0, 2] = 1.0
        linears[1].weight[0, 0] = 1.0
    images = generator(torch.zeros(2, 1), torch.tensor([0, 1]))
    torch.testing.assert_close(images[:, 0], torch.tensor([0.0, 1.0]).tanh())


def test_critic_uses_label_with_controlled_weights() -> None:
    critic = ConditionalCritic(2, (1,), (1,))
    linears = [layer for layer in critic.modules() if isinstance(layer, nn.Linear)]
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        linears[0].weight[0, 2] = 1.0
        linears[1].weight[0, 0] = 1.0
    scores = critic(torch.zeros(2, 1), torch.tensor([0, 1]))
    torch.testing.assert_close(scores, torch.tensor([0.0, 1.0]))


def test_critic_scores_are_unrestricted_and_independent_across_samples() -> None:
    critic = ConditionalCritic()
    sample = torch.randn(1, 1, 28, 28)
    score_alone = critic(sample, torch.tensor([2]))
    score_in_batch = critic(
        torch.cat((sample, torch.randn_like(sample))), torch.tensor([2, 7])
    )[:1]
    torch.testing.assert_close(score_alone, score_in_batch)
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.network[-1].bias.fill_(-3.0)
    torch.testing.assert_close(critic(sample, torch.tensor([2])), torch.tensor([-3.0]))
    with torch.no_grad():
        critic.network[-1].bias.fill_(3.0)
    torch.testing.assert_close(critic(sample, torch.tensor([2])), torch.tensor([3.0]))
    forbidden_layers = (nn.Sigmoid, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
    assert not any(isinstance(layer, forbidden_layers) for layer in critic.modules())


def test_gradient_reaches_generator_through_frozen_critic() -> None:
    generator, critic = ConditionalGenerator(), ConditionalCritic()
    critic.requires_grad_(False)
    labels = torch.tensor([0, 3, 7])
    images = generator(torch.randn(3, 100), labels)
    critic(images, labels).sum().backward()
    gradients = [parameter.grad for parameter in generator.parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().sum().item() > 0 for gradient in gradients)
    assert all(parameter.grad is None for parameter in critic.parameters())


def test_input_gradient_can_be_differentiated_to_critic_parameters() -> None:
    critic = ConditionalCritic(2, (4,), (5,))
    images = torch.randn(2, 4, requires_grad=True)
    scores = critic(images, torch.tensor([0, 1]))
    (input_gradients,) = torch.autograd.grad(scores.sum(), images, create_graph=True)
    gradients = torch.autograd.grad(
        input_gradients.square().sum(), tuple(critic.parameters()), allow_unused=True
    )
    used_gradients = [gradient for gradient in gradients if gradient is not None]
    assert input_gradients.shape == images.shape
    assert used_gradients
    assert all(torch.isfinite(gradient).all() for gradient in used_gradients)
    assert any(gradient.abs().sum().item() > 0 for gradient in used_gradients)


@pytest.mark.parametrize("factory", [ConditionalGenerator, ConditionalCritic])
def test_state_dict_round_trip_preserves_outputs(factory) -> None:
    model = factory().eval()
    data = torch.randn(2, 100) if factory is ConditionalGenerator else torch.randn(2, 1, 28, 28)
    labels = torch.tensor([1, 8])
    expected = model(data, labels).detach()
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = factory().eval()
    restored.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
    torch.testing.assert_close(restored(data, labels), expected, rtol=0, atol=0)


def test_seed_reproduces_initial_parameters() -> None:
    torch.manual_seed(17)
    first = ConditionalGenerator()
    torch.manual_seed(17)
    second = ConditionalGenerator()
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


@pytest.mark.parametrize("factory", [ConditionalGenerator, ConditionalCritic])
@pytest.mark.parametrize("labels", [torch.tensor([-1, 0]), torch.tensor([0, 10])])
def test_rejects_out_of_range_labels(factory, labels: torch.Tensor) -> None:
    model = factory()
    data = torch.zeros(2, 100) if factory is ConditionalGenerator else torch.zeros(2, 1, 28, 28)
    with pytest.raises(ValueError, match="labels must be between"):
        model(data, labels)


def test_rejects_float_labels_and_mismatched_batches() -> None:
    generator = ConditionalGenerator()
    with pytest.raises(TypeError, match="torch.int64"):
        generator(torch.zeros(2, 100), torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="match the data batch"):
        generator(torch.zeros(2, 100), torch.tensor([0]))


def test_rejects_wrong_shapes_empty_batches_and_nonfinite_data() -> None:
    generator, critic = ConditionalGenerator(), ConditionalCritic()
    with pytest.raises(ValueError, match="noise must have shape"):
        generator(torch.zeros(2, 99), torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="images must have shape"):
        critic(torch.zeros(2, 28, 28), torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="must not be empty"):
        generator(torch.zeros(0, 100), torch.zeros(0, dtype=torch.long))
    with pytest.raises(ValueError, match="finite"):
        critic(torch.full((1, 1, 28, 28), float("nan")), torch.tensor([0]))


@pytest.mark.parametrize(
    "kwargs",
    [{"noise_dim": 0}, {"num_classes": 0}, {"image_shape": (1, 0)}, {"hidden_dims": ()}],
)
def test_rejects_invalid_architecture(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ConditionalGenerator(**kwargs)


def test_project_model_configuration_builds_both_networks() -> None:
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs" / "mnist_wgan_gp.json").read_text())
    generator, critic = build_models(**config["model"])
    labels = torch.arange(10)
    images = generator(torch.randn(10, config["model"]["noise_dim"]), labels)
    assert images.shape == (10, 1, 28, 28)
    assert critic(images, labels).shape == (10,)
