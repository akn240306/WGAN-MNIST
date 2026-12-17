"""Analytical and numerical checks for conditional GP, without MNIST."""

import pytest
import torch
from torch import nn

from wgan_gp.gradient_penalty import gradient_penalty


class LinearCritic(nn.Module):
    def __init__(self, weights=(3.0, 4.0), dtype=torch.float32) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.tensor(weights, dtype=dtype))
        self.condition_scale = nn.Parameter(torch.tensor(1000.0, dtype=dtype))

    def forward(self, data, labels):
        return data.flatten(1) @ self.weights + self.condition_scale * labels.to(data.dtype)


class QuadraticCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, data, labels):
        return self.scale * data.flatten(1)[:, 0].square() + 100 * labels.to(data.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_linear_penalty_and_parameter_derivative(dtype) -> None:
    critic = LinearCritic(dtype=dtype)
    real = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
    fake = torch.zeros_like(real)
    labels = torch.tensor([0, 1])
    penalty = gradient_penalty(critic, real, fake, labels)
    weight_gradient, condition_gradient = torch.autograd.grad(
        penalty, (critic.weights, critic.condition_scale), allow_unused=True
    )
    # ||[3,4]|| = 5; GP = 16; dGP/dw = 2*(5-1)*[3,4]/5.
    torch.testing.assert_close(penalty, torch.tensor(16.0, dtype=dtype))
    torch.testing.assert_close(weight_gradient, torch.tensor([4.8, 6.4], dtype=dtype))
    # The condition contribution is not part of the input gradient norm.
    assert condition_gradient is None


def test_controlled_interpolation_and_nonlinear_derivative() -> None:
    critic = QuadraticCritic()
    real, fake = torch.tensor([[2.0], [4.0]]), torch.tensor([[0.0], [2.0]])
    epsilon = torch.tensor([0.25, 0.75])
    penalty = gradient_penalty(critic, real, fake, torch.tensor([0, 1]), epsilon=epsilon)
    (scale_gradient,) = torch.autograd.grad(penalty, critic.scale)
    # x_hat = [0.5,3.5]; input derivatives = [1,7].
    # GP = (0^2 + 6^2)/2 = 18; dGP/d(scale) = (0 + 84)/2 = 42.
    torch.testing.assert_close(penalty, torch.tensor(18.0))
    torch.testing.assert_close(scale_gradient, torch.tensor(42.0))


def test_norms_and_penalties_are_computed_per_sample_before_mean() -> None:
    critic = QuadraticCritic()
    samples = torch.tensor([[0.5], [1.5]])
    labels = torch.tensor([0, 1])
    penalty = gradient_penalty(critic, samples, samples, labels)
    # Input derivatives are [1,3], so mean penalty is (0+4)/2 = 2.
    torch.testing.assert_close(penalty, torch.tensor(2.0))
    duplicated = gradient_penalty(
        critic, samples.repeat(3, 1), samples.repeat(3, 1), labels.repeat(3)
    )
    torch.testing.assert_close(duplicated, penalty)


def test_fixed_labels_select_the_correct_conditional_input_derivatives() -> None:
    class LabelDependentCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.slopes = nn.Parameter(torch.tensor([1.0, 3.0]))

        def forward(self, data, labels):
            return self.slopes[labels] * data.flatten(1)[:, 0]

    critic = LabelDependentCritic()
    samples = torch.ones(2, 1)
    penalty = gradient_penalty(critic, samples, samples, torch.tensor([0, 1]))
    (gradient,) = torch.autograd.grad(penalty, critic.slopes)
    # Label 0 selects slope 1, label 1 slope 3: GP=(0+4)/2=2.
    # The batch mean makes dGP/d(slopes) = [0,2].
    torch.testing.assert_close(penalty, torch.tensor(2.0))
    torch.testing.assert_close(gradient, torch.tensor([0.0, 2.0]))


@pytest.mark.parametrize("shape", [(2, 2), (2, 1, 1, 2)])
def test_vector_and_image_shapes_use_the_same_feature_norm(shape) -> None:
    samples = torch.tensor([[0.0, 1.0], [2.0, 3.0]]).reshape(shape)
    penalty = gradient_penalty(LinearCritic(), samples, samples, torch.tensor([0, 1]))
    torch.testing.assert_close(penalty, torch.tensor(16.0))


def test_endpoints_and_epsilon_are_not_training_targets() -> None:
    critic = QuadraticCritic()
    real = torch.tensor([[2.0], [4.0]], requires_grad=True)
    fake = torch.tensor([[0.0], [2.0]], requires_grad=True)
    epsilon = torch.tensor([0.25, 0.75], requires_grad=True)
    gradient_penalty(critic, real, fake, torch.tensor([0, 1]), epsilon=epsilon).backward()
    assert real.grad is None
    assert fake.grad is None
    assert epsilon.grad is None
    torch.testing.assert_close(critic.scale.grad, torch.tensor(42.0))


@pytest.mark.parametrize("weights, expected", [((0.6, 0.8), 0.0), ((0.0, 0.0), 1.0)])
def test_unit_and_zero_norm_have_finite_backward(weights, expected) -> None:
    critic = LinearCritic(weights=weights)
    samples = torch.zeros(1, 2)
    penalty = gradient_penalty(critic, samples, samples, torch.tensor([0]))
    penalty.backward()
    torch.testing.assert_close(penalty, torch.tensor(expected))
    assert torch.isfinite(critic.weights.grad).all()


def test_random_interpolation_is_reproducible_with_the_same_seed() -> None:
    critic = QuadraticCritic()
    real, fake, labels = torch.ones(4, 1), torch.zeros(4, 1), torch.zeros(4, dtype=torch.long)
    torch.manual_seed(37)
    first = gradient_penalty(critic, real, fake, labels)
    torch.manual_seed(37)
    second = gradient_penalty(critic, real, fake, labels)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("epsilon", [torch.tensor([-0.1, 0.5]), torch.tensor([0.5, 1.1])])
def test_rejects_out_of_range_interpolation(epsilon) -> None:
    samples = torch.zeros(2, 2)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        gradient_penalty(LinearCritic(), samples, samples, torch.tensor([0, 1]), epsilon=epsilon)


def test_rejects_per_feature_interpolation_and_mismatched_endpoints() -> None:
    samples, labels = torch.zeros(2, 2), torch.tensor([0, 1])
    with pytest.raises(ValueError, match="epsilon must have shape"):
        gradient_penalty(LinearCritic(), samples, samples, labels, epsilon=torch.ones(2, 2))
    with pytest.raises(ValueError, match="share a nonempty shape"):
        gradient_penalty(LinearCritic(), samples, torch.zeros(3, 2), labels)


def test_rejects_mismatched_labels_and_dtypes() -> None:
    samples = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="labels must have shape"):
        gradient_penalty(LinearCritic(), samples, samples, torch.tensor([0]))
    with pytest.raises(ValueError, match="dtype"):
        gradient_penalty(LinearCritic(), samples, samples.double(), torch.tensor([0, 1]))


def test_rejects_batch_shaped_critic_output() -> None:
    samples = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="critic must return"):
        gradient_penalty(lambda data, labels: data.sum(1, keepdim=True), samples, samples, torch.tensor([0, 1]))


def test_requires_autograd_and_rejects_nonfinite_input_gradients() -> None:
    samples = torch.zeros(1, 2)
    with torch.no_grad(), pytest.raises(RuntimeError, match="requires autograd"):
        gradient_penalty(LinearCritic(), samples, samples, torch.tensor([0]))
    # sqrt(0) is finite, but its input derivative is infinite.
    with pytest.raises(ValueError, match="input gradients must be finite"):
        gradient_penalty(lambda data, labels: data[:, 0].sqrt(), samples, samples, torch.tensor([0]))
