"""Check objective values and derivatives against independent calculations."""

import pytest
import torch

from wgan_gp.losses import critic_loss, critic_score_gap, generator_loss


def test_loss_values_match_hand_calculation() -> None:
    real = torch.tensor([3.0, 5.0])
    fake = torch.tensor([1.0, 1.0])
    penalty = torch.tensor(0.2)
    torch.testing.assert_close(critic_score_gap(real, fake), torch.tensor(3.0))
    torch.testing.assert_close(generator_loss(fake), torch.tensor(-1.0))
    torch.testing.assert_close(critic_loss(real, fake, penalty, gp_weight=10), torch.tensor(-1.0))


def test_critic_loss_gradients_have_correct_sign_and_scale() -> None:
    real = torch.tensor([3.0, 5.0], requires_grad=True)
    fake = torch.tensor([1.0, 1.0], requires_grad=True)
    penalty = torch.tensor(0.2, requires_grad=True)
    gradients = torch.autograd.grad(critic_loss(real, fake, penalty), (real, fake, penalty))
    torch.testing.assert_close(gradients[0], torch.tensor([-0.5, -0.5]))
    torch.testing.assert_close(gradients[1], torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(gradients[2], torch.tensor(10.0))


def test_generator_loss_gradients_and_batch_mean() -> None:
    fake = torch.tensor([2.0, -1.0, 5.0, 2.0], requires_grad=True)
    loss = generator_loss(fake)
    (gradient,) = torch.autograd.grad(loss, fake)
    torch.testing.assert_close(loss, torch.tensor(-2.0))
    torch.testing.assert_close(gradient, torch.full((4,), -0.25))
    torch.testing.assert_close(generator_loss(fake.repeat(3)), loss)


def test_score_gap_is_unchanged_by_a_common_offset() -> None:
    real, fake = torch.tensor([3.0, 5.0]), torch.tensor([1.0, 1.0])
    gap = critic_score_gap(real, fake)
    torch.testing.assert_close(critic_score_gap(real + 100, fake + 100), gap)


def test_zero_weight_is_an_explicit_ablation() -> None:
    real, fake = torch.tensor([3.0]), torch.tensor([1.0])
    torch.testing.assert_close(
        critic_loss(real, fake, torch.tensor(100.0), gp_weight=0), torch.tensor(-2.0)
    )


@pytest.mark.parametrize("scores", [torch.empty(0), torch.zeros(2, 1)])
def test_rejects_wrong_score_shapes(scores: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="shape"):
        generator_loss(scores)


def test_rejects_nonfinite_scores_and_mismatched_batches() -> None:
    with pytest.raises(ValueError, match="finite"):
        generator_loss(torch.tensor([float("nan")]))
    with pytest.raises(ValueError, match="same batch shape"):
        critic_score_gap(torch.zeros(2), torch.zeros(3))


@pytest.mark.parametrize("penalty", [torch.tensor(-1.0), torch.tensor(float("inf"))])
def test_rejects_invalid_penalties(penalty: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        critic_loss(torch.zeros(2), torch.zeros(2), penalty)


def test_rejects_nonscalar_penalty_and_mixed_dtypes() -> None:
    with pytest.raises(ValueError, match="scalar"):
        critic_loss(torch.zeros(2), torch.zeros(2), torch.zeros(1))
    with pytest.raises(ValueError, match="dtype"):
        critic_score_gap(torch.zeros(2), torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize("weight", [-1, float("nan"), True])
def test_rejects_invalid_gp_weight(weight: float) -> None:
    with pytest.raises(ValueError, match="gp_weight"):
        critic_loss(torch.zeros(2), torch.zeros(2), torch.tensor(0.0), gp_weight=weight)
