"""One-step Adam wiring checks on synthetic data, not MNIST training."""

import torch

from wgan_gp import ConditionalCritic, ConditionalGenerator
from wgan_gp import critic_loss, generator_loss, gradient_penalty


def _networks():
    torch.manual_seed(42)
    return (
        ConditionalGenerator(3, 2, (2,), (5,)),
        ConditionalCritic(2, (2,), (5,)),
    )


def test_critic_objective_updates_critic_without_updating_generator() -> None:
    generator, critic = _networks()
    labels = torch.tensor([0, 1])
    real = torch.tensor([[0.2, -0.4], [0.7, 0.1]])
    fake = generator(torch.randn(2, 3), labels).detach()
    penalty = gradient_penalty(critic, real, fake, labels)
    loss = critic_loss(critic(real, labels), critic(fake, labels), penalty)
    before_g = [parameter.detach().clone() for parameter in generator.parameters()]
    before_c = [parameter.detach().clone() for parameter in critic.parameters()]
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-4, betas=(0.0, 0.9))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(before, after) for before, after in zip(before_c, critic.parameters(), strict=True))
    for before, after in zip(before_g, generator.parameters(), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert after.grad is None
    assert all(torch.isfinite(parameter).all() for parameter in critic.parameters())


def test_generator_objective_updates_generator_through_frozen_critic() -> None:
    generator, critic = _networks()
    critic.requires_grad_(False)
    labels = torch.tensor([0, 1])
    fake = generator(torch.randn(2, 3), labels)
    loss = generator_loss(critic(fake, labels))
    before_g = [parameter.detach().clone() for parameter in generator.parameters()]
    before_c = [parameter.detach().clone() for parameter in critic.parameters()]
    optimizer = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.0, 0.9))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(before, after) for before, after in zip(before_g, generator.parameters(), strict=True))
    for before, after in zip(before_c, critic.parameters(), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert after.grad is None
    assert all(torch.isfinite(parameter).all() for parameter in generator.parameters())
