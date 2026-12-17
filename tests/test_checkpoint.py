"""Check restoration including the next Adam update, without training MNIST."""

import pytest
import torch

from wgan_gp import ConditionalCritic, ConditionalGenerator
from wgan_gp.checkpoint import load_checkpoint, save_checkpoint
from wgan_gp.training import critic_step, generator_step


def _networks(lr):
    generator = ConditionalGenerator(3, 2, (2,), (5,))
    critic = ConditionalCritic(2, (2,), (5,))
    return generator, critic, torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.0, 0.9)), torch.optim.Adam(critic.parameters(), lr=lr, betas=(0.0, 0.9))


def test_checkpoint_restores_both_adam_updates_and_refuses_overwrite(tmp_path) -> None:
    torch.manual_seed(42)
    generator, critic, optimizer_g, optimizer_c = _networks(1e-4)
    real, labels = torch.tensor([[0.2, -0.4], [0.7, 0.1]]), torch.tensor([0, 1])
    noise, epsilon = torch.randn(2, 3), torch.tensor([0.25, 0.75])

    def update(g, c, og, oc):
        critic_step(g, c, oc, real, labels, gp_weight=10, noise=noise, epsilon=epsilon)
        generator_step(g, c, og, labels, noise=noise)

    update(generator, critic, optimizer_g, optimizer_c)
    path = tmp_path / "checkpoint.pt"
    kwargs = dict(
        generator=generator, critic=critic, optimizer_g=optimizer_g, optimizer_c=optimizer_c,
        config={"seed": 42}, counters={"generator_updates": 1, "critic_updates": 1},
        fixed_noise=noise, fixed_labels=labels, split_sha256="synthetic-source",
        loader_rng_state=torch.Generator().manual_seed(42).get_state(),
    )
    save_checkpoint(path, **kwargs)
    original_bytes = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, **kwargs)
    assert path.read_bytes() == original_bytes
    restored_g, restored_c, restored_og, restored_oc = _networks(0.25)
    rng_before_load = torch.get_rng_state().clone()
    payload = load_checkpoint(path, generator=restored_g, critic=restored_c,
                              optimizer_g=restored_og, optimizer_c=restored_oc)
    assert torch.equal(torch.get_rng_state(), rng_before_load)
    assert payload["counters"] == kwargs["counters"]
    assert payload["config"] == kwargs["config"]
    assert payload["split_sha256"] == "synthetic-source"
    assert restored_og.param_groups[0]["lr"] == 1e-4
    assert restored_oc.param_groups[0]["betas"] == (0.0, 0.9)
    torch.testing.assert_close(generator(noise, labels), restored_g(noise, labels), rtol=0, atol=0)
    torch.testing.assert_close(critic(real, labels), restored_c(real, labels), rtol=0, atol=0)
    # Exact next updates detect missing optimizer moments/step counters.
    update(generator, critic, optimizer_g, optimizer_c)
    update(restored_g, restored_c, restored_og, restored_oc)
    for original, restored in ((generator, restored_g), (critic, restored_c)):
        for first, second in zip(original.parameters(), restored.parameters(), strict=True):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
