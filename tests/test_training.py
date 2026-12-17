"""Exercise the actual update helpers, iterator traversal, and CPU repeatability."""

import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from wgan_gp import ConditionalCritic, ConditionalGenerator
from wgan_gp.training import critic_step, generator_step, train_steps
import wgan_gp.training as training_module


def networks():
    generator = ConditionalGenerator(3, 2, (2,), (5,))
    critic = ConditionalCritic(2, (2,), (5,))
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=1e-4, betas=(0.0, 0.9))
    optimizer_c = torch.optim.Adam(critic.parameters(), lr=1e-4, betas=(0.0, 0.9))
    return generator, critic, optimizer_g, optimizer_c


def snapshot(model):
    return [p.detach().clone() for p in model.parameters()]


def test_actual_updates_change_only_the_intended_network() -> None:
    torch.manual_seed(42)
    generator, critic, optimizer_g, optimizer_c = networks()
    real, labels = torch.tensor([[0.2, -0.4], [0.7, 0.1]]), torch.tensor([0, 1])
    before_g, before_c = snapshot(generator), snapshot(critic)
    result_c = critic_step(generator, critic, optimizer_c, real, labels, gp_weight=10)
    assert all(torch.equal(a, b) for a, b in zip(before_g, generator.parameters(), strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(before_c, critic.parameters(), strict=True))
    assert all(p.grad is None for p in generator.parameters())
    assert result_c["critic_loss"] == pytest.approx(-result_c["score_gap"] + result_c["weighted_gradient_penalty"], abs=1e-6)
    before_c = snapshot(critic)
    result_g = generator_step(generator, critic, optimizer_g, labels)
    assert all(torch.equal(a, b) for a, b in zip(before_c, critic.parameters(), strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(before_g, generator.parameters(), strict=True))
    assert all(p.grad is None and p.requires_grad for p in critic.parameters())
    assert result_g["generator_parameter_grad_norm"] > 0


def test_generator_restores_critic_flags_after_an_exception() -> None:
    generator, critic, optimizer_g, _ = networks()
    list(critic.parameters())[-1].requires_grad_(False)
    flags = [p.requires_grad for p in critic.parameters()]
    with pytest.raises(ValueError, match="labels"):
        generator_step(generator, critic, optimizer_g, torch.tensor([99]))
    assert [p.requires_grad for p in critic.parameters()] == flags


def test_nonfinite_gradients_prevent_optimizer_update() -> None:
    generator, critic, optimizer_g, _ = networks()
    before = snapshot(generator)
    hook = next(generator.parameters()).register_hook(lambda grad: torch.full_like(grad, float("nan")))
    try:
        with pytest.raises(FloatingPointError, match="nonfinite"):
            generator_step(generator, critic, optimizer_g, torch.tensor([0, 1]))
    finally:
        hook.remove()
    assert all(torch.equal(a, b) for a, b in zip(before, generator.parameters(), strict=True))
    assert all(p.requires_grad for p in critic.parameters())
    assert not optimizer_g.state


class TrackedDataset(TensorDataset):
    def __init__(self):
        super().__init__(torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]), torch.tensor([0, 1, 0]))
        self.observed = []

    def __getitem__(self, index):
        self.observed.append(index)
        return super().__getitem__(index)


def test_training_ratio_fresh_batches_wraparound_and_small_final_batch() -> None:
    torch.manual_seed(42)
    generator, critic, optimizer_g, optimizer_c = networks()
    dataset = TrackedDataset()
    loader = DataLoader(dataset, batch_size=2, shuffle=False, generator=torch.Generator().manual_seed(42))
    observed_cycles = []
    result = train_steps(
        generator, critic, loader, optimizer_g, optimizer_c,
        n_critic=3, gp_weight=10, max_generator_steps=2, max_train_seconds=60,
        on_cycle=lambda row: observed_cycles.append(row["generator_step"]),
    )
    assert (result["generator_updates"], result["critic_updates"], result["real_samples_seen"]) == (2, 6, 9)
    assert result["completed_epochs"] == 3
    assert dataset.observed == [0, 1, 2] * 3
    assert observed_cycles == [1, 2]
    assert result["stop_reason"] == "max_generator_steps"
    assert all(math.isfinite(value) for row in result["history"] for value in row.values())


def test_seed_repeats_training_parameters_and_metrics_on_cpu() -> None:
    def run():
        torch.manual_seed(42)
        generator, critic, optimizer_g, optimizer_c = networks()
        dataset = TrackedDataset()
        loader = DataLoader(dataset, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42))
        result = train_steps(
            generator, critic, loader, optimizer_g, optimizer_c,
            n_critic=2, gp_weight=10, max_generator_steps=2, max_train_seconds=60,
        )
        metrics = [{key: value for key, value in row.items() if key != "elapsed_seconds"} for row in result["history"]]
        return snapshot(generator) + snapshot(critic), metrics

    parameters_a, metrics_a = run()
    parameters_b, metrics_b = run()
    assert all(torch.equal(a, b) for a, b in zip(parameters_a, parameters_b, strict=True))
    assert metrics_a == metrics_b


def test_time_budget_stops_between_complete_cycles(monkeypatch) -> None:
    tick = iter(range(100))
    monkeypatch.setattr(training_module, "monotonic", lambda: float(next(tick)))
    generator, critic, optimizer_g, optimizer_c = networks()
    loader = DataLoader(TrackedDataset(), batch_size=2)
    result = train_steps(
        generator, critic, loader, optimizer_g, optimizer_c,
        n_critic=3, gp_weight=10, max_generator_steps=10, max_train_seconds=0.5,
    )
    assert result["generator_updates"] == 1 and result["critic_updates"] == 3
    assert result["stop_reason"] == "max_train_seconds"


def test_empty_loader_is_rejected() -> None:
    generator, critic, optimizer_g, optimizer_c = networks()
    loader = DataLoader(TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError, match="at least one batch"):
        train_steps(generator, critic, loader, optimizer_g, optimizer_c,
                    n_critic=5, gp_weight=10, max_generator_steps=1, max_train_seconds=60)
