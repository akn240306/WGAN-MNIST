"""Run analytical WGAN-GP reference checks and save a new JSON report."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch
from torch import nn

from wgan_gp import critic_loss, critic_score_gap, generator_loss, gradient_penalty


class LinearReferenceCritic(nn.Module):
    """C(x, y) = [3,4].x + 1000*y; only the data derivative enters GP."""

    def __init__(self) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.tensor([3.0, 4.0]))

    def forward(self, data: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return data.flatten(1) @ self.weights + 1000 * labels.to(data.dtype)


class QuadraticReferenceCritic(nn.Module):
    """C(x, y) = a*x[0]^2 + 100*y, initially a=1."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, data: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.scale * data.flatten(1)[:, 0].square() + 100 * labels.to(data.dtype)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="New report path; never overwritten.")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = args.report or project_root / "reports" / f"objective-check-{timestamp}.json"
    if report_path.exists():
        raise FileExistsError(f"Report already exists: {report_path}")

    real_scores = torch.tensor([3.0, 5.0], requires_grad=True)
    fake_scores = torch.tensor([1.0, 1.0], requires_grad=True)
    example_penalty = torch.tensor(0.2, requires_grad=True)
    loss_c = critic_loss(real_scores, fake_scores, example_penalty, gp_weight=10)
    loss_g = generator_loss(fake_scores)
    gap = critic_score_gap(real_scores, fake_scores)
    critic_derivatives = torch.autograd.grad(
        loss_c, (real_scores, fake_scores, example_penalty)
    )
    (generator_derivative,) = torch.autograd.grad(loss_g, fake_scores)
    torch.testing.assert_close(gap, torch.tensor(3.0))
    torch.testing.assert_close(loss_c, torch.tensor(-1.0))
    torch.testing.assert_close(loss_g, torch.tensor(-1.0))
    torch.testing.assert_close(critic_derivatives[0], torch.tensor([-0.5, -0.5]))
    torch.testing.assert_close(critic_derivatives[1], torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(critic_derivatives[2], torch.tensor(10.0))
    torch.testing.assert_close(generator_derivative, torch.tensor([-0.5, -0.5]))

    labels = torch.tensor([0, 1])
    epsilon = torch.tensor([0.25, 0.75])
    linear = LinearReferenceCritic()
    linear_gp = gradient_penalty(
        linear, torch.ones(2, 2), torch.zeros(2, 2), labels, epsilon=epsilon
    )
    (linear_derivative,) = torch.autograd.grad(linear_gp, linear.weights)
    torch.testing.assert_close(linear_gp, torch.tensor(16.0))
    torch.testing.assert_close(linear_derivative, torch.tensor([4.8, 6.4]))

    quadratic = QuadraticReferenceCritic()
    quadratic_gp = gradient_penalty(
        quadratic,
        torch.tensor([[2.0], [4.0]]),
        torch.tensor([[0.0], [2.0]]),
        labels,
        epsilon=epsilon,
    )
    (quadratic_derivative,) = torch.autograd.grad(quadratic_gp, quadratic.scale)
    torch.testing.assert_close(quadratic_gp, torch.tensor(18.0))
    torch.testing.assert_close(quadratic_derivative, torch.tensor(42.0))

    report = {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "device": "cpu",
        "dtype": "float32",
        "scope": (
            "Analytical objective checks on synthetic values only. "
            "No MNIST data or training. Separate pytest integration checks "
            "exercise one optimizer update per network on synthetic samples."
        ),
        "loss_example": {
            "real_scores": real_scores.detach().tolist(),
            "fake_scores": fake_scores.detach().tolist(),
            "provided_unweighted_gp": example_penalty.item(),
            "gp_weight": 10,
            "critic_score_gap": gap.item(),
            "critic_loss": loss_c.item(),
            "generator_loss": loss_g.item(),
            "critic_derivative_wrt_real_scores": critic_derivatives[0].tolist(),
            "critic_derivative_wrt_fake_scores": critic_derivatives[1].tolist(),
            "critic_derivative_wrt_gp": critic_derivatives[2].item(),
            "generator_derivative_wrt_fake_scores": generator_derivative.tolist(),
        },
        "linear_reference": {
            "weights": linear.weights.detach().tolist(),
            "expected_gp": 16.0,
            "computed_gp": linear_gp.item(),
            "expected_weight_derivative": [4.8, 6.4],
            "computed_weight_derivative": linear_derivative.tolist(),
        },
        "quadratic_reference": {
            "epsilon": epsilon.tolist(),
            "expected_interpolated_first_feature": [0.5, 3.5],
            "expected_gp": 18.0,
            "computed_gp": quadratic_gp.item(),
            "expected_scale_derivative": 42.0,
            "computed_scale_derivative": quadratic_derivative.item(),
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"PASS loss example: critic={loss_c.item()}, generator={loss_g.item()}, gap={gap.item()}")
    print(f"PASS linear reference: GP={linear_gp.item()}, derivative={linear_derivative.tolist()}")
    print(f"PASS quadratic reference: GP={quadratic_gp.item()}, derivative={quadratic_derivative.item()}")
    print(f"Report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
