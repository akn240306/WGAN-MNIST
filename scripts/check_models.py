"""Inspect the untrained conditional models offline; do not download MNIST."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from wgan_gp.models import build_models


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=project_root / "configs" / "mnist_wgan_gp.json"
    )
    parser.add_argument("--report", type=Path, help="New JSON path; never overwritten.")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_path = args.report or project_root / "reports" / f"model-check-{timestamp}.json"
    if report_path.exists():
        raise FileExistsError(f"Report already exists: {report_path}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["device"] != "cpu" or config["dtype"] != "float32":
        raise ValueError("This step-2 inspection checks CPU/float32 only")

    torch.manual_seed(config["seed"])
    generator, critic = build_models(**config["model"])
    generator.eval()
    critic.eval()
    labels = torch.arange(generator.num_classes, dtype=torch.long)
    noise = torch.randn(len(labels), generator.noise_dim)
    images = generator(noise, labels)

    # Freezing C's parameters must still allow a derivative through C to G.
    critic.requires_grad_(False)
    scores = critic(images, labels)
    generator_gradients = torch.autograd.grad(scores.sum(), tuple(generator.parameters()))
    assert all(torch.isfinite(grad).all().item() for grad in generator_gradients)
    assert any(grad.abs().sum().item() > 0 for grad in generator_gradients)
    assert all(parameter.grad is None for parameter in critic.parameters())

    # The later GP must be differentiable with respect to C's parameters.
    critic.requires_grad_(True)
    probe_images = images.detach().requires_grad_(True)
    probe_scores = critic(probe_images, labels)
    (input_gradients,) = torch.autograd.grad(
        probe_scores.sum(), probe_images, create_graph=True
    )
    critic_gradients = torch.autograd.grad(
        input_gradients.square().sum(), tuple(critic.parameters()), allow_unused=True
    )
    used_gradients = [grad for grad in critic_gradients if grad is not None]
    assert used_gradients
    assert all(torch.isfinite(grad).all().item() for grad in used_gradients)
    assert any(grad.abs().sum().item() > 0 for grad in used_gradients)
    assert torch.isfinite(images).all().item()
    assert torch.isfinite(scores).all().item()
    assert images.min().item() >= -1 and images.max().item() <= 1

    report = {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Untrained conditional model shapes and derivative paths only. "
            "No MNIST download, optimizer updates, production GP or training. "
            "This does not establish digit quality or label accuracy."
        ),
        "torch_version": torch.__version__,
        "config": config,
        "labels": labels.tolist(),
        "noise_shape": list(noise.shape),
        "generated_image_shape": list(images.shape),
        "critic_score_shape": list(scores.shape),
        "critic_input_gradient_shape": list(input_gradients.shape),
        "parameter_counts": {
            "generator": sum(parameter.numel() for parameter in generator.parameters()),
            "critic": sum(parameter.numel() for parameter in critic.parameters()),
        },
        "checks": {
            "finite_outputs_and_tanh_bounds": True,
            "gradient_to_generator_through_frozen_critic": True,
            "critic_supports_derivatives_through_input_gradient": True,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"G: noise {tuple(noise.shape)} + labels -> images {tuple(images.shape)}")
    print(f"C: images + labels -> scores {tuple(scores.shape)}")
    print(f"Parameter counts: {report['parameter_counts']}")
    for check in report["checks"]:
        print(f"PASS {check}")
    print(f"Report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
