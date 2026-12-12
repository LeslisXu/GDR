"""Inspect architecture, parameter counts, and optional synthetic forward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import torch

from .config import load_config
from .models import build_model, count_parameters
from .train import resolve_device


def _synthetic_kwargs(
    *,
    size: int,
    timesteps: int,
    device: torch.device,
) -> dict[str, list[torch.Tensor]]:
    if size <= 0 or size % 8:
        raise ValueError("size must be a positive multiple of 8")
    inputs = [torch.zeros(1, timesteps, size, size, device=device)]
    zeros_float = [torch.zeros(1, device=device)]
    zeros_long = [torch.zeros(1, dtype=torch.long, device=device)]
    return {
        "x": inputs,
        "simulation_time": [value.clone() for value in zeros_float],
        "channel_type": [value.clone() for value in zeros_long],
        "pde_type": [value.clone() for value in zeros_long],
        "pde_parameters": [torch.zeros(1, 1, device=device)],
        "pde_parameters_class": [
            torch.zeros(1, 1, dtype=torch.long, device=device)
        ],
        "simulation_dt": [torch.ones(1, device=device)],
        "task": [value.clone() for value in zeros_long],
        "t": [value.clone() for value in zeros_float],
    }


def _sample_tensor(output: object) -> torch.Tensor:
    sample = getattr(output, "sample", output)
    if isinstance(sample, (list, tuple)):
        sample = torch.stack(list(sample), dim=1)
    if not isinstance(sample, torch.Tensor):
        raise ValueError("model output does not contain a tensor sample")
    return sample


def _routing_report(model: torch.nn.Module) -> dict[str, object] | None:
    implementation = getattr(model, "model", model)
    if not hasattr(implementation, "routing_mode"):
        return None
    return {
        "mode": implementation.routing_mode,
        "gradient_route_ratio": implementation.gradient_route_ratio,
        "gradient_score_mode": implementation.gradient_score_mode,
        "num_shared_experts": implementation.moe_num_shared_experts,
        "num_routed_experts": implementation.moe_num_routed_experts,
        "top_k": implementation.moe_top_k,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect a dense or GDR PDE model.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--forward", action="store_true")
    parser.add_argument("--size", type=int)
    return parser


def run(arguments: argparse.Namespace) -> dict[str, object]:
    config = load_config(arguments.config)
    device = resolve_device(arguments.device)
    model = build_model(config.model).to(device).eval()
    total, trainable = count_parameters(model)
    report: dict[str, object] = {
        "model": config.model.name,
        "device": str(device),
        "total_parameters": total,
        "trainable_parameters": trainable,
        "routing": _routing_report(model),
    }
    if arguments.forward:
        size = arguments.size or config.model.sample_size
        with torch.inference_mode():
            output = model(
                **_synthetic_kwargs(
                    size=size,
                    timesteps=config.model.num_timesteps,
                    device=device,
                )
            )
        sample = _sample_tensor(output)
        auxiliary = getattr(output, "aux_loss", None)
        report["forward"] = {
            "shape": list(sample.shape),
            "finite": bool(torch.isfinite(sample).all()),
            "aux_loss": (
                None
                if auxiliary is None
                else float(torch.as_tensor(auxiliary).detach().cpu())
            ),
        }
    return report


def main(argv: Sequence[str] | None = None) -> None:
    arguments = build_parser().parse_args(argv)
    try:
        report = run(arguments)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
