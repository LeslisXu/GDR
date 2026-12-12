"""Reusable, deterministic test inputs."""

from __future__ import annotations

import torch


def synthetic_model_kwargs(
    batch: int = 1,
    channels: int = 1,
    timesteps: int = 2,
    size: int = 16,
) -> dict[str, list[torch.Tensor]]:
    generator = torch.Generator().manual_seed(7)
    inputs = [
        torch.randn(batch, timesteps, size, size, generator=generator)
        for _ in range(channels)
    ]
    zeros_float = [torch.zeros(batch) for _ in range(channels)]
    zeros_long = [
        torch.zeros(batch, dtype=torch.long) for _ in range(channels)
    ]
    return {
        "x": inputs,
        "simulation_time": [value.clone() for value in zeros_float],
        "channel_type": [value.clone() for value in zeros_long],
        "pde_type": [value.clone() for value in zeros_long],
        "pde_parameters": [
            torch.zeros(batch, 1) for _ in range(channels)
        ],
        "pde_parameters_class": [
            torch.zeros(batch, 1, dtype=torch.long)
            for _ in range(channels)
        ],
        "simulation_dt": [torch.ones(batch) for _ in range(channels)],
        "task": [value.clone() for value in zeros_long],
        "t": [value.clone() for value in zeros_float],
    }


def valid_record(
    size: int = 16,
    channels: int = 1,
    dataset: str = "gs_alpha",
) -> dict[str, object]:
    generator = torch.Generator().manual_seed(11)
    target = torch.randn(channels, 2, size, size, generator=generator)
    inputs = target.clone()
    inputs[:, -1].zero_()
    return {
        "input": inputs,
        "target": target,
        "simulation_time": torch.zeros(channels),
        "channel_type": torch.arange(channels, dtype=torch.long),
        "pde_type": torch.zeros(channels, dtype=torch.long),
        "pde_parameters": torch.zeros(channels, 1),
        "pde_parameter_class": torch.zeros(channels, 1, dtype=torch.long),
        "simulation_dt": torch.ones(channels),
        "task": torch.zeros(channels, dtype=torch.long),
        "dataset": dataset,
    }
