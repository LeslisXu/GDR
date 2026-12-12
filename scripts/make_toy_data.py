#!/usr/bin/env python3
"""Generate a tiny deterministic dataset for smoke testing only."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

TASKS = ("gs_alpha", "diff", "burgers", "kdv", "ks")


def _make_record(
    index: int,
    *,
    size: int,
    channels: int,
    generator: torch.Generator,
) -> dict[str, object]:
    axis = torch.linspace(0.0, 2.0 * torch.pi, size)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    fields = []
    for channel in range(channels):
        phase = torch.rand((), generator=generator) * 2.0 * torch.pi
        frequency = float(channel + 1)
        field = (
            torch.sin(frequency * xx + phase)
            + 0.5 * torch.cos(frequency * yy - phase)
        )
        fields.append(field)
    current = torch.stack(fields, dim=0)
    laplacian = (
        torch.roll(current, 1, dims=-2)
        + torch.roll(current, -1, dims=-2)
        + torch.roll(current, 1, dims=-1)
        + torch.roll(current, -1, dims=-1)
        - 4.0 * current
    )
    following = current + 0.05 * laplacian
    target = torch.stack([current, following], dim=1).float()
    inputs = target.clone()
    inputs[:, -1].zero_()
    return {
        "input": inputs,
        "target": target,
        "simulation_time": torch.zeros(channels),
        "channel_type": torch.arange(channels, dtype=torch.long),
        "pde_type": torch.full(
            (channels,),
            index % len(TASKS),
            dtype=torch.long,
        ),
        "pde_parameters": torch.full(
            (channels, 1),
            float(index) / 100.0,
        ),
        "pde_parameter_class": torch.zeros(
            channels,
            1,
            dtype=torch.long,
        ),
        "simulation_dt": torch.full((channels,), 0.05),
        "task": torch.zeros(channels, dtype=torch.long),
        "dataset": TASKS[index % len(TASKS)],
    }


def write_toy_splits(
    *,
    output: str | Path,
    train_samples: int,
    val_samples: int,
    test_samples: int,
    size: int,
    channels: int,
    seed: int,
) -> None:
    """Write train/validation/test smoke splits."""

    counts = {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
    }
    if any(count <= 0 for count in counts.values()):
        raise ValueError("all split sample counts must be positive")
    if size <= 0 or size % 8:
        raise ValueError("size must be a positive multiple of 8")
    if channels <= 0:
        raise ValueError("channels must be positive")

    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(seed)
    offset = 0
    for split, count in counts.items():
        records = [
            _make_record(
                offset + local_index,
                size=size,
                channels=channels,
                generator=generator,
            )
            for local_index in range(count)
        ]
        torch.save(records, output_path / f"{split}.pt")
        offset += count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic toy tensor records.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-samples", type=int, default=4)
    parser.add_argument("--val-samples", type=int, default=2)
    parser.add_argument("--test-samples", type=int, default=2)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    write_toy_splits(
        output=arguments.output,
        train_samples=arguments.train_samples,
        val_samples=arguments.val_samples,
        test_samples=arguments.test_samples,
        size=arguments.size,
        channels=arguments.channels,
        seed=arguments.seed,
    )
    print(f"toy splits written to {arguments.output}")


if __name__ == "__main__":
    main()
