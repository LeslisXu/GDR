"""Command-line entry point for checkpoint evaluation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Sequence

from .config import load_config
from .data import make_loader
from .engine import evaluate_loader, evaluate_rollout, load_checkpoint
from .models import build_model
from .train import precision_dtype, resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a dense or GDR PDE checkpoint.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser


def run(arguments: argparse.Namespace) -> dict[str, object]:
    config = load_config(arguments.config)
    if arguments.data_root is not None:
        config = replace(
            config,
            data=replace(config.data, root=str(arguments.data_root)),
        )
    device = resolve_device(arguments.device)
    autocast_dtype = precision_dtype(config.optimization.precision, device)
    model = build_model(config.model).to(device)
    checkpoint = load_checkpoint(
        arguments.checkpoint,
        model=model,
        strict=True,
    )
    loader = make_loader(
        Path(config.data.root) / config.data.test_file,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        datasets=config.data.datasets,
    )
    if config.evaluation.rollout_steps == 1:
        metrics = evaluate_loader(
            model,
            loader,
            device=device,
            prediction_start=config.evaluation.prediction_start,
            autocast_dtype=autocast_dtype,
        )
    else:
        metrics = evaluate_rollout(
            model,
            loader,
            device=device,
            rollout_steps=config.evaluation.rollout_steps,
            autocast_dtype=autocast_dtype,
        )
    report = {
        **metrics,
        "model": config.model.name,
        "checkpoint_epoch": checkpoint["epoch"],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = arguments.output.with_suffix(
        arguments.output.suffix + ".tmp"
    )
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(arguments.output)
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
