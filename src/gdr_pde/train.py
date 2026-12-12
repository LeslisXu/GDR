"""Command-line entry point for minimal supervised training."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
import yaml

from .config import ExperimentConfig, load_config
from .data import make_loader
from .engine import evaluate_loader, save_checkpoint, train_one_epoch
from .models import build_model, count_parameters


def resolve_device(name: str) -> torch.device:
    """Resolve an explicit or automatic compute device."""

    normalized = name.lower()
    if normalized == "auto":
        normalized = "cuda" if torch.cuda.is_available() else "cpu"
    if normalized == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    return torch.device(normalized)


def precision_dtype(name: str, device: torch.device) -> torch.dtype | None:
    if name == "fp32":
        return None
    if name == "fp16":
        if device.type != "cuda":
            raise ValueError("fp16 precision requires CUDA")
        return torch.float16
    if name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("bf16 precision is not supported by this GPU")
        return torch.bfloat16
    raise ValueError("precision must be fp32, bf16, or fp16")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _with_overrides(
    config: ExperimentConfig,
    *,
    data_root: Path | None,
    epochs: int | None,
) -> ExperimentConfig:
    data = config.data
    optimization = config.optimization
    if data_root is not None:
        data = replace(data, root=str(data_root))
    if epochs is not None:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        optimization = replace(optimization, epochs=epochs)
    return replace(config, data=data, optimization=optimization)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a dense or GDR PDE model on external tensor records.",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--epochs", type=int)
    return parser


def run(arguments: argparse.Namespace) -> dict[str, object]:
    config = _with_overrides(
        load_config(arguments.config),
        data_root=arguments.data_root,
        epochs=arguments.epochs,
    )
    device = resolve_device(arguments.device)
    autocast_dtype = precision_dtype(config.optimization.precision, device)
    seed_everything(config.optimization.seed)
    output_dir = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = output_dir / "resolved_config.yaml"
    resolved_path.write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False),
        encoding="utf-8",
    )

    data_root = Path(config.data.root)
    train_loader = make_loader(
        data_root / config.data.train_file,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        datasets=config.data.datasets,
    )
    validation_loader = make_loader(
        data_root / config.data.val_file,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        datasets=config.data.datasets,
    )
    model = build_model(config.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optimization.learning_rate,
        weight_decay=config.optimization.weight_decay,
    )
    history_path = output_dir / "metrics.jsonl"
    best_metric = float("inf")
    latest: dict[str, object] = {}
    with history_path.open("w", encoding="utf-8") as history:
        for epoch in range(1, config.optimization.epochs + 1):
            training = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device=device,
                prediction_start=config.evaluation.prediction_start,
                aux_loss_weight=config.optimization.aux_loss_weight,
                gradient_accumulation=(
                    config.optimization.gradient_accumulation
                ),
                autocast_dtype=autocast_dtype,
            )
            validation = evaluate_loader(
                model,
                validation_loader,
                device=device,
                prediction_start=config.evaluation.prediction_start,
                autocast_dtype=autocast_dtype,
            )
            latest = {
                "epoch": epoch,
                "train": training,
                "validation": validation,
            }
            history.write(json.dumps(latest, sort_keys=True) + "\n")
            history.flush()
            save_checkpoint(
                output_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=config.to_dict(),
                metrics=validation,
            )
            if validation["macro_nrmse"] < best_metric:
                best_metric = float(validation["macro_nrmse"])
                save_checkpoint(
                    output_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    config=config.to_dict(),
                    metrics=validation,
                )

    total, trainable = count_parameters(model)
    return {
        "model": config.model.name,
        "device": str(device),
        "epochs": config.optimization.epochs,
        "total_parameters": total,
        "trainable_parameters": trainable,
        "best_macro_nrmse": best_metric,
        "last": latest,
        "output_dir": str(output_dir),
    }


def main(argv: Sequence[str] | None = None) -> None:
    arguments = build_parser().parse_args(argv)
    try:
        report = run(arguments)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
