"""Typed, strict configuration loading for the public artifact."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

PUBLIC_MODELS = (
    "gdr-s",
    "gdr-b",
    "pde-s",
    "pde-b",
    "pde-s-pm",
    "pde-b-pm",
)
INTERNAL_MODELS = ("gdr-custom", "pde-custom")


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    sample_size: int = 256
    num_timesteps: int = 2
    patch_size: int = 4
    periodic: bool = True
    carrier_token_active: bool = False
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DataConfig:
    root: str = "."
    train_file: str = "train.pt"
    val_file: str = "val.pt"
    test_file: str = "test.pt"
    datasets: tuple[str, ...] = ()
    batch_size: int = 1
    num_workers: int = 0


@dataclass(frozen=True)
class OptimizationConfig:
    epochs: int = 100
    learning_rate: float = 3.0e-4
    weight_decay: float = 0.0
    gradient_accumulation: int = 1
    aux_loss_weight: float = 0.1
    precision: str = "fp32"
    seed: int = 0


@dataclass(frozen=True)
class EvaluationConfig:
    rollout_steps: int = 1
    prediction_start: int = 1


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig
    data: DataConfig
    optimization: OptimizationConfig
    evaluation: EvaluationConfig

    def to_dict(self) -> dict[str, Any]:
        output = asdict(self)
        output["data"]["datasets"] = list(self.data.datasets)
        return output


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{name} must be a mapping")
    return dict(value)


def _positive(value: int | float, name: str) -> None:
    if value <= 0:
        raise ConfigError(f"{name} must be positive")


def _build(dataclass_type, values: dict[str, Any], section: str):
    try:
        return dataclass_type(**values)
    except TypeError as error:
        raise ConfigError(f"invalid {section} section: {error}") from error


def _validate(config: ExperimentConfig) -> None:
    if config.model.name not in PUBLIC_MODELS + INTERNAL_MODELS:
        raise ConfigError(f"unknown model: {config.model.name}")
    _positive(config.model.sample_size, "model.sample_size")
    _positive(config.model.num_timesteps, "model.num_timesteps")
    _positive(config.model.patch_size, "model.patch_size")
    if not isinstance(config.model.args, dict):
        raise ConfigError("model.args must be a mapping")

    _positive(config.data.batch_size, "data.batch_size")
    if config.data.num_workers < 0:
        raise ConfigError("data.num_workers must be non-negative")
    if not all(isinstance(name, str) and name for name in config.data.datasets):
        raise ConfigError("data.datasets must contain non-empty strings")

    _positive(config.optimization.epochs, "optimization.epochs")
    _positive(config.optimization.learning_rate, "optimization.learning_rate")
    _positive(
        config.optimization.gradient_accumulation,
        "optimization.gradient_accumulation",
    )
    if config.optimization.weight_decay < 0:
        raise ConfigError("optimization.weight_decay must be non-negative")
    if config.optimization.aux_loss_weight < 0:
        raise ConfigError("optimization.aux_loss_weight must be non-negative")
    if config.optimization.precision not in {"fp32", "bf16", "fp16"}:
        raise ConfigError("optimization.precision must be fp32, bf16, or fp16")

    _positive(config.evaluation.rollout_steps, "evaluation.rollout_steps")
    if config.evaluation.prediction_start < 0:
        raise ConfigError("evaluation.prediction_start must be non-negative")
    if config.evaluation.prediction_start >= config.model.num_timesteps:
        raise ConfigError(
            "evaluation.prediction_start must be smaller than model.num_timesteps"
        )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate one experiment YAML file."""

    config_path = Path(path)
    try:
        document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigError(f"cannot read configuration: {config_path}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"invalid YAML in configuration: {config_path}") from error

    root = _mapping(document, "configuration")
    sections = ("model", "data", "optimization", "evaluation")
    missing = [name for name in sections if name not in root]
    if missing:
        raise ConfigError(f"missing configuration section: {', '.join(missing)}")
    unknown = sorted(set(root) - set(sections))
    if unknown:
        raise ConfigError(f"unknown configuration section: {', '.join(unknown)}")

    model_values = _mapping(root["model"], "model")
    data_values = _mapping(root["data"], "data")
    optimization_values = _mapping(root["optimization"], "optimization")
    evaluation_values = _mapping(root["evaluation"], "evaluation")

    if "datasets" in data_values:
        datasets = data_values["datasets"]
        if not isinstance(datasets, (list, tuple)):
            raise ConfigError("data.datasets must be a list")
        data_values["datasets"] = tuple(datasets)
    if "args" in model_values:
        model_values["args"] = _mapping(model_values["args"], "model.args")

    config = ExperimentConfig(
        model=_build(ModelConfig, model_values, "model"),
        data=_build(DataConfig, data_values, "data"),
        optimization=_build(
            OptimizationConfig, optimization_values, "optimization"
        ),
        evaluation=_build(EvaluationConfig, evaluation_values, "evaluation"),
    )
    _validate(config)
    return config
