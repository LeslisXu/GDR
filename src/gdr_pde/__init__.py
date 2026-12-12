"""GDR implementation for our paper on region-heterogeneous PDE modeling."""

from .config import (
    ConfigError,
    DataConfig,
    EvaluationConfig,
    ExperimentConfig,
    ModelConfig,
    OptimizationConfig,
    load_config,
)

__version__ = "1.0.0"

__all__ = [
    "ConfigError",
    "DataConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "ModelConfig",
    "OptimizationConfig",
    "load_config",
]
