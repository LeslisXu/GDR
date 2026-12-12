"""Public model registry."""

from __future__ import annotations

from torch import nn

from gdr_pde.config import ModelConfig

from .dense import PDEImpl as DenseImpl
from .dense import PDETransformer as DenseTransformer
from .gdr_moe import PDEImpl as GDRImpl
from .gdr_moe import PDETransformer as GDRTransformer

DENSE_TYPES = {
    "pde-s": "PDE-S",
    "pde-b": "PDE-B",
    "pde-s-pm": "PDE-S-PM",
    "pde-b-pm": "PDE-B-PM",
}

GDR_TYPES = {
    "gdr-s": "PDE-S",
    "gdr-b": "PDE-B",
}


def _reject_duplicates(
    args: dict,
    normalized_names: set[str],
) -> None:
    duplicates = sorted(set(args) & normalized_names)
    if duplicates:
        names = ", ".join(duplicates)
        raise ValueError(f"model.args duplicates normalized fields: {names}")


def build_model(config: ModelConfig) -> nn.Module:
    """Build one public preset or a small explicit test model."""

    common = {
        "sample_size": config.sample_size,
        "num_timesteps": config.num_timesteps,
        "patch_size": config.patch_size,
        "periodic": config.periodic,
        "carrier_token_active": config.carrier_token_active,
    }
    if config.name in DENSE_TYPES:
        if config.args:
            raise ValueError("public dense presets do not accept model.args")
        return DenseTransformer(
            type=DENSE_TYPES[config.name],
            **common,
        )
    if config.name in GDR_TYPES:
        return GDRTransformer(
            type=GDR_TYPES[config.name],
            **common,
            **config.args,
        )
    if config.name == "pde-custom":
        _reject_duplicates(
            config.args,
            {
                "num_timesteps",
                "patch_size",
                "periodic",
                "use_carrier_tokens",
            },
        )
        return DenseImpl(
            num_timesteps=config.num_timesteps,
            patch_size=config.patch_size,
            periodic=config.periodic,
            use_carrier_tokens=config.carrier_token_active,
            **config.args,
        )
    if config.name == "gdr-custom":
        _reject_duplicates(
            config.args,
            {"num_timesteps", "patch_size", "periodic", "use_carrier_tokens"},
        )
        return GDRImpl(
            num_timesteps=config.num_timesteps,
            patch_size=config.patch_size,
            periodic=config.periodic,
            use_carrier_tokens=config.carrier_token_active,
            **config.args,
        )
    raise ValueError(f"unsupported model: {config.name}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return total and trainable parameter counts."""

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total, trainable


__all__ = [
    "DENSE_TYPES",
    "DenseImpl",
    "DenseTransformer",
    "GDR_TYPES",
    "GDRImpl",
    "GDRTransformer",
    "build_model",
    "count_parameters",
]
