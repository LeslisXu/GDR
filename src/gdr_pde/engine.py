"""Minimal pure-PyTorch supervised training and evaluation engine."""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch import Tensor, nn

from .data import PDEBatch
from .metrics import mse, relative_l2_per_sample


@dataclass
class LossResult:
    """Components of the supervised objective."""

    total: Tensor
    mse: Tensor
    auxiliary: Tensor
    prediction: Tensor
    routing: object = None


def _normalize_output(
    output: object,
) -> tuple[Tensor, Tensor | None, object]:
    sample = getattr(output, "sample", output)
    if isinstance(sample, (list, tuple)):
        if not sample:
            raise ValueError("model returned an empty sample list")
        sample = torch.stack(list(sample), dim=1)
    if not isinstance(sample, Tensor) or sample.ndim != 5:
        raise ValueError("model sample must have shape [B,C,T,H,W]")
    auxiliary = getattr(output, "aux_loss", None)
    routing = getattr(output, "moe_info", None)
    return sample, auxiliary, routing


def supervised_loss(
    model: nn.Module,
    batch: PDEBatch,
    *,
    prediction_start: int,
    aux_loss_weight: float,
) -> LossResult:
    """Compute next-frame MSE plus the optional GDR auxiliary loss."""

    if not 0 <= prediction_start < batch.targets.shape[2]:
        raise ValueError(
            "prediction_start must select at least one target timestep"
        )
    if aux_loss_weight < 0:
        raise ValueError("aux_loss_weight must be non-negative")

    output = model(**batch.model_kwargs())
    prediction, auxiliary, routing = _normalize_output(output)
    if prediction.shape != batch.targets.shape:
        raise ValueError(
            "model prediction shape does not match target shape"
        )
    prediction_slice = prediction[:, :, prediction_start:]
    target_slice = batch.targets[:, :, prediction_start:]
    mse_loss = mse(prediction_slice, target_slice)

    if auxiliary is None:
        auxiliary_loss = mse_loss.new_zeros(())
    elif isinstance(auxiliary, Tensor):
        auxiliary_loss = auxiliary.mean()
    else:
        auxiliary_loss = mse_loss.new_tensor(float(auxiliary))
    if not torch.isfinite(auxiliary_loss):
        raise FloatingPointError("auxiliary loss is not finite")
    total = mse_loss + aux_loss_weight * auxiliary_loss
    if not torch.isfinite(total):
        raise FloatingPointError("supervised loss is not finite")
    return LossResult(
        total=total,
        mse=mse_loss,
        auxiliary=auxiliary_loss,
        prediction=prediction,
        routing=routing,
    )


def _scale_gradients(model: nn.Module, factor: float) -> None:
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(factor)


def _autocast_context(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[PDEBatch],
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    prediction_start: int,
    aux_loss_weight: float,
    gradient_accumulation: int,
    autocast_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Train for one epoch and return sample-weighted scalar metrics."""

    if gradient_accumulation <= 0:
        raise ValueError("gradient_accumulation must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sums = defaultdict(float)
    samples = 0
    pending = 0

    for batch in loader:
        batch = batch.to(device)
        with _autocast_context(device, autocast_dtype):
            result = supervised_loss(
                model,
                batch,
                prediction_start=prediction_start,
                aux_loss_weight=aux_loss_weight,
            )
        (result.total / gradient_accumulation).backward()
        pending += 1
        if pending == gradient_accumulation:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0

        batch_size = batch.inputs.shape[0]
        samples += batch_size
        sums["loss"] += float(result.total.detach()) * batch_size
        sums["mse"] += float(result.mse.detach()) * batch_size
        sums["aux_loss"] += float(result.auxiliary.detach()) * batch_size

    if pending:
        _scale_gradients(model, gradient_accumulation / pending)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if samples == 0:
        raise ValueError("training loader is empty")
    return {name: value / samples for name, value in sums.items()}


def evaluate_loader(
    model: nn.Module,
    loader: Iterable[PDEBatch],
    *,
    device: torch.device,
    prediction_start: int,
    autocast_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate sample-level MSE/nRMSE and equal-dataset macro nRMSE."""

    model.eval()
    total_mse = 0.0
    total_nrmse = 0.0
    sample_count = 0
    dataset_nrmse: dict[str, list[float]] = defaultdict(list)
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            with _autocast_context(device, autocast_dtype):
                result = supervised_loss(
                    model,
                    batch,
                    prediction_start=prediction_start,
                    aux_loss_weight=0.0,
                )
            prediction = result.prediction[:, :, prediction_start:]
            target = batch.targets[:, :, prediction_start:]
            per_sample_mse = (
                (prediction - target).square().flatten(1).mean(dim=1)
            )
            per_sample_nrmse = relative_l2_per_sample(
                prediction,
                target,
            )
            total_mse += float(per_sample_mse.sum())
            total_nrmse += float(per_sample_nrmse.sum())
            sample_count += len(batch.datasets)
            for dataset, value in zip(
                batch.datasets,
                per_sample_nrmse.tolist(),
            ):
                dataset_nrmse[dataset].append(float(value))

    if sample_count == 0:
        raise ValueError("evaluation loader is empty")
    datasets = {
        name: {
            "nrmse": sum(values) / len(values),
            "samples": len(values),
        }
        for name, values in sorted(dataset_nrmse.items())
    }
    macro_nrmse = sum(
        item["nrmse"] for item in datasets.values()
    ) / len(datasets)
    return {
        "mse": total_mse / sample_count,
        "nrmse": total_nrmse / sample_count,
        "macro_nrmse": macro_nrmse,
        "samples": sample_count,
        "datasets": datasets,
    }


def evaluate_rollout(
    model: nn.Module,
    loader: Iterable[PDEBatch],
    *,
    device: torch.device,
    rollout_steps: int,
    autocast_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate autoregressive feedback against optional rollout targets."""

    if rollout_steps <= 0:
        raise ValueError("rollout_steps must be positive")
    model.eval()
    total_mse = 0.0
    total_nrmse = 0.0
    sample_count = 0
    dataset_nrmse: dict[str, list[float]] = defaultdict(list)
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            if batch.rollout_targets is None:
                raise ValueError(
                    "rollout_steps > 1 requires rollout_target records"
                )
            if batch.rollout_targets.shape[2] < rollout_steps:
                raise ValueError(
                    "rollout_target contains fewer than rollout_steps frames"
                )
            history = batch.inputs[:, :, :-1]
            if history.shape[2] == 0:
                raise ValueError(
                    "autoregressive evaluation requires at least two timesteps"
                )
            predictions = []
            for _ in range(rollout_steps):
                masked = torch.cat(
                    [history, torch.zeros_like(history[:, :, :1])],
                    dim=2,
                )
                step_batch = PDEBatch(
                    inputs=masked,
                    targets=batch.targets,
                    simulation_time=batch.simulation_time,
                    channel_type=batch.channel_type,
                    pde_type=batch.pde_type,
                    pde_parameters=batch.pde_parameters,
                    pde_parameter_class=batch.pde_parameter_class,
                    simulation_dt=batch.simulation_dt,
                    task=batch.task,
                    datasets=batch.datasets,
                    rollout_targets=batch.rollout_targets,
                )
                with _autocast_context(device, autocast_dtype):
                    output = model(**step_batch.model_kwargs())
                    prediction, _, _ = _normalize_output(output)
                next_frame = prediction[:, :, -1]
                predictions.append(next_frame)
                if history.shape[2] == 1:
                    history = next_frame.unsqueeze(2)
                else:
                    history = torch.cat(
                        [history[:, :, 1:], next_frame.unsqueeze(2)],
                        dim=2,
                    )

            prediction_rollout = torch.stack(predictions, dim=2)
            target_rollout = batch.rollout_targets[:, :, :rollout_steps]
            per_sample_mse = (
                (prediction_rollout - target_rollout)
                .square()
                .flatten(1)
                .mean(dim=1)
            )
            per_sample_nrmse = relative_l2_per_sample(
                prediction_rollout,
                target_rollout,
            )
            total_mse += float(per_sample_mse.sum())
            total_nrmse += float(per_sample_nrmse.sum())
            sample_count += len(batch.datasets)
            for dataset, value in zip(
                batch.datasets,
                per_sample_nrmse.tolist(),
            ):
                dataset_nrmse[dataset].append(float(value))

    if sample_count == 0:
        raise ValueError("evaluation loader is empty")
    datasets = {
        name: {
            "nrmse": sum(values) / len(values),
            "samples": len(values),
        }
        for name, values in sorted(dataset_nrmse.items())
    }
    return {
        "mse": total_mse / sample_count,
        "nrmse": total_nrmse / sample_count,
        "macro_nrmse": (
            sum(item["nrmse"] for item in datasets.values())
            / len(datasets)
        ),
        "samples": sample_count,
        "datasets": datasets,
        "rollout_steps": rollout_steps,
    }


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    config: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> Path:
    """Atomically write the artifact checkpoint schema."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(
        {
            "format_version": 1,
            "model_state": model.state_dict(),
            "optimizer_state": (
                optimizer.state_dict() if optimizer is not None else None
            ),
            "epoch": int(epoch),
            "config": dict(config),
            "metrics": dict(metrics),
        },
        temporary,
    )
    temporary.replace(destination)
    return destination


def _load_file(path: Path) -> object:
    try:
        try:
            return torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )
        except TypeError:
            return torch.load(path, map_location="cpu")
    except (OSError, RuntimeError, ValueError, EOFError) as error:
        raise ValueError(f"cannot load checkpoint: {path}") from error


def _adapt_state_dict(
    state: Mapping[str, Tensor],
    model: nn.Module,
) -> dict[str, Tensor]:
    target_keys = set(model.state_dict())
    adapted: dict[str, Tensor] = {}
    for key, value in state.items():
        candidates = [key]
        if key.startswith("model.model."):
            candidates.append(key[len("model."):])
        if key.startswith("model."):
            candidates.append(key[len("model."):])
            candidates.append("model." + key)
        selected = next(
            (candidate for candidate in candidates if candidate in target_keys),
            key,
        )
        adapted[selected] = value
    return adapted


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load artifact or audited legacy state dictionaries safely."""

    loaded = _load_file(Path(path))
    if not isinstance(loaded, Mapping):
        raise ValueError("checkpoint must be a mapping")
    if "model_state" in loaded:
        state = loaded["model_state"]
    elif "state_dict" in loaded:
        state = loaded["state_dict"]
    else:
        state = loaded
    if not isinstance(state, Mapping) or not all(
        isinstance(value, Tensor) for value in state.values()
    ):
        raise ValueError("checkpoint model state must map names to tensors")
    incompatible = model.load_state_dict(
        _adapt_state_dict(state, model),
        strict=strict,
    )
    if optimizer is not None and loaded.get("optimizer_state") is not None:
        optimizer.load_state_dict(loaded["optimizer_state"])
    return {
        "format_version": loaded.get("format_version", 0),
        "epoch": int(loaded.get("epoch", -1)),
        "config": loaded.get("config", {}),
        "metrics": loaded.get("metrics", {}),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }
