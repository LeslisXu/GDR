"""Framework-independent tensor record data interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

REQUIRED_FIELDS = (
    "input",
    "target",
    "simulation_time",
    "channel_type",
    "pde_type",
    "pde_parameters",
    "pde_parameter_class",
    "simulation_dt",
    "task",
)
FLOAT_FIELDS = (
    "input",
    "target",
    "simulation_time",
    "pde_parameters",
    "simulation_dt",
)
INTEGER_FIELDS = (
    "channel_type",
    "pde_type",
    "pde_parameter_class",
    "task",
)


class DataError(ValueError):
    """Raised for malformed external tensor records."""


def _load_records(path: Path) -> object:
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
        raise DataError(f"cannot load tensor records: {path}") from error


def _tensor(record: Mapping[str, Any], field: str, index: int) -> torch.Tensor:
    value = record[field]
    if not isinstance(value, torch.Tensor):
        raise DataError(f"record {index} field {field} must be a tensor")
    return value.detach().cpu()


def _validate_record(
    source: Mapping[str, Any],
    index: int,
) -> dict[str, Any]:
    missing = [field for field in REQUIRED_FIELDS if field not in source]
    if missing:
        raise DataError(
            f"record {index} missing fields: {', '.join(missing)}"
        )

    record = {
        field: _tensor(source, field, index)
        for field in REQUIRED_FIELDS
    }
    for field in FLOAT_FIELDS:
        value = record[field]
        if not value.is_floating_point():
            raise DataError(f"record {index} field {field} must be floating")
        if not torch.isfinite(value).all():
            raise DataError(f"record {index} field {field} must be finite")
    for field in INTEGER_FIELDS:
        value = record[field]
        if value.dtype not in {
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        }:
            raise DataError(f"record {index} field {field} must be integer")

    inputs = record["input"]
    targets = record["target"]
    if inputs.ndim != 4:
        raise DataError(
            f"record {index} input must have shape [C,T,H,W]"
        )
    if targets.shape != inputs.shape:
        raise DataError(
            f"record {index} input and target shapes must match"
        )
    channels, timesteps, height, width = inputs.shape
    if min(channels, timesteps, height, width) <= 0:
        raise DataError(f"record {index} input dimensions must be positive")

    one_dimensional = (
        "simulation_time",
        "channel_type",
        "pde_type",
        "simulation_dt",
        "task",
    )
    for field in one_dimensional:
        if record[field].shape != (channels,):
            raise DataError(
                f"record {index} field {field} must have shape [{channels}]"
            )

    parameters = record["pde_parameters"]
    parameter_class = record["pde_parameter_class"]
    if parameters.ndim != 2 or parameters.shape[0] != channels:
        raise DataError(
            f"record {index} pde_parameters must have shape [C,P]"
        )
    if parameter_class.shape != parameters.shape:
        raise DataError(
            f"record {index} pde_parameter_class shape must match "
            "pde_parameters"
        )

    rollout_target = source.get("rollout_target")
    if rollout_target is not None:
        if not isinstance(rollout_target, torch.Tensor):
            raise DataError(f"record {index} rollout_target must be a tensor")
        rollout_target = rollout_target.detach().cpu()
        expected = (channels, rollout_target.shape[1], height, width) if rollout_target.ndim == 4 else None
        if expected is None or rollout_target.shape != expected or rollout_target.shape[1] <= 0:
            raise DataError(f"record {index} rollout_target must have shape [C,R,H,W]")
        if not rollout_target.is_floating_point() or not torch.isfinite(rollout_target).all():
            raise DataError(f"record {index} rollout_target must be finite floating data")
    record["rollout_target"] = rollout_target

    dataset = source.get("dataset", "unknown")
    if not isinstance(dataset, str) or not dataset:
        raise DataError(f"record {index} dataset must be a non-empty string")
    record["dataset"] = dataset
    return record


class PDERecordDataset(Dataset):
    """Validated list-backed dataset loaded from one tensor split."""

    def __init__(
        self,
        path: str | Path,
        datasets: Sequence[str] = (),
    ):
        self.path = Path(path)
        loaded = _load_records(self.path)
        if not isinstance(loaded, (list, tuple)):
            raise DataError("split file must contain a list of records")
        self.records = [
            _validate_record(record, index)
            if isinstance(record, Mapping)
            else self._invalid_record(index)
            for index, record in enumerate(loaded)
        ]
        if datasets:
            selected = set(datasets)
            self.records = [
                record for record in self.records
                if record["dataset"] in selected
            ]
            if not self.records:
                raise DataError("no records match the selected datasets")

    @staticmethod
    def _invalid_record(index: int):
        raise DataError(f"record {index} must be a mapping")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


@dataclass
class PDEBatch:
    """Batched tensor records in channel-major form."""

    inputs: torch.Tensor
    targets: torch.Tensor
    simulation_time: torch.Tensor
    channel_type: torch.Tensor
    pde_type: torch.Tensor
    pde_parameters: torch.Tensor
    pde_parameter_class: torch.Tensor
    simulation_dt: torch.Tensor
    task: torch.Tensor
    datasets: tuple[str, ...]
    rollout_targets: torch.Tensor | None

    def to(self, device: torch.device | str) -> "PDEBatch":
        return PDEBatch(
            inputs=self.inputs.to(device),
            targets=self.targets.to(device),
            simulation_time=self.simulation_time.to(device),
            channel_type=self.channel_type.to(device),
            pde_type=self.pde_type.to(device),
            pde_parameters=self.pde_parameters.to(device),
            pde_parameter_class=self.pde_parameter_class.to(device),
            simulation_dt=self.simulation_dt.to(device),
            task=self.task.to(device),
            datasets=self.datasets,
            rollout_targets=(
                None
                if self.rollout_targets is None
                else self.rollout_targets.to(device)
            ),
        )

    def model_kwargs(self) -> dict[str, list[torch.Tensor]]:
        split = lambda value: list(value.unbind(dim=1))
        batch_size, channels = self.inputs.shape[:2]
        return {
            "x": split(self.inputs),
            "simulation_time": split(self.simulation_time),
            "channel_type": split(self.channel_type),
            "pde_type": split(self.pde_type),
            "pde_parameters": split(self.pde_parameters),
            "pde_parameters_class": split(self.pde_parameter_class),
            "simulation_dt": split(self.simulation_dt),
            "task": split(self.task),
            "t": [
                torch.zeros(
                    batch_size,
                    device=self.inputs.device,
                    dtype=self.inputs.dtype,
                )
                for _ in range(channels)
            ],
        }


def collate_records(records: Sequence[Mapping[str, Any]]) -> PDEBatch:
    """Validate and stack records into one batch."""

    if not records:
        raise DataError("cannot collate an empty record sequence")
    validated = [
        _validate_record(record, index)
        for index, record in enumerate(records)
    ]
    shapes = {tuple(record["input"].shape) for record in validated}
    if len(shapes) != 1:
        raise DataError("all batch records must have the same input shape")

    def stack(name: str) -> torch.Tensor:
        return torch.stack(
            [record[name] for record in validated],
            dim=0,
        )

    has_rollout = [record["rollout_target"] is not None for record in validated]
    if any(has_rollout) and not all(has_rollout):
        raise DataError("all batch records must agree on rollout_target")
    rollout_targets = stack("rollout_target") if all(has_rollout) else None

    return PDEBatch(
        inputs=stack("input"),
        targets=stack("target"),
        simulation_time=stack("simulation_time"),
        channel_type=stack("channel_type"),
        pde_type=stack("pde_type"),
        pde_parameters=stack("pde_parameters"),
        pde_parameter_class=stack("pde_parameter_class"),
        simulation_dt=stack("simulation_dt"),
        task=stack("task"),
        datasets=tuple(record["dataset"] for record in validated),
        rollout_targets=rollout_targets,
    )


def make_loader(
    path: str | Path,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    datasets: Sequence[str] = (),
) -> DataLoader:
    """Build a deterministic-schema PyTorch loader."""

    if batch_size <= 0:
        raise DataError("batch_size must be positive")
    if num_workers < 0:
        raise DataError("num_workers must be non-negative")
    return DataLoader(
        PDERecordDataset(path, datasets=datasets),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_records,
    )
