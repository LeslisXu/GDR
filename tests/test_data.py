from pathlib import Path

import pytest
import torch

from gdr_pde.data import (
    DataError,
    PDEBatch,
    PDERecordDataset,
    collate_records,
    make_loader,
)
from tests.helpers import valid_record


def test_collate_converts_channel_axis_to_model_lists():
    batch = collate_records([valid_record(), valid_record()])

    assert isinstance(batch, PDEBatch)
    assert batch.inputs.shape == (2, 1, 2, 16, 16)
    kwargs = batch.model_kwargs()
    assert len(kwargs["x"]) == 1
    assert kwargs["x"][0].shape == (2, 2, 16, 16)
    assert kwargs["pde_parameters"][0].shape == (2, 1)
    assert kwargs["t"][0].shape == (2,)


def test_batch_to_preserves_dataset_labels():
    batch = collate_records(
        [valid_record(dataset="diff"), valid_record(dataset="ks")]
    )

    moved = batch.to(torch.device("cpu"))

    assert moved.datasets == ("diff", "ks")
    assert moved.inputs.device.type == "cpu"


def test_dataset_loads_valid_records(tmp_path: Path):
    path = tmp_path / "train.pt"
    torch.save([valid_record(dataset="burgers")], path)

    dataset = PDERecordDataset(path)

    assert len(dataset) == 1
    assert dataset[0]["dataset"] == "burgers"


def test_dataset_rejects_shape_mismatch(tmp_path: Path):
    record = valid_record()
    record["target"] = torch.randn(1, 2, 8, 8)
    path = tmp_path / "bad.pt"
    torch.save([record], path)

    with pytest.raises(DataError, match="input and target"):
        PDERecordDataset(path)


def test_dataset_rejects_nonfinite_input(tmp_path: Path):
    record = valid_record()
    record["input"][0, 0, 0, 0] = float("nan")
    path = tmp_path / "nan.pt"
    torch.save([record], path)

    with pytest.raises(DataError, match="finite"):
        PDERecordDataset(path)


def test_dataset_rejects_missing_key(tmp_path: Path):
    record = valid_record()
    del record["simulation_dt"]
    path = tmp_path / "missing.pt"
    torch.save([record], path)

    with pytest.raises(DataError, match="simulation_dt"):
        PDERecordDataset(path)


def test_make_loader_collates_records(tmp_path: Path):
    path = tmp_path / "train.pt"
    torch.save([valid_record(), valid_record()], path)

    loader = make_loader(path, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    assert isinstance(batch, PDEBatch)
    assert batch.inputs.shape[0] == 2


def test_make_loader_filters_selected_datasets(tmp_path: Path):
    path = tmp_path / "train.pt"
    torch.save(
        [
            valid_record(dataset="gs_alpha"),
            valid_record(dataset="fisher"),
        ],
        path,
    )

    loader = make_loader(
        path,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        datasets=("gs_alpha",),
    )
    batch = next(iter(loader))

    assert batch.datasets == ("gs_alpha",)


def test_toy_generator_writes_valid_splits(tmp_path: Path):
    from scripts.make_toy_data import write_toy_splits

    write_toy_splits(
        output=tmp_path,
        train_samples=2,
        val_samples=1,
        test_samples=1,
        size=16,
        channels=1,
        seed=5,
    )

    assert len(PDERecordDataset(tmp_path / "train.pt")) == 2
    assert len(PDERecordDataset(tmp_path / "val.pt")) == 1
    assert len(PDERecordDataset(tmp_path / "test.pt")) == 1


def test_collate_preserves_optional_rollout_targets():
    record = valid_record()
    record["rollout_target"] = record["target"][:, -1:].repeat(1, 3, 1, 1)

    batch = collate_records([record])

    assert batch.rollout_targets.shape == (1, 1, 3, 16, 16)
