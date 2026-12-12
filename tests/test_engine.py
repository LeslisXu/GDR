from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gdr_pde.data import collate_records
from gdr_pde.engine import (
    evaluate_loader,
    evaluate_rollout,
    load_checkpoint,
    save_checkpoint,
    supervised_loss,
    train_one_epoch,
)
from gdr_pde.metrics import mse, relative_l2_nrmse
from tests.helpers import valid_record


class ConstantModel(nn.Module):
    def __init__(self, value: float, aux_loss: float = 0.0):
        super().__init__()
        self.value = value
        self.aux_loss = aux_loss

    def forward(self, x, **kwargs):
        del kwargs
        return SimpleNamespace(
            sample=[torch.full_like(channel, self.value) for channel in x],
            aux_loss=x[0].new_tensor(self.aux_loss),
            moe_info=None,
        )


class TrainableConstantModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, **kwargs):
        del kwargs
        return SimpleNamespace(
            sample=[
                torch.zeros_like(channel) + self.value
                for channel in x
            ],
            aux_loss=None,
            moe_info=None,
        )


def test_metrics_are_zero_for_equal_tensors():
    target = torch.randn(2, 1, 1, 4, 4)

    assert mse(target, target).item() == 0.0
    assert relative_l2_nrmse(target, target).item() == 0.0


def test_supervised_loss_uses_only_prediction_frames():
    batch = collate_records([valid_record()])
    model = ConstantModel(value=0.0, aux_loss=2.0)

    result = supervised_loss(
        model,
        batch,
        prediction_start=1,
        aux_loss_weight=0.1,
    )

    expected_mse = batch.targets[:, :, 1:].square().mean()
    assert torch.allclose(result.mse, expected_mse)
    assert torch.allclose(result.auxiliary, torch.tensor(2.0))
    assert torch.allclose(result.total, expected_mse + 0.2)
    assert result.prediction.shape == batch.targets.shape


def test_supervised_loss_rejects_empty_prediction_slice():
    batch = collate_records([valid_record()])

    with pytest.raises(ValueError, match="prediction_start"):
        supervised_loss(
            ConstantModel(0.0),
            batch,
            prediction_start=2,
            aux_loss_weight=0.0,
        )


def test_train_one_epoch_updates_parameter():
    batch = collate_records([valid_record()])
    model = TrainableConstantModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    before = model.value.detach().clone()

    metrics = train_one_epoch(
        model,
        [batch],
        optimizer,
        device=torch.device("cpu"),
        prediction_start=1,
        aux_loss_weight=0.0,
        gradient_accumulation=1,
    )

    assert not torch.equal(model.value.detach(), before)
    assert metrics["loss"] >= 0.0
    assert metrics["mse"] >= 0.0


def test_evaluation_returns_macro_dataset_metrics():
    loader = [
        collate_records([valid_record(dataset="ks")]),
        collate_records([valid_record(dataset="diff")]),
    ]

    metrics = evaluate_loader(
        ConstantModel(value=0.0),
        loader,
        device=torch.device("cpu"),
        prediction_start=1,
    )

    assert set(metrics) >= {"mse", "nrmse", "macro_nrmse", "datasets"}
    assert set(metrics["datasets"]) == {"ks", "diff"}
    assert metrics["macro_nrmse"] == pytest.approx(
        sum(item["nrmse"] for item in metrics["datasets"].values()) / 2
    )


def test_checkpoint_round_trip(tmp_path):
    model = TrainableConstantModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model.value.data.fill_(3.5)
    path = tmp_path / "model.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=4,
        config={"model": {"name": "pde-custom"}},
        metrics={"nrmse": 0.25},
    )
    restored = TrainableConstantModel()

    metadata = load_checkpoint(path, model=restored)

    assert restored.value.item() == pytest.approx(3.5)
    assert metadata["epoch"] == 4
    assert metadata["metrics"]["nrmse"] == pytest.approx(0.25)


def test_train_one_epoch_supports_cpu_bfloat16():
    batch = collate_records([valid_record()])
    model = TrainableConstantModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    metrics = train_one_epoch(
        model,
        [batch],
        optimizer,
        device=torch.device("cpu"),
        prediction_start=1,
        aux_loss_weight=0.0,
        gradient_accumulation=1,
        autocast_dtype=torch.bfloat16,
    )

    assert metrics["loss"] >= 0.0


def test_evaluate_rollout_feeds_predictions_for_requested_steps():
    record = valid_record(dataset="kdv")
    record["rollout_target"] = record["target"][:, -1:].repeat(1, 2, 1, 1)
    batch = collate_records([record])

    metrics = evaluate_rollout(
        ConstantModel(value=0.0),
        [batch],
        device=torch.device("cpu"),
        rollout_steps=2,
    )

    assert metrics["rollout_steps"] == 2
    assert metrics["samples"] == 1
    assert metrics["nrmse"] >= 0.0
