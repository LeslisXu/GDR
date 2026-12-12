"""Numerically stable prediction metrics."""

from __future__ import annotations

import torch
from torch import Tensor


def mse(prediction: Tensor, target: Tensor) -> Tensor:
    """Return element-wise mean squared error."""

    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    return torch.mean((prediction - target) ** 2)


def relative_l2_per_sample(
    prediction: Tensor,
    target: Tensor,
    eps: float = 1.0e-12,
) -> Tensor:
    """Return relative L2 error for every batch item."""

    if prediction.shape != target.shape:
        raise ValueError("prediction and target shapes must match")
    if prediction.ndim < 2:
        raise ValueError("prediction must include a batch dimension")
    error = torch.linalg.vector_norm(
        (prediction - target).flatten(1),
        dim=1,
    )
    scale = torch.linalg.vector_norm(
        target.flatten(1),
        dim=1,
    ).clamp_min(eps)
    return error / scale


def relative_l2_nrmse(
    prediction: Tensor,
    target: Tensor,
    eps: float = 1.0e-12,
) -> Tensor:
    """Return batch-mean relative L2 nRMSE."""

    return relative_l2_per_sample(
        prediction,
        target,
        eps=eps,
    ).mean()
