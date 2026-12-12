"""Shared layers used by the standalone dense implementation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LayerNorm2d(nn.LayerNorm):
    """Layer normalization over channels for NCHW tensors."""

    def __init__(self, num_channels, eps=1e-6, affine=True):
        super().__init__(
            num_channels,
            eps=eps,
            elementwise_affine=affine,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(
            x,
            self.normalized_shape,
            self.weight,
            self.bias,
            self.eps,
        )
        return x.permute(0, 3, 1, 2)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (
        x * (1 + scale.unsqueeze(-1).unsqueeze(-1))
        + shift.unsqueeze(-1).unsqueeze(-1)
    )


class FinalLayer(nn.Module):
    """Adaptive-normalized convolutional projection."""

    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = LayerNorm2d(
            hidden_size,
            affine=False,
            eps=1e-6,
        )
        self.out_proj = nn.Conv2d(
            hidden_size,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.out_proj(
            modulate(self.norm_final(x), shift, scale)
        )


def precompute_freqs_cis_2d(
    dim: int,
    end: int,
    theta: float = 10000.0,
    scale=1.0,
    use_cls=False,
):
    del scale
    height = int(end ** 0.5)
    flat_patch_pos = torch.arange(0 if not use_cls else -1, end)
    x_pos = flat_patch_pos % height
    y_pos = flat_patch_pos // height
    freqs = 1.0 / (
        theta
        ** (
            torch.arange(0, dim, 4)[: (dim // 4)].float()
            / dim
        )
    )
    x_freqs = torch.outer(x_pos, freqs).float()
    y_freqs = torch.outer(y_pos, freqs).float()
    x_cis = torch.polar(torch.ones_like(x_freqs), x_freqs)
    y_cis = torch.polar(torch.ones_like(y_freqs), y_freqs)
    freqs_cis = torch.cat(
        [x_cis.unsqueeze(dim=-1), y_cis.unsqueeze(dim=-1)],
        dim=-1,
    )
    return freqs_cis.reshape(
        end if not use_cls else end + 1,
        -1,
    )


def reshape_for_broadcast(
    freqs_cis: torch.Tensor,
    x: torch.Tensor,
):
    if freqs_cis.shape[-1] == x.shape[-1]:
        shape = [
            1 if index in (0, 2) else dimension
            for index, dimension in enumerate(x.shape)
        ]
    else:
        shape = [
            1 if index == 0 else dimension
            for index, dimension in enumerate(x.shape)
        ]
    return freqs_cis.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
):
    xq_complex = torch.view_as_complex(
        xq.float().reshape(*xq.shape[:-1], -1, 2)
    )
    xk_complex = torch.view_as_complex(
        xk.float().reshape(*xk.shape[:-1], -1, 2)
    )
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_complex)
    xq_out = torch.view_as_real(xq_complex * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_complex * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class Mlp(nn.Module):
    """Two-layer feed-forward block."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        original_size = x.size()
        x = x.view(-1, original_size[-1])
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x.view(original_size)
