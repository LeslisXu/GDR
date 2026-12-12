import gc
import warnings

import pytest
import torch

from gdr_pde.config import ModelConfig
from gdr_pde.models import build_model, count_parameters
from gdr_pde.models.coordinate import top_fraction_mask
from gdr_pde.models.gdr_moe import PDEImpl
from tests.helpers import synthetic_model_kwargs


def test_top_fraction_mask_selects_exact_half():
    scores = torch.arange(16, dtype=torch.float32).view(1, 16)

    mask = top_fraction_mask(scores, ratio=0.5)

    assert mask.dtype == torch.bool
    assert mask.sum().item() == 8
    assert mask[0, -1]
    assert not mask[0, 0]


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.1])
def test_top_fraction_mask_rejects_invalid_ratio(ratio: float):
    with pytest.raises(ValueError, match="ratio"):
        top_fraction_mask(torch.ones(1, 8), ratio=ratio)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("gdr-s", 61_055_096),
        ("gdr-b", 236_843_208),
    ],
)
def test_gdr_parameter_counts(name: str, expected: int):
    model = build_model(ModelConfig(name=name))

    assert count_parameters(model) == (expected, expected)

    del model
    gc.collect()


def test_tiny_gdr_forward_exposes_routing():
    model = PDEImpl(
        num_timesteps=2,
        window_size=2,
        patch_size=4,
        hidden_size=16,
        depth=(1, 1, 1),
        num_heads=4,
        mlp_ratio=2,
        learn_sigma=False,
        periodic=True,
        use_carrier_tokens=False,
        num_shared_experts=1,
        num_routed_experts=2,
        top_k=1,
        gradient_route_ratio=0.5,
        gradient_score_mode="grad+lap",
    ).eval()

    with torch.inference_mode():
        output = model(**synthetic_model_kwargs(size=16))

    assert output.shape == (1, 1, 2, 16, 16)
    assert torch.isfinite(output).all()
    info = model.latest_moe_info
    assert info["mode"] == "gradient_moe"
    assert torch.isfinite(info["aux_loss"])
    split = info["split"]
    assert split["n_tokens_high"] + split["n_tokens_low"] == split["n_tokens_total"]
    assert split["n_tokens_high"] == split["n_tokens_low"]


def test_custom_gdr_registry_builds_tiny_impl():
    model = build_model(
        ModelConfig(
            name="gdr-custom",
            sample_size=16,
            args={
                "window_size": 2,
                "hidden_size": 16,
                "depth": [1, 1, 1],
                "num_heads": 4,
                "mlp_ratio": 2,
                "learn_sigma": False,
                "num_shared_experts": 1,
                "num_routed_experts": 2,
                "top_k": 1,
            },
        )
    )

    assert isinstance(model, PDEImpl)


def test_gdr_construction_emits_no_meshgrid_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message="torch.meshgrid: in an upcoming release",
            category=UserWarning,
        )
        PDEImpl(
            num_timesteps=2,
            window_size=2,
            patch_size=4,
            hidden_size=16,
            depth=(1, 1, 1),
            num_heads=4,
            mlp_ratio=2,
            learn_sigma=False,
            periodic=True,
            use_carrier_tokens=False,
            num_shared_experts=1,
            num_routed_experts=2,
            top_k=1,
        )
