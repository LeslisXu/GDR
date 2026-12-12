import gc
import warnings

import pytest
import torch

from gdr_pde.config import ModelConfig
from gdr_pde.models import build_model, count_parameters
from gdr_pde.models.dense import PDEImpl
from tests.helpers import synthetic_model_kwargs


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("pde-s", 46_566_768),
        ("pde-b", 178_965_184),
        ("pde-s-pm", 62_662_752),
        ("pde-b-pm", 242_164_128),
    ],
)
def test_dense_parameter_counts(name: str, expected: int):
    model = build_model(ModelConfig(name=name))

    assert count_parameters(model) == (expected, expected)

    del model
    gc.collect()


def test_tiny_dense_forward():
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
    ).eval()

    with torch.inference_mode():
        output = model(**synthetic_model_kwargs(size=16))

    assert output.shape == (1, 1, 2, 16, 16)
    assert torch.isfinite(output).all()


def test_custom_dense_registry_builds_tiny_impl():
    model = build_model(
        ModelConfig(
            name="pde-custom",
            sample_size=16,
            args={
                "window_size": 2,
                "hidden_size": 16,
                "depth": [1, 1, 1],
                "num_heads": 4,
                "mlp_ratio": 2,
                "learn_sigma": False,
            },
        )
    )

    assert isinstance(model, PDEImpl)


def test_dense_construction_emits_no_meshgrid_warning():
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
        )
