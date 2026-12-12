import gc
from pathlib import Path

import pytest
import yaml

from gdr_pde.config import load_config
from gdr_pde.models import build_model, count_parameters

EXPECTED = {
    "gdr_s.yaml": ("gdr-s", 61_055_096),
    "gdr_b.yaml": ("gdr-b", 236_843_208),
    "pde_s.yaml": ("pde-s", 46_566_768),
    "pde_b.yaml": ("pde-b", 178_965_184),
    "pde_s_param_matched.yaml": ("pde-s-pm", 62_662_752),
    "pde_b_param_matched.yaml": ("pde-b-pm", 242_164_128),
}
FIVE_TASKS = ["gs_alpha", "diff", "burgers", "kdv", "ks"]


@pytest.mark.parametrize("filename", EXPECTED)
def test_paper_preset_builds_expected_model(filename: str):
    name, expected = EXPECTED[filename]

    config = load_config(Path("configs") / filename)
    model = build_model(config.model)

    assert config.model.name == name
    assert config.data.datasets == tuple(FIVE_TASKS)
    assert count_parameters(model) == (expected, expected)
    del model
    gc.collect()


def test_five_task_selection_is_exact():
    document = yaml.safe_load(
        Path("configs/data/five_tasks.yaml").read_text(encoding="utf-8")
    )

    assert document == {"datasets": FIVE_TASKS}


@pytest.mark.parametrize(
    ("filename", "batch_size", "epochs", "learning_rate"),
    [
        ("gdr_s.yaml", 48, 100, 3.0e-4),
        ("gdr_b.yaml", 20, 120, 4.0e-5),
        ("pde_s.yaml", 48, 100, 4.0e-5),
        ("pde_b.yaml", 8, 100, 4.0e-5),
        ("pde_s_param_matched.yaml", 48, 100, 3.0e-4),
        ("pde_b_param_matched.yaml", 20, 100, 4.0e-5),
    ],
)
def test_paper_preset_records_training_settings(
    filename: str,
    batch_size: int,
    epochs: int,
    learning_rate: float,
):
    config = load_config(Path("configs") / filename)

    assert config.data.batch_size == batch_size
    assert config.optimization.epochs == epochs
    assert config.optimization.learning_rate == pytest.approx(learning_rate)
    assert config.optimization.gradient_accumulation == 8
    assert config.optimization.precision == "bf16"


def test_reviewer_documentation_and_license_files_exist():
    readme = Path("README.md").read_text(encoding="utf-8")
    license_text = Path("LICENSE").read_text(encoding="utf-8")
    notice = Path("NOTICE").read_text(encoding="utf-8")
    citation = yaml.safe_load(
        Path("CITATION.cff").read_text(encoding="utf-8")
    )
    data_guide = Path("docs/data_format.md").read_text(encoding="utf-8")

    for heading in (
        "Installation",
        "Quick smoke test",
        "Model presets",
        "Training",
        "Evaluation",
        "Parameter-matched controls",
        "License",
    ):
        assert heading in readme
    assert "Apache License" in license_text
    assert "PDE-Transformer" in notice
    assert citation["title"].startswith("Gradient-Density Routing")
    assert citation["authors"] == [{"name": "Anonymous"}]
    assert "rollout_target" in data_guide


def test_smoke_config_builds_tiny_dense_model():
    config = load_config(Path("configs/smoke_tiny.yaml"))

    model = build_model(config.model)

    assert config.model.name == "pde-custom"
    assert count_parameters(model)[0] < 1_000_000
