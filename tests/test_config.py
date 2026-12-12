from pathlib import Path

import pytest

from gdr_pde.config import ConfigError, load_config


def test_load_config_resolves_sections(tmp_path: Path):
    path = tmp_path / "run.yaml"
    path.write_text(
        """
model:
  name: pde-s
  sample_size: 32
  num_timesteps: 2
  patch_size: 4
data:
  root: data
  datasets: [gs_alpha, diff]
optimization:
  epochs: 2
evaluation:
  rollout_steps: 1
""".strip(),
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.model.name == "pde-s"
    assert config.model.sample_size == 32
    assert config.data.datasets == ("gs_alpha", "diff")
    assert config.optimization.epochs == 2
    assert config.evaluation.rollout_steps == 1


def test_load_config_rejects_unknown_model(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "model: {name: unknown}\n"
        "data: {}\n"
        "optimization: {}\n"
        "evaluation: {}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="unknown model"):
        load_config(path)


def test_load_config_rejects_missing_section(tmp_path: Path):
    path = tmp_path / "missing.yaml"
    path.write_text(
        "model: {name: pde-s}\n"
        "data: {}\n"
        "optimization: {}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="evaluation"):
        load_config(path)


def test_load_config_rejects_invalid_values(tmp_path: Path):
    path = tmp_path / "invalid.yaml"
    path.write_text(
        "model: {name: pde-s, patch_size: 0}\n"
        "data: {batch_size: 0}\n"
        "optimization: {epochs: 0, precision: fp8}\n"
        "evaluation: {prediction_start: -1}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_config(path)
