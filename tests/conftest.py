from pathlib import Path

import pytest

from scripts.make_toy_data import write_toy_splits


@pytest.fixture
def toy_root(tmp_path: Path) -> Path:
    root = tmp_path / "toy"
    write_toy_splits(
        output=root,
        train_samples=2,
        val_samples=1,
        test_samples=1,
        size=16,
        channels=1,
        seed=19,
    )
    return root


@pytest.fixture
def tiny_config(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.yaml"
    path.write_text(
        """
model:
  name: pde-custom
  sample_size: 16
  num_timesteps: 2
  patch_size: 4
  periodic: true
  carrier_token_active: false
  args:
    window_size: 2
    hidden_size: 16
    depth: [1, 1, 1]
    num_heads: 4
    mlp_ratio: 2
    learn_sigma: false
data:
  root: .
  train_file: train.pt
  val_file: val.pt
  test_file: test.pt
  datasets: [gs_alpha, diff, burgers, kdv, ks]
  batch_size: 1
  num_workers: 0
optimization:
  epochs: 1
  learning_rate: 0.001
  weight_decay: 0.0
  gradient_accumulation: 1
  aux_loss_weight: 0.1
  precision: fp32
  seed: 3
evaluation:
  rollout_steps: 1
  prediction_start: 1
""".strip(),
        encoding="utf-8",
    )
    return path
