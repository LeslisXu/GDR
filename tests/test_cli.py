import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch


def run_module(name: str, *args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", name, *(str(item) for item in args)],
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    "module",
    (
        "gdr_pde.train",
        "gdr_pde.evaluate",
        "gdr_pde.inspect_model",
    ),
)
def test_cli_help(module: str):
    result = run_module(module, "--help")

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_inspect_tiny_model_with_forward(tiny_config: Path):
    result = run_module(
        "gdr_pde.inspect_model",
        "--config",
        tiny_config,
        "--device",
        "cpu",
        "--forward",
        "--size",
        "16",
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["model"] == "pde-custom"
    assert report["total_parameters"] > 0
    assert report["forward"]["shape"] == [1, 1, 2, 16, 16]
    assert report["forward"]["finite"]


def test_tiny_train_evaluate_round_trip(
    toy_root: Path,
    tiny_config: Path,
    tmp_path: Path,
):
    run_dir = tmp_path / "run"
    trained = run_module(
        "gdr_pde.train",
        "--config",
        tiny_config,
        "--data-root",
        toy_root,
        "--output-dir",
        run_dir,
        "--device",
        "cpu",
        "--epochs",
        "1",
    )

    assert trained.returncode == 0, trained.stderr
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "last.pt").is_file()
    assert (run_dir / "metrics.jsonl").is_file()
    history = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert history[0]["train"]["loss"] >= 0
    assert history[0]["validation"]["nrmse"] >= 0

    result_path = run_dir / "evaluation.json"
    evaluated = run_module(
        "gdr_pde.evaluate",
        "--config",
        tiny_config,
        "--data-root",
        toy_root,
        "--checkpoint",
        run_dir / "best.pt",
        "--output",
        result_path,
        "--device",
        "cpu",
    )

    assert evaluated.returncode == 0, evaluated.stderr
    metrics = json.loads(result_path.read_text())
    assert metrics["mse"] >= 0
    assert metrics["nrmse"] >= 0
    assert metrics["macro_nrmse"] >= 0


def test_precision_resolution_rejects_cpu_fp16():
    from gdr_pde.train import precision_dtype

    assert precision_dtype("fp32", torch.device("cpu")) is None
    assert precision_dtype("bf16", torch.device("cpu")) is torch.bfloat16
    with pytest.raises(ValueError, match="fp16"):
        precision_dtype("fp16", torch.device("cpu"))
