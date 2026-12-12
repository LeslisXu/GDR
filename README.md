# Gradient-Density Routing for Region-Heterogeneous PDE Foundation Models

Anonymous AAAI-27 research artifact containing the paper's Gradient-Density
Routing (GDR) models, dense PDE-Transformer controls, and minimal supervised
training and evaluation code. Datasets and pretrained weights are not included.

## Installation

Python 3.10 or newer is required. A CUDA-enabled PyTorch installation is
recommended for the paper-scale presets.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Quick smoke test

The following CPU-only test creates synthetic records outside the repository,
checks a forward pass, trains for one epoch, and evaluates the saved checkpoint.

```bash
python scripts/make_toy_data.py --output /tmp/gdr_toy --size 16
gdr-inspect --config configs/smoke_tiny.yaml --forward --device cpu
gdr-train --config configs/smoke_tiny.yaml --data-root /tmp/gdr_toy \
  --output-dir /tmp/gdr_run --device cpu
gdr-evaluate --config configs/smoke_tiny.yaml --data-root /tmp/gdr_toy \
  --checkpoint /tmp/gdr_run/best.pt --output /tmp/gdr_eval.json \
  --device cpu
```

## Model presets

All counts include trainable parameters and are checked automatically by the
test suite.

| Config | Model | Parameters | Epochs | Batch | Learning rate |
| --- | --- | ---: | ---: | ---: | ---: |
| `configs/gdr_s.yaml` | GDR-S | 61,055,096 | 100 | 48 | 3e-4 |
| `configs/gdr_b.yaml` | GDR-B | 236,843,208 | 120 | 20 | 4e-5 |
| `configs/pde_s.yaml` | PDE-S | 46,566,768 | 100 | 48 | 4e-5 |
| `configs/pde_b.yaml` | PDE-B | 178,965,184 | 100 | 8 | 4e-5 |
| `configs/pde_s_param_matched.yaml` | PDE-S-PM | 62,662,752 | 100 | 48 | 3e-4 |
| `configs/pde_b_param_matched.yaml` | PDE-B-PM | 242,164,128 | 100 | 20 | 4e-5 |

The paper experiments select exactly `gs_alpha`, `diff`, `burgers`, `kdv`, and
`ks`; records with other `dataset` labels are excluded by the loader. The public
artifact uses external PyTorch tensor records so it does not depend on private
data infrastructure. See [the data contract](docs/data_format.md).

## Training

For example, train GDR-S for its configured 100 epochs on prepared splits:

```bash
gdr-train --config configs/gdr_s.yaml --data-root DATA_ROOT \
  --output-dir RUN_DIRECTORY --device cuda
```

`DATA_ROOT` must contain `train.pt`, `val.pt`, and `test.pt`. Each run writes
`resolved_config.yaml`, `metrics.jsonl`, `best.pt`, and `last.pt` under the
chosen output directory. No network logger is enabled. Change `--config` to run
another preset; `--epochs` is available for short diagnostics.

## Evaluation

One-step evaluation reports sample-weighted MSE, relative L2 nRMSE, and the
equal-dataset macro average used for checkpoint selection:

```bash
gdr-evaluate --config configs/gdr_s.yaml --data-root DATA_ROOT \
  --checkpoint RUN_DIRECTORY/best.pt --output evaluation.json --device cuda
```

For autoregressive evaluation, set `evaluation.rollout_steps` above one in a
copy of the config and provide `rollout_target` in every record. The prediction
is fed back into the final history frame at each step.

## Parameter-matched controls

The dense controls keep the official PDE-S/PDE-B depth, attention, and MLP
definitions while changing only the hidden width: 96 to 112 for PDE-S-PM and
192 to 224 for PDE-B-PM. This gives 62,662,752 and 242,164,128 parameters,
respectively, within 2.7% of GDR-S and GDR-B, and isolates gains from a simple
increase in parameter count.

Inspect any count directly:

```bash
gdr-inspect --config configs/pde_s_param_matched.yaml --device cpu
gdr-inspect --config configs/pde_b_param_matched.yaml --device cpu
```

## Reproducibility scope

- Core GDR and dense model definitions are included under `src/gdr_pde/models/`.
- YAML files record architecture, optimizer, precision, and task selection.
- Checkpoints store model, optimizer, epoch, metrics, and resolved config.
- Data and pretrained checkpoints are intentionally excluded from the archive.
- Dataset preprocessing and normalization must match the paper setup before
  conversion to the documented tensor schema.

Run all local checks with:

```bash
python -m pytest -q
```

## Building the submission archive

The release scanner rejects private paths, credentials, personal email
addresses, large files, datasets, and checkpoints. The builder normalizes file
metadata so repeated builds are byte-identical.

```bash
gdr-hygiene .
python scripts/build_submission.py
```

## License

Released under the Apache License 2.0. See `LICENSE` and `NOTICE`.
