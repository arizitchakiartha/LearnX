# LearnX

A domain-independent Python toolkit for statistical analysis, machine learning, deep learning and reproducible research.

## Repository structure

| Directory | Contents |
|---|---|
| `configs/` | Dataset paths, targets, models and split settings |
| `notebooks/` | Progressive learning workflows |
| `scripts/` | Data generation and statistical execution |
| `src/data/` | Loading, acquisition, validation, preprocessing, feature engineering |
| `src/statistics/` | Descriptive statistics, inference, diagnostics, survey and causal methods |
| `src/machine_learning/` | Models, training, tuning, validation, ensembles and clustering |
| `src/deep_learning/` | CNNs, transfer learning and image training |
| `src/time_series/` | Rolling forecasts |
| `src/explainability/` | Permutation importance and SHAP |
| `src/evaluation/` | Metrics, uncertainty, robustness, ablation and efficiency |
| `src/visualization/` | Figures and performance plots |
| `src/utils/` | Seeds, provenance, model persistence and table export |
| `docs/` | Method selection and file index |
| `tests/` | Automated tests |
| `outputs/` | Generated results |

## Installation (Python 3.10+)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Use `requirements-tested.txt` for the verified core package versions.

## Execution

```bash
python -m scripts.generate_learning_data
python -m scripts.run_statistics
python -m src.machine_learning.train --config configs/classification.json
python -m src.machine_learning.train --config configs/regression.json
python -m src.time_series.time_series --data data/raw/research_data.csv --date date --target outcome
```

Edit dataset paths, targets, excluded columns and split strategies in `configs/`. Generated learning data are synthetic; do not report their results as empirical findings.

## Additional methods

```bash
pip install -r requirements-optional.txt
python -m src.deep_learning.vision_train --data data/raw/images --model resnet18 --epochs 10
```

Image layout: `data/raw/images/{train,val,test}/{class_name}/image.jpg`.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
jupyter lab
```

[File index](docs/file_index.md) · [Method selection](docs/method_selection.md) · [Research workflow](docs/research_workflow.md) · [Validation status](docs/validation_status.md)
