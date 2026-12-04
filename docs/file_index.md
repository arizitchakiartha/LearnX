# File index

| File | Contents |
|---|---|
| `src/data/acquisition.py` | Download a public CSV/JSON resource with a recorded source and checksum. |
| `src/data/data_loader.py` | Load CSV, Excel, Stata, SPSS or Parquet files. |
| `src/data/data_validation.py` | Inspect data quality without silently deleting observations. |
| `src/data/feature_engineering.py` | Deterministic transformations and fold-safe feature selection. |
| `src/data/outlier_detection.py` | Fit outlier thresholds on training observations only. |
| `src/data/preprocessing.py` | Clean data, create leakage-safe splits and build sklearn preprocessing. |
| `src/deep_learning/vision_models.py` | PyTorch image classifiers; optional dependencies. |
| `src/deep_learning/vision_train.py` | Image classification for general image classification. |
| `src/evaluation/ablation.py` | Compare predefined components under identical cross-validation folds. |
| `src/evaluation/efficiency.py` | Measure wall-clock prediction latency and serialized estimator size. |
| `src/evaluation/evaluation.py` | Classification, regression and probability-based evaluation. |
| `src/evaluation/robustness.py` | Evaluate fixed fitted models under explicitly defined input perturbations. |
| `src/evaluation/statistical_comparison.py` | Uncertainty for independent test units; paired predictions must align. |
| `src/evaluation/uncertainty.py` | Basic uncertainty workflows; use independent calibration data, never test data. |
| `src/explainability/explainability.py` | Model-agnostic permutation importance and optional tree SHAP. |
| `src/machine_learning/ensemble_models.py` | Voting and stacking estimators; base pipelines own preprocessing. |
| `src/machine_learning/imbalance.py` | Imbalanced classification; resampling is restricted to training folds. |
| `src/machine_learning/models.py` | Baseline and advanced tabular model definitions; enable names in JSON config. |
| `src/machine_learning/train.py` | Run tabular ML: python -m src.machine_learning.train --config configs/classification.json |
| `src/machine_learning/tuning.py` | Tune hyperparameters using training folds only. |
| `src/machine_learning/unsupervised.py` | Clustering and low-dimensional visualization for numeric feature matrices. |
| `src/machine_learning/validation.py` | Cross-validation strategies and nested validation. |
| `src/statistics/assumptions.py` | Diagnostics are evidence, not automatic pass/fail rules. |
| `src/statistics/causal_inference.py` | Cross-fitted partially linear treatment-effect estimation for independent units. |
| `src/statistics/descriptive_statistics.py` | Descriptive statistics, data quality, frequencies and correlations. |
| `src/statistics/inference.py` | Effect sizes, intervals, paired tests, count regression and study planning. |
| `src/statistics/statistical_analysis.py` | Independent workflows: select tests based on research question and study design. |
| `src/statistics/survey_analysis.py` | Questionnaire reliability and weighted descriptive statistics. |
| `src/time_series/time_series.py` | One-step-ahead forecasting: continuous observations (one regular time series). |
| `src/utils/libraries.py` | Quick reference: common research libraries and reproducibility helper. |
| `src/utils/model_export.py` | Save and load complete preprocessing/model pipelines. |
| `src/utils/report_generator.py` | Export research tables from actual experiment outputs. |
| `src/utils/reproducibility.py` | Record configuration, dataset fingerprint and software versions. |
| `src/visualization/visualization.py` | Save publication-style plots; edit titles, units and DPI for your paper. |
