# Method selection

| Objective | Method | Main considerations |
|---|---|---|
| Describe numeric variables | Mean, SD, median, IQR | Distribution, missingness and units |
| Compare independent means | Welch t-test | Independent units, sampling distribution |
| Compare paired means | Paired t-test | Matched observations, distribution of differences |
| Compare independent rank distributions | Mann–Whitney U / Kruskal–Wallis | Similar shape needed for location interpretation |
| Compare multiple means | ANOVA | Independence, equal variance, residual distribution |
| Categorical association | Chi-square / Fisher exact | Counts, expected frequency, independence |
| Linear / monotonic association | Pearson / Spearman | Outliers, paired observations |
| Continuous outcome | OLS / quantile regression | Functional form, residuals, dependence |
| Binary outcome | Logistic regression | Separation, calibration, covariates |
| Counts | Poisson / negative binomial | Dispersion, exposure, zero inflation |
| Questionnaire structure | Alpha, EFA, SEM | Item coding, dimensionality, ordinal measurement and fit |
| Predict categories | Classifier | Macro F1, balanced accuracy, class prevalence |
| Predict continuous values | Regressor | MAE, RMSE, R², residual structure |
| Forecast future values | Rolling-origin evaluation | Chronology and information availability |
| Cluster observations | K-means, DBSCAN, hierarchical | Scaling, stability and domain meaning |
| Treatment effects | Causal identification and DML | Confounding, overlap, identification assumptions |

- Report confidence intervals and effect sizes alongside p-values; correct for multiplicity within planned families of tests.
- A normality-test p-value does not prove normality. Inspect distributions and residual plots.
- Observed data alone cannot establish MAR versus MNAR. Document missingness assumptions and sensitivity analyses.
- Survey-weighted means are point estimates only; design-correct inference requires weights, strata and PSUs.
- Use group splits for shared subjects, chronological splits for temporal predictions and external cohorts for transportability.
- Tune within training folds. Use nested validation for tuning-procedure assessment. Do not repeatedly select against the final test set.
- For correlated test units use group/block bootstrap, not independent-row bootstrap.
- SHAP and feature importance explain predictions, not causal mechanisms.
