"""Run statistical inference; edit column names and formulas for your study."""
import argparse
from pathlib import Path
import pandas as pd
from src.data.data_loader import load_data
from src.statistics.statistical_analysis import (correlation_test, compare_two_groups,
    compare_multiple_groups, chi_square_test, fit_ols, fit_logistic, fit_quantile)
from src.statistics.assumptions import ols_diagnostics
from src.statistics.descriptive_statistics import describe_data

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data",default="data/raw/research_data.csv"); a=p.parse_args()
    df=load_data(a.data); out=Path("outputs/statistics"); out.mkdir(parents=True,exist_ok=True)
    describe_data(df,out)
    tests={"correlation":correlation_test(df,"feature_1","outcome"),
           "two_groups":compare_two_groups(df,"outcome","category","A","B"),
           "multiple_groups":compare_multiple_groups(df,"outcome","category"),
           "chi_square":chi_square_test(df,"category","class_label")}
    pd.DataFrame(tests).T.to_csv(out/"hypothesis_tests.csv")
    models={"ols":fit_ols(df,"outcome ~ feature_1 + feature_2 + C(category)"),
            "logit":fit_logistic(df,"class_label ~ feature_1 + feature_2 + C(category)"),
            "quantile":fit_quantile(df,"outcome ~ feature_1 + feature_2",q=.1)}
    for name,m in models.items():
        (out/f"{name}.txt").write_text(m.summary().as_text())
        pd.concat([m.params.rename("estimate"),m.pvalues.rename("p_value"),m.conf_int().rename(columns={0:"ci_lower",1:"ci_upper"})],axis=1).to_csv(out/f"{name}_coefficients.csv")
    print(ols_diagnostics(models["ols"])); print(tests)
