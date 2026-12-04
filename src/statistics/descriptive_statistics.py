"""Descriptive statistics, data quality, frequencies and correlations."""
from pathlib import Path
import pandas as pd


def describe_data(df, output_dir):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    df.describe(include="all").T.to_csv(out / "descriptive_statistics.csv")
    pd.DataFrame({"dtype": df.dtypes.astype(str), "missing_n": df.isna().sum(),
                  "missing_pct": df.isna().mean()*100, "unique_n": df.nunique()}).to_csv(out / "data_quality.csv")
    numeric = df.select_dtypes(include="number")
    numeric.corr(method="pearson").to_csv(out / "pearson_correlation.csv")
    numeric.corr(method="spearman").to_csv(out / "spearman_correlation.csv")
    # Use a single table for categorical frequencies.
    frequencies = pd.DataFrame([{"variable": str(c), "category": str(v), "count": n,
                                "percent": n/len(df)*100}
                               for c in df.select_dtypes(exclude="number")
                               for v,n in df[c].value_counts(dropna=False).items()])
    frequencies.to_csv(out / "category_frequencies.csv", index=False)
    print("Exact duplicate rows (review before removal):", df.duplicated().sum())
    # TODO: for complex survey data, use supplied survey weights, strata and clusters.
