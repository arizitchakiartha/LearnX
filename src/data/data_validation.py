"""Inspect data quality without silently deleting observations."""
import pandas as pd


def audit_data(df):
    return pd.DataFrame({"column":df.columns, "dtype":df.dtypes.astype(str).values,
        "missing_count":df.isna().sum().values,"missing_fraction":df.isna().mean().values,
        "unique_count":df.nunique().values})


def validate_schema(df, required, unique_key=None):
    missing=set(required)-set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty or not df.columns.is_unique: raise ValueError("Empty data or repeated column names")
    if unique_key is not None and (df[unique_key].isna().any() or df[unique_key].duplicated().any()):
        raise ValueError("Key must be complete and unique")
    return {"rows":len(df),"duplicate_rows":int(df.duplicated().sum())}


def shared_identifiers(train,test,key):
    # Use participant, specimen or source identifiers, not arbitrary row indices.
    return set(train[key].dropna()) & set(test[key].dropna())


def missingness_by_group(df,group,column):
    # Association is diagnostic only; observed data cannot establish MAR vs MNAR.
    return df[column].isna().groupby(df[group]).mean()
