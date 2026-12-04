"""Clean data, create leakage-safe splits and build sklearn preprocessing."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def clean_data(df, target):
    df = df.copy().replace([np.inf, -np.inf], np.nan)
    # TODO: apply dataset-specific missing-value codes, units and plausible ranges.
    # Do not remove duplicates blindly: repeated participant/group observations may be valid.
    if target not in df.columns:
        raise ValueError(f"Target {target!r} not found. Available: {list(df.columns)}")
    return df.dropna(subset=[target]).reset_index(drop=True)


def split_data(df, cfg):
    target = cfg["target"]
    y = df[target]
    # TODO: remove IDs, future information, target-derived features and post-outcome data.
    drops = [target, *cfg.get("drop_columns", [])]
    X = df.drop(columns=drops, errors="ignore")
    mode = cfg.get("split", "random")
    test_size, seed = cfg.get("test_size", .2), cfg.get("seed", 42)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if mode == "group":
        # Keep participants, sites or study IDs separate across splits.
        groups = df[cfg["group_column"]]
        if groups.isna().any():
            raise ValueError("Group IDs must not be missing")
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size,
                                            random_state=seed).split(X, y, groups))
    elif mode == "time":
        # Split whole timestamps; never randomly split a forecasting task.
        dates = pd.to_datetime(df[cfg["date_column"]], errors="raise")
        if dates.isna().any():
            raise ValueError("Dates must not be missing")
        unique = np.sort(dates.unique())
        if len(unique) < 2:
            raise ValueError("Need at least two unique dates")
        cut = max(1, min(len(unique)-1, int(len(unique)*(1-test_size))))
        train, test = np.flatnonzero(dates < unique[cut]), np.flatnonzero(dates >= unique[cut])
    elif mode == "random":
        stratify = y if cfg["task"] == "classification" else None
        train, test = train_test_split(np.arange(len(df)), test_size=test_size,
                                      random_state=seed, stratify=stratify)
    else:
        raise ValueError("split must be random, group or time")
    # Remove split metadata by default. Derive permitted date features separately.
    X = X.drop(columns=[cfg.get("group_column"), cfg.get("date_column")], errors="ignore")
    if X.shape[1] == 0:
        raise ValueError("No input features left")
    if cfg["task"] == "classification":
        if y.iloc[train].nunique() < 2 or not set(y.iloc[test]).issubset(set(y.iloc[train])):
            raise ValueError("Training classes insufficient or unseen classes in test. Review split.")
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]


def build_preprocessor(X):
    # Fit this only on TRAINING data via the model pipeline.
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    # Dense one-hot output is convenient for these small-data workflows; change for large data.
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", num, numeric), ("categorical", cat, categorical)])
