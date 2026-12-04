"""Fit outlier thresholds on training observations only."""
import numpy as np
from sklearn.ensemble import IsolationForest


def fit_iqr(X, multiplier=1.5):
    q1,q3=X.quantile(.25),X.quantile(.75); spread=q3-q1
    return q1-multiplier*spread,q3+multiplier*spread


def flag_iqr(X,bounds):
    lower,upper=bounds
    return (X.lt(lower)|X.gt(upper))  # Investigate; do not automatically remove valid extremes.


def fit_zscore(X):
    return X.mean(),X.std(ddof=0).replace(0,np.nan)


def flag_zscore(X,params,threshold=3):
    mean,sd=params; return ((X-mean)/sd).abs()>threshold


def isolation_forest(X_train,seed=42):
    # Supply numeric, imputed training features.
    return IsolationForest(random_state=seed).fit(X_train)
