"""Deterministic transformations and fold-safe feature selection."""
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, f_regression, RFE
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.decomposition import PCA


def date_features(df,column):
    out=df.copy(); date=pd.to_datetime(out.pop(column),errors="raise")
    out["month"]=date.dt.month; out["weekday"]=date.dt.dayofweek
    return out


def interaction(df,left,right):
    out=df.copy(); out[f"{left}_x_{right}"]=out[left]*out[right]; return out


def select_features(task,k=5):
    # Insert after preprocessing and before model in Pipeline; k <= transformed feature count.
    return SelectKBest(f_classif if task=="classification" else f_regression,k=k)


def recursive_selection(task,k=5):
    estimator=LogisticRegression(max_iter=1000) if task=="classification" else Ridge()
    return RFE(estimator,n_features_to_select=k)


def pca(n_components=.95):
    return PCA(n_components=n_components)  # Scale first, fit within training folds.
