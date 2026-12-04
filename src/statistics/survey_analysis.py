"""Questionnaire reliability and weighted descriptive statistics."""
import numpy as np


def cronbach_alpha(items):
    # Reverse-code negatively keyed items first. Complete-case approach.
    x=items.dropna(); k=x.shape[1]
    if k<2 or len(x)<2: raise ValueError("Need multiple items and respondents")
    total=x.sum(axis=1).var(ddof=1)
    if total<=0: raise ValueError("Total score variance must be positive")
    return k/(k-1)*(1-x.var(ddof=1).sum()/total)


def weighted_mean(values,weights):
    x,w=np.asarray(values,float),np.asarray(weights,float)
    keep=np.isfinite(x)&np.isfinite(w)
    if (w[keep]<0).any() or w[keep].sum()<=0: raise ValueError("Invalid weights")
    # Point estimate only. Survey SEs require strata, PSUs and design information.
    return float(np.average(x[keep],weights=w[keep]))


def exploratory_factor_analysis(items,n_factors=2):
    from factor_analyzer import FactorAnalyzer
    # Confirm ordinal vs continuous item assumptions before using Pearson-based EFA.
    model=FactorAnalyzer(n_factors=n_factors,rotation="oblimin")
    model.fit(items.dropna()); return model


def structural_equation_model(df,description):
    from semopy import Model
    # Specify measurement and structural paths from theory; inspect fit and identification.
    model=Model(description); model.fit(df.dropna()); return model
