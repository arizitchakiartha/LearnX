"""Diagnostics are evidence, not automatic pass/fail rules."""
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson


def normality(x):
    x=pd.Series(x).dropna(); result=stats.shapiro(x)
    return {"n":len(x),"W":result.statistic,"p":result.pvalue}


def equal_variance(*groups):
    return stats.levene(*[pd.Series(g).dropna() for g in groups],center="median")


def ols_diagnostics(result):
    lm,p,_,_=het_breuschpagan(result.resid,result.model.exog)
    return {"breusch_pagan_p":p,"durbin_watson":durbin_watson(result.resid),
            "residual_normality":normality(result.resid)}


def vif(numeric):
    # VIF is assessed on the design matrix (including an intercept).
    import statsmodels.api as sm
    X=sm.add_constant(numeric.dropna(),has_constant="add")
    return pd.Series([variance_inflation_factor(X.to_numpy(),i) for i in range(1,X.shape[1])],index=X.columns[1:])
