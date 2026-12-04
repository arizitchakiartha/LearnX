"""Cross-fitted partially linear treatment-effect estimation for independent units."""
import numpy as np
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.model_selection import KFold


def partially_linear_dml(X,treatment,outcome,outcome_model,treatment_model,folds=5,seed=42):
    # Requires pre-treatment confounders, overlap, unconfoundedness and a suitable partially linear model.
    # Treatment model must predict conditional mean; use a regressor or classifier predict_proba for binary treatment.
    X=np.asarray(X); d=np.asarray(treatment,float); y=np.asarray(outcome,float)
    if not (len(X)==len(d)==len(y)): raise ValueError("Aligned inputs required")
    dy=np.empty(len(y)); dd=np.empty(len(d))
    for train,test in KFold(folds,shuffle=True,random_state=seed).split(X):
        m=clone(outcome_model).fit(X[train],y[train]); g=clone(treatment_model).fit(X[train],d[train])
        propensity=g.predict_proba(X[test])[:,1] if hasattr(g,"predict_proba") else g.predict(X[test])
        dy[test]=y[test]-m.predict(X[test]); dd[test]=d[test]-propensity
    if np.mean(dd**2)<1e-10: raise ValueError("Insufficient residual treatment variation")
    return sm.OLS(dy,dd[:,None]).fit(cov_type="HC3")
