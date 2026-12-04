"""Uncertainty for independent test units; paired predictions must align."""
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar


def bootstrap_metric(y,pred,metric,repeats=1000,seed=42):
    y,pred=np.asarray(y),np.asarray(pred)
    if len(y)!=len(pred) or not len(y): raise ValueError("Aligned nonempty arrays required")
    rng=np.random.default_rng(seed); values=[]
    for _ in range(repeats):
        ids=rng.integers(0,len(y),len(y)); values.append(metric(y[ids],pred[ids]))
    return {"estimate":metric(y,pred),"ci_lower":np.quantile(values,.025),"ci_upper":np.quantile(values,.975)}


def mcnemar_predictions(y,a,b):
    # Compare two fixed classifiers on the same independent test units.
    y,a,b=map(np.asarray,(y,a,b)); ca=a==y; cb=b==y
    table=[[np.sum(ca&cb),np.sum(ca&~cb)],[np.sum(~ca&cb),np.sum(~ca&~cb)]]
    return mcnemar(table,exact=True)


def paired_bootstrap_difference(y,a,b,metric,repeats=1000,seed=42):
    y,a,b=map(np.asarray,(y,a,b)); rng=np.random.default_rng(seed)
    if not(len(y)==len(a)==len(b)) or len(y)==0: raise ValueError("Aligned nonempty arrays required")
    diffs=[]
    for _ in range(repeats):
        i=rng.integers(0,len(y),len(y)); diffs.append(metric(y[i],a[i])-metric(y[i],b[i]))
    return metric(y,a)-metric(y,b),*np.quantile(diffs,[.025,.975])
