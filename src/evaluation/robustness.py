"""Evaluate fixed fitted models under explicitly defined input perturbations."""
import numpy as np
import pandas as pd


def numeric_noise_curve(model,X,y,metric,train_scale,levels=(0,.1,.25,.5),seed=42):
    # train_scale is computed from training data; noise levels are in standard deviations.
    rng=np.random.default_rng(seed); columns=list(train_scale.index)
    noise=rng.normal(size=(len(X),len(columns)))
    rows=[]
    for level in levels:
        changed=X.copy(); changed[columns]=changed[columns].astype(float)+noise*train_scale.to_numpy()*level
        rows.append({"noise_sd":level,"metric":metric(y,model.predict(changed))})
    return pd.DataFrame(rows)


def subgroup_scores(model,X,y,groups,metric):
    groups=np.asarray(groups); y=np.asarray(y); pred=model.predict(X)
    return pd.DataFrame([{"group":g,"n":int((groups==g).sum()),"metric":metric(y[groups==g],pred[groups==g])} for g in np.unique(groups)])
