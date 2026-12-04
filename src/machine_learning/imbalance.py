"""Imbalanced classification; resampling is restricted to training folds."""
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


def balanced_weights(y):
    classes=np.unique(y)
    return dict(zip(classes,compute_class_weight("balanced",classes=classes,y=y)))


def resampling_pipeline(preprocessor,model,method="over"):
    from imblearn.pipeline import Pipeline
    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    methods={"over":RandomOverSampler(random_state=42),"under":RandomUnderSampler(random_state=42),"smote":SMOTE(random_state=42)}
    # Ordinary SMOTE is for continuous features; do not interpolate one-hot categories blindly.
    return Pipeline([("preprocess",preprocessor),("resample",methods[method]),("model",model)])
