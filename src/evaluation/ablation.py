"""Compare predefined components under identical cross-validation folds."""
import pandas as pd
from sklearn.model_selection import cross_val_score


def compare_variants(variants,X,y,cv,scoring,groups=None):
    splits=list(cv.split(X,y,groups)) if hasattr(cv,"split") else list(cv)
    results=[]
    for name,model in variants.items():
        values=cross_val_score(model,X,y,cv=splits,scoring=scoring,error_score="raise")
        for fold,value in enumerate(values,1): results.append({"variant":name,"fold":fold,"score":value})
    return pd.DataFrame(results)
