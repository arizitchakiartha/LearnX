"""Cross-validation strategies and nested validation."""
from sklearn.model_selection import (KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit,
                                     GridSearchCV, cross_val_score)


def make_cv(task,mode="random",folds=5,seed=42):
    if mode=="group": return GroupKFold(folds)
    if mode=="time": return TimeSeriesSplit(folds)  # Sort observations; use date blocks for ties.
    if mode!="random": raise ValueError("Invalid split mode")
    return StratifiedKFold(folds,shuffle=True,random_state=seed) if task=="classification" else KFold(folds,shuffle=True,random_state=seed)


def nested_random_cv(pipeline,X,y,grid,task,folds=3):
    # For independent observations only. For grouped/temporal data use design-aware nested loops.
    scoring="f1_macro" if task=="classification" else "neg_mean_absolute_error"
    inner=make_cv(task,folds=folds,seed=11); outer=make_cv(task,folds=folds,seed=42)
    search=GridSearchCV(pipeline,grid,cv=inner,scoring=scoring,error_score="raise")
    return cross_val_score(search,X,y,cv=outer,scoring=scoring,error_score="raise")
