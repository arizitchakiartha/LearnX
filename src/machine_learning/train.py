"""Run tabular ML: python -m src.machine_learning.train --config configs/classification.json"""
import argparse
import json
from pathlib import Path
import time
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import (cross_val_score, StratifiedKFold, KFold, GroupKFold, TimeSeriesSplit)
from src.utils.libraries import set_seed
from src.utils.reproducibility import record_run
from src.data.data_validation import audit_data
from src.data.data_loader import load_data
from src.data.preprocessing import clean_data,split_data,build_preprocessor
from src.statistics.descriptive_statistics import describe_data
from src.machine_learning.models import get_model
from src.evaluation.evaluation import classification_metrics, regression_metrics, expected_calibration_error
from src.visualization.visualization import plot_eda,plot_classification,plot_regression,plot_model_comparison
from src.explainability.explainability import permutation_xai


def run(cfg):
    seed=cfg.get("seed",42); set_seed(seed)
    out=Path(cfg["output_dir"]); out.mkdir(parents=True,exist_ok=True)
    record_run(cfg,out)
    df=clean_data(load_data(cfg["data_path"]),cfg["target"])
    Xtr,Xte,ytr,yte=split_data(df,cfg)
    if cfg["task"] not in {"classification","regression"}: raise ValueError("Unknown task")
    classification=cfg["task"]=="classification"
    # Training-only encoder permits XGBoost and consistent class probability ordering.
    encoder=None
    if classification:
        encoder=LabelEncoder().fit(ytr); ytr=encoder.transform(ytr); yte=encoder.transform(yte)
        joblib.dump(encoder,out/"label_encoder.joblib")
    else:
        ytr=pd.to_numeric(ytr,errors="raise"); yte=pd.to_numeric(yte,errors="raise")
    # Explore training data; keep the holdout untouched until final evaluation.
    train_frame=df.loc[Xtr.index]; audit_data(train_frame).to_csv(out/"data_audit.csv",index=False); describe_data(train_frame,out/"eda"); plot_eda(train_frame,out/"eda")
    mode=cfg.get("split","random"); groups=None
    if mode=="group":
        groups=train_frame[cfg["group_column"]].to_numpy()
        cv=GroupKFold(n_splits=min(3,len(set(groups))))
    elif mode=="time":
        # Block CV on unique dates, not individual rows with duplicate timestamps.
        import numpy as np
        dates=pd.to_datetime(train_frame[cfg["date_column"]]).to_numpy()
        unique=np.sort(np.unique(dates))
        if len(unique)<3: raise ValueError("Need at least three training dates for temporal CV")
        cv=[(np.flatnonzero(np.isin(dates,unique[a])),np.flatnonzero(np.isin(dates,unique[b])))
            for a,b in TimeSeriesSplit(n_splits=min(3,len(unique)-1)).split(unique)]
    else:
        cv=StratifiedKFold(3,shuffle=True,random_state=seed) if classification else KFold(3,shuffle=True,random_state=seed)
    scoring="f1_macro" if classification else "neg_mean_absolute_error"
    records=[]; best=None; best_score=-float("inf")
    # Select model using training CV only. Holdout metrics are not used for model selection.
    for name in dict.fromkeys(["dummy",*cfg["models"]]):
        pipe=Pipeline([("preprocess",build_preprocessor(Xtr)),("model",get_model(name,cfg["task"],seed))])
        start=time.perf_counter()
        scores=cross_val_score(pipe,Xtr,ytr,cv=cv,groups=groups,scoring=scoring,error_score="raise")
        pipe.fit(Xtr,ytr); elapsed=time.perf_counter()-start
        record={"model":name,"cv_score_mean":scores.mean(),"cv_score_std":scores.std(),"cv_plus_fit_seconds":elapsed}
        records.append(record)
        if scores.mean()>best_score: best_score=scores.mean(); best=(name,pipe)
        print(record)
    results=pd.DataFrame(records).sort_values("cv_score_mean",ascending=False)
    results.to_csv(out/"cv_model_comparison.csv",index=False); plot_model_comparison(results,"cv_score_mean",out)
    name,pipe=best; pred=pipe.predict(Xte)
    if classification:
        prob=pipe.predict_proba(Xte); labels=pipe.classes_
        metrics=classification_metrics(yte,pred,prob,labels); metrics["ece"]=expected_calibration_error(yte,prob,labels)
        plot_classification(yte,pred,prob,labels,out)
        pd.DataFrame({"row_index":Xte.index,"actual":encoder.inverse_transform(yte),"predicted":encoder.inverse_transform(pred)}).to_csv(out/"test_predictions.csv",index=False)
    else:
        metrics=regression_metrics(yte,pred); plot_regression(yte,pred,out)
        pd.DataFrame({"row_index":Xte.index,"actual":yte,"predicted":pred}).to_csv(out/"test_predictions.csv",index=False)
    pd.DataFrame([{"model":name,**metrics}]).to_csv(out/"test_metrics.csv",index=False)
    joblib.dump(pipe,out/"best_model.joblib")
    # Use training data for exploratory importance, not to choose features after seeing test scores.
    permutation_xai(pipe,Xtr,ytr,cfg["task"],out/"xai",seed)
    print("Selected model:",name,"Holdout metrics:",metrics)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); args=parser.parse_args()
    run(json.loads(Path(args.config).read_text()))
