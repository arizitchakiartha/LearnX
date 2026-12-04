"""Model-agnostic permutation importance and optional tree SHAP."""
from pathlib import Path
import pandas as pd
from sklearn.inspection import permutation_importance
from src.visualization.visualization import plt, save


def permutation_xai(pipeline,X,y,task,out,seed=42):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    score="f1_macro" if task=="classification" else "neg_mean_absolute_error"
    imp=permutation_importance(pipeline,X,y,scoring=score,n_repeats=5,random_state=seed,n_jobs=1)
    table=pd.DataFrame({"feature":X.columns,"importance":imp.importances_mean,"std":imp.importances_std}).sort_values("importance",ascending=False)
    table.to_csv(out/"permutation_importance.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5)); table.head(15).sort_values("importance").plot.barh(x="feature",y="importance",legend=False,ax=ax)
    save(fig,out/"permutation_importance.png")
    # Correlated predictors can share importance; this is not a causal effect.


def tree_shap(pipeline,X_train,X_eval,out):
    # Optional: install shap. Use a fitted supported tree model (e.g. RF, XGBoost).
    import shap
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    prep=pipeline.named_steps["preprocess"]; model=pipeline.named_steps["model"]
    names=prep.get_feature_names_out()
    background=prep.transform(X_train.sample(min(100,len(X_train)),random_state=42))
    sample=prep.transform(X_eval.sample(min(200,len(X_eval)),random_state=42))
    explainer=shap.TreeExplainer(model,data=background,feature_names=names)
    explanation=explainer(sample)
    # Multiclass outputs: choose class index to explain (last dimension).
    if explanation.values.ndim==3:
        explanation=explanation[:,:,0]
    shap.plots.beeswarm(explanation,show=False); plt.savefig(out/"shap_beeswarm.png",dpi=250,bbox_inches="tight"); plt.close()
