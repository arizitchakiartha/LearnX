"""Save publication-style plots; edit titles, units and DPI for your paper."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # works on servers and CI without a display
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
from sklearn.calibration import CalibrationDisplay


def save(fig, path):
    fig.tight_layout(); fig.savefig(path,dpi=250,bbox_inches="tight"); plt.close(fig)


def plot_eda(df, out):
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        axes = numeric.iloc[:,:12].hist(figsize=(12,8),bins=20)
        save(np.asarray(axes).flat[0].figure,out/"distributions.png")
        fig,ax = plt.subplots(figsize=(9,7)); sns.heatmap(numeric.iloc[:,:15].corr(),cmap="vlag",center=0,ax=ax)
        save(fig,out/"correlation_heatmap.png")
    fig,ax=plt.subplots(figsize=(9,4)); df.isna().mean().mul(100).sort_values(ascending=False).head(20).plot.bar(ax=ax)
    ax.set_ylabel("Missing (%)"); save(fig,out/"missing_values.png")


def plot_classification(y,pred,prob,labels,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(6,5)); ConfusionMatrixDisplay.from_predictions(y,pred,labels=labels,ax=ax,cmap="Blues")
    save(fig,out/"confusion_matrix.png")
    if prob is not None and len(labels)==2 and len(np.unique(y))==2:
        binary=(np.asarray(y)==labels[1]).astype(int)
        for cls,name in [(RocCurveDisplay,"roc"),(PrecisionRecallDisplay,"precision_recall"),(CalibrationDisplay,"calibration")]:
            fig,ax=plt.subplots(figsize=(6,5)); cls.from_predictions(binary,prob[:,1],ax=ax)
            save(fig,out/f"{name}.png")


def plot_regression(y,pred,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    y=np.asarray(y); pred=np.asarray(pred)
    fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(y,pred,alpha=.5)
    lo=min(y.min(),pred.min()); hi=max(y.max(),pred.max()); ax.plot([lo,hi],[lo,hi],"k--")
    ax.set(xlabel="Observed",ylabel="Predicted"); save(fig,out/"observed_vs_predicted.png")
    fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(pred,y-pred,alpha=.5); ax.axhline(0,ls="--",color="black")
    ax.set(xlabel="Predicted",ylabel="Residual"); save(fig,out/"residuals.png")


def plot_model_comparison(results,metric,out):
    fig,ax=plt.subplots(figsize=(9,5)); results.set_index("model")[metric].plot.bar(ax=ax)
    ax.set_ylabel(metric); save(fig,Path(out)/"model_comparison.png")
