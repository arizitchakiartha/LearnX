"""Classification, regression and probability-based evaluation."""
import numpy as np
from sklearn import metrics as m


def classification_metrics(y, pred, prob=None, labels=None):
    result = {"accuracy":m.accuracy_score(y,pred), "balanced_accuracy":m.balanced_accuracy_score(y,pred),
              "precision_macro":m.precision_score(y,pred,average="macro",zero_division=0),
              "recall_macro":m.recall_score(y,pred,average="macro",zero_division=0),
              "f1_macro":m.f1_score(y,pred,average="macro",zero_division=0)}
    if prob is not None and labels is not None:
        result["log_loss"] = m.log_loss(y, prob, labels=labels)
        if len(labels)==2:
            binary = (np.asarray(y)==labels[1]).astype(int)
            result["brier_score"] = m.brier_score_loss(binary,prob[:,1])
            if len(np.unique(binary))==2:
                result["roc_auc"] = m.roc_auc_score(binary,prob[:,1])
                result["average_precision"] = m.average_precision_score(binary,prob[:,1])
        elif len(np.unique(y))==len(labels):
            result["roc_auc_ovr_macro"] = m.roc_auc_score(y,prob,labels=labels,multi_class="ovr",average="macro")
    return result


def regression_metrics(y,pred):
    return {"mae":m.mean_absolute_error(y,pred),"rmse":np.sqrt(m.mean_squared_error(y,pred)),
            "r2":m.r2_score(y,pred),"median_ae":m.median_absolute_error(y,pred)}


def expected_calibration_error(y, prob, labels, n_bins=10):
    # Top-label ECE: equal-width confidence bins. Report binning in the paper.
    confidence = prob.max(axis=1); correct = np.asarray(labels)[prob.argmax(axis=1)] == np.asarray(y)
    bins = np.minimum((confidence*n_bins).astype(int), n_bins-1)
    return sum(mask.mean()*abs(correct[mask].mean()-confidence[mask].mean())
               for b in range(n_bins) if (mask := bins==b).any())
