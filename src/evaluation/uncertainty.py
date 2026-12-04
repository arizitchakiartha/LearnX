"""Basic uncertainty workflows; use independent calibration data, never test data."""
import numpy as np


def split_conformal_interval(y_cal,pred_cal,pred_test,alpha=.1):
    # Marginal prediction coverage under exchangeability (not guaranteed under shift).
    residuals=np.abs(np.asarray(y_cal)-np.asarray(pred_cal)); n=len(residuals)
    k=int(np.ceil((n+1)*(1-alpha)))
    if not 0<alpha<1 or n==0 or k>n:
        raise ValueError("Need sufficient calibration observations and valid alpha")
    q=np.sort(residuals)[k-1]; pred=np.asarray(pred_test)
    return pred-q,pred+q


def interval_metrics(y,lower,upper):
    y=np.asarray(y); lower=np.asarray(lower); upper=np.asarray(upper)
    return {"coverage":float(np.mean((y>=lower)&(y<=upper))),"mean_width":float(np.mean(upper-lower))}


def selective_metrics(y,prob,labels,threshold=.8):
    # Choose threshold using validation/calibration only. Report coverage and accuracy.
    prob=np.asarray(prob); keep=prob.max(axis=1)>=threshold
    pred=np.asarray(labels)[prob.argmax(axis=1)]; correct=pred==np.asarray(y)
    return {"coverage":float(keep.mean()),"accepted_accuracy":float(correct[keep].mean()) if keep.any() else None}
