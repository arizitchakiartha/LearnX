"""One-step-ahead forecasting: continuous observations (one regular time series)."""
import argparse
from pathlib import Path
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor
from src.data.data_loader import load_data
from src.evaluation.evaluation import regression_metrics
from src.visualization.visualization import save


def run(path,date,target,lags=6,out="outputs/forecast"):
    df=load_data(path); df[date]=pd.to_datetime(df[date]); df=df.sort_values(date)
    if df[date].duplicated().any() or df[date].isna().any():
        raise ValueError("One observation per date required; separate or aggregate locations first")
    y=pd.Series(pd.to_numeric(df[target],errors="raise").to_numpy(),index=df[date])
    if y.isna().any() or pd.infer_freq(y.index) is None:
        raise ValueError("Regular spacing and complete target required. Handle gaps explicitly.")
    # Change lags to match frequency and seasonality. Use ONLY past values.
    data=pd.DataFrame({"actual":y})
    for lag in range(1,lags+1): data[f"lag_{lag}"]=y.shift(lag)
    data["rolling_mean"]=y.shift(1).rolling(lags).mean()
    data=data.dropna(); cut=int(len(data)*.8)
    if cut<20 or cut==len(data): raise ValueError("Need a longer time series")
    train,test=data.iloc[:cut],data.iloc[cut:]; Xtr=train.drop(columns="actual"); Xte=test.drop(columns="actual")
    rf=RandomForestRegressor(n_estimators=150,random_state=42,n_jobs=2).fit(Xtr,train.actual)
    preds={"actual":test.actual,"persistence":test.lag_1,"random_forest":rf.predict(Xte)}
    # Rolling one-step forecasts: the previous actual becomes available after each prediction.
    # NOT a multi-step forecast made from a single origin.
    history=y.loc[y.index<test.index[0]]
    fitted=SARIMAX(history.to_numpy(),order=(1,1,1),enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
    arima=[]
    for actual in test.actual:
        arima.append(float(fitted.forecast(1)[0])); fitted=fitted.append([actual],refit=False)
    preds["arima"]=arima
    pred=pd.DataFrame(preds,index=test.index); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    pred.to_csv(out/"forecast_predictions.csv")
    pd.DataFrame([{"model":c,**regression_metrics(pred.actual,pred[c])} for c in pred if c!="actual"]).to_csv(out/"metrics.csv",index=False)
    ax=pred.plot(figsize=(12,5)); ax.set_ylabel(target); save(ax.figure,out/"forecast.png")
    # TODO: tune on rolling training validation, add exogenous variables known at prediction time.

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data",required=True); p.add_argument("--date",required=True); p.add_argument("--target",required=True); p.add_argument("--lags",type=int,default=6)
    a=p.parse_args(); run(a.data,a.date,a.target,a.lags)
