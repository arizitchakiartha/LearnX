import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score
from scripts.generate_learning_data import generate
from src.data.preprocessing import clean_data,split_data,build_preprocessor
from src.data.data_validation import audit_data,shared_identifiers
from src.data.outlier_detection import fit_iqr,flag_iqr
from src.statistics.inference import mean_ci,hedges_g,power_two_groups
from src.statistics.survey_analysis import cronbach_alpha,weighted_mean
from src.statistics.statistical_analysis import fit_ols
from src.evaluation.statistical_comparison import bootstrap_metric,mcnemar_predictions
from src.evaluation.uncertainty import split_conformal_interval,interval_metrics
from src.machine_learning.validation import nested_random_cv
from src.machine_learning.unsupervised import cluster
from src.statistics.causal_inference import partially_linear_dml
from src.utils.report_generator import export_table


def test_group_pipeline(tmp_path):
    df=generate(tmp_path/'data.csv',n=180)
    cfg=dict(target='class_label',task='classification',drop_columns=['outcome'],split='group',group_column='group_id',date_column='date')
    Xtr,Xte,ytr,yte=split_data(clean_data(df,'class_label'),cfg)
    assert not shared_identifiers(df.loc[Xtr.index],df.loc[Xte.index],'group_id')
    assert 'outcome' not in Xtr and 'group_id' not in Xtr
    assert audit_data(df).missing_count.sum()==20
    p=Pipeline([('preprocess',build_preprocessor(Xtr)),('model',LogisticRegression())]).fit(Xtr,ytr)
    assert len(p.predict(Xte))==len(yte)


def test_time_split(tmp_path):
    df=generate(tmp_path/'data.csv',n=100)
    cfg=dict(target='outcome',task='regression',drop_columns=['class_label'],split='time',date_column='date',group_column='group_id')
    Xtr,Xte,_,_=split_data(df,cfg)
    assert df.loc[Xtr.index,'date'].max()<df.loc[Xte.index,'date'].min()


def test_stats_and_outliers(tmp_path):
    df=generate(tmp_path/'data.csv',n=100)
    mean,lo,hi=mean_ci([1,2,3,4]); assert lo<mean<hi
    assert hedges_g([3,4,5],[1,2,3])>0
    assert power_two_groups()>0
    assert np.isfinite(fit_ols(df,'outcome ~ feature_2').params).all()
    X=pd.DataFrame({'a':[1,2,3,4,100]}); assert flag_iqr(X,fit_iqr(X)).iloc[-1,0]
    assert cronbach_alpha(pd.DataFrame({'a':[1,2,3],'b':[1,2,3]}))==1
    assert weighted_mean([1,3],[1,3])==2.5


def test_metrics():
    y=np.array([0,1,0,1,1,0]); pred=y.copy()
    assert bootstrap_metric(y,pred,accuracy_score,repeats=20)['ci_lower']==1
    assert mcnemar_predictions(y,pred,pred).pvalue==1
    lo,hi=split_conformal_interval(np.ones(20),np.zeros(20),[0,1],alpha=.1)
    assert interval_metrics([1,2],lo,hi)['coverage']==1


def test_nested_and_clustering(tmp_path):
    df=generate(tmp_path/'data.csv',n=150)
    X=df[['feature_1','feature_2','feature_3']]; y=df.class_label
    p=Pipeline([('preprocess',build_preprocessor(X)),('model',LogisticRegression())])
    scores=nested_random_cv(p,X,y,{'model__C':[.1,1]},'classification')
    assert len(scores)==3 and np.isfinite(scores).all()
    labels,score=cluster(X); assert len(labels)==len(X) and score is not None


def test_dml():
    rng=np.random.default_rng(12); X=rng.normal(size=(1000,2)); d=X[:,0]+rng.normal(size=1000); y=2*d+X[:,1]+rng.normal(size=1000)
    result=partially_linear_dml(X,d,y,LinearRegression(),LinearRegression())
    assert abs(result.params[0]-2)<.2


def test_export(tmp_path):
    export_table(pd.DataFrame({'macro_f1':[.9]}),tmp_path)
    assert all((tmp_path/f'results.{ext}').exists() for ext in ['csv','xlsx','tex'])
