"""Effect sizes, intervals, paired tests, count regression and study planning."""
import numpy as np
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.power import TTestIndPower


def mean_ci(x, confidence=.95):
    x=np.asarray(x,dtype=float); x=x[np.isfinite(x)]
    if len(x)<2: raise ValueError("At least two observations required")
    mean=x.mean(); half=stats.t.ppf((1+confidence)/2,len(x)-1)*stats.sem(x)
    return mean,mean-half,mean+half


def hedges_g(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    a,b=a[np.isfinite(a)],b[np.isfinite(b)]
    if min(len(a),len(b))<2: raise ValueError("Need two observations per group")
    df=len(a)+len(b)-2; pooled=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/df)
    return (a.mean()-b.mean())/pooled*(1-3/(4*df-1)) if pooled else np.nan


def paired_tests(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    keep=np.isfinite(a)&np.isfinite(b)
    return stats.ttest_rel(a[keep],b[keep]),stats.wilcoxon(a[keep],b[keep])


def pearson(x,y):
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float); keep=np.isfinite(x)&np.isfinite(y)
    return stats.pearsonr(x[keep],y[keep])


def fisher_2x2(table):
    return stats.fisher_exact(table)


def negative_binomial(df,formula):
    return smf.negativebinomial(formula,df).fit(disp=False)


def power_two_groups(effect_size=.5,alpha=.05,power=.8):
    # Independent equal-sized groups, two-sided t-test; account for dropout separately.
    return int(np.ceil(TTestIndPower().solve_power(effect_size=effect_size,alpha=alpha,power=power,ratio=1)))
