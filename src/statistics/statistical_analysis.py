"""Independent workflows: select tests based on research question and study design."""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def correlation_test(df, x, y):
    d = df[[x,y]].dropna()
    r,p = stats.spearmanr(d[x], d[y])  # monotonic association; not causation
    return {"n":len(d), "spearman_r":r, "p_value":p}


def compare_two_groups(df, outcome, group, a, b):
    # Welch t-test: independent observations, approximately normal sampling distribution.
    x = df.loc[df[group]==a, outcome].dropna(); y = df.loc[df[group]==b, outcome].dropna()
    t,p = stats.ttest_ind(x, y, equal_var=False)
    u,pu = stats.mannwhitneyu(x, y, alternative="two-sided")
    return {"n_a":len(x),"n_b":len(y),"mean_difference":x.mean()-y.mean(),
            "welch_t":t,"welch_p":p,"mann_whitney_u":u,"mann_whitney_p":pu}


def compare_multiple_groups(df, outcome, group):
    groups = [g[outcome].dropna().to_numpy() for _,g in df.groupby(group)]
    # ANOVA assumes independent errors, equal variances; Kruskal-Wallis tests rank distributions.
    f,p = stats.f_oneway(*groups); h,pk = stats.kruskal(*groups)
    return {"anova_F":f,"anova_p":p,"kruskal_H":h,"kruskal_p":pk}


def chi_square_test(df, x, y):
    table = pd.crosstab(df[x],df[y]); chi,p,dof,expected = stats.chi2_contingency(table)
    # Sparse cells may require Fisher exact or a suitable resampling procedure.
    return {"chi2":chi,"p_value":p,"dof":dof,"expected_min":expected.min()}


def fit_ols(df, formula, cluster=None):
    # Formula: 'outcome ~ feature_1 + feature_2 + C(group)'
    model = smf.ols(formula, data=df, missing="drop")
    if cluster:
        return model.fit(cov_type="cluster", cov_kwds={"groups":df.loc[model.data.row_labels,cluster]})
    return model.fit(cov_type="HC3")  # heteroskedasticity-robust standard errors


def fit_logistic(df, formula):
    # Binary 0/1 outcome. np.exp(result.params) gives odds ratios.
    return smf.logit(formula, data=df).fit(disp=False)


def fit_poisson(df, formula):
    # Count outcome. Check overdispersion; add an exposure offset when needed.
    return smf.poisson(formula, data=df).fit(disp=False)


def fit_quantile(df, formula, q=.5):
    # Useful for conditional price/yield risk, rather than the conditional mean.
    return smf.quantreg(formula, data=df).fit(q=q)


def adjust_pvalues(p_values):
    return multipletests(p_values, method="fdr_bh")[1]

# TODO: use survey design, clustered/panel errors, repeated-measures tests, SEM or causal
# identification methods when required. These simple tests assume independent observations.
#
