"""Tune hyperparameters using training folds only."""
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV


def tune(pipeline,X,y,parameters,cv,scoring,groups=None,randomized=False,iterations=20):
    common=dict(estimator=pipeline,cv=cv,scoring=scoring,n_jobs=1,error_score="raise",refit=True)
    search=RandomizedSearchCV(param_distributions=parameters,n_iter=iterations,random_state=42,**common) if randomized else GridSearchCV(param_grid=parameters,**common)
    search.fit(X,y,**({"groups":groups} if groups is not None else {})); return search


def optuna_tune(pipeline_factory, X, y, cv, scoring, trials=20, groups=None):
    import optuna
    from sklearn.model_selection import cross_val_score
    def objective(trial):
        estimator=pipeline_factory(trial)  # Define trial.suggest_* and build an entire pipeline.
        return cross_val_score(estimator,X,y,cv=cv,groups=groups,scoring=scoring,error_score="raise").mean()
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective,n_trials=trials); return study
