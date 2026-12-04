"""Voting and stacking estimators; base pipelines own preprocessing."""
from sklearn.ensemble import VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor
from sklearn.linear_model import LogisticRegression, Ridge


def voting(estimators,task):
    return VotingClassifier(estimators,voting="soft") if task=="classification" else VotingRegressor(estimators)


def stacking(estimators,task,cv=5):
    # Default CV suits independent observations only. Group/time stacking needs custom OOF predictions.
    if task=="classification": return StackingClassifier(estimators,final_estimator=LogisticRegression(),cv=cv)
    return StackingRegressor(estimators,final_estimator=Ridge(),cv=cv)
