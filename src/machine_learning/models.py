"""Baseline and advanced tabular model definitions; enable names in JSON config."""
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB


def get_model(name, task, seed=42):
    # Hyperparameters are starting points, not tuned values. Tune only within training folds.
    classification = task == "classification"
    if task not in ("classification", "regression"):
        raise ValueError("Unknown task")
    if name == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBClassifier if classification else XGBRegressor
        return cls(n_estimators=200, max_depth=4, learning_rate=.05, random_state=seed, n_jobs=2)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        cls = LGBMClassifier if classification else LGBMRegressor
        return cls(n_estimators=200, learning_rate=.05, random_state=seed, n_jobs=2, verbosity=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        cls = CatBoostClassifier if classification else CatBoostRegressor
        return cls(iterations=200, depth=5, learning_rate=.05, random_seed=seed,
                   verbose=False, thread_count=2, allow_writing_files=False)
    if classification:
        models = {
            "dummy": DummyClassifier(strategy="prior"),
            "logistic": LogisticRegression(max_iter=1000, random_state=seed),
            "decision_tree": DecisionTreeClassifier(max_depth=6, random_state=seed),
            "random_forest": RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=2),
            "extra_trees": ExtraTreesClassifier(n_estimators=150, random_state=seed, n_jobs=2),
            "gradient_boosting": GradientBoostingClassifier(random_state=seed),
            "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
            "svm": SVC(C=1, probability=True, random_state=seed),
            "knn": KNeighborsClassifier(n_neighbors=5),
            "naive_bayes": GaussianNB(),
            "mlp": MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500, random_state=seed),
        }
    else:
        models = {
            "dummy": DummyRegressor(strategy="mean"),
            "linear": LinearRegression(),
            "ridge": Ridge(alpha=1),
            "decision_tree": DecisionTreeRegressor(max_depth=6, random_state=seed),
            "random_forest": RandomForestRegressor(n_estimators=150, random_state=seed, n_jobs=2),
            "extra_trees": ExtraTreesRegressor(n_estimators=150, random_state=seed, n_jobs=2),
            "gradient_boosting": GradientBoostingRegressor(random_state=seed),
            "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=seed),
            "svm": SVR(C=1, epsilon=.1),
            "knn": KNeighborsRegressor(n_neighbors=5),
            "mlp": MLPRegressor(hidden_layer_sizes=(64,32), max_iter=500, random_state=seed),
        }
    if name not in models:
        raise ValueError(f"Unsupported {task} model: {name}")
    return models[name]
