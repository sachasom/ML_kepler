"""Candidate models and their search spaces for the AutoML step."""
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.preprocessing import make_preprocessor

SEED = config.RANDOM_STATE
WEIGHTS = [None, "balanced"]


def candidate_models():
    """Model name -> (estimator, search space for its own parameters)."""
    return {
        "logreg": (
            LogisticRegression(max_iter=2000),
            {"model__C": loguniform(1e-2, 1e2), "model__class_weight": WEIGHTS},
        ),
        "knn": (
            KNeighborsClassifier(),
            {"model__n_neighbors": randint(3, 60), "model__weights": ["uniform", "distance"]},
        ),
        "svm_rbf": (
            SVC(random_state=SEED),
            {"model__C": loguniform(1e-1, 1e2), "model__gamma": loguniform(1e-3, 1),
             "model__class_weight": WEIGHTS},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"model__max_depth": randint(3, 20), "model__min_samples_leaf": randint(1, 50),
             "model__class_weight": WEIGHTS},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED),
            {"model__max_depth": [None, 8, 12, 16, 20], "model__min_samples_leaf": randint(1, 20),
             "model__max_features": ["sqrt", 0.5], "model__class_weight": WEIGHTS},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {"model__learning_rate": loguniform(1e-2, 3e-1), "model__max_leaf_nodes": [15, 31, 63],
             "model__min_samples_leaf": randint(10, 100), "model__l2_regularization": loguniform(1e-4, 1),
             "model__class_weight": WEIGHTS},
        ),
    }


def run_automl(X, y, features, n_iter=15):
    """Random search (5-fold stratified CV, macro-F1) for every candidate model.

    The preprocessing is part of the search: with or without missing-value
    indicators, and how many features SelectKBest keeps.
    Returns a summary table and the fitted searches.
    """
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=SEED)
    shared_space = {
        "prep": [make_preprocessor(features), make_preprocessor(features, add_indicator=True)],
        "select__k": [6, 9, "all"],
    }

    rows, searches = [], {}
    for name, (model, space) in candidate_models().items():
        pipe = Pipeline([
            ("prep", make_preprocessor(features)),
            ("select", SelectKBest(f_classif)),
            ("model", model),
        ])
        search = RandomizedSearchCV(
            pipe, {**shared_space, **space}, n_iter=n_iter, cv=cv, scoring="f1_macro",
            return_train_score=True, random_state=SEED, n_jobs=-1,
        )
        search.fit(X, y)
        searches[name] = search

        best = search.best_index_
        res = search.cv_results_
        rows.append({
            "model": name,
            "cv_macro_f1": res["mean_test_score"][best],
            "cv_std": res["std_test_score"][best],
            "train_macro_f1": res["mean_train_score"][best],
            "fit_time_s": res["mean_fit_time"][best],
        })

    summary = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    return summary.round(3), searches
