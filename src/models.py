"""Candidate models and their search spaces for the AutoML step."""
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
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


def tuned_models():
    """Week 3 (v0.2): larger search spaces for the two best families of v0.1.

    Compared with v0.1, both get more settings that limit overfitting:
    - random forest: more trees, max_samples (each tree sees part of the rows)
    - gradient boosting: early stopping, max_depth, max_features, wider L2 range
    """
    return {
        "random_forest": (
            RandomForestClassifier(n_estimators=500, random_state=SEED),
            {"model__max_depth": [8, 10, 12, 14, 16, None],
             "model__min_samples_leaf": randint(1, 30),
             "model__max_features": ["sqrt", 0.3, 0.5, 0.7],
             "model__max_samples": [None, 0.5, 0.7],
             "model__class_weight": [None, "balanced", "balanced_subsample"]},
        ),
        "hist_gradient_boosting": (
            # early stopping: 10% of the training fold is kept aside to stop
            # adding trees when the loss stops improving
            HistGradientBoostingClassifier(max_iter=1000, early_stopping=True,
                                           n_iter_no_change=20, random_state=SEED),
            {"model__learning_rate": loguniform(1e-2, 2e-1),
             "model__max_leaf_nodes": [7, 15, 31, 63],
             "model__max_depth": [None, 3, 5, 8],
             "model__min_samples_leaf": randint(10, 150),
             "model__l2_regularization": loguniform(1e-3, 10),
             "model__max_features": [0.5, 0.75, 1.0],
             "model__class_weight": WEIGHTS},
        ),
    }


def neural_network():
    """Week 3 (v0.4): multi-layer perceptron, the model from outside the course.

    No early stopping: in scikit-learn 1.6.1, MLPClassifier(early_stopping=True)
    crashes when the classes are strings (it calls np.isnan on the predicted
    labels). The number of epochs (max_iter) is searched by the CV instead.
    """
    return (
        MLPClassifier(random_state=SEED),
        {"model__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64), (64, 64, 32)],
         "model__alpha": loguniform(1e-5, 1e-1),
         "model__learning_rate_init": loguniform(1e-4, 1e-2),
         "model__batch_size": [64, 128, 256],
         "model__max_iter": [50, 100, 200, 400]},
    )


def summary_row(name, search):
    """CV score, train score and fit time of the best setting of a search."""
    best = search.best_index_
    res = search.cv_results_
    return {
        "model": name,
        "cv_macro_f1": res["mean_test_score"][best],
        "cv_std": res["std_test_score"][best],
        "train_macro_f1": res["mean_train_score"][best],
        "fit_time_s": res["mean_fit_time"][best],
    }


def tune(model, space, X, y, features, n_iter=40):
    """Random search (5-fold stratified CV, macro-F1) for one model.

    No SelectKBest here: it never removed a feature in v0.1. The missing-value
    indicators are still searched (with or without).
    """
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=SEED)
    pipe = Pipeline([("prep", make_preprocessor(features)), ("model", model)])
    space = {"prep": [make_preprocessor(features), make_preprocessor(features, add_indicator=True)],
             **space}
    search = RandomizedSearchCV(
        pipe, space, n_iter=n_iter, cv=cv, scoring="f1_macro",
        return_train_score=True, random_state=SEED, n_jobs=-1,
    )
    return search.fit(X, y)


def run_automl(X, y, features, n_iter=15, names=None):
    """Random search (5-fold stratified CV, macro-F1) for every candidate model.

    The preprocessing is part of the search: with or without missing-value
    indicators, and how many features SelectKBest keeps.
    names: only run these models (default: all of them).
    Returns a summary table and the fitted searches.
    """
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=SEED)
    shared_space = {
        "prep": [make_preprocessor(features), make_preprocessor(features, add_indicator=True)],
        "select__k": [6, 9, "all"],
    }

    models = candidate_models()
    if names is not None:
        models = {name: models[name] for name in names}

    rows, searches = [], {}
    for name, (model, space) in models.items():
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
        rows.append(summary_row(name, search))

    summary = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    return summary.round(3), searches
