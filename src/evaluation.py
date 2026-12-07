"""Evaluation helpers: macro-F1, balanced accuracy, confidence intervals and
confusion matrix.

Confidence intervals use the bootstrap: the rows of the evaluated set are drawn
again with replacement many times, and the metric is recomputed on each draw.
The model is NOT refitted: the interval only measures how much the score
depends on which rows ended up in the evaluated set (about 1,435 rows for the
validation and test sets). It says nothing about the variability due to
training (other seeds, other training rows); that part is given by the
standard deviation between CV folds.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score, f1_score

from src import config

N_BOOT = 2000  # number of bootstrap draws
ALPHA = 0.05   # 95% intervals


def macro_f1(y, pred, labels=config.CLASSES):
    # labels fixed so that a class missing from a draw counts as F1 = 0
    return f1_score(y, pred, labels=labels, average="macro", zero_division=0)


def balanced_accuracy(y, pred):
    return balanced_accuracy_score(y, pred)



def _draws(n_rows, n_boot, seed):
    """n_boot arrays of row positions drawn with replacement (fixed seed)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_rows, size=(n_boot, n_rows))


def _interval(values):
    """Percentile interval of the bootstrap values."""
    low, high = np.percentile(values, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return low, high


def scores(model, X, y, n_boot=N_BOOT, seed=config.RANDOM_STATE, labels=config.CLASSES):
    """Macro-F1 and balanced accuracy of a fitted model on (X, y), each with a
    95% bootstrap interval (keys *_low and *_high).

    n_boot=0 skips the interval (e.g. on the training set, where the model has
    already seen the rows and an interval would not mean much).
    labels: the classes of the task (the two classes for the binary task).
    """
    y = np.asarray(y)
    pred = np.asarray(model.predict(X))
    metrics = {
        "macro_f1": lambda a, b: macro_f1(a, b, labels),
        "balanced_accuracy": balanced_accuracy,
    }

    out = {}
    draws = _draws(len(y), n_boot, seed) if n_boot else []
    for name, metric in metrics.items():
        out[name] = round(float(metric(y, pred)), 3)
        if n_boot:
            boot = [metric(y[i], pred[i]) for i in draws]
            low, high = _interval(boot)
            out[f"{name}_low"] = round(float(low), 3)
            out[f"{name}_high"] = round(float(high), 3)
    return out


def compare(model_a, X_a, model_b, X_b, y, n_boot=N_BOOT, seed=config.RANDOM_STATE,
            labels=config.CLASSES):
    """Paired bootstrap of macro-F1(b) - macro-F1(a) on the same rows.

    Both models are scored on exactly the same draw each time, so the part of
    the noise that is common to both (easy or hard rows in the draw) cancels
    out. This is narrower, and more correct, than comparing two separate
    intervals. X_a and X_b can differ (e.g. with and without the flags) but
    must describe the same rows, in the same order, as y.

    share_b_not_better: share of draws where b does not beat a. A small value
    (< 0.025) means the gain is clearly larger than the sampling noise.
    """
    y = np.asarray(y)
    pred_a = np.asarray(model_a.predict(X_a))
    pred_b = np.asarray(model_b.predict(X_b))

    diffs = np.array([
        macro_f1(y[i], pred_b[i], labels) - macro_f1(y[i], pred_a[i], labels)
        for i in _draws(len(y), n_boot, seed)
    ])
    low, high = _interval(diffs)
    return {
        "diff_macro_f1": round(float(macro_f1(y, pred_b, labels) - macro_f1(y, pred_a, labels)), 3),
        "diff_low": round(float(low), 3),
        "diff_high": round(float(high), 3),
        "share_b_not_better": round(float((diffs <= 0).mean()), 4),
    }


def plot_confusion(model, X, y, title, labels=config.CLASSES):
    """Confusion matrix, each row divided by the number of true objects of that class."""
    ConfusionMatrixDisplay.from_estimator(
        model, X, y,
        labels=labels,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
    )
    plt.title(title)
    plt.grid(False)
