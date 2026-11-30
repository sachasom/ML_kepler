"""Evaluation helpers: macro-F1, balanced accuracy and confusion matrix."""
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score, f1_score

from src import config


def scores(model, X, y):
    """Macro-F1 and balanced accuracy of a fitted model on (X, y)."""
    pred = model.predict(X)
    return {
        "macro_f1": round(f1_score(y, pred, average="macro", zero_division=0), 3),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 3),
    }


def plot_confusion(model, X, y, title):
    """Confusion matrix, each row divided by the number of true objects of that class."""
    ConfusionMatrixDisplay.from_estimator(
        model, X, y,
        labels=config.CLASSES,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
    )
    plt.title(title)
    plt.grid(False)
