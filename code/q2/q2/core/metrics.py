"""Official classification/regression metrics and validation score."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)


#: Fixed class encoding from plan section 1.
CLASS_NAMES: tuple = ("Negative", "Neutral", "Positive")


def task_metrics(
    classification_logits: np.ndarray,
    regression_prediction: np.ndarray,
    classification_label: np.ndarray,
    regression_label: np.ndarray,
) -> Dict[str, float]:
    predicted_class = np.asarray(classification_logits).argmax(axis=-1)
    true_class = np.asarray(classification_label).reshape(-1)
    predicted_regression = np.asarray(regression_prediction).reshape(-1)
    true_regression = np.asarray(regression_label).reshape(-1)
    if len(true_regression) > 1 and np.std(predicted_regression) > 0 and np.std(true_regression) > 0:
        pearson = float(np.corrcoef(predicted_regression, true_regression)[0, 1])
    else:
        pearson = 0.0
    return {
        "accuracy": float(accuracy_score(true_class, predicted_class)),
        "macro_f1": float(f1_score(true_class, predicted_class, average="macro", zero_division=0)),
        "mae": float(mean_absolute_error(true_regression, predicted_regression)),
        "pearson": pearson,
    }


def normalized_quality(metrics: Dict[str, float]) -> float:
    """Q(D) from the locked experimental plan."""

    return 0.25 * (
        metrics["accuracy"]
        + metrics["macro_f1"]
        + (1.0 - metrics["mae"] / 6.0)
        + (metrics["pearson"] + 1.0) / 2.0
    )


def selection_quality(clean: Dict[str, float], masked: Dict[str, float]) -> float:
    return 0.5 * normalized_quality(clean) + 0.5 * normalized_quality(masked)


def confusion_counts(
    classification_logits: np.ndarray,
    classification_label: np.ndarray,
    labels: Sequence[int] = (0, 1, 2),
) -> np.ndarray:
    """Confusion matrix, rows = true class, columns = predicted class.

    Required by plan section 12 item 10; ``task_metrics`` deliberately stays a
    scalar summary so the checkpoint format does not grow.
    """

    predicted = np.asarray(classification_logits).argmax(axis=-1)
    true = np.asarray(classification_label).reshape(-1)
    return confusion_matrix(true, predicted, labels=list(labels))


def per_class_metrics(
    classification_logits: np.ndarray,
    classification_label: np.ndarray,
    labels: Sequence[int] = (0, 1, 2),
) -> Dict[str, Dict[str, float]]:
    """Per-class precision / recall / F1 / support, keyed by class name."""

    predicted = np.asarray(classification_logits).argmax(axis=-1)
    true = np.asarray(classification_label).reshape(-1)
    precision, recall, f1, support = precision_recall_fscore_support(
        true, predicted, labels=list(labels), zero_division=0
    )
    return {
        str(name): {
            "label": int(label),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, (name, label) in enumerate(zip(CLASS_NAMES, labels))
    }


def bank_selection_quality(clean: Dict[str, float], bank_masked: Sequence[Dict[str, float]]) -> float:
    """Q_select from plan section 9.

    ``0.5 * Q(D_clean) + 0.5 * mean_{s in S_fixed} Q(D_s)`` where ``S_fixed`` is
    the pre-generated validation mask bank.  Replaces ``selection_quality``
    whenever a saved bank is available, so the masked half of the selection
    score is a mean over several fixed masks instead of one draw.
    """

    masked = list(bank_masked)
    if not masked:
        raise ValueError("bank_masked cannot be empty")
    return 0.5 * normalized_quality(clean) + 0.5 * float(
        np.mean([normalized_quality(metrics) for metrics in masked])
    )
