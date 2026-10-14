"""Tests for the plan-section-12 metric helpers: confusion matrix and per-class."""

from __future__ import annotations

import numpy as np

from q2.metrics import CLASS_NAMES, confusion_counts, per_class_metrics


def _logits(predicted: list) -> np.ndarray:
    """Build logits whose argmax is exactly ``predicted``."""

    rows = []
    for cls in predicted:
        row = np.zeros(3, dtype=np.float64)
        row[cls] = 3.0
        rows.append(row)
    return np.stack(rows)


def test_class_names_follow_the_plan_encoding() -> None:
    assert CLASS_NAMES == ("Negative", "Neutral", "Positive")


def test_confusion_counts_rows_are_true_classes() -> None:
    # true:     0, 2, 2, 0
    # predicted:0, 2, 1, 0
    logits = _logits([0, 2, 1, 0])
    labels = np.asarray([0, 2, 2, 0])
    matrix = confusion_counts(logits, labels)
    assert matrix.shape == (3, 3)
    assert matrix.sum() == 4
    assert matrix[0, 0] == 2, "true Negative predicted Negative"
    assert matrix[2, 2] == 2 - 1, "true Positive predicted Positive"
    assert matrix[2, 1] == 1, "true Positive predicted Neutral"


def test_confusion_counts_matches_sklearn_orientation() -> None:
    rng = np.random.RandomState(0)
    logits = rng.randn(50, 3)
    labels = rng.randint(0, 3, size=50)
    matrix = confusion_counts(logits, labels)
    predicted = logits.argmax(axis=-1)
    for true_class in range(3):
        for predicted_class in range(3):
            expected = int(((labels == true_class) & (predicted == predicted_class)).sum())
            assert matrix[true_class, predicted_class] == expected


def test_per_class_metrics_keys_and_support() -> None:
    logits = _logits([0, 0, 1, 2, 2, 2])
    labels = np.asarray([0, 1, 1, 2, 2, 2])
    metrics = per_class_metrics(logits, labels)
    assert set(metrics) == set(CLASS_NAMES)
    assert metrics["Negative"]["label"] == 0
    assert metrics["Neutral"]["label"] == 1
    assert metrics["Positive"]["label"] == 2
    assert sum(entry["support"] for entry in metrics.values()) == len(labels)
    assert metrics["Negative"]["support"] == 1
    assert metrics["Neutral"]["support"] == 2
    assert metrics["Positive"]["support"] == 3


def test_per_class_metrics_values_are_correct() -> None:
    # Negative: 2 true, 1 predicted Negative -> precision 1.0, recall 0.5
    logits = _logits([0, 1, 1, 2])
    labels = np.asarray([0, 0, 1, 2])
    metrics = per_class_metrics(logits, labels)
    assert metrics["Negative"]["precision"] == 1.0
    assert metrics["Negative"]["recall"] == 0.5
    assert metrics["Positive"]["precision"] == 1.0
    assert metrics["Positive"]["recall"] == 1.0


def test_per_class_metrics_absent_class_is_zero_not_nan() -> None:
    logits = _logits([0, 0, 0])
    labels = np.asarray([0, 0, 0])
    metrics = per_class_metrics(logits, labels)
    for name in ("Neutral", "Positive"):
        assert metrics[name]["support"] == 0
        assert metrics[name]["precision"] == 0.0
        assert metrics[name]["recall"] == 0.0
        assert metrics[name]["f1"] == 0.0
    assert not any(
        np.isnan(value)
        for entry in metrics.values()
        for key, value in entry.items()
        if isinstance(value, float)
    )
