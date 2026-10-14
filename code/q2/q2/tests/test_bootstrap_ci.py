"""Tests for q2.bootstrap_ci -- the parts that could silently go wrong.

The bootstrap itself is straightforward; what is dangerous is everything around
it: silently trusting that two dumps are paired, collapsing a degenerate
resample (undefined Pearson, missing class) into a real number, or letting a
"point estimate" quietly become a bootstrap mean.  Every test below pins one of
those, plus the full-sample cross-check against the stored metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from q2 import bootstrap_ci
from q2.bootstrap_ci import (
    IMPROVEMENT_SIGN,
    METRIC_ORDER,
    PredictionDump,
    all_classes_present,
    bootstrap_differences,
    bootstrap_indices,
    build_report,
    confidence_interval,
    format_summary,
    full_sample_metrics,
    load_dump,
    macro_f1_classes_defined,
    pearson_defined,
    summarize,
    verify_pairing,
)
from q2.metrics import task_metrics

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / "q2_artifacts" / "predictions"
RUNS = ROOT / "q2_artifacts" / "runs"


# --------------------------------------------------------------------------- #
# Synthetic dumps
# --------------------------------------------------------------------------- #


def _dump(name: str, probabilities, regression, classification, regression_label) -> PredictionDump:
    return PredictionDump(
        path=Path("%s.npz" % name),
        run=name,
        mtime=0.0,
        sample_id=np.asarray(["s%04d" % i for i in range(len(classification))]),
        probabilities=np.asarray(probabilities, dtype=np.float64),
        regression_prediction=np.asarray(regression, dtype=np.float64),
        classification_label=np.asarray(classification, dtype=np.int64),
        regression_label=np.asarray(regression_label, dtype=np.float64),
        selected_epoch=None,
    )


def _onehot_argmax(classes) -> np.ndarray:
    """Probabilities whose argmax is exactly ``classes``."""

    rows = []
    for cls in classes:
        row = np.zeros(3, dtype=np.float64)
        row[cls] = 0.9
        rows.append(row)
    return np.stack(rows)


def _balanced_dumps(n_per_class: int = 100, iterations: int = 40):
    """Two models over a balanced 3-class problem; M clearly the better one."""

    rng = np.random.default_rng(7)
    labels = np.repeat([0, 1, 2], n_per_class)
    regression_label = rng.uniform(0.0, 6.0, size=labels.size)

    m_classes = labels.copy()  # M perfect on classification
    b5_classes = labels.copy()
    flip = rng.random(labels.size) < 0.20
    b5_classes[flip] = (b5_classes[flip] + 1) % 3

    m_reg = regression_label + rng.normal(0.0, 0.2, size=labels.size)
    b5_reg = regression_label + rng.normal(0.0, 0.6, size=labels.size)

    dump_m = _dump("m", _onehot_argmax(m_classes), m_reg, labels, regression_label)
    dump_b5 = _dump("b5", _onehot_argmax(b5_classes), b5_reg, labels, regression_label)
    return dump_m, dump_b5


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #


def test_verify_pairing_accepts_aligned_dumps():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=4, iterations=4)
    verify_pairing(dump_m, dump_b5)  # must not raise


def test_verify_pairing_rejects_length_mismatch():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=4, iterations=4)
    short = _dump(
        "b5short",
        _onehot_argmax([0, 1]),
        [0.0, 1.0],
        [0, 1],
        [0.0, 1.0],
    )
    with pytest.raises(ValueError, match="equal sample counts"):
        verify_pairing(dump_m, short)


def test_verify_pairing_rejects_reordered_samples():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=4, iterations=4)
    shuffled = PredictionDump(
        path=dump_b5.path,
        run=dump_b5.run,
        mtime=dump_b5.mtime,
        sample_id=np.roll(dump_b5.sample_id, 1),
        probabilities=dump_b5.probabilities,
        regression_prediction=dump_b5.regression_prediction,
        classification_label=dump_b5.classification_label,
        regression_label=dump_b5.regression_label,
    )
    with pytest.raises(ValueError, match="not aligned"):
        verify_pairing(dump_m, shuffled)


def test_verify_pairing_rejects_different_ground_truth():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=4, iterations=4)
    changed = PredictionDump(
        path=dump_b5.path,
        run=dump_b5.run,
        mtime=dump_b5.mtime,
        sample_id=dump_b5.sample_id,
        probabilities=dump_b5.probabilities,
        regression_prediction=dump_b5.regression_prediction,
        classification_label=dump_b5.classification_label.copy(),
        regression_label=dump_b5.regression_label,
    )
    changed.classification_label[0] = (changed.classification_label[0] + 1) % 3
    with pytest.raises(ValueError, match="classification_label"):
        verify_pairing(dump_m, changed)


# --------------------------------------------------------------------------- #
# Determinism of the resampling
# --------------------------------------------------------------------------- #


def test_bootstrap_indices_shape_range_and_dtype():
    indices = bootstrap_indices(n=37, iterations=25, seed=1)
    assert indices.shape == (25, 37)
    assert indices.dtype == np.int64
    assert indices.min() >= 0 and indices.max() < 37


def test_bootstrap_indices_are_seed_deterministic():
    first = bootstrap_indices(n=50, iterations=10, seed=123)
    again = bootstrap_indices(n=50, iterations=10, seed=123)
    other = bootstrap_indices(n=50, iterations=10, seed=124)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_bootstrap_indices_rejects_bad_inputs():
    with pytest.raises(ValueError):
        bootstrap_indices(n=0, iterations=10, seed=1)
    with pytest.raises(ValueError):
        bootstrap_indices(n=10, iterations=0, seed=1)


def test_one_index_matrix_drives_both_models():
    """The SAME resample indices must hit both models in every iteration.

    This is the single easiest pairing mistake: draw an independent index matrix
    per model and the paired bootstrap silently becomes an unpaired one.  The
    synthetic gaps are wide enough that such a regression would leave every other
    test green, so this pins the per-iteration differences recomputed directly
    from the exposed index matrix against the differences the result carries.
    """

    iterations = 30
    seed = 101
    dump_m, dump_b5 = _balanced_dumps(n_per_class=120, iterations=iterations)
    result = bootstrap_differences(dump_m, dump_b5, iterations=iterations, seed=seed)

    indices = bootstrap_indices(dump_m.n, iterations, seed)
    assert indices.shape == (iterations, dump_m.n)

    for metric in METRIC_ORDER:
        entry = result.metrics[metric]
        expected = np.full(iterations, np.nan, dtype=np.float64)
        for position in range(iterations):
            index = indices[position]
            metrics_m = task_metrics(
                dump_m.probabilities[index],
                dump_m.regression_prediction[index],
                dump_m.classification_label[index],
                dump_m.regression_label[index],
            )
            metrics_b5 = task_metrics(
                dump_b5.probabilities[index],
                dump_b5.regression_prediction[index],
                dump_b5.classification_label[index],
                dump_b5.regression_label[index],
            )
            expected[position] = metrics_m[metric] - metrics_b5[metric]

        mask = entry.valid
        assert mask.any()
        # degenerate iterations stay nan, never a silent 0.0
        assert np.all(np.isnan(entry.diff[~mask]))
        # ... and every valid iteration equals m(idx) - b5(idx) on the SAME index
        np.testing.assert_allclose(entry.diff[mask], expected[mask], rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# Degeneracy
# --------------------------------------------------------------------------- #


def test_all_classes_present_detects_missing_rare_class():
    assert all_classes_present(np.array([0, 0, 1, 2, 2]))
    assert not all_classes_present(np.array([0, 0, 1, 1]))  # class 2 absent
    assert not all_classes_present(np.array([0, 0, 0]))


def test_pearson_defined_rejects_zero_variance():
    assert pearson_defined(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0]))
    assert not pearson_defined(np.array([1.0, 1.0, 1.0]), np.array([0.0, 1.0, 2.0]))
    assert not pearson_defined(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.5, 0.5]))
    assert not pearson_defined(np.array([1.0]), np.array([0.5]))


def test_all_constant_labels_mark_macro_and_pearson_degenerate():
    # ~ every resample of an all-one-class problem misses classes and has a
    # constant regression label, so the two fragile metrics are never defined.
    n = 40
    dump_m = _dump("m", _onehot_argmax([0] * n), np.zeros(n), [0] * n, np.zeros(n))
    dump_b5 = _dump("b5", _onehot_argmax([0] * n), np.zeros(n), [0] * n, np.zeros(n))
    result = bootstrap_differences(dump_m, dump_b5, iterations=20, seed=3)
    assert result.metrics["accuracy"].iterations_valid == 20
    assert result.metrics["mae"].iterations_valid == 20
    assert result.metrics["macro_f1"].iterations_valid == 0
    assert result.metrics["macro_f1"].iterations_degenerate == 20
    assert result.metrics["pearson"].iterations_valid == 0
    # degenerate entries must be nan, never a silent 0.0
    assert np.all(np.isnan(result.metrics["pearson"].diff))


def test_balanced_problem_keeps_all_metrics_defined():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=100, iterations=40)
    result = bootstrap_differences(dump_m, dump_b5, iterations=40, seed=5)
    for metric in ("accuracy", "mae"):
        assert result.metrics[metric].iterations_valid == 40
    for metric in ("macro_f1", "pearson"):
        # essentially never degenerate on a large balanced sample; allow a tiny margin
        assert result.metrics[metric].iterations_valid >= int(0.9 * 40)


# --------------------------------------------------------------------------- #
# Point estimates, direction and CI
# --------------------------------------------------------------------------- #


def test_point_estimate_comes_from_the_full_sample_not_the_bootstrap_mean():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=60, iterations=30)
    result = bootstrap_differences(dump_m, dump_b5, iterations=30, seed=11)
    block = summarize(result, confidence=0.95)["accuracy"]
    reference = (
        full_sample_metrics(dump_m)["accuracy"] - full_sample_metrics(dump_b5)["accuracy"]
    )
    assert block["diff_m_minus_b5"] == pytest.approx(reference)
    assert block["point_m"] == pytest.approx(full_sample_metrics(dump_m)["accuracy"])
    assert block["point_b5"] == pytest.approx(full_sample_metrics(dump_b5)["accuracy"])


def test_ci_matches_percentiles_of_signed_differences():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=60, iterations=50)
    result = bootstrap_differences(dump_m, dump_b5, iterations=50, seed=13)
    entry = result.metrics["accuracy"]
    low, high = confidence_interval(entry.diff[entry.valid], 0.95)
    expected = np.percentile(entry.diff[entry.valid], [2.5, 97.5])
    assert (low, high) == pytest.approx(tuple(expected))


def test_conclusive_gap_excludes_zero_and_names_the_better_model():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=150, iterations=60)
    result = bootstrap_differences(dump_m, dump_b5, iterations=60, seed=17)
    block = summarize(result, confidence=0.95)["accuracy"]
    assert block["ci_excludes_zero"] is True
    assert block["better_model"] == "M"
    assert block["ci_low"] > 0.0


def test_mae_sign_convention_marks_a_larger_error_as_worse():
    # M has strictly larger absolute error -> higher MAE -> must be called worse.
    labels = np.array([0, 1, 2, 0, 1, 2] * 10)
    regression_label = np.linspace(0.0, 5.0, labels.size)
    dump_m = _dump("m", _onehot_argmax(labels), regression_label + 3.0, labels, regression_label)
    dump_b5 = _dump("b5", _onehot_argmax(labels), regression_label + 0.1, labels, regression_label)
    result = bootstrap_differences(dump_m, dump_b5, iterations=30, seed=19)
    block = summarize(result, confidence=0.95)["mae"]
    assert IMPROVEMENT_SIGN["mae"] == -1
    assert block["diff_m_minus_b5"] > 0.0
    assert block["better_model"] == "B5"


def test_zero_valid_iterations_yields_no_ci_not_a_nan_interval():
    n = 20
    dump_m = _dump("m", _onehot_argmax([1] * n), np.zeros(n), [1] * n, np.zeros(n))
    dump_b5 = _dump("b5", _onehot_argmax([1] * n), np.zeros(n), [1] * n, np.zeros(n))
    result = bootstrap_differences(dump_m, dump_b5, iterations=10, seed=23)
    block = summarize(result, confidence=0.95)["pearson"]
    assert block["iterations_valid"] == 0
    assert block["ci_low"] is None and block["ci_high"] is None
    assert block["ci_excludes_zero"] is None


# --------------------------------------------------------------------------- #
# Report plumbing
# --------------------------------------------------------------------------- #


def test_build_report_carries_everything_a_reader_needs():
    dump_m, dump_b5 = _balanced_dumps(n_per_class=40, iterations=20)
    result = bootstrap_differences(dump_m, dump_b5, iterations=20, seed=29)
    validation = {
        "m": bootstrap_ci.build_validation(dump_m, Path("no_such_runs"), full_sample_metrics(dump_m)),
        "b5": bootstrap_ci.build_validation(dump_b5, Path("no_such_runs"), full_sample_metrics(dump_b5)),
    }
    report = build_report(dump_m, dump_b5, result, 0.95, validation)
    assert report["rng"]["seed"] == 29
    assert report["iterations_requested"] == 20
    assert report["n_samples"] == dump_m.n
    assert report["inputs"]["m"]["mtime"] == dump_m.mtime
    assert report["inputs"]["b5"]["path"].endswith("b5.npz")
    for metric in METRIC_ORDER:
        assert metric in report["metrics"]
        assert "iterations_degenerate" in report["degeneracy"][metric]
    assert "seed-to-seed" in report["limitation_zh"] or "种子间差异" in report["limitation_zh"]
    # JSON-serialisable without a custom numpy encoder
    text = json.dumps(report, ensure_ascii=False, default=float)
    assert "limitation_zh" in json.loads(text)
    # the Chinese summary renders and states the MAE direction
    summary = format_summary(report)
    assert "MAE" in summary and "误差" in summary


def test_confidence_interval_rejects_out_of_range_confidence():
    with pytest.raises(ValueError):
        confidence_interval(np.array([1.0, 2.0]), 1.0)


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #


def test_load_dump_rejects_missing_arrays(tmp_path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, sample_id=np.array(["a"]), probabilities=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="missing arrays"):
        load_dump(bad)


def test_load_dump_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dump(tmp_path / "absent.npz")


# --------------------------------------------------------------------------- #
# Integration: the real dumps must reproduce the stored metrics
# --------------------------------------------------------------------------- #

M_DUMP = PREDICTIONS / "mtp_prmf_seed1111.npz"
B5_DUMP = PREDICTIONS / "prmf_block_seed1111.npz"


@pytest.mark.skipif(not (M_DUMP.exists() and B5_DUMP.exists()), reason="prediction dumps absent")
def test_real_dumps_are_paired_on_the_same_728_samples():
    dump_m = load_dump(M_DUMP)
    dump_b5 = load_dump(B5_DUMP)
    assert dump_m.n == dump_b5.n == 728
    verify_pairing(dump_m, dump_b5)
    for dump in (dump_m, dump_b5):
        history = json.loads((RUNS / dump.run / "history.json").read_text(encoding="utf-8"))
        expected = max(history, key=lambda row: row["selection_quality"])["epoch"]
        assert dump.selected_epoch == expected


@pytest.mark.skipif(not (M_DUMP.exists() and B5_DUMP.exists()), reason="prediction dumps absent")
@pytest.mark.parametrize("dump_path", [M_DUMP, B5_DUMP])
def test_full_sample_metrics_reproduce_the_stored_clean_metrics(dump_path):
    dump = load_dump(dump_path)
    computed = full_sample_metrics(dump)
    stored = bootstrap_ci.stored_clean_metrics(RUNS / dump.run, dump.selected_epoch)
    assert stored is not None
    for metric in METRIC_ORDER:
        # accuracy/macro_f1 match exactly; MAE/Pearson can drift ~1e-5 when the
        # dump was re-run on a different device than training (M is a cpu dump).
        assert computed[metric] == pytest.approx(stored[metric], abs=1e-4), metric


# --------------------------------------------------------------------------- #
# Guards closing review findings: winner, loader, degeneracy, iteration floor
# --------------------------------------------------------------------------- #


def test_no_winner_is_named_when_the_interval_covers_zero():
    """A row whose interval covers zero must not print a winner (review D2)."""

    dump_m, dump_b5 = _balanced_dumps(n_per_class=40, iterations=30)
    # Identical classification predictions -> the accuracy difference is exactly
    # 0 in every resample, so the CI is [0, 0] and cannot exclude zero.
    tie = PredictionDump(
        path=dump_b5.path,
        run=dump_b5.run,
        mtime=dump_b5.mtime,
        sample_id=dump_b5.sample_id,
        probabilities=dump_m.probabilities,
        regression_prediction=dump_b5.regression_prediction,
        classification_label=dump_m.classification_label,
        regression_label=dump_m.regression_label,
    )
    result = bootstrap_differences(dump_m, tie, iterations=30, seed=37)
    block = summarize(result, confidence=0.95)["accuracy"]
    assert block["ci_excludes_zero"] is False
    assert block["better_model"] is None
    assert block["diff_m_minus_b5"] == 0.0


def test_load_dump_rejects_truncated_regression_array(tmp_path):
    """A truncated dump must fail in the loader, not with a bare IndexError."""

    bad = tmp_path / "truncated.npz"
    np.savez(
        bad,
        sample_id=np.array(["a", "b"]),
        probabilities=np.zeros((2, 3)),
        regression_prediction=np.zeros(1),  # one row short of sample_id
        classification_label=np.array([0, 0]),
        regression_label=np.zeros(2),
    )
    with pytest.raises(ValueError, match="regression_prediction"):
        load_dump(bad)


def test_load_dump_rejects_non_finite_regression(tmp_path):
    """A single NaN must name the dump and the array instead of dying in sklearn."""

    bad = tmp_path / "nan.npz"
    np.savez(
        bad,
        sample_id=np.array(["a", "b"]),
        probabilities=np.zeros((2, 3)),
        regression_prediction=np.array([0.0, np.nan]),
        classification_label=np.array([0, 0]),
        regression_label=np.zeros(2),
    )
    with pytest.raises(ValueError, match="regression_prediction"):
        load_dump(bad)


def test_macro_f1_union_counts_the_predicted_classes():
    """macro-F1 stays 3-class when the prediction supplies a missing label class."""

    labels = np.array([0, 0, 1, 1])  # class 2 absent from the labels
    assert macro_f1_classes_defined(labels, _onehot_argmax([0, 1, 2, 2]))
    # class 2 absent from BOTH labels and predictions -> genuinely degenerate
    assert not macro_f1_classes_defined(labels, _onehot_argmax([0, 1, 0, 1]))


def test_too_few_iterations_is_flagged_unreliable():
    """--iterations 1 must not present itself as a reliable 95% CI (review D7)."""

    dump_m, dump_b5 = _balanced_dumps(n_per_class=30, iterations=1)
    result = bootstrap_differences(dump_m, dump_b5, iterations=1, seed=41)
    validation = {
        "m": bootstrap_ci.build_validation(
            dump_m, Path("no_such_runs"), full_sample_metrics(dump_m)
        ),
        "b5": bootstrap_ci.build_validation(
            dump_b5, Path("no_such_runs"), full_sample_metrics(dump_b5)
        ),
    }
    report = build_report(dump_m, dump_b5, result, 0.95, validation)
    assert report["iterations_requested"] == 1
    assert report["min_reliable_iterations"] > 1
    assert report["reliable"] is False
    assert any("重采样次数" in reason for reason in report["unreliable_reasons"])
