"""Paired bootstrap CI for the main model M against the strong baseline B5.

WHY THIS EXISTS
---------------
Plan requirement (``readme/Q2完整建模与实验方案.md`` line 356): report mean±std
over seeds, and for the main model versus P-RMF-Block run a 1000-iteration paired
bootstrap over the FIXED validation samples, giving a 95% CI for the difference
in each of the four metrics.

A paired bootstrap answers one narrow question: *given these two frozen
checkpoints and these 728 validation samples, how much of the observed M-vs-B5
gap is sampling noise from which samples happened to be drawn?*  It resamples
sample indices with replacement, recomputes both models on the SAME indices, and
looks at the distribution of the per-metric difference.

WHAT IT DOES NOT MEASURE  (read this before quoting any number)
--------------------------------------------------------------
A paired bootstrap over samples is NOT seed-to-seed variance.  It says nothing
about how much the method's *score* moves when you retrain from a different
random seed, so a CI that excludes zero licenses only the sentence "THIS
checkpoint beats THIS checkpoint on THESE samples", never "the method beats B5".

The evidence for that warning is per-run, so it is printed from the run instead
of being written down here: :func:`limitation_note` reads the main model's seeds
out of ``seed_spread_evidence`` and the interval verdicts out of the summary, and
composes the caveat from them.  This section used to carry those figures as
literals -- including B5's own Q_select, which a later retrain of B5 moved -- and
so went on describing a comparison that no longer existed.  Keep the rule here;
let the numbers come from the data.

输入是两次已保存的预测 dump（clean pass）：
    M  : q2_artifacts/predictions/mtp_prmf_seed1111.npz
    B5 : q2_artifacts/predictions/prmf_block_seed1111.npz
两者必须覆盖同样的 728 个验证样本且顺序一致，否则直接报错退出，绝不默默相信
数组顺序 —— 一个建立在错误配对上的 bootstrap 比没有 bootstrap 更糟。

DEGENERATE RESAMPLES (handled explicitly, never left as nan)
------------------------------------------------------------
* Pearson r is undefined when either the resampled predictions or the resampled
  labels have zero variance.  ``q2.core.metrics.task_metrics`` silently returns 0.0 in
  that case; here such an iteration is marked INVALID for pearson and dropped
  from the percentile computation instead of being averaged in as a real zero.
* Macro-F1 needs every class present.  ``sklearn`` macro-averages over the union
  of the classes appearing in y_true and y_pred, so a resample is only degraded
  to a 2-class macro when a rare class is missing from BOTH.  The guard therefore
  tests the union of the true labels and each model's argmax predictions and
  demands every plan class be present for both models; a failing iteration is
  marked INVALID for macro_f1 and dropped.
Accuracy and MAE are always defined.  Per-metric degenerate counts are reported;
if more than ``DEGENERATE_WARN_FRACTION`` of iterations are dropped the output is
flagged ``reliable: false`` and says so in the summary.

MAE is an ERROR: a positive (M - B5) difference in MAE means M has the larger
average absolute error, i.e. M is WORSE.  ``IMPROVEMENT_SIGN`` encodes this and
the summary states it in words so a reader cannot misread the sign.

Usage::

    python -m q2.evaluation.bootstrap_ci --iterations 1000 --seed 20260925
"""

from __future__ import annotations

import argparse
import json
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from q2.core.metrics import CLASS_NAMES, task_metrics

#: Metrics reported, in the plan's order.
METRIC_ORDER: Tuple[str, ...] = ("accuracy", "macro_f1", "mae", "pearson")

#: +1 where a larger value is an improvement, -1 for MAE which is an error.
IMPROVEMENT_SIGN: Dict[str, int] = {"accuracy": 1, "macro_f1": 1, "mae": -1, "pearson": 1}

#: Chinese labels for the printed summary.
METRIC_LABELS_ZH: Dict[str, str] = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "mae": "MAE(误差)",
    "pearson": "Pearson r",
}

#: Class encoding fixed by plan section 1.
CLASS_LABELS: Tuple[int, ...] = (0, 1, 2)

#: Above this dropped-iteration fraction the CI is called unreliable.
DEGENERATE_WARN_FRACTION = 0.05

#: Below this many resamples a 95% percentile CI is degenerate (one or a handful
#: of draws can produce a zero-width interval) and the result is flagged
#: ``reliable: false`` regardless of the degenerate fraction.
MIN_RELIABLE_ITERATIONS = 100

#: Arrays required in every dump.  Deliberately excludes the masked passes:
#: the stored Accuracy/Macro-F1/MAE/Pearson are clean-pass numbers, so a
#: bootstrap over masked arrays would not be comparable to the reported table.
REQUIRED_ARRAYS: Tuple[str, ...] = (
    "sample_id",
    "probabilities",
    "regression_prediction",
    "classification_label",
    "regression_label",
)

#: The rule, which is structural and therefore stable.  The evidence for it is
#: not: see :func:`limitation_note`, which composes this with the seed spread and
#: the interval verdicts of the run being reported.
LIMITATION_ZH = (
    "【重要限制】本配对 bootstrap 只衡量这两个 checkpoint 在固定验证样本上的"
    "抽样不确定性（sampling uncertainty），不衡量种子间差异（seed-to-seed variance）。"
)
LIMITATION_CONCLUSION_ZH = (
    "因此即使区间排除 0，也只能支持“该 checkpoint 在这批样本上优于该 checkpoint”，"
    "不能支持“该方法优于 B5”，不得据此下“显著提升”结论。"
)


def limitation_note(
    n_samples: int,
    summary: Dict[str, Dict[str, object]],
    seed_spread: Optional[Sequence[Dict[str, object]]] = None,
) -> str:
    """The caveat, its numbers read from this run rather than remembered.

    The sentence this replaces carried the seed figures as literals -- "两个已完成
    的种子", "0.7311 vs 0.7256", and a Q_select for B5 that a later retrain of B5
    moved.  A literal cannot notice either event, so the caveat went on quoting a
    B5 that no longer existed from inside a freshly generated file.  The rule is
    structural; only the evidence moves, so only the evidence is computed here.
    """

    spread = [item for item in (seed_spread or []) if item.get("run")]
    scores = [
        float(item["stored_selection_quality"])
        for item in spread
        if isinstance(item.get("stored_selection_quality"), (int, float))
    ]
    # Named with their scores, not counted by marker.  Counting markers once read
    # as counting *finished* seeds -- and the shipped main model carries no marker,
    # because it predates the queue, so the caveat appeared to call the model that
    # produced this very report unfinished.  The runs and their stored selection
    # qualities are what the claim is actually about.
    named = [
        "%s（%.4f）" % (item["run"], float(item["stored_selection_quality"]))
        for item in spread
        if isinstance(item.get("stored_selection_quality"), (int, float))
    ]
    if len(named) >= 2:
        evidence = "本报告取到 %d 个主模型种子：%s，跨度 %.4f。" % (
            len(named),
            "、".join(named),
            max(scores) - min(scores),
        )
    elif named:
        evidence = "本报告只取到 1 个主模型种子：%s，种子间跨度无法给出。" % named[0]
    else:
        evidence = "本报告未取到主模型种子的历史记录，种子间跨度无法给出。"

    verdicts = [
        "%s 偏向 %s" % (summary[metric].get("label_zh", metric), summary[metric]["better_model"])
        for metric in METRIC_ORDER
        if metric in summary and summary[metric].get("ci_excludes_zero")
    ]
    if verdicts:
        intervals = (
            "本次区间排除 0 的指标有：%s；这些区间同样只描述该 checkpoint，不描述方法。"
            % "、".join(verdicts)
        )
    else:
        intervals = "本次四项指标的 95% 区间均包含 0，两个方向上都不足以支持结论。"

    return "%s本次比较使用 %d 个固定验证样本；%s%s%s" % (
        LIMITATION_ZH,
        int(n_samples),
        evidence,
        intervals,
        LIMITATION_CONCLUSION_ZH,
    )

MAE_DIRECTION_ZH = (
    "差值定义为 M - B5。MAE 是误差指标，数值越小越好：差值为正表示 M 的平均绝对误差"
    "更大、即 M 更差；只有差值为负才代表 M 在 MAE 上更好。"
)


@dataclass
class PredictionDump:
    """The clean-pass arrays of one saved prediction dump."""

    path: Path
    run: str
    mtime: float
    sample_id: np.ndarray
    probabilities: np.ndarray
    regression_prediction: np.ndarray
    classification_label: np.ndarray
    regression_label: np.ndarray
    selected_epoch: Optional[int] = None
    #: Training-time Q_select recorded in the dump meta, when present.  Storing
    #: it makes the seed-spread / M-vs-B5 caveat checkable from the JSON alone.
    stored_selection_quality: Optional[float] = None

    @property
    def n(self) -> int:
        return int(len(self.sample_id))


@dataclass
class MetricBootstrap:
    """Bootstrap result for one metric (signed difference, M minus B5)."""

    metric: str
    point_m: float
    point_b5: float
    point_diff: float
    diff: np.ndarray          # (iterations,) signed, nan where invalid
    valid: np.ndarray         # (iterations,) bool

    @property
    def iterations_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def iterations_degenerate(self) -> int:
        return int(self.valid.size - self.valid.sum())

    @property
    def abs_diff(self) -> np.ndarray:
        """Per-iteration ``|diff|`` aligned to ``diff`` (nan where invalid).

        The plan asks for both the signed and the absolute difference.  The
        signed series is ``diff``; this is its elementwise absolute value.  The
        single full-sample scalar is reported separately as ``abs_point_diff``.
        """
        return np.abs(self.diff)


@dataclass
class BootstrapResult:
    iterations: int
    seed: int
    n: int
    metrics: Dict[str, MetricBootstrap]


# --------------------------------------------------------------------------- #
# Loading and pairing
# --------------------------------------------------------------------------- #


def load_dump(path: Path) -> PredictionDump:
    """Load one prediction dump, refusing anything not written by dump_predictions."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("prediction dump not found: %s" % path)
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in REQUIRED_ARRAYS if key not in data.files]
        if missing:
            raise ValueError("%s is missing arrays %s" % (path, missing))
        sample_id = np.asarray(data["sample_id"])
        probabilities = np.asarray(data["probabilities"], dtype=np.float64)
        regression_prediction = np.asarray(data["regression_prediction"], dtype=np.float64)
        classification_label = np.asarray(data["classification_label"])
        regression_label = np.asarray(data["regression_label"], dtype=np.float64)
        meta: Dict[str, object] = {}
        if "meta" in data.files:
            meta = json.loads(str(data["meta"]))

    if probabilities.ndim != 2 or probabilities.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            "%s: probabilities has shape %s, expected (N, %d)"
            % (path, probabilities.shape, len(CLASS_NAMES))
        )

    # Every array must line up with sample_id.  A truncated dump would otherwise
    # pass here and die with a bare IndexError deep inside the bootstrap loop,
    # naming neither the dump nor the offending array.
    n = len(sample_id)
    for array_name, array in (
        ("probabilities", probabilities),
        ("regression_prediction", regression_prediction),
        ("classification_label", classification_label),
        ("regression_label", regression_label),
    ):
        if array.shape[0] != n:
            raise ValueError(
                "%s: %s has %d row(s) but sample_id has %d; the dump is truncated "
                "or misaligned" % (path, array_name, array.shape[0], n)
            )
    if classification_label.ndim != 1:
        raise ValueError(
            "%s: classification_label has shape %s, expected (N,)"
            % (path, classification_label.shape)
        )

    # The regression arrays feed sklearn directly; a single NaN would raise
    # mid-loop with a message naming neither the dump nor the array.  Refuse it
    # here instead.  probabilities are checked too so a corrupt argmax is caught.
    for array_name, array in (
        ("probabilities", probabilities),
        ("regression_prediction", regression_prediction),
        ("regression_label", regression_label),
    ):
        non_finite = int((~np.isfinite(array)).sum())
        if non_finite:
            raise ValueError(
                "%s: %s contains %d non-finite value(s); refusing to bootstrap "
                "over a corrupt dump" % (path, array_name, non_finite)
            )

    stored_selection_quality = meta.get("stored_selection_quality")

    return PredictionDump(
        path=path,
        run=str(meta.get("run", path.stem)),
        mtime=path.stat().st_mtime,
        sample_id=sample_id,
        probabilities=probabilities,
        regression_prediction=regression_prediction,
        classification_label=classification_label,
        regression_label=regression_label,
        selected_epoch=int(meta["selected_epoch"]) if "selected_epoch" in meta else None,
        stored_selection_quality=(
            float(stored_selection_quality) if stored_selection_quality is not None else None
        ),
    )


def verify_pairing(dump_m: PredictionDump, dump_b5: PredictionDump) -> None:
    """Fail loudly unless the two dumps cover the same samples in the same order.

    The pairing is the whole point of a paired bootstrap, so it is checked here
    instead of being trusted: identical ``sample_id`` sequence, and identical
    ground-truth labels (the metrics are computed against the shared truth).
    """

    if dump_m.n != dump_b5.n:
        raise ValueError(
            "paired bootstrap needs equal sample counts: M has %d, B5 has %d"
            % (dump_m.n, dump_b5.n)
        )
    if not np.array_equal(dump_m.sample_id, dump_b5.sample_id):
        mismatch = np.flatnonzero(dump_m.sample_id != dump_b5.sample_id)
        first = int(mismatch[0]) if mismatch.size else -1
        raise ValueError(
            "sample_id arrays are not aligned: %d/%d positions differ, first at index %d "
            "(%r vs %r). Refusing to bootstrap over a misidentified pairing."
            % (mismatch.size, dump_m.n, first, dump_m.sample_id[first], dump_b5.sample_id[first])
        )
    if not np.array_equal(dump_m.classification_label, dump_b5.classification_label):
        raise ValueError("paired dumps disagree on classification_label; ground truth must be shared")
    if not np.array_equal(dump_m.regression_label, dump_b5.regression_label):
        raise ValueError("paired dumps disagree on regression_label; ground truth must be shared")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def full_sample_metrics(dump: PredictionDump) -> Dict[str, float]:
    """The four metrics on the full clean pass, via the shared ``task_metrics``.

    ``task_metrics`` argmaxes its first argument for classification, so the
    softmax probabilities from the dump give exactly the same predicted class as
    logits would; the regression prediction is used as-is.  Reusing the shared
    helper is deliberate -- a second, subtly different macro-F1 would silently
    invalidate every comparison against the reported table.
    """

    return task_metrics(
        dump.probabilities,
        dump.regression_prediction,
        dump.classification_label,
        dump.regression_label,
    )


def bootstrap_indices(n: int, iterations: int, seed: int) -> np.ndarray:
    """``(iterations, n)`` resample indices, drawn with replacement.

    All draws come from one ``numpy.random.default_rng(seed)`` (PCG64) so a
    rerun with the same seed reproduces the CI exactly.  Drawing the full matrix
    up front also keeps the RNG stream independent of per-iteration work.
    """

    if n <= 0:
        raise ValueError("n must be positive")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(iterations, n), dtype=np.int64)


def pearson_defined(prediction: np.ndarray, label: np.ndarray) -> bool:
    """Mirror of the zero-variance guard inside ``metrics.task_metrics``."""

    return bool(len(label) > 1 and np.std(prediction) > 0.0 and np.std(label) > 0.0)


def all_classes_present(label: np.ndarray) -> bool:
    """True when every plan class appears, so macro-F1 keeps its 3-class meaning."""

    return set(np.unique(np.asarray(label)).tolist()) >= set(CLASS_LABELS)


def macro_f1_classes_defined(labels: np.ndarray, prediction: np.ndarray) -> bool:
    """True when this model's macro-F1 is still a 3-class macro.

    ``sklearn`` macro-averages over the union of the classes present in y_true
    and y_pred, so a class missing from the labels alone does not change the
    definition as long as the prediction supplies it.  Requiring the union of the
    true labels and this model's argmax predictions to cover every plan class is
    exactly the condition under which macro-F1 keeps its 3-class meaning.
    """

    predicted = np.asarray(prediction).argmax(axis=-1)
    present = set(np.unique(np.asarray(labels)).tolist()) | set(np.unique(predicted).tolist())
    return present >= set(CLASS_LABELS)


def _degeneracy(dump_m: PredictionDump, dump_b5: PredictionDump, index: np.ndarray) -> Dict[str, bool]:
    """Which metrics are well defined on this resample."""

    labels = dump_m.classification_label[index]
    regression_labels = dump_m.regression_label[index]
    return {
        "accuracy": True,
        "macro_f1": (
            macro_f1_classes_defined(labels, dump_m.probabilities[index])
            and macro_f1_classes_defined(labels, dump_b5.probabilities[index])
        ),
        "mae": True,
        "pearson": pearson_defined(dump_m.regression_prediction[index], regression_labels)
        and pearson_defined(dump_b5.regression_prediction[index], regression_labels),
    }


def bootstrap_differences(
    dump_m: PredictionDump,
    dump_b5: PredictionDump,
    iterations: int,
    seed: int,
) -> BootstrapResult:
    """Run the paired bootstrap and return signed (M - B5) differences per metric."""

    verify_pairing(dump_m, dump_b5)
    n = dump_m.n
    indices = bootstrap_indices(n, iterations, seed)

    diff = {metric: np.full(iterations, np.nan, dtype=np.float64) for metric in METRIC_ORDER}
    valid = {metric: np.zeros(iterations, dtype=bool) for metric in METRIC_ORDER}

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
        degeneracy = _degeneracy(dump_m, dump_b5, index)
        for metric in METRIC_ORDER:
            if degeneracy[metric]:
                valid[metric][position] = True
                diff[metric][position] = metrics_m[metric] - metrics_b5[metric]

    point_m = full_sample_metrics(dump_m)
    point_b5 = full_sample_metrics(dump_b5)
    metrics = {
        metric: MetricBootstrap(
            metric=metric,
            point_m=float(point_m[metric]),
            point_b5=float(point_b5[metric]),
            point_diff=float(point_m[metric] - point_b5[metric]),
            diff=diff[metric],
            valid=valid[metric],
        )
        for metric in METRIC_ORDER
    }
    return BootstrapResult(iterations=iterations, seed=seed, n=n, metrics=metrics)


def confidence_interval(samples: np.ndarray, confidence: float) -> Tuple[float, float]:
    """Percentile CI; the plan asks for the 2.5th and 97.5th percentiles."""

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1), got %r" % confidence)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.percentile(np.asarray(samples, dtype=np.float64), [alpha * 100.0, (1.0 - alpha) * 100.0])
    return float(low), float(high)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _display_width(text: str) -> int:
    """Terminal display width; East Asian wide/fullwidth glyphs count as 2.

    ``str.ljust`` counts characters, not columns, so padding a Chinese label with
    ``%-12s`` leaves the table visibly ragged in a terminal that renders CJK as
    double width.
    """

    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(text))


def _pad(text: str, width: int) -> str:
    """Left-justify ``text`` to ``width`` display columns."""

    text = str(text)
    return text + " " * max(0, width - _display_width(text))


def _iso_utc(mtime: float) -> str:
    """A raw epoch float as an auditable ISO-8601 UTC timestamp."""

    return datetime.fromtimestamp(float(mtime), timezone.utc).isoformat()


def summarize(result: BootstrapResult, confidence: float) -> Dict[str, Dict[str, object]]:
    """Per-metric point estimate, CI, direction and degeneracy counts."""

    summary: Dict[str, Dict[str, object]] = {}
    for metric in METRIC_ORDER:
        entry = result.metrics[metric]
        values = entry.diff[entry.valid]
        block: Dict[str, object] = {
            "metric": metric,
            "label_zh": METRIC_LABELS_ZH[metric],
            "improvement_sign": IMPROVEMENT_SIGN[metric],
            "point_m": entry.point_m,
            "point_b5": entry.point_b5,
            "diff_m_minus_b5": entry.point_diff,
            # Full-sample |M - B5| as a SINGLE scalar.  This is NOT a per-iteration
            # series (the per-iteration absolute differences are available as
            # ``MetricBootstrap.abs_diff``); the old name ``abs_diff`` invited
            # exactly that misreading.
            "abs_point_diff": abs(entry.point_diff),
            "iterations_requested": result.iterations,
            "iterations_valid": entry.iterations_valid,
            "iterations_degenerate": entry.iterations_degenerate,
            "degenerate_fraction": entry.iterations_degenerate / float(result.iterations),
        }
        if values.size:
            low, high = confidence_interval(values, confidence)
            excludes_zero = bool(low > 0.0 or high < 0.0)
            # A winner is named ONLY when the interval excludes zero.  Deriving it
            # from the point estimate alone is exactly the failure this module
            # exists to prevent: a reader who drops the CI column would otherwise
            # read a "win" on a metric whose interval covers zero.
            if excludes_zero:
                improvement = IMPROVEMENT_SIGN[metric] * entry.point_diff
                better = "M" if improvement > 0 else ("B5" if improvement < 0 else "tie")
                better_reason = "CI excludes 0"
            else:
                better = None
                better_reason = "CI includes 0; no winner claimed"
            block.update(
                {
                    "ci_low": low,
                    "ci_high": high,
                    "ci_excludes_zero": excludes_zero,
                    "better_model": better,
                    "better_model_reason": better_reason,
                    "bootstrap_mean": float(np.mean(values)),
                }
            )
        else:
            block.update(
                {
                    "ci_low": None,
                    "ci_high": None,
                    "ci_excludes_zero": None,
                    "better_model": None,
                    "better_model_reason": "no valid resamples; cannot form a CI",
                    "bootstrap_mean": None,
                    "note": "no valid resamples; cannot form a CI (report as such)",
                }
            )
        summary[metric] = block
    return summary


def stored_clean_metrics(run_dir: Path, epoch: Optional[int]) -> Optional[Dict[str, float]]:
    """Best-effort read of the stored ``valid_clean`` block for cross-checking.

    Uses the history entry whose epoch matches the dump meta when available,
    otherwise the entry with the highest selection_quality.  Returns None when
    no history exists so validation degrades to "not available" rather than a
    false pass.
    """

    history_path = Path(run_dir) / "history.json"
    if not history_path.exists():
        return None
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if not history:
        return None
    if epoch is not None:
        for entry in history:
            if int(entry.get("epoch", -1)) == int(epoch):
                return {key: float(value) for key, value in entry["valid_clean"].items()}
    best = max(history, key=lambda item: item.get("selection_quality", float("-inf")))
    return {key: float(value) for key, value in best["valid_clean"].items()}


def _best_history_entry(run_dir: Path) -> Optional[Dict[str, object]]:
    """History entry with the highest stored ``selection_quality``, or None."""

    history_path = Path(run_dir) / "history.json"
    if not history_path.exists():
        return None
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if not history:
        return None
    return max(history, key=lambda item: item.get("selection_quality", float("-inf")))


def seed_spread_evidence(
    runs_dir: Path, m_run: str, b5_run: str
) -> List[Dict[str, object]]:
    """Stored Q_select / Macro-F1 for each seed of the main model.

    The limitation caveat compares the M-vs-B5 gap against the spread across the
    main model's own seeds, so those numbers must be recoverable from the report
    JSON rather than only asserted in prose.  Sibling seed runs are found by the
    prefix before ``_seed`` in the M run name; a missing runs directory degrades
    to an empty list so the report still builds (e.g. in unit tests).
    """

    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    prefix = str(m_run).split("_seed")[0]
    evidence: List[Dict[str, object]] = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir() or child.name == b5_run:
            continue
        if child.name.split("_seed")[0] != prefix:
            continue
        entry = _best_history_entry(child)
        if entry is None:
            continue
        valid_clean = entry.get("valid_clean") or {}
        selection = entry.get("selection_quality")
        evidence.append(
            {
                "run": child.name,
                "queue_done": bool((child / "queue_done.json").exists()),
                "selected_epoch": int(entry.get("epoch", -1)),
                "stored_selection_quality": (
                    float(selection) if selection is not None else None
                ),
                "macro_f1": (
                    float(valid_clean["macro_f1"]) if "macro_f1" in valid_clean else None
                ),
                "accuracy": (
                    float(valid_clean["accuracy"]) if "accuracy" in valid_clean else None
                ),
            }
        )
    return evidence


def build_validation(
    dump: PredictionDump,
    runs_dir: Path,
    computed: Dict[str, float],
) -> Dict[str, object]:
    """Compare freshly computed full-sample metrics against the stored ones."""

    stored = stored_clean_metrics(Path(runs_dir) / dump.run, dump.selected_epoch)
    block: Dict[str, object] = {
        "run": dump.run,
        "computed_full_sample": {metric: float(computed[metric]) for metric in METRIC_ORDER},
        "stored": stored,
    }
    if stored is None:
        block["status"] = "no stored metrics found"
        return block
    deltas = {
        metric: float(computed[metric] - stored[metric]) for metric in METRIC_ORDER if metric in stored
    }
    block["delta"] = deltas
    block["status"] = "match" if all(abs(value) < 1e-4 for value in deltas.values()) else "MISMATCH"
    return block


def build_report(
    dump_m: PredictionDump,
    dump_b5: PredictionDump,
    result: BootstrapResult,
    confidence: float,
    validation: Dict[str, object],
    seed_spread: Optional[List[Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Assemble the JSON payload written to q2_artifacts/report/."""

    summary = summarize(result, confidence)
    degenerate = {
        metric: {
            "iterations_valid": int(summary[metric]["iterations_valid"]),
            "iterations_degenerate": int(summary[metric]["iterations_degenerate"]),
            "degenerate_fraction": float(summary[metric]["degenerate_fraction"]),
        }
        for metric in METRIC_ORDER
    }
    worst_fraction = max(item["degenerate_fraction"] for item in degenerate.values())
    unreliable_reasons: List[str] = []
    if worst_fraction > DEGENERATE_WARN_FRACTION:
        unreliable_reasons.append(
            "退化重采样比例 %.1f%% 超过阈值 %.1f%%"
            % (worst_fraction * 100.0, DEGENERATE_WARN_FRACTION * 100.0)
        )
    if result.iterations < MIN_RELIABLE_ITERATIONS:
        unreliable_reasons.append(
            "重采样次数 %d 少于可靠下限 %d：百分位区间退化，不能当作有效的 95%% CI"
            % (result.iterations, MIN_RELIABLE_ITERATIONS)
        )
    reliable = not unreliable_reasons
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "comparison": "%s (M) vs %s (B5)" % (dump_m.run, dump_b5.run),
        "n_samples": result.n,
        "iterations_requested": result.iterations,
        "confidence": confidence,
        "rng": {"seed": result.seed, "generator": "numpy.random.default_rng (PCG64)"},
        "inputs": {
            "m": {"path": str(dump_m.path), "mtime": dump_m.mtime,
                  "mtime_iso": _iso_utc(dump_m.mtime), "run": dump_m.run,
                  "selected_epoch": dump_m.selected_epoch,
                  "stored_selection_quality": dump_m.stored_selection_quality},
            "b5": {"path": str(dump_b5.path), "mtime": dump_b5.mtime,
                   "mtime_iso": _iso_utc(dump_b5.mtime), "run": dump_b5.run,
                   "selected_epoch": dump_b5.selected_epoch,
                   "stored_selection_quality": dump_b5.stored_selection_quality},
        },
        # Q_select / Macro-F1 for every main-model seed, so the seed-spread caveat
        # can be checked from this JSON without opening the run histories.
        "seed_spread_evidence": seed_spread or [],
        "metrics": summary,
        "degeneracy": degenerate,
        "degenerate_warn_fraction": DEGENERATE_WARN_FRACTION,
        "min_reliable_iterations": MIN_RELIABLE_ITERATIONS,
        "reliable": reliable,
        "unreliable_reasons": unreliable_reasons,
        "validation_full_sample": validation,
        "mae_direction_zh": MAE_DIRECTION_ZH,
        "limitation_zh": limitation_note(result.n, summary, seed_spread),
    }


def format_summary(report: Dict[str, object]) -> str:
    """The human-readable Chinese summary printed to stdout."""

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("配对 bootstrap：主模型 M vs P-RMF-Block (B5)")
    lines.append("=" * 78)
    lines.append(
        "验证样本 %d 对 | 重采样 %d 次 | 置信度 %.0f%% | RNG seed %d"
        % (
            report["n_samples"],
            report["iterations_requested"],
            float(report["confidence"]) * 100.0,
            report["rng"]["seed"],
        )
    )
    lines.append("M  : %s" % report["inputs"]["m"]["path"])
    lines.append("B5 : %s" % report["inputs"]["b5"]["path"])
    lines.append("")
    columns = ("指标", "M", "B5", "差值(M-B5)", "95% CI", "排除0", "更优")
    widths = (14, 10, 10, 14, 24, 8, 14)
    header = "  ".join(_pad(name, width) for name, width in zip(columns, widths))
    lines.append(header)
    lines.append("-" * _display_width(header))
    for metric in METRIC_ORDER:
        block = report["metrics"][metric]
        interval = (
            "[%+.4f, %+.4f]" % (block["ci_low"], block["ci_high"])
            if block["ci_low"] is not None
            else "不可用"
        )
        excludes = (
            "是" if block["ci_excludes_zero"] else "否"
        ) if block["ci_excludes_zero"] is not None else "-"
        # No winner is printed unless the interval excludes zero; "未定(含0)"
        # cannot be read as a win.
        if block["better_model"] is not None:
            better = block["better_model"]
        elif block["ci_excludes_zero"] is False:
            better = "未定(含0)"
        else:
            better = "-"
        cells = (
            block["label_zh"],
            "%.4f" % block["point_m"],
            "%.4f" % block["point_b5"],
            "%+.4f" % block["diff_m_minus_b5"],
            interval,
            excludes,
            better,
        )
        lines.append("  ".join(_pad(cell, width) for cell, width in zip(cells, widths)))
    lines.append("")
    lines.append(MAE_DIRECTION_ZH)
    lines.append("")
    lines.append("退化重采样统计（已从对应指标的百分位中剔除，不做 nan/0 填充）：")
    for metric in METRIC_ORDER:
        block = report["metrics"][metric]
        lines.append(
            "  %s 有效 %d/%d，退化 %d 次（%.2f%%）"
            % (
                _pad(block["label_zh"], 12),
                block["iterations_valid"],
                block["iterations_requested"],
                block["iterations_degenerate"],
                float(block["degenerate_fraction"]) * 100.0,
            )
        )
    for reason in report.get("unreliable_reasons", []):
        lines.append("  !! %s，本 CI 结论不可靠。" % reason)
    lines.append("")
    lines.append("全样本点估计校验（自算 vs 已存储）：")
    for key in ("m", "b5"):
        block = report["validation_full_sample"][key]
        stored = block.get("stored")
        if stored is None:
            lines.append("  %-10s %s" % (block["run"], "无可用存储指标"))
            continue
        parts = []
        for metric in METRIC_ORDER:
            parts.append(
                "%s %.6f vs %.6f" % (metric, block["computed_full_sample"][metric], stored[metric])
            )
        lines.append("  %-10s %s [%s]" % (block["run"], " | ".join(parts), block["status"]))
    lines.append("")
    lines.append(report["limitation_zh"])
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--m-dump",
        type=Path,
        default=Path("q2_artifacts/predictions/mtp_prmf_seed1111.npz"),
        help="main model M clean-pass dump",
    )
    parser.add_argument(
        "--b5-dump",
        type=Path,
        default=Path("q2_artifacts/predictions/prmf_block_seed1111.npz"),
        help="P-RMF-Block (B5) clean-pass dump",
    )
    parser.add_argument("--runs", type=Path, default=Path("q2_artifacts/runs"),
                        help="run directory tree, for the stored-metric cross-check")
    parser.add_argument("--output", type=Path,
                        default=Path("q2_artifacts/report/bootstrap_m_vs_b5.json"))
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260925,
                        help="RNG seed; fixed so a rerun reproduces the CI exactly")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--dry-run", action="store_true",
                        help="shrink to 100 iterations, print only, write no JSON")
    parser.add_argument("--no-overwrite", action="store_true",
                        help="refuse instead of replacing an existing output file")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    iterations = min(args.iterations, 100) if args.dry_run else args.iterations

    dump_m = load_dump(args.m_dump)
    dump_b5 = load_dump(args.b5_dump)
    verify_pairing(dump_m, dump_b5)

    started = time.perf_counter()
    result = bootstrap_differences(dump_m, dump_b5, iterations=iterations, seed=args.seed)
    elapsed = time.perf_counter() - started

    validation = {
        "m": build_validation(dump_m, args.runs, full_sample_metrics(dump_m)),
        "b5": build_validation(dump_b5, args.runs, full_sample_metrics(dump_b5)),
    }
    seed_spread = seed_spread_evidence(args.runs, dump_m.run, dump_b5.run)
    report = build_report(dump_m, dump_b5, result, args.confidence, validation, seed_spread)

    print(format_summary(report))
    print("")
    print("bootstrap 用时 %.2fs" % elapsed)

    if args.dry_run:
        print("[dry-run] 未写出 JSON（%s）" % args.output)
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    existed = args.output.exists()
    if existed and args.no_overwrite:
        raise SystemExit(
            "拒绝覆盖已存在的产物 %s；如确要覆盖请去掉 --no-overwrite" % args.output
        )
    if existed:
        print(
            "显式覆盖已有产物 %s（原 mtime=%s）"
            % (args.output, _iso_utc(args.output.stat().st_mtime))
        )
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print("已写出 %s" % args.output)


if __name__ == "__main__":
    main()
