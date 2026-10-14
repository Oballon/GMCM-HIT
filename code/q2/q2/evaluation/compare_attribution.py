"""Section 6.10 attribution comparison: reference basis B3 vs main model M.

Reads the two prediction dumps and prints the four attribution categories side
by side so the paper can be re-based on the actual main model.  Read-only: no
training, no CUDA.

Usage::

    python -m q2.evaluation.compare_attribution
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from q2.evaluation.error_analysis import (
    CLASS_NAMES,
    FRACTION_BUCKETS,
    NEUTRAL,
    per_sample_statistics,
    wilson_interval,
)

PREDICTIONS = Path("q2_artifacts/predictions")
MAIN = "mtp_prmf_seed1111"
REFERENCE = "b3_late_fusion_seed1111"
TEXT_ONLY = "b0_text_seed1111"


def load(run: str) -> Dict[str, object]:
    path = PREDICTIONS / ("%s.npz" % run)
    with np.load(path, allow_pickle=False) as values:
        return {key: np.asarray(values[key]) for key in values.files if key != "meta"}


def accuracy(probabilities: np.ndarray, truth: np.ndarray) -> float:
    return float((probabilities.argmax(axis=1) == truth).mean())


def per_class_f1(probabilities: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    predicted = probabilities.argmax(axis=1)
    out: Dict[str, float] = {}
    for index, name in enumerate(CLASS_NAMES):
        mask = truth == index
        tp = int(((predicted == index) & mask).sum())
        fp = int(((predicted == index) & ~mask).sum())
        fn = int(((predicted != index) & mask).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[name] = {"f1": round(f1, 6), "precision": round(precision, 6),
                     "recall": round(recall, 6), "support": int(mask.sum())}
    return out


def neutral_block(dump: Dict[str, object]) -> Dict[str, object]:
    truth = dump["classification_label"]
    predicted = dump["probabilities"].argmax(axis=1)
    errors = predicted != truth
    missed = (truth == NEUTRAL) & errors
    false = (predicted == NEUTRAL) & errors
    support = int((truth == NEUTRAL).sum())
    hits = int(((truth == NEUTRAL) & (predicted == NEUTRAL)).sum())
    low, high = wilson_interval(hits, support)
    total_errors = int(errors.sum())
    return {
        "n_errors": total_errors,
        "error_rate": round(float(errors.mean()), 6),
        "neutral_support": support,
        "neutral_recall": round(hits / support, 6),
        "neutral_recall_ci95": [round(low, 4), round(high, 4)],
        "neutral_missed": int(missed.sum()),
        "neutral_missed_to_negative": int(((truth == NEUTRAL) & (predicted == 0)).sum()),
        "neutral_missed_to_positive": int(((truth == NEUTRAL) & (predicted == 2)).sum()),
        "neutral_false": int(false.sum()),
        "neutral_false_from_negative": int(((truth == 0) & (predicted == NEUTRAL)).sum()),
        "neutral_false_from_positive": int(((truth == 2) & (predicted == NEUTRAL)).sum()),
        "share_true_neutral": round(float(missed.sum() / total_errors), 6) if total_errors else None,
        "share_pred_neutral": round(float(false.sum() / total_errors), 6) if total_errors else None,
        "share_either_side": round(float((missed | false).sum() / total_errors), 6) if total_errors else None,
    }


def conflict_block(dump: Dict[str, object], text: Dict[str, object]) -> Dict[str, object]:
    index = {str(s): i for i, s in enumerate(text["sample_id"])}
    rows = np.asarray([index[str(s)] for s in dump["sample_id"] if str(s) in index])
    truth = dump["classification_label"]
    multi_pred = dump["probabilities"].argmax(axis=1)
    text_pred = text["probabilities"][rows].argmax(axis=1)
    text_truth = text["classification_label"][rows]
    text_ok = text_pred == text_truth
    multi_ok = multi_pred == truth
    disagree = text_pred != multi_pred
    return {
        "n_shared": int(len(rows)),
        "disagreement_count": int(disagree.sum()),
        "disagreement_rate": round(float(disagree.mean()), 6),
        "text_accuracy": round(float(text_ok.mean()), 6),
        "multimodal_accuracy": round(float(multi_ok.mean()), 6),
        "corrects_text": int((disagree & (~text_ok) & multi_ok).sum()),
        "harms_text": int((disagree & text_ok & (~multi_ok)).sum()),
        "both_wrong_on_disagreement": int((disagree & (~text_ok) & (~multi_ok)).sum()),
        "agree_but_both_wrong": int(((~disagree) & (~text_ok)).sum()),
    }


def missing_fraction_block(dump: Dict[str, object]) -> Dict[str, object]:
    """Accuracy by missing fraction, plus the count-fraction correlation."""

    truth = dump["classification_label"]
    members = np.asarray(dump["masked_artificial_missing"]).astype(np.float64)
    totals = members.sum(axis=-1)
    content = np.asarray(dump["content_len"], dtype=np.float64)
    capacity = np.maximum(1.0, 3.0 * content)
    fractions = totals / capacity[None, :]
    correct = (dump["masked_probabilities"].argmax(axis=2) == truth[None, :]).astype(np.float64)

    buckets = []
    for name, low, high in FRACTION_BUCKETS:
        mask = (fractions > low) & (fractions <= high)
        if not mask.any():
            continue
        selected = correct[mask]
        lo, hi = wilson_interval(int(selected.sum()), int(selected.size))
        buckets.append({
            "bucket": name,
            "n_pairs": int(selected.size),
            "mean_fraction": round(float(fractions[mask].mean()), 4),
            "accuracy": round(float(selected.mean()), 6),
            "ci95": [round(lo, 4), round(hi, 4)],
        })

    per_sample_total = totals.mean(axis=0)
    per_sample_correct = correct.mean(axis=0)
    correlation = float("nan")
    if np.std(per_sample_total) > 0 and np.std(per_sample_correct) > 0:
        correlation = float(np.corrcoef(per_sample_total, per_sample_correct)[0, 1])

    order = np.argsort(-per_sample_total)[:12]
    worst = [{"sample_id": str(dump["sample_id"][i]),
              "mean_missing": round(float(per_sample_total[i]), 2),
              "mean_accuracy": round(float(per_sample_correct[i]), 4)} for i in order]
    return {
        "n_members": int(members.shape[0]),
        "n_pairs": int(fractions.size),
        "clean_accuracy": round(accuracy(dump["probabilities"], truth), 6),
        "pearson_count_vs_accuracy": round(correlation, 6),
        "fraction_buckets": buckets,
        "worst12": worst,
        "worst12_perfect": sum(1 for row in worst if row["mean_accuracy"] >= 0.999),
    }


def native_vision_block(dump: Dict[str, object]) -> Dict[str, object]:
    native = np.asarray(dump["native_missing"])
    truth = dump["classification_label"]
    predicted = dump["probabilities"].argmax(axis=1)
    correct = predicted == truth
    affected = native[:, 2] > 0
    result = {
        "affected_samples": int(affected.sum()),
        "unaffected_samples": int((~affected).sum()),
        "fully_all_zero": int(((native[:, 2] > 0)
                               & (native[:, 2] >= np.asarray(dump["content_len"]))).sum()),
        "audio_affected": int((native[:, 1] > 0).sum()),
        "text_affected": int((native[:, 0] > 0).sum()),
        "accuracy_affected": round(float(correct[affected].mean()), 6) if affected.any() else None,
        "accuracy_unaffected": round(float(correct[~affected].mean()), 6) if (~affected).any() else None,
    }
    if affected.any():
        lo, hi = wilson_interval(int(correct[affected].sum()), int(affected.sum()))
        result["accuracy_affected_ci95"] = [round(lo, 4), round(hi, 4)]
    if (~affected).any():
        lo, hi = wilson_interval(int(correct[~affected].sum()), int((~affected).sum()))
        result["accuracy_unaffected_ci95"] = [round(lo, 4), round(hi, 4)]
    if result["accuracy_affected"] is not None and result["accuracy_unaffected"] is not None:
        result["difference"] = round(result["accuracy_affected"] - result["accuracy_unaffected"], 6)
        a_lo, a_hi = result["accuracy_affected_ci95"]
        u_lo, u_hi = result["accuracy_unaffected_ci95"]
        result["difference_supported"] = bool(a_hi < u_lo or u_hi < a_lo)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path,
                        default=Path("results/attribution_main_vs_reference.json"))
    args = parser.parse_args()

    main_dump = load(MAIN)
    reference_dump = load(REFERENCE)
    text_dump = load(TEXT_ONLY)

    report = {
        "meta": {
            "main_run": MAIN,
            "reference_run": REFERENCE,
            "text_run": TEXT_ONLY,
            "note": "M 为主模型口径；B3 为论文早期使用的参考口径。",
        },
        "clean_performance": {
            "M": per_class_f1(main_dump["probabilities"], main_dump["classification_label"]),
            "B3": per_class_f1(reference_dump["probabilities"],
                               reference_dump["classification_label"]),
        },
        "neutral_confusion": {
            "M": neutral_block(main_dump),
            "B3": neutral_block(reference_dump),
        },
        "text_modality_conflict": {
            "M": conflict_block(main_dump, text_dump),
            "B3": conflict_block(reference_dump, text_dump),
        },
        "long_missing": {
            "M": missing_fraction_block(main_dump),
            "B3": missing_fraction_block(reference_dump),
        },
        "native_vision_zero": {
            "M": native_vision_block(main_dump),
            "B3": native_vision_block(reference_dump),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print("wrote %s" % args.output)

    for section in ("neutral_confusion", "text_modality_conflict"):
        print("\n=== %s ===" % section)
        for run in ("M", "B3"):
            print(" %s: %s" % (run, json.dumps(report[section][run], ensure_ascii=False)))
    print("\n=== long_missing: fraction buckets ===")
    for run in ("M", "B3"):
        block = report["long_missing"][run]
        print(" %s clean=%.4f  r_count=%.4f  worst12_perfect=%d/%d" % (
            run, block["clean_accuracy"], block["pearson_count_vs_accuracy"],
            block["worst12_perfect"], len(block["worst12"])))
        for row in block["fraction_buckets"]:
            print("     %-12s n=%-5d mean=%.3f acc=%.4f %s" % (
                row["bucket"], row["n_pairs"], row["mean_fraction"], row["accuracy"], row["ci95"]))
    print("\n=== native_vision_zero ===")
    for run in ("M", "B3"):
        print(" %s: %s" % (run, json.dumps(report["native_vision_zero"][run], ensure_ascii=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
