#!/usr/bin/env python3
"""由 V3.1 的逐样本预测画验证集（728 条）图：混淆矩阵 + 回归/残差。

论文 §6.7.6 与 §7 用的同一批图。**本脚本只画图、只统计，不训练也不改动模型**；
输入是 ``dump_predictions.py`` 导出的逐样本 CSV（728 行、20 个字段），
列名需含 ``sample_id / classification_label / predicted_class /
regression_label / regression_prediction``。

用法::

    python plot_q3_validation.py --input <...>/v31_valid728_per_sample_predictions.csv \
        --out <输出目录>

输出（--out 目录下）
    q3_v31_validation_confusion.png/.pdf
    q3_v31_validation_regression.png/.pdf
    q3_v31_validation_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAMES = ("Negative", "Neutral", "Positive")
BLUE = "#246B9A"
ORANGE = "#D9893D"


def summarize(frame: pd.DataFrame) -> dict:
    required = {
        "sample_id", "classification_label", "predicted_class",
        "regression_label", "regression_prediction",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if len(frame) != 728 or frame["sample_id"].duplicated().any():
        raise ValueError("Expected 728 distinct validation samples")

    truth = frame["classification_label"].to_numpy(dtype=int)
    pred = frame["predicted_class"].to_numpy(dtype=int)
    y = frame["regression_label"].to_numpy(dtype=float)
    yhat = frame["regression_prediction"].to_numpy(dtype=float)
    if not (np.isin(truth, (0, 1, 2)).all() and np.isin(pred, (0, 1, 2)).all()):
        raise ValueError("Class labels must be 0, 1, or 2")

    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (truth, pred), 1)
    per_class = []
    for i, name in enumerate(NAMES):
        tp = int(matrix[i, i])
        support = int(matrix[i].sum())
        predicted = int(matrix[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({
            "class": name, "support": support, "precision": precision,
            "recall": recall, "f1": f1,
        })

    soft_class = np.where(yhat < -1 / 6, 0, np.where(yhat > 1 / 12, 2, 1))
    sign_class = np.where(yhat < 0, 0, np.where(yhat > 0, 2, 1))
    errors = int((truth != pred).sum())
    return {
        "n": len(frame),
        "correct": int((truth == pred).sum()),
        "errors": errors,
        "accuracy": float((truth == pred).mean()),
        "macro_f1": float(np.mean([row["f1"] for row in per_class])),
        "mae": float(np.abs(yhat - y).mean()),
        "pearson": float(np.corrcoef(y, yhat)[0, 1]),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
        "error_flows": {
            "true_neutral_to_other": int(matrix[1, 0] + matrix[1, 2]),
            "other_to_neutral": int(matrix[0, 1] + matrix[2, 1]),
            "negative_positive_direct": int(matrix[0, 2] + matrix[2, 0]),
        },
        "classification_regression_conflict": {
            "training_boundary_count": int((pred != soft_class).sum()),
            "training_boundary_rate": float((pred != soft_class).mean()),
            "zero_sign_count": int((pred != sign_class).sum()),
            "zero_sign_rate": float((pred != sign_class).mean()),
        },
    }


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_confusion(summary: dict, output: Path) -> None:
    matrix = np.asarray(summary["confusion_matrix"])
    fractions = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            color = "white" if fractions[i, j] > 0.55 else "#142B3A"
            ax.text(j, i, f"{matrix[i, j]}\n{fractions[i, j]:.1%}",
                    ha="center", va="center", fontsize=11, color=color)
    ax.set_xticks(range(3), NAMES)
    ax.set_yticks(range(3), NAMES)
    ax.set_xlabel("Predicted polarity")
    ax.set_ylabel("True polarity")
    ax.set_title("V3.1 validation confusion matrix (n = 728)", pad=14)
    bar = fig.colorbar(image, ax=ax, shrink=0.82, pad=0.03)
    bar.set_label("Recall within true class")
    fig.tight_layout()
    save_figure(fig, output)


def plot_regression(frame: pd.DataFrame, summary: dict, output: Path) -> None:
    y = frame["regression_label"].to_numpy(dtype=float)
    yhat = frame["regression_prediction"].to_numpy(dtype=float)
    truth = frame["classification_label"].to_numpy(dtype=int)
    residual = yhat - y
    fig, (scatter, box) = plt.subplots(1, 2, figsize=(10.6, 4.9),
                                       gridspec_kw={"width_ratios": [1.15, 1]})
    scatter.scatter(y, yhat, s=13, alpha=0.34, color=BLUE, edgecolors="none")
    scatter.plot([-3, 3], [-3, 3], ls="--", lw=1.2, color="#66727A", label="Ideal prediction")
    scatter.set(xlim=(-3.15, 3.15), ylim=(-3.15, 3.15),
                xlabel="True sentiment intensity", ylabel="Predicted intensity")
    scatter.text(0.03, 0.97,
                 f"MAE = {summary['mae']:.3f}\nPearson r = {summary['pearson']:.3f}",
                 transform=scatter.transAxes, va="top", ha="left", fontsize=10,
                 bbox={"facecolor": "white", "edgecolor": "#CBD4D9", "alpha": 0.95})
    scatter.legend(loc="lower right", frameon=False, fontsize=9)
    scatter.grid(alpha=0.17)

    groups = [residual[truth == i] for i in range(3)]
    box.boxplot(groups, labels=NAMES, patch_artist=True, showfliers=True,
                medianprops={"color": "#17354A", "linewidth": 1.4},
                boxprops={"facecolor": "#DCEBF4", "edgecolor": BLUE},
                whiskerprops={"color": BLUE}, capprops={"color": BLUE},
                flierprops={"marker": ".", "markersize": 3, "alpha": 0.35,
                            "markerfacecolor": ORANGE, "markeredgecolor": ORANGE})
    box.axhline(0, ls="--", lw=1.2, color="#66727A")
    box.set(xlabel="True polarity", ylabel="Prediction minus true intensity")
    box.grid(axis="y", alpha=0.17)
    fig.suptitle("V3.1 validation regression and residuals (n = 728)", y=1.01)
    fig.tight_layout()
    save_figure(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="V3.1 验证集（728 条）混淆矩阵与回归残差图",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True,
                        help="逐样本预测 CSV（728 行，由 Q2/dump_predictions.py 导出）")
    parser.add_argument("--out", type=Path, default=Path("q3_figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.input)
    summary = summarize(frame)
    plot_confusion(summary, args.out / "q3_v31_validation_confusion")
    plot_regression(frame, summary, args.out / "q3_v31_validation_regression")
    (args.out / "q3_v31_validation_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "n": summary["n"], "accuracy": summary["accuracy"],
        "macro_f1": summary["macro_f1"], "mae": summary["mae"],
        "pearson": summary["pearson"],
        "error_flows": summary["error_flows"],
        "conflicts": summary["classification_regression_conflict"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
