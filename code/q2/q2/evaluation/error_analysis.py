"""Plan section 12 item 11: 典型错误样本与错误归因 (for 四(一)3(4)).

Section 12 is built **around the main model MTP-P-RMF (M)**, with the section-6
baselines as reference rows only.  This module therefore resolves the main model
first (a run directory named ``mtp_prmf*`` / ``prmf_mtp*``, or ``--main-run``);
when M's prediction dump resolves it takes every main-model number from it, and
in the fallback (that run cannot be resolved, including under ``--synthetic``)
it emits an explicit ``尚未产出`` for every
main-model number and, separately, reports the four error categories on the
*strongest available multimodal run* under a clearly-labelled 参考口径 so the
code is proven end-to-end and the same口径 can be re-run on M unchanged.

The four categories are the ones the plan names:

    1. 中性混淆 (Neutral)   - true Neutral predicted 负向/正向 and the converse;
    2. 文本与非语言模态冲突  - B0-T text signal vs the attribution model;
    3. 长缺失               - accuracy as bank-member artificial-missing count grows;
    4. 原生 Vision 全零      - samples whose Vision was never observable.

Hard constraints honoured here:

* read-only: no training, no model construction, no CUDA.  Prediction dumps are
  only ever read, never written or regenerated.
* the validation mask bank is the comparable criterion.  B4 (``prmf_iid``) had
  its *stored* masked number measured on an IID fixed-rate-0.5 mask, so that
  stored value is marked non-comparable; ``Q_masked_bank_mean`` / ``Q_select_bank``
  are the columns tables must use.
* anything not yet produced (plan-section-7 ablations A1-A4, plan-section-8
  sensitivity grid) is emitted as ``尚未产出``, never invented.
* every subset too small to support a claim is reported as such, with 95% Wilson
  intervals, not as a difference.

Run with ``--synthetic`` to validate the whole pipeline on schema-matching
synthetic arrays (which do contain errors) without touching any real dump.
"""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from q2.reporting.report_tables import b4_vs_b5_note

# --------------------------------------------------------------------------- #
# Frozen conventions (aligned with q2/report_tables.py and q2/report_figures.py)
# --------------------------------------------------------------------------- #

CLASS_NAMES: Tuple[str, str, str] = ("Negative", "Neutral", "Positive")
#: Same Chinese class names report_figures.py uses for the item-10 figure.
CLASS_NAMES_ZH: Dict[str, str] = {"Negative": "负向", "Neutral": "中性", "Positive": "正向"}
NEUTRAL = 1

#: Plan section 6 rows, in plan order.  ``__MAIN__`` is a reserved first row.
RUN_ORDER: Tuple[Tuple[str, str, str], ...] = (
    ("b0_text_seed1111", "B0-T", "Text-only BiGRU"),
    ("b0_audio_seed1111", "B0-A", "Audio-only BiGRU"),
    ("b0_vision_seed1111", "B0-V", "Vision-only BiGRU"),
    ("b1_concat_seed1111", "B1", "Concat-BiGRU, clean training"),
    ("b2_concat_mask_seed1111", "B2", "Concat-BiGRU + Balanced Block Mask"),
    ("b3_late_fusion_seed1111", "B3", "Late Fusion-Avg + Block Mask"),
    ("prmf_iid_seed1111", "B4", "P-RMF-IID"),
    ("prmf_block_seed1111", "B5", "P-RMF-Block"),
    ("cmad_student_seed1111", "B6", "CMAD-Local (adapted) student"),
    ("__MAIN__", "M", "MTP-P-RMF"),
)

SINGLE_MODALITY_RUNS = ("b0_text_seed1111", "b0_audio_seed1111", "b0_vision_seed1111")
TEXT_ONLY_RUN = "b0_text_seed1111"

MAIN_CODE = "M"
MAIN_NAME = "MTP-P-RMF"
#: Run-directory prefixes that identify a trained main model once it exists.
MAIN_RUN_PREFIXES: Tuple[str, ...] = ("mtp_prmf", "prmf_mtp")
MAIN_RUN_MISSING_NOTE = (
    "未能从主模型 MTP-P-RMF 的预测 dump 取用主模型数字。解析器解析主模型时查看的位置是：--predictions 目录下"
    "名称以 mtp_prmf*/prmf_mtp* 开头的预测 dump、bank_reeval.csv 中的同名 run，以及 --main-run 显式指定。"
    "本提示可由多种情形触发，且无法在本提示内区分：（1）上述位置均未给出主模型 run（解析失败）；"
    "（2）虽解析到主模型 run，但其预测 dump 不存在（--main-run 指向的目录没有 dump，"
    "或 bank_reeval.csv 中存在主模型 run 却缺少对应 dump）；"
    "（3）--synthetic 校验路径本就不读取任何预测 dump。"
    "因此本提示不对主模型 run 是否已解析、也不对其预测 dump 是否存在作任何判断；"
    "请检查 --predictions 目录或 --main-run 参数。"
)

#: cmad_teacher cannot be rebuilt by q2/model_registry.py; INVALID/NONFINAL are
#: abandoned runs.  Mirrors q2/report_tables.py so exclusions cannot drift.
EXCLUDE_SUBSTRINGS: Tuple[str, ...] = ("teacher", "INVALID", "NONFINAL")

#: B4's stored masked quality was measured on a different (IID) validation mask.
NON_COMPARABLE_STORED = {
    "prmf_iid_seed1111": "B4 的 stored 掩码分数取自 bank_reeval.csv 中遗留的 stored_selection_quality 列，"
    "它是在 IID 固定缺失率 0.5 掩码上测得的；其余八个 run 的同列则是在各 run 训练时遗留的"
    "单次抽取验证掩码下测得的（8 个块掩码 run 用 seed 9191）。"
    "二者口径不同，与共享验证掩码库 valid_mask_bank.npz（现用种子 3131）口径的 "
    "Q_masked_bank_mean / Q_select_bank 不可直接比较，也不得称这些存储值测于 3131 bank；"
    "请改用 bank 口径；该口径下 B4 与 B5 的比较由复评现算给出，不以固定数字陈述。"
}

#: Count buckets for category 3 (chosen so every bucket is populated by the bank).
COUNT_BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("0（无人工缺失）", -0.5, 0.5),
    ("1–2", 0.5, 2.5),
    ("3–5", 2.5, 5.5),
    ("6–10", 5.5, 10.5),
    ("11–20", 10.5, 20.5),
    ("≥21", 20.5, 1e9),
)
FRACTION_BUCKETS: Tuple[Tuple[str, float, float], ...] = (
    ("0（无人工缺失）", -1e-9, 1e-9),
    ("(0, 0.1]", 1e-9, 0.1),
    ("(0.1, 0.2]", 0.1, 0.2),
    ("(0.2, 0.3]", 0.2, 0.3),
    ("(0.3, 0.5]", 0.3, 0.5),
    ("> 0.5", 0.5, 1.0 + 1e-9),
)

# --------------------------------------------------------------------------- #
# Figure style.  q2/report_style.py is the single owner of every visual
# decision, so the whole paper reads as one system; it is imported when present
# and a faithful inline copy of the same constants keeps this script runnable
# (and testable) without it.
# --------------------------------------------------------------------------- #

try:  # pragma: no cover - depends on the package being importable
    from q2 import report_style as _style
except Exception:  # noqa: BLE001 - standalone/synthetic use must not fail
    _style = None

STYLE_SOURCE = "q2.reporting.report_style" if _style is not None else "inline fallback"

if _style is not None:
    PALETTE: Tuple[str, ...] = tuple(_style.CATEGORICAL)
    DIVERGING_POLES: Tuple[str, str, str] = tuple(_style.DIVERGING_ANCHORS)
    INK = _style.INK
    INK_SECONDARY = _style.INK_SECONDARY
    INK_MUTED = _style.INK_MUTED
    GRID = _style.GRID
    SURFACE = _style.SURFACE
    PLACEHOLDER_TEXT = _style.PLACEHOLDER_TEXT
    FIGURE_DPI = _style.FIGURE_DPI
    MARKER_SIZE = _style.MARKER_SIZE
    LINE_WIDTH = _style.LINE_WIDTH
    configure_matplotlib = _style.configure_matplotlib
    save_figure = _style.save_figure
    style_axes = _style.style_axes
    figure_note = _style.figure_note
    apply_headroom = _style.apply_headroom
    label_columns = _style.label_columns
    categorical_color = _style.categorical_color
else:  # pragmatic fallback: same values, local implementations
    PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
    DIVERGING_POLES = ("#0d366b", "#f0efec", "#e34948")
    INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
    GRID, SURFACE = "#e1e0d9", "#fcfcfb"
    PLACEHOLDER_TEXT = "尚未产出"
    FIGURE_DPI, MARKER_SIZE, LINE_WIDTH = 200, 7.0, 2.0

    def configure_matplotlib(dpi: int = FIGURE_DPI) -> Dict[str, object]:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import font_manager, rcParams

        available = {font.name for font in font_manager.fontManager.ttflist}
        chosen = next((n for n in CJK_FALLBACK_CANDIDATES if n in available), None)
        stack = [n for n in CJK_FALLBACK_CANDIDATES if n in available] + ["DejaVu Sans"]
        rcParams.update({
            "font.family": "sans-serif", "font.sans-serif": stack,
            "axes.unicode_minus": False, "font.size": 10.5,
            "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
            "savefig.dpi": dpi, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
            "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
            "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK,
            "text.color": INK, "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
            "grid.color": GRID, "grid.linewidth": 0.7, "axes.grid": False,
            "axes.axisbelow": True, "legend.frameon": True,
            "legend.framealpha": 0.92, "legend.facecolor": SURFACE,
            "legend.edgecolor": GRID, "legend.fontsize": 9.5,
        })
        return {"font": chosen, "fallback_engaged": chosen is None, "font_stack": tuple(stack), "dpi": dpi}

    def categorical_color(index: int) -> str:
        if not 0 <= index < len(PALETTE):
            raise ValueError("categorical slot %r out of range" % (index,))
        return PALETTE[index]

    def style_axes(ax, grid_axis: Optional[str] = "y"):
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if grid_axis:
            ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
        return ax

    def apply_headroom(ax, fraction: float = 0.14):
        low, high = ax.get_ylim()
        if high <= low:
            low, high = 0.0, 1.0
        ax.set_ylim(low, high + (high - low) * fraction)
        return ax

    def label_columns(ax, bars_by_series, values_by_series, color: str = INK, fontsize: float = 8.5):
        apply_headroom(ax)
        for handle, values in zip(bars_by_series, values_by_series):
            for bar, value in zip(handle, values):
                ax.annotate(
                    "%d" % int(value) if float(value).is_integer() else "%.2f" % float(value),
                    xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                    xytext=(0, 2.5), textcoords="offset points",
                    ha="center", va="bottom", color=color, fontsize=fontsize, zorder=4,
                )
        return ax

    def figure_note(fig, text: str, y: float = 0.01, fontsize: float = 8.5):
        fig.text(0.5, y, text, ha="center", va="bottom", color=INK_MUTED, fontsize=fontsize)
        return fig

    def save_figure(fig, stem: str, outdir, vector: bool = True, raster: bool = True, dpi: int = FIGURE_DPI):
        import matplotlib.pyplot as plt

        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        written = []
        if vector:
            path = outdir / ("%s.pdf" % stem)
            fig.savefig(path, format="pdf")
            written.append(path.resolve())
        if raster:
            path = outdir / ("%s.png" % stem)
            fig.savefig(path, format="png", dpi=dpi)
            written.append(path.resolve())
        plt.close(fig)
        return written

CJK_FALLBACK_CANDIDATES: Tuple[str, ...] = (
    "SimHei", "Microsoft YaHei", "SimSun", "KaiTi", "DengXian",
    "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei",
    "Arial Unicode MS", "DejaVu Sans",
)

#: Colour follows the entity: class hues are fixed for the whole paper and come
#: from the shared categorical slots in fixed order, matching the item-10 figure.
CLASS_COLORS: Dict[str, str] = {
    "Negative": PALETTE[0],
    "Neutral": PALETTE[1],
    "Positive": PALETTE[2],
}
#: Error-type entities use the documented diverging poles (a recall miss and a
#: false alarm are opposite directions of the same Neutral entity) plus the
#: neutral grey for "other confusions", so no class hue is reused.
ERROR_TYPE_COLORS: Tuple[str, str, str] = (DIVERGING_POLES[2], DIVERGING_POLES[0], INK_MUTED)
#: A count series is a different measure from accuracy: recessive grey, not a hue.
COUNT_COLOR = INK_MUTED


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _east_asian_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text: str, width: int, align: str = "left") -> str:
    """Pad to a *display* width so mixed CJK/ASCII tables stay aligned."""

    text = str(text)
    fill = max(0, width - _east_asian_width(text))
    if align == "right":
        return " " * fill + text
    if align == "center":
        left = fill // 2
        return " " * left + text + " " * (fill - left)
    return text + " " * fill


def print_table(title: str, header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Print a Chinese summary table and return it as text."""

    widths = [_east_asian_width(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], _east_asian_width(str(cell)))
    lines = [title, "  ".join(pad(h, widths[i], "center") for i, h in enumerate(header))]
    lines.append("  ".join("-" * widths[i] for i in range(len(header))))
    for row in rows:
        lines.append("  ".join(pad(str(c), widths[i]) for i, c in enumerate(row)))
    block = "\n".join(lines)
    print("\n" + block)
    return block


def fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if np.isnan(value):
            return "—"
        return ("%%.%df" % digits) % value
    return str(value)


def argmax_class(probabilities: np.ndarray) -> np.ndarray:
    return np.asarray(probabilities).argmax(axis=-1).astype(np.int64)


def accuracy(predicted: np.ndarray, truth: np.ndarray) -> float:
    if len(truth) == 0:
        return float("nan")
    return float((np.asarray(predicted) == np.asarray(truth)).mean())


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson interval; keeps honest error bars on small subsets."""

    if total <= 0:
        return float("nan"), float("nan")
    phat = successes / total
    denom = 1.0 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half = z * np.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def is_excluded_run(run: str) -> bool:
    return any(token in run for token in EXCLUDE_SUBSTRINGS)


def _json_default(value: object):
    """Last-resort encoder so one stray numpy scalar cannot lose the artifact."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


# --------------------------------------------------------------------------- #
# Input loading
# --------------------------------------------------------------------------- #


def load_dump(path: Path) -> Dict[str, object]:
    """Load one prediction dump; ``allow_pickle=False`` rejects object arrays."""

    with np.load(path, allow_pickle=False) as values:
        dump: Dict[str, object] = {}
        for key in values.files:
            if key == "meta":
                dump["meta"] = json.loads(str(values["meta"]))
            else:
                dump[key] = np.asarray(values[key])
    dump["_path"] = str(path)
    dump["_run"] = path.stem
    return dump


def load_bank_reeval(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["run"]: row for row in csv.DictReader(handle)}


def load_audit(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - audit is optional context
        return {}


def _reeval_float(row: Dict[str, str], key: str) -> float:
    try:
        text = (row.get(key) or "").strip()
        return float(text) if text else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def resolve_main_run(dumps: Dict[str, object], reeval: Dict[str, Dict[str, str]],
                     override: Optional[str]) -> Tuple[Optional[str], str]:
    """The trained main model, if one exists.  Never guessed from a baseline."""

    if override:
        return override, "由 --main-run 显式指定。"
    for run in sorted(dumps):
        if any(run.startswith(prefix) for prefix in MAIN_RUN_PREFIXES):
            return run, "按 run 目录名前缀（%s）识别到已训练的主模型。" % "/".join(MAIN_RUN_PREFIXES)
    for run in sorted(reeval):
        if any(run.startswith(prefix) for prefix in MAIN_RUN_PREFIXES):
            return run, "bank_reeval.csv 中存在主模型 run，但缺少预测 dump。"
    return None, MAIN_RUN_MISSING_NOTE


def build_model_table(
    reeval: Dict[str, Dict[str, str]], available_runs: Sequence[str], main_run: Optional[str]
) -> List[Dict[str, object]]:
    """One row per plan-section-6 model plus the reserved main-model row."""

    table: List[Dict[str, object]] = []
    for run, label, descr in RUN_ORDER:
        if run == "__MAIN__":
            entry: Dict[str, object] = {
                "run": main_run, "label": MAIN_CODE, "name": MAIN_NAME, "group": "主模型",
                "dump_present": bool(main_run and main_run in available_runs),
                "status": "已产出" if (main_run and main_run in available_runs) else PLACEHOLDER_TEXT,
                "reason": None if (main_run and main_run in available_runs) else MAIN_RUN_MISSING_NOTE,
            }
            if main_run and main_run in reeval:
                row = reeval[main_run]
                entry.update(_metrics_of_row(row))
            table.append(entry)
            continue
        row = reeval.get(run)
        entry = {
            "run": run, "label": label, "name": descr, "group": "参考基线",
            "dump_present": run in available_runs,
            "status": "已产出",
            "stored_comparable": run not in NON_COMPARABLE_STORED,
            "stored_non_comparable_reason": (
                None
                if run not in NON_COMPARABLE_STORED
                else NON_COMPARABLE_STORED[run] + b4_vs_b5_note(reeval)
            ),
        }
        if not row or (row.get("status") or "").strip() != "ok":
            entry["status"] = PLACEHOLDER_TEXT
            entry["reason"] = "bank_reeval.csv 中该 run 非 ok（未能重建或未评估）。"
            table.append(entry)
            continue
        entry.update(_metrics_of_row(row))
        if not entry["dump_present"]:
            entry["status"] = "dump 待写入"
        table.append(entry)
    return table


def _metrics_of_row(row: Dict[str, str]) -> Dict[str, object]:
    return {
        "model_type": row.get("model_type"),
        "selected_epoch": int(_reeval_float(row, "selected_epoch")) if row.get("selected_epoch") else None,
        "stored_selection_quality": _reeval_float(row, "stored_selection_quality"),
        "Q_clean": _reeval_float(row, "Q_clean"),
        "Q_masked_bank_mean": _reeval_float(row, "Q_masked_bank_mean"),
        "Q_select_bank": _reeval_float(row, "Q_select_bank"),
        "clean_accuracy": _reeval_float(row, "clean_accuracy"),
        "clean_macro_f1": _reeval_float(row, "clean_macro_f1"),
        "clean_mae": _reeval_float(row, "clean_mae"),
        "clean_pearson": _reeval_float(row, "clean_pearson"),
    }


def choose_strongest_multimodal(
    table: Sequence[Dict[str, object]], forced: Optional[str]
) -> Tuple[Optional[str], str]:
    """Strongest multimodal run by the *comparable* criterion Q_select_bank."""

    if forced:
        return forced, "由 --primary-run 显式指定。"
    candidates = [
        entry
        for entry in table
        if entry.get("run")
        and entry["run"] not in SINGLE_MODALITY_RUNS
        and entry.get("dump_present")
        and isinstance(entry.get("Q_select_bank"), float)
        and not np.isnan(entry["Q_select_bank"])
    ]
    if not candidates:
        return None, "没有任何多模态 run 同时具备预测 dump 与 bank 指标，参考口径按尚未产出处理。"
    ranked = sorted(candidates, key=lambda entry: -entry["Q_select_bank"])
    best = ranked[0]
    return str(best["run"]), (
        "按可比口径 Q_select_bank（固定 mask bank）在多模态 run 中取最大："
        + "，".join("%s=%.4f" % (e["label"], e["Q_select_bank"]) for e in ranked)
        + "。"
    )


# --------------------------------------------------------------------------- #
# Category 1: 中性混淆
# --------------------------------------------------------------------------- #


def neutral_confusion(dump: Dict[str, object]) -> Dict[str, object]:
    truth = np.asarray(dump["classification_label"])
    predicted = argmax_class(np.asarray(dump["probabilities"]))
    total = len(truth)
    errors = predicted != truth
    neutral_missed = (truth == NEUTRAL) & errors
    neutral_false = (predicted == NEUTRAL) & errors
    support = int((truth == NEUTRAL).sum())
    hits = int(((truth == NEUTRAL) & (predicted == NEUTRAL)).sum())
    per_class: Dict[str, Dict[str, float]] = {}
    for index, name in enumerate(CLASS_NAMES):
        mask = truth == index
        per_class[name] = {
            "support": int(mask.sum()),
            "recall": float((predicted[mask] == index).mean()) if mask.any() else float("nan"),
        }
    low, high = wilson_interval(hits, support)
    return {
        "n_valid": total,
        "n_errors": int(errors.sum()),
        "error_rate": float(errors.mean()),
        "neutral_support": support,
        "neutral_hits": hits,
        "neutral_recall": float(hits / support) if support else float("nan"),
        "neutral_recall_ci95": [low, high],
        "neutral_missed": int(neutral_missed.sum()),
        "neutral_missed_to_negative": int(((truth == NEUTRAL) & (predicted == 0)).sum()),
        "neutral_missed_to_positive": int(((truth == NEUTRAL) & (predicted == 2)).sum()),
        "neutral_false": int(neutral_false.sum()),
        "neutral_false_from_negative": int(((truth == 0) & (predicted == NEUTRAL)).sum()),
        "neutral_false_from_positive": int(((truth == 2) & (predicted == NEUTRAL)).sum()),
        "share_of_errors_true_neutral": float(neutral_missed.sum() / errors.sum()) if errors.sum() else float("nan"),
        "share_of_errors_pred_neutral": float(neutral_false.sum() / errors.sum()) if errors.sum() else float("nan"),
        "share_of_errors_neutral_either_side": float((neutral_missed | neutral_false).sum() / errors.sum())
        if errors.sum() else float("nan"),
        "per_class_recall": per_class,
        "minority_caveat": "中性是少数类（train 758 / valid 184），其召回率与总体准确率不可直接互推。",
    }


def error_composition(neutral: Dict[str, object]) -> List[Dict[str, object]]:
    total_errors = max(1, int(neutral["n_errors"]))
    segments = [
        ("真值中性被误判", int(neutral["neutral_missed"])),
        ("其他类被误判为中性", int(neutral["neutral_false"])),
    ]
    other = int(neutral["n_errors"]) - sum(value for _, value in segments)
    segments.append(("其余类别混淆", max(0, other)))
    return [{"name": name, "count": count, "share": count / total_errors} for name, count in segments]


# --------------------------------------------------------------------------- #
# Category 2: 文本与非语言模态冲突
# --------------------------------------------------------------------------- #


def text_modality_conflict(text_dump: Dict[str, object], multi_dump: Dict[str, object]) -> Dict[str, object]:
    text_ids = [str(s) for s in np.asarray(text_dump["sample_id"])]
    multi_ids = [str(s) for s in np.asarray(multi_dump["sample_id"])]
    index = {sample_id: i for i, sample_id in enumerate(multi_ids)}
    shared = [i for i, sample_id in enumerate(text_ids) if sample_id in index]
    if not shared:
        return {"status": PLACEHOLDER_TEXT, "reason": "B0-T 与多模态 dump 的 sample_id 无交集。"}
    text_rows = np.asarray(shared, dtype=np.int64)
    multi_rows = np.asarray([index[text_ids[i]] for i in shared], dtype=np.int64)

    truth = np.asarray(text_dump["classification_label"])[text_rows]
    text_pred = argmax_class(np.asarray(text_dump["probabilities"])[text_rows])
    multi_pred = argmax_class(np.asarray(multi_dump["probabilities"])[multi_rows])
    text_ok = text_pred == truth
    multi_ok = multi_pred == truth
    disagree = text_pred != multi_pred

    def _rate(mask: np.ndarray) -> float:
        return float(mask.mean()) if len(mask) else float("nan")

    return {
        "n_shared_samples": len(shared),
        "disagreement_count": int(disagree.sum()),
        "disagreement_rate": _rate(disagree),
        "text_accuracy": _rate(text_ok),
        "multimodal_accuracy": _rate(multi_ok),
        "multimodal_accuracy_ci95": list(wilson_interval(int(multi_ok.sum()), len(multi_ok))),
        "text_accuracy_ci95": list(wilson_interval(int(text_ok.sum()), len(text_ok))),
        "multimodal_minus_text_accuracy": _rate(multi_ok) - _rate(text_ok),
        "case_multimodal_corrects_text": int((disagree & (~text_ok) & multi_ok).sum()),
        "case_multimodal_harms_text": int((disagree & text_ok & (~multi_ok)).sum()),
        "case_both_wrong_on_disagreement": int((disagree & (~text_ok) & (~multi_ok)).sum()),
        "case_agree_but_both_wrong": int(((~disagree) & (~text_ok)).sum()),
        "note": "冲突 = argmax(B0-T clean) ≠ argmax(归因模型 clean)；"
        "“多模态纠正文本”指文本错而归因模型对，“引入偏差”为反向。",
        "_text_rows": text_rows,
        "_multi_rows": multi_rows,
        "_truth": truth,
        "_text_pred": text_pred,
        "_multi_pred": multi_pred,
        "_disagree": disagree,
    }


# --------------------------------------------------------------------------- #
# Category 3: 长缺失
# --------------------------------------------------------------------------- #


def _bucket_row(name: str, low: float, high: float, pairs: np.ndarray) -> Optional[Dict[str, object]]:
    mask = (pairs[:, 0] > low) & (pairs[:, 0] <= high)
    if not mask.any():
        return None
    selected = pairs[mask]
    correct = selected[:, 1]
    low_ci, high_ci = wilson_interval(int(correct.sum()), len(correct))
    return {
        "bucket": name,
        "n_pairs": int(len(selected)),
        "mean_missing": float(selected[:, 0].mean()),
        "accuracy": float(correct.mean()),
        "accuracy_ci95": [low_ci, high_ci],
    }


def long_missing(dump: Dict[str, object]) -> Dict[str, object]:
    if "masked_artificial_missing" not in dump:
        return {"status": PLACEHOLDER_TEXT, "reason": "该 dump 没有 mask bank 成员预测（缺 masked_artificial_missing）。"}
    truth = np.asarray(dump["classification_label"])
    members = np.asarray(dump["masked_artificial_missing"])
    masked_probs = np.asarray(dump["masked_probabilities"])
    content_len = np.asarray(dump["content_len"], dtype=np.float64)
    n_members, n_samples, _ = members.shape
    totals = members.sum(axis=-1).astype(np.float64)  # (M, N) positions
    correct = (argmax_class(masked_probs) == truth[None, :]).astype(np.float64)
    capacity = np.maximum(1.0, 3.0 * content_len)
    fractions = totals / capacity[None, :]

    count_pairs = np.stack([totals.reshape(-1), correct.reshape(-1)], axis=1)
    fraction_pairs = np.stack([fractions.reshape(-1), correct.reshape(-1)], axis=1)
    clean_correct = float((argmax_class(np.asarray(dump["probabilities"])) == truth).mean())

    count_rows, fraction_rows = [], []
    for name, low, high in COUNT_BUCKETS:
        row = _bucket_row(name, low, high, count_pairs)
        if row is not None:
            count_rows.append(row)
    for name, low, high in FRACTION_BUCKETS:
        row = _bucket_row(name, low, high, fraction_pairs)
        if row is not None:
            fraction_rows.append(row)

    per_sample_total = totals.mean(axis=0)
    order = np.argsort(-per_sample_total)
    top = order[: min(25, len(order))]

    correlation = float("nan")
    if n_samples > 2 and np.std(per_sample_total) > 0:
        per_sample_correct = correct.mean(axis=0)
        if np.std(per_sample_correct) > 0:
            correlation = float(np.corrcoef(per_sample_total, per_sample_correct)[0, 1])

    monotone = None
    if len(count_rows) >= 2:
        accuracies = [row["accuracy"] for row in count_rows]
        monotone = bool(all(b <= a + 1e-12 for a, b in zip(accuracies, accuracies[1:])))

    return {
        "n_samples": n_samples,
        "n_members": n_members,
        "clean_accuracy": clean_correct,
        "max_total_missing": float(totals.max()),
        "mean_total_missing": float(totals.mean()),
        "count_buckets": count_rows,
        "fraction_buckets": fraction_rows,
        "monotone_decrease_by_count": monotone,
        "pearson_sample_meancount_vs_accuracy": correlation,
        "top_samples": [
            {
                "sample_id": str(np.asarray(dump["sample_id"])[i]),
                "mean_total_missing": float(per_sample_total[i]),
                "content_len": int(content_len[i]),
                "mean_accuracy": float(correct[:, i].mean()),
            }
            for i in top
        ],
        "top_rows": [int(i) for i in top],
        "caveat": "人工缺失位置数与该样本正文长度强相关（容量 = 3 × content_len），"
        "因此按“位置数”分桶与按“缺失比例”分桶需同时看；两者都只描述相关，不构成因果。",
    }


# --------------------------------------------------------------------------- #
# Category 4: 原生 Vision 全零
# --------------------------------------------------------------------------- #


def native_vision_zero(dump: Dict[str, object], audit: Dict[str, object]) -> Dict[str, object]:
    native = np.asarray(dump["native_missing"])
    content_len = np.asarray(dump["content_len"])
    truth = np.asarray(dump["classification_label"])
    predicted = argmax_class(np.asarray(dump["probabilities"]))
    correct = predicted == truth
    affected = native[:, 2] > 0
    unaffected = ~affected
    result: Dict[str, object] = {
        "n_valid": int(len(truth)),
        "affected_samples": int(affected.sum()),
        "unaffected_samples": int(unaffected.sum()),
        "affected_position_total": int(native[affected, 2].sum()) if affected.any() else 0,
        "accuracy_affected": float(correct[affected].mean()) if affected.any() else float("nan"),
        "accuracy_unaffected": float(correct[unaffected].mean()) if unaffected.any() else float("nan"),
        "accuracy_affected_ci95": list(wilson_interval(int(correct[affected].sum()), int(affected.sum())))
        if affected.any() else [float("nan"), float("nan")],
        "accuracy_unaffected_ci95": list(wilson_interval(int(correct[unaffected].sum()), int(unaffected.sum())))
        if unaffected.any() else [float("nan"), float("nan")],
        "definition_note": "本类别按题目口径取 native_missing[:,2] > 0，即 Vision 在正文位置存在"
        "“从未可观测”的位置（部分或全部）；整段全零是它的严格子集。",
    }
    result["accuracy_difference"] = (
        result["accuracy_affected"] - result["accuracy_unaffected"]
        if affected.any() and unaffected.any() else float("nan")
    )
    result["fully_all_zero_samples"] = int(((native[:, 2] > 0) & (native[:, 2] >= content_len)).sum())
    audit_valid = (((audit or {}).get("attachment2") or {}).get("aligned") or {}).get("valid") or {}
    vision_audit = audit_valid.get("vision") or {}
    result["audit_all_zero_samples"] = vision_audit.get("all_zero_samples")
    result["audit_samples_with_content_zero_rows"] = vision_audit.get("samples_with_content_zero_rows")
    result["audio_affected_samples"] = int((native[:, 1] > 0).sum())
    result["text_affected_samples"] = int((native[:, 0] > 0).sum())

    if affected.any() and unaffected.any():
        low_a, high_a = result["accuracy_affected_ci95"]
        low_u, high_u = result["accuracy_unaffected_ci95"]
        overlap = not (high_a < low_u or high_u < low_a)
        result["difference_supported"] = bool(not overlap)
        result["verdict"] = (
            "两子集的 95% Wilson 区间重叠，样本量不足以支持“准确率存在差异”的结论，只报告点估计。"
            if overlap else
            "两子集的 95% Wilson 区间不重叠，差异在点估计层面成立，但仍需注意子集规模。"
        )
    else:
        result["difference_supported"] = False
        result["verdict"] = "存在一个空子集，不比较准确率。"
    if int(affected.sum()) < 30:
        result["verdict"] += "（受影响子集不足 30 条，任何差异都不应作为论文结论。）"
    return result


# --------------------------------------------------------------------------- #
# Error cards
# --------------------------------------------------------------------------- #

CARD_FIELDS = (
    "sample_id", "raw_text", "true_label", "true_label_name",
    "predicted_label", "predicted_label_name",
    "prob_negative", "prob_neutral", "prob_positive",
    "regression_prediction", "regression_label", "content_len",
    "native_missing_text", "native_missing_audio", "native_missing_vision",
    "art_missing_text_mean", "art_missing_audio_mean", "art_missing_vision_mean",
    "art_missing_total_mean", "art_missing_total_max", "art_missing_fraction_mean",
    "mean_masked_accuracy",
)

_STAT_KEYS = (
    "art_missing_text_mean", "art_missing_audio_mean", "art_missing_vision_mean",
    "art_missing_total_mean", "art_missing_total_max", "art_missing_fraction_mean",
    "mean_masked_accuracy",
)


def per_sample_statistics(dump: Dict[str, object]) -> Dict[str, np.ndarray]:
    n_samples = len(np.asarray(dump["sample_id"]))
    if "masked_artificial_missing" not in dump:
        return {key: np.full(n_samples, np.nan) for key in _STAT_KEYS}
    members = np.asarray(dump["masked_artificial_missing"]).astype(np.float64)
    totals = members.sum(axis=-1)
    capacity = np.maximum(1.0, 3.0 * np.asarray(dump["content_len"], dtype=np.float64))
    correct = (argmax_class(np.asarray(dump["masked_probabilities"])) == np.asarray(dump["classification_label"])[None, :])
    return {
        "art_missing_text_mean": members[:, :, 0].mean(axis=0),
        "art_missing_audio_mean": members[:, :, 1].mean(axis=0),
        "art_missing_vision_mean": members[:, :, 2].mean(axis=0),
        "art_missing_total_mean": totals.mean(axis=0),
        "art_missing_total_max": totals.max(axis=0),
        "art_missing_fraction_mean": totals.mean(axis=0) / capacity,
        "mean_masked_accuracy": correct.mean(axis=0).astype(np.float64),
    }


def build_card(dump: Dict[str, object], index: int, stats: Dict[str, np.ndarray],
               extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    probabilities = np.asarray(dump["probabilities"])[index]
    truth = int(np.asarray(dump["classification_label"])[index])
    predicted = int(probabilities.argmax())
    card: Dict[str, object] = {
        "sample_id": str(np.asarray(dump["sample_id"])[index]),
        "raw_text": str(np.asarray(dump["raw_text"])[index]),
        "true_label": truth,
        "true_label_name": CLASS_NAMES_ZH[CLASS_NAMES[truth]],
        "predicted_label": predicted,
        "predicted_label_name": CLASS_NAMES_ZH[CLASS_NAMES[predicted]],
        "prob_negative": float(probabilities[0]),
        "prob_neutral": float(probabilities[1]),
        "prob_positive": float(probabilities[2]),
        "regression_prediction": float(np.asarray(dump["regression_prediction"])[index]),
        "regression_label": float(np.asarray(dump["regression_label"])[index]),
        "content_len": int(np.asarray(dump["content_len"])[index]),
        "native_missing_text": int(np.asarray(dump["native_missing"])[index, 0]),
        "native_missing_audio": int(np.asarray(dump["native_missing"])[index, 1]),
        "native_missing_vision": int(np.asarray(dump["native_missing"])[index, 2]),
    }
    for key in _STAT_KEYS:
        card[key] = float(stats[key][index])
    if extra:
        card.update(extra)
    return card


def write_cards(path: Path, cards: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = sorted({key for card in cards for key in card} - set(CARD_FIELDS))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CARD_FIELDS) + extra)
        writer.writeheader()
        for card in cards:
            writer.writerow(card)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def render_neutral_figure(neutral: Dict[str, object], model_label: str, out_dir: Path) -> List[str]:
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    names = list(CLASS_NAMES)
    recalls = [neutral["per_class_recall"][name]["recall"] for name in names]
    bars = left.bar(range(3), recalls, width=0.6, color=[CLASS_COLORS[n] for n in names], zorder=3)
    left.set_xticks(range(3))
    left.set_xticklabels([CLASS_NAMES_ZH[n] for n in names])
    left.set_ylim(0, 1.0)
    left.set_ylabel("召回率 Recall")
    left.set_title("各类召回率（中性为少数类）", color=INK, loc="left", pad=10)
    style_axes(left, grid_axis="y")
    label_columns(left, [bars], [recalls])

    segments = error_composition(neutral)
    xstart = 0.0
    handles = []
    for segment, color in zip(segments, ERROR_TYPE_COLORS):
        share = segment["share"]
        right.barh(0, share, left=xstart, height=0.5, color=color, zorder=3,
                   edgecolor=SURFACE, linewidth=2.0)  # >=2px surface gap between fills
        if share > 0.06:
            right.text(xstart + share / 2, 0, "%.1f%%" % (share * 100), ha="center", va="center",
                       color="white" if color != INK_MUTED else INK, fontsize=9, zorder=4)
        handles.append((segment["name"] + "（%d）" % segment["count"], color))
        xstart += share
    right.set_xlim(0, 1.0)
    right.set_ylim(-0.6, 0.6)
    right.set_yticks([])
    right.set_xlabel("占全部错误样本的比例")
    right.set_title("错误构成", color=INK, loc="left", pad=10)
    right.legend([Rectangle((0, 0), 1, 1, facecolor=c) for _, c in handles],
                 [name for name, _ in handles], loc="upper center",
                 bbox_to_anchor=(0.5, -0.26), ncol=3)
    for side in ("top", "right", "left"):
        right.spines[side].set_visible(False)

    fig.suptitle("图 12-11a  中性混淆归因（%s，clean 验证集）" % model_label, color=INK, fontsize=12)
    figure_note(fig, "中性召回率 95%% 置信区间 [%.3f, %.3f]；颜色固定绑定类别，与全文一致。"
                % (neutral["neutral_recall_ci95"][0], neutral["neutral_recall_ci95"][1]), y=0.015)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.32, wspace=0.25)
    return [str(p) for p in save_figure(fig, "fig_12_11a_neutral_confusion", out_dir)]


def render_long_missing_figure(buckets: Sequence[Dict[str, object]], clean_accuracy: float,
                               model_label: str, out_dir: Path) -> List[str]:
    from matplotlib import pyplot as plt

    labels = [row["bucket"] for row in buckets]
    accuracies = [row["accuracy"] for row in buckets]
    counts = [row["n_pairs"] for row in buckets]
    x = np.arange(len(labels))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.2), sharex=True)

    left.axhline(clean_accuracy, color=INK_MUTED, linewidth=LINE_WIDTH, linestyle="--", zorder=2)
    left.plot(x, accuracies, color=PALETTE[0], linewidth=LINE_WIDTH, marker="o",
              markersize=MARKER_SIZE, markerfacecolor=SURFACE,
              markeredgewidth=2.0, markeredgecolor=PALETTE[0], zorder=3)
    left.set_ylim(0, 1.0)
    left.set_ylabel("掩码成员准确率")
    left.set_title("准确率随人工缺失位置数变化", color=INK, loc="left", pad=10)
    style_axes(left, grid_axis="y")
    left.annotate("干净输入 %.3f" % clean_accuracy, xy=(0.0, clean_accuracy), xytext=(2.0, -6.0),
                  textcoords="offset points", ha="left", va="top", color=INK_MUTED,
                  fontsize=8.5, zorder=4)
    left.annotate("%.3f" % accuracies[-1], (x[-1], accuracies[-1]), textcoords="offset points",
                  xytext=(0, 10), ha="center", color=INK, fontsize=9)

    bars = right.bar(x, counts, width=0.62, color=COUNT_COLOR, zorder=3)
    right.set_ylabel("样本-成员对数量")
    right.set_title("各分桶样本量", color=INK, loc="left", pad=10)
    style_axes(right, grid_axis="y")
    label_columns(right, [bars], [counts])

    right.set_xticks(x)
    right.set_xticklabels(labels, rotation=15, ha="right")
    fig.suptitle("图 12-11b  长缺失与准确率（%s，固定 mask bank 5 个成员）" % model_label,
                 color=INK, fontsize=12)
    figure_note(fig, "缺失位置数与该样本正文长度相关，分桶只描述相关关系，不构成因果。", y=0.02)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.26, wspace=0.22)
    return [str(p) for p in save_figure(fig, "fig_12_11b_long_missing", out_dir)]


# --------------------------------------------------------------------------- #
# Synthetic schema-matching data (pipeline validation only; contains errors)
# --------------------------------------------------------------------------- #


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=-1, keepdims=True)


def synthetic_dumps(n: int = 240, seed: int = 7) -> Dict[str, Dict[str, object]]:
    """Schema-matching arrays with genuine errors, so every code path is exercised."""

    rng = np.random.RandomState(seed)
    labels = np.array([0, 1, 2] * (n // 3 + 1), dtype=np.int64)[:n]
    rng.shuffle(labels)
    content_len = rng.randint(6, 49, size=n)
    native = np.zeros((n, 3), dtype=np.int64)
    for i in range(n):
        if rng.rand() < 0.14:  # ~15% partial/full native vision absence
            native[i, 2] = rng.randint(1, content_len[i] + 1)

    def _scores(scale: float, neutral_pull: float) -> np.ndarray:
        scores = np.zeros((n, 3)) + rng.randn(n, 3) * 0.6
        scores[np.arange(n), labels] += scale
        pulled = rng.rand(n) < 0.18
        scores[pulled, 1] += neutral_pull
        return scores

    text_only = _softmax(_scores(1.0, 0.0))
    multi = _softmax(_scores(1.5, 0.5))

    def _payload(probabilities: np.ndarray) -> Dict[str, object]:
        members = 5
        masked = np.repeat(probabilities[None, :, :], members, axis=0)
        art = np.zeros((members, n, 3), dtype=np.int64)
        for member in range(members):
            for i in range(n):
                budget = rng.randint(0, max(1, 3 * content_len[i] // 3 + 1))
                for modality in range(3):
                    take = min(budget // 3, max(0, content_len[i] - native[i, modality]))
                    art[member, i, modality] = take
                    if take:
                        masked[member, i] = _softmax(
                            np.log(np.clip(masked[member, i], 1e-6, None)) + rng.randn(3) * 0.05 * take
                        )
        return {
            "sample_id": np.asarray(["syn%04d" % i for i in range(n)]),
            "raw_text": np.asarray(["synthetic transcript %d" % i for i in range(n)]),
            "probabilities": probabilities.astype(np.float32),
            "regression_prediction": (labels - 1).astype(np.float32),
            "classification_label": labels,
            "regression_label": (labels - 1).astype(np.float32),
            "content_len": content_len.astype(np.int64),
            "native_missing": native,
            "masked_probabilities": masked.astype(np.float32),
            "masked_regression": np.repeat((labels[None, :] - 1).astype(np.float32), members, axis=0),
            "masked_artificial_missing": art,
            "meta": {"run": "synthetic", "model_type": "synthetic", "selected_epoch": 1,
                     "stored_selection_quality": float("nan"), "train_selection_mode": "joint",
                     "params": 0, "latency_clean_s": float("nan"), "latency_masked_s": float("nan"),
                     "bank_repeats": members, "device": "cpu"},
        }

    return {"syn_text": _payload(text_only), "syn_multimodal": _payload(multi)}


def synthetic_model_table() -> List[Dict[str, object]]:
    table = build_model_table({}, ("syn_text", "syn_multimodal"), None)
    main_row = next(entry for entry in table if entry["label"] == MAIN_CODE)
    return [
        {"run": "syn_text", "label": "B0-T", "name": "Text-only BiGRU", "group": "参考基线",
         "dump_present": True, "status": "synthetic", "Q_select_bank": 0.55, "stored_comparable": True},
        {"run": "syn_multimodal", "label": "syn-M", "name": "synthetic multimodal", "group": "参考基线",
         "dump_present": True, "status": "synthetic", "Q_select_bank": 0.66, "stored_comparable": True},
        main_row,
    ]


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan section 12 item 11: 典型错误样本")
    parser.add_argument("--predictions", type=Path, default=Path("q2_artifacts/predictions"))
    parser.add_argument("--reeval", type=Path, default=Path("q2_artifacts/bank_reeval.csv"))
    parser.add_argument("--audit", type=Path, default=Path("audit_results/data_audit.json"))
    parser.add_argument("--output", type=Path, default=Path("q2_artifacts/report/errors"))
    parser.add_argument("--figures", type=Path, default=Path("q2_artifacts/report/figures"))
    parser.add_argument("--main-run", default=None, help="Explicit run directory of the main model M")
    parser.add_argument("--primary-run", default=None, help="Override the strongest-multimodal reference run")
    parser.add_argument("--top-cards", type=int, default=25)
    parser.add_argument("--synthetic", action="store_true", help="Validate on synthetic arrays matching the schema")
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    font_notes = configure_matplotlib()

    output_dir, figures_dir = args.output, args.figures
    if args.synthetic:
        output_dir = output_dir.parent / "errors_synthetic"
        figures_dir = figures_dir.parent / "figures_synthetic"

    skipped: List[str] = []
    if args.synthetic:
        dumps = synthetic_dumps()
        reeval_rows: Dict[str, Dict[str, str]] = {}
        audit: Dict[str, object] = {}
        main_run, main_reason = None, MAIN_RUN_MISSING_NOTE
        strongest, strongest_reason = "syn_multimodal", "synthetic 校验模式：显式指定参考多模态模型。"
        text_run = "syn_text"
        available = sorted(dumps)
        model_table = synthetic_model_table()
    else:
        reeval_rows = load_bank_reeval(args.reeval)
        audit = load_audit(args.audit)
        dumps = {}
        for path in sorted(args.predictions.glob("*.npz")):
            if is_excluded_run(path.stem):
                continue
            try:
                dumps[path.stem] = load_dump(path)
            except Exception as error:  # noqa: BLE001 - one corrupt dump must not kill the run
                skipped.append("%s: %s" % (path.name, error))
        available = sorted(dumps)
        main_run, main_reason = resolve_main_run(dumps, reeval_rows, args.main_run)
        model_table = build_model_table(reeval_rows, available, main_run)
        strongest, strongest_reason = choose_strongest_multimodal(model_table, args.primary_run)
        text_run = TEXT_ONLY_RUN

    # Section 12 is built around the main model: attribute to M when it exists,
    # otherwise fall back to the strongest multimodal run under a 参考口径 label.
    if main_run and main_run in dumps:
        attribution_run, attribution_mode = main_run, "主模型 %s" % MAIN_NAME
    else:
        attribution_run, attribution_mode = strongest, "参考口径（主模型 %s 尚未产出）" % MAIN_NAME
    if attribution_run is None:
        attribution_label, attribution_text = "—", "尚未产出（无可用多模态预测 dump）"
    else:
        attribution_label = next(
            (entry["label"] for entry in model_table if entry.get("run") == attribution_run),
            attribution_run,
        )
        attribution_text = "%s（%s）" % (attribution_label, attribution_mode)

    print("\n" + "=" * 78)
    print("问题 2 · 计划第 12 节第 11 项：典型错误样本与错误归因（围绕主模型）")
    print("=" * 78)
    print("主模型 %s：%s" % (MAIN_NAME, "已产出" if main_run in dumps else "尚未产出"))
    print("  依据：%s" % main_reason)
    print("归因模型：%s" % attribution_text)
    print("  依据：%s" % (strongest_reason if attribution_run == strongest else main_reason))
    print("已发现 dump：%s" % (", ".join(available) if available else "无"))
    if skipped:
        print("读取失败（已跳过）：%s" % "; ".join(skipped))
    print("样式来源：%s；中文字体：%s" % (STYLE_SOURCE, font_notes.get("font") or "未找到（回退 DejaVu Sans）"))
    if font_notes.get("fallback_engaged"):
        print("警告：未找到 CJK 字体，图内中文可能显示为方框（脚本仍可运行）。")
    print("注意：第 12 节以主模型为中心；%s" % (
        "主模型预测 dump 已产出（run %s）时下面数字即主模型口径。" % main_run
        if (main_run and main_run in dumps) else
        "未能取用主模型预测 dump（未解析到主模型 run、该 run 缺 dump，或为 --synthetic 校验路径）时，"
        "下面数字回退为**参考基线**口径，此时不得当作主模型结论。"
    ))

    # Comparable-criterion model table: bank columns are the ones tables may use,
    # and B4's stored value is marked不可比 rather than silently tabled.
    model_rows = []
    for entry in model_table:
        stored = entry.get("stored_selection_quality")
        if entry.get("run") is None:
            stored_text = PLACEHOLDER_TEXT
        elif entry.get("stored_comparable") is False:
            stored_text = "%s（不可比）" % fmt(stored)
        else:
            stored_text = fmt(stored)
        model_rows.append([
            entry["label"], entry.get("run") or "—", entry["status"],
            fmt(entry.get("Q_clean")), fmt(entry.get("Q_masked_bank_mean")),
            fmt(entry.get("Q_select_bank")), stored_text,
            fmt(entry.get("clean_accuracy")), fmt(entry.get("clean_macro_f1")),
        ])
    model_table_text = print_table(
        "【表 12-11-0】模型与可比口径（第 12 节围绕主模型 %s；基线仅作对照；可比列为 bank 口径）" % MAIN_NAME,
        ["编号", "run", "状态", "Q_clean", "Q_masked_bank_mean", "Q_select_bank",
         "stored 选择质量", "clean Acc", "clean Macro-F1"],
        model_rows,
    )

    # Each reason states what THIS module does not build -- a fact about its own
    # scope, which cannot go stale.  They used to assert whether the work had
    # been done instead ("A1–A4 无训练 run", "控制网格未执行", "checkpoint 未锁定"),
    # which is a fact about the tree rather than about this module, so they went
    # on describing the night they were written: once the ablation runs, the
    # controlled grid and the locked checkpoint all existed, every one of those
    # sentences was false.  Where the input is in hand, the state is read from it.
    pending: List[Dict[str, str]] = [
        {"item": "12.2 主模型结构图", "status": PLACEHOLDER_TEXT, "reason": (
            "主模型已训练（run %s），结构图尚未生成。" % main_run
            if (main_run and main_run in dumps) else "主模型结构图尚未生成。")},
        {"item": "12.5 消融表", "status": PLACEHOLDER_TEXT,
         "reason": "该表由 q2/report_tables.py 第 12 节条目 5 的 builder 产出（本模块不重复构建）。"},
        {"item": "12.6 缺失模态组合柱状图", "status": PLACEHOLDER_TEXT,
         "reason": "该图由 q2/report_figures.py 依受控场景 CSV 产出（本模块不重复构建）。"},
        {"item": "12.7 缺失率曲线", "status": PLACEHOLDER_TEXT,
         "reason": "该图由 q2/report_figures.py 依受控场景 CSV 产出（本模块不重复构建）。"},
        {"item": "12.8 前/中/后位置对比图", "status": PLACEHOLDER_TEXT,
         "reason": "该图由 q2/report_figures.py 依受控场景 CSV 产出（本模块不重复构建）。"},
        {"item": "12.9 K=1/2/3/5 连续程度曲线", "status": PLACEHOLDER_TEXT,
         "reason": "该图由 q2/report_figures.py 依受控场景 CSV 产出（本模块不重复构建）。"},
        {"item": "12.12 附件 3 全量预测表", "status": PLACEHOLDER_TEXT,
         "reason": "附件 3 预测由 q2/infer_attachment3.py 写出提交文件（本模块不重复构建）；"
                   "主模型 checkpoint %s。" % (
                       "已锁定（run %s）" % main_run
                       if (main_run and main_run in dumps) else "未锁定")},
    ]
    if not (main_run and main_run in dumps):
        pending.insert(0, {"item": "12.11 主模型错误归因（%s）" % MAIN_NAME, "status": PLACEHOLDER_TEXT,
                           "reason": MAIN_RUN_MISSING_NOTE + "本次仅给出参考基线口径。"})

    if main_run and main_run in dumps:
        main_dump_caveat = (
            "第 12 节围绕主模型展开；本次解析到的主模型 %s run 为 %s，其预测 dump 已产出，"
            "主模型数字取自该 dump；仅在解析不到主模型 run 时才改用**参考口径**"
            "（最强可用多模态 run，按 Q_select_bank 选择），此时不得当作主模型结论。" % (MAIN_NAME, main_run)
        )
    elif args.synthetic:
        main_dump_caveat = (
            "第 12 节围绕主模型展开，但本次为 --synthetic 校验路径，未读取任何主模型 %s 的预测 dump；"
            "本文数字来自**参考口径**（%s），不得当作主模型结论。" % (MAIN_NAME, attribution_text)
        )
    elif main_run:
        main_dump_caveat = (
            "第 12 节围绕主模型展开，但本次已解析到的主模型 run（%s）没有预测 dump，未取用主模型 %s 数字；"
            "本文数字来自**参考口径**（%s），不得当作主模型结论。" % (main_run, MAIN_NAME, attribution_text)
        )
    else:
        main_dump_caveat = (
            "第 12 节围绕主模型展开，但本次未能解析到主模型 %s 的 run，未取用主模型数字；"
            "本文数字来自**参考口径**（%s），不得当作主模型结论。" % (MAIN_NAME, attribution_text)
        )

    summary: Dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "module": "q2/error_analysis.py",
        "plan_item": 11,
        "plan_item_title": "典型错误样本",
        "plan_context": "四(一)3(4) 错误归因",
        "mode": "synthetic" if args.synthetic else "real",
        "focus": "主模型 MTP-P-RMF；参考基线仅作对照",
        "style_source": STYLE_SOURCE,
        "font": font_notes,
        "dumps_found": available,
        "dumps_skipped": skipped,
        "main_model": {"run": main_run, "label": MAIN_CODE, "name": MAIN_NAME,
                       "status": "已产出" if main_run in dumps else PLACEHOLDER_TEXT, "reason": main_reason},
        "attribution_model": {"run": attribution_run, "label": attribution_label, "mode": attribution_mode,
                              "reason": strongest_reason if attribution_run == strongest else main_reason},
        "text_only_model": {"run": text_run, "label": "B0-T"},
        "models": model_table,
        "caveats": [
            main_dump_caveat,
            "B4（prmf_iid）的 stored 掩码分数取自 bank_reeval.csv 中遗留的 stored_selection_quality 列，"
            "它在 IID 固定缺失率 0.5 掩码上测得；其余八个 run 的同列取自各 run 训练时遗留的"
            "单次抽取验证掩码（8 个块掩码 run 用 seed 9191）。"
            "二者口径不同，与共享验证掩码库 valid_mask_bank.npz（现用种子 3131）口径的 "
            "Q_masked_bank_mean / Q_select_bank 不可直接比较，也不得称这些存储值测于 3131 bank；"
            "所有对照统一使用 bank 口径。" + b4_vs_b5_note(reeval_rows),
            "归因模型选取规则：主模型 %s 的预测 dump 可解析时以主模型为准，否则取参考口径；本次选中 %s。" % (MAIN_NAME, attribution_label),
            "所有子集比较均给出 95% Wilson 区间；区间重叠或子集过小时只报点估计，不下结论。",
            "cmad_teacher / INVALID / NONFINAL 运行已排除，与 report_tables.py 的排除口径一致。",
        ],
    }

    categories: Dict[str, object] = {}
    summary["categories"] = categories
    summary["model_table_text"] = model_table_text

    # ---------------- category 1 ----------------
    if attribution_run in dumps:
        neutral = neutral_confusion(dumps[attribution_run])
        categories["neutral_confusion"] = neutral
        rows = [
            ["错误样本数 / 验证集", neutral["n_errors"], neutral["n_valid"]],
            ["中性真值样本数", neutral["neutral_support"], "—"],
            ["中性召回率", fmt(neutral["neutral_recall"]),
             "[%.3f, %.3f]" % tuple(neutral["neutral_recall_ci95"])],
            ["真值中性被误判（占比）", neutral["neutral_missed"], fmt(neutral["share_of_errors_true_neutral"])],
            ["  ├ 判成负向", neutral["neutral_missed_to_negative"], "—"],
            ["  └ 判成正向", neutral["neutral_missed_to_positive"], "—"],
            ["他类被误判为中性（占比）", neutral["neutral_false"], fmt(neutral["share_of_errors_pred_neutral"])],
            ["  ├ 由负向判来", neutral["neutral_false_from_negative"], "—"],
            ["  └ 由正向判来", neutral["neutral_false_from_positive"], "—"],
            ["中性相关错误合计占比", fmt(neutral["share_of_errors_neutral_either_side"]), "—"],
        ]
        for name in CLASS_NAMES:
            rows.append(["召回率 %s" % CLASS_NAMES_ZH[name],
                         fmt(neutral["per_class_recall"][name]["recall"]),
                         "n=%d" % neutral["per_class_recall"][name]["support"]])
        neutral["table_text"] = print_table(
            "【表 12-11-1】中性混淆（%s，clean 验证集）" % attribution_text,
            ["项目", "数值", "备注"], rows,
        )
    else:
        categories["neutral_confusion"] = {"status": PLACEHOLDER_TEXT, "reason": "缺少可用多模态预测 dump。"}
        pending.append({"item": "12.11 中性混淆", "status": PLACEHOLDER_TEXT,
                        "reason": "缺少可用多模态预测 dump。"})

    # ---------------- category 2 ----------------
    if attribution_run in dumps and text_run in dumps:
        conflict = text_modality_conflict(dumps[text_run], dumps[attribution_run])
        categories["text_modality_conflict"] = {k: v for k, v in conflict.items() if not k.startswith("_")}
        rows = [
            ["共有样本数", conflict["n_shared_samples"], "—"],
            ["B0-T 与归因模型不一致样本数", conflict["disagreement_count"], fmt(conflict["disagreement_rate"])],
            ["B0-T 准确率", fmt(conflict["text_accuracy"]),
             "[%.3f, %.3f]" % tuple(conflict["text_accuracy_ci95"])],
            ["归因模型准确率", fmt(conflict["multimodal_accuracy"]),
             "[%.3f, %.3f]" % tuple(conflict["multimodal_accuracy_ci95"])],
            ["多模态纠正文本（文本错/多模态对）", conflict["case_multimodal_corrects_text"], "—"],
            ["多模态引入偏差（文本对/多模态错）", conflict["case_multimodal_harms_text"], "—"],
            ["冲突且两者皆错", conflict["case_both_wrong_on_disagreement"], "—"],
            ["一致但两者皆错", conflict["case_agree_but_both_wrong"], "—"],
        ]
        categories["text_modality_conflict"]["table_text"] = print_table(
            "【表 12-11-2】文本情感与非语言模态冲突（B0-T vs %s，clean 验证集）" % attribution_text,
            ["项目", "数值", "备注"], rows,
        )
    else:
        missing = [n for n in (text_run, attribution_run) if n not in dumps]
        categories["text_modality_conflict"] = {"status": PLACEHOLDER_TEXT,
                                                "reason": "缺少 dump：%s。" % ", ".join(str(m) for m in missing)}
        pending.append({"item": "12.11 文本模态冲突", "status": PLACEHOLDER_TEXT,
                        "reason": "缺少 dump：%s。" % ", ".join(str(m) for m in missing)})

    # ---------------- category 3 ----------------
    long_result: Dict[str, object] = {"status": PLACEHOLDER_TEXT, "reason": "缺少可用多模态预测 dump。"}
    if attribution_run in dumps:
        long_result = long_missing(dumps[attribution_run])
        categories["long_missing"] = long_result
        if "status" not in long_result:
            rows = [["干净输入（参考）", "—", fmt(long_result["clean_accuracy"]), "—"]]
            for row in long_result["count_buckets"]:
                rows.append([row["bucket"], row["n_pairs"], fmt(row["accuracy"]),
                             "[%.3f, %.3f]" % tuple(row["accuracy_ci95"])])
            long_result["table_text"] = print_table(
                "【表 12-11-3a】长缺失：按人工缺失位置数分桶（%s，mask bank 全部成员）" % attribution_text,
                ["人工缺失位置数", "样本-成员对", "准确率", "95% Wilson"], rows,
            )
            rows2 = [[row["bucket"], row["n_pairs"], fmt(row["accuracy"]),
                      "[%.3f, %.3f]" % tuple(row["accuracy_ci95"])] for row in long_result["fraction_buckets"]]
            long_result["table_text_fraction"] = print_table(
                "【表 12-11-3b】长缺失：按缺失比例分桶（比例 = 缺失位置数 / (3 × 正文长度)）",
                ["缺失比例", "样本-成员对", "准确率", "95% Wilson"], rows2,
            )
            rows3 = [[entry["sample_id"], fmt(entry["mean_total_missing"], 1), entry["content_len"],
                      fmt(entry["mean_accuracy"])] for entry in long_result["top_samples"][:12]]
            long_result["table_text_top"] = print_table(
                "【表 12-11-3c】长缺失最严重的样本（前 12，按成员平均缺失位置数）",
                ["sample_id", "平均缺失位置数", "正文长度", "平均掩码准确率"], rows3,
            )
            print("\n" + long_result["caveat"])
            if long_result["monotone_decrease_by_count"] is False:
                print("注：按位置数分桶的准确率并非单调下降，即在归因模型上“缺失位置数越多越差”"
                      "并未成立；需结合缺失比例分桶与 95% 区间解读，不可外推为因果。")
        else:
            pending.append({"item": "12.11 长缺失", "status": PLACEHOLDER_TEXT, "reason": str(long_result["reason"])})
    else:
        categories["long_missing"] = long_result
        pending.append({"item": "12.11 长缺失", "status": PLACEHOLDER_TEXT, "reason": "缺少可用多模态预测 dump。"})

    # ---------------- category 4 ----------------
    if attribution_run in dumps:
        vision = native_vision_zero(dumps[attribution_run], audit)
        categories["native_vision_zero"] = vision
        rows = [
            ["原生 Vision 缺失样本（native_missing[:,2] > 0）", vision["affected_samples"], "—"],
            ["  其中 Vision 整段全零", vision["fully_all_zero_samples"],
             "audit valid all_zero_samples=%s" % fmt(vision["audit_all_zero_samples"])],
            ["其余样本", vision["unaffected_samples"], "—"],
            ["受影响样本准确率", fmt(vision["accuracy_affected"]),
             "[%.3f, %.3f]" % tuple(vision["accuracy_affected_ci95"])],
            ["其余样本准确率", fmt(vision["accuracy_unaffected"]),
             "[%.3f, %.3f]" % tuple(vision["accuracy_unaffected_ci95"])],
            ["准确率差（受影响 − 其余）", fmt(vision["accuracy_difference"]), "—"],
            ["原生 Audio 缺失样本", vision["audio_affected_samples"], "—"],
            ["原生 Text 缺失样本", vision["text_affected_samples"], "—"],
        ]
        vision["table_text"] = print_table(
            "【表 12-11-4】原生 Vision 全零子集（%s，clean 验证集）" % attribution_text,
            ["项目", "数值", "备注"], rows,
        )
        print("\n" + vision["verdict"])
    else:
        categories["native_vision_zero"] = {"status": PLACEHOLDER_TEXT, "reason": "缺少可用多模态预测 dump。"}
        pending.append({"item": "12.11 原生 Vision 全零", "status": PLACEHOLDER_TEXT,
                        "reason": "缺少可用多模态预测 dump。"})

    # ---------------- error cards ----------------
    cards_written: Dict[str, str] = {}
    dump = dumps.get(attribution_run)
    if dump is not None:
        stats = per_sample_statistics(dump)
        truth = np.asarray(dump["classification_label"])
        predicted = argmax_class(np.asarray(dump["probabilities"]))
        neutral = categories.get("neutral_confusion") or {}
        if "neutral_support" in neutral:
            mask = ((truth == NEUTRAL) & (predicted != NEUTRAL)) | ((truth != NEUTRAL) & (predicted == NEUTRAL))
            cards = [build_card(dump, int(i), stats, {"error_category": "中性混淆"})
                     for i in np.flatnonzero(mask)]
            cards.sort(key=lambda card: -max(card["prob_neutral"], card["prob_negative"], card["prob_positive"]))
            path = output_dir / "cards_neutral_confusion.csv"
            write_cards(path, cards)
            cards_written["neutral_confusion"] = str(path)
        conflict = categories.get("text_modality_conflict") or {}
        if "disagreement_count" in conflict and text_run in dumps:
            text_pred = argmax_class(np.asarray(dumps[text_run]["probabilities"]))
            mask = text_pred != predicted
            cards = [build_card(dump, int(i), stats, {
                "error_category": "文本与非语言模态冲突",
                "text_only_label": int(text_pred[i]),
                "text_only_label_name": CLASS_NAMES_ZH[CLASS_NAMES[int(text_pred[i])]],
            }) for i in np.flatnonzero(mask)]
            cards.sort(key=lambda card: (card["text_only_label"] != card["true_label"],
                                         card["predicted_label"] != card["true_label"]))
            path = output_dir / "cards_text_modality_conflict.csv"
            write_cards(path, cards)
            cards_written["text_modality_conflict"] = str(path)
        if "top_rows" in long_result:
            cards = [build_card(dump, int(i), stats, {"error_category": "长缺失"}) for i in long_result["top_rows"]]
            path = output_dir / "cards_long_missing_top.csv"
            write_cards(path, cards)
            cards_written["long_missing"] = str(path)
        if "affected_samples" in (categories.get("native_vision_zero") or {}):
            mask = np.asarray(dump["native_missing"])[:, 2] > 0
            cards = [build_card(dump, int(i), stats, {"error_category": "原生 Vision 全零"})
                     for i in np.flatnonzero(mask)]
            path = output_dir / "cards_native_vision_zero.csv"
            write_cards(path, cards)
            cards_written["native_vision_zero"] = str(path)
        path = output_dir / "cards_all_clean_errors.csv"
        write_cards(path, [build_card(dump, int(i), stats, {"error_category": "clean 误判"})
                           for i in np.flatnonzero(truth != predicted)])
        cards_written["all_clean_errors"] = str(path)

    # ---------------- figures ----------------
    figures: List[str] = []
    if not args.no_figures:
        try:
            neutral = categories.get("neutral_confusion") or {}
            if "neutral_support" in neutral:
                figures += render_neutral_figure(neutral, attribution_text, figures_dir)
            if isinstance(long_result, dict) and "count_buckets" in long_result:
                figures += render_long_missing_figure(long_result["count_buckets"],
                                                      long_result["clean_accuracy"],
                                                      attribution_text, figures_dir)
        except Exception as error:  # noqa: BLE001 - figures must not lose the JSON
            print("图渲染失败（不影响 JSON/CSV）：%s" % error)
            summary.setdefault("figure_errors", []).append(str(error))

    # ---------------- persist ----------------
    summary["pending"] = pending
    summary["artifacts"] = {"cards": cards_written, "figures": figures}
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "error_summary.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )

    print("\n" + "-" * 78)
    print("尚未产出（未使用任何占位数值）：")
    for entry in pending:
        print("  · %s：%s" % (entry["item"], entry["reason"]))
    print("JSON : %s" % json_path)
    for name, path in cards_written.items():
        print("CSV  : %-24s %s" % (name, path))
    for path in figures:
        print("FIG  : %s" % path)
    print("-" * 78)


if __name__ == "__main__":
    main()
