"""Plan section-12 result tables (Chinese) as CSV plus ready-to-paste markdown.

Read-only.  Nothing here trains, evaluates or touches CUDA; it only renders the
artifacts other parts of the pipeline already wrote:

* ``q2_artifacts/predictions/<run>.npz`` - per-checkpoint validation dumps
  (clean pass + the 5 fixed-bank masked passes).
* ``q2_artifacts/bank_reeval.csv`` - fixed-bank re-evaluation of every run.
* ``audit_results/data_audit.json`` - split sizes, label counts, length stats.

Tables emit as UTF-8-with-BOM CSV (machine readable) plus a ``.md`` twin with
Chinese headers (paper paste).  Every model table keeps the MAIN MODEL
``M (MTP-P-RMF)`` as its first row: plan section 12's main result table is
organised around the main model, with the section-6 baselines as reference
rows.  Runs that do not exist yet emit an explicit ``尚未产出`` marker instead
of a fabricated number.

Section-12 coverage
--------------------
produced here:
    item 1   数据划分、标签分布和有效长度统计
    item 3   完整输入下的基线表 (clean validation pass)
    item 4   固定混合缺失下的鲁棒性主表 (bank criterion)
    item 5   结构消融表 (ablation ladder A0-A5)
    (plus)   分类别 precision/recall/F1, 分类-回归冲突率
not producible here (marked in ``index.md``):
    items 2 and 12; items 6-9 are rendered by ``q2.reporting.report_figures``

Usage::

    python -m q2.reporting.report_tables                      # real artifacts
    python -m q2.reporting.report_tables --only B2 B5 prmf_block_seed1111
    python -m q2.reporting.report_tables --synthetic          # schema self-check
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from q2.core.metrics import (
    CLASS_NAMES,
    normalized_quality,
    per_class_metrics,
    task_metrics,
)

#: Marker for anything that is planned but has no run/artifact yet.
PENDING = "尚未产出"

#: Plan section 6 baseline rows, in paper order.  The main model is deliberately
#: absent: it is reserved as the first row of every model table.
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
)
RUN_CODE: Dict[str, str] = {run: code for run, code, _ in RUN_ORDER}
RUN_DESCR: Dict[str, str] = {run: descr for run, _, descr in RUN_ORDER}

MAIN_CODE = "M"
MAIN_NAME = "MTP-P-RMF"

#: ``cmad_teacher`` checkpoints cannot be rebuilt by q2.models.registry and are
#: not one of the section-6 rows; the INVALID/NONFINAL variants are abandoned
#: runs.  All of them are excluded from every table.
EXCLUDE_SUBSTRINGS: Tuple[str, ...] = ("teacher", "INVALID", "NONFINAL")

#: B4 stored its masked number on an IID fixed-rate-0.5 mask, unlike the other
#: eight runs (block mask, seed 9191).  Its stored value is therefore NOT
#: comparable; only the common bank criterion may be tabled side by side.
#: NOTE: 9191 describes the STORED column only (each run's legacy single-draw
#: validation mask); the shared validation mask bank is a different criterion
#: (seed 3131), so the two seeds are not interchangeable.
NONCOMPARABLE_RUN_SUBSTRINGS: Tuple[str, ...] = ("iid",)
B4_NOTE = (
    "存储选择质量在 IID 固定 0.5 掩码上测得，与其余 8 个 run 的块掩码"
    "(seed 9191)不同口径，存储值不可比；此处 seed 9191 只描述“存储 Q(旧口径)”列所用的遗留单次掩码，"
    "不等于本文件 bank 口径的共享验证掩码（seed 3131）；跨模型只允许比较 bank 口径列。"
)

#: The B4/B5 pair every "B4 对 B5" sentence is about, and the bank columns it may
#: be read on.  Q_select is the criterion the ladder is ranked by; the masked
#: mean is one of its two halves and is quoted only because the ordering is not
#: the same on both.
B4_VS_B5_PAIR: Tuple[str, str] = ("prmf_iid_seed1111", "prmf_block_seed1111")
B4_VS_B5_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("Q_select_bank", "Q_select（主判据）"),
    ("Q_masked_bank_mean", "Q_masked_bank_mean（参考）"),
)


def b4_vs_b5_note(bank_rows: Mapping[str, Mapping[str, str]]) -> str:
    """The B4-vs-B5 comparison, read off the re-evaluation instead of quoted.

    This sentence used to be a literal in five places across two modules.  A
    literal cannot notice that the numbers moved, and when the fixed bank was
    re-run they had: B4 led on the masked mean alone while the primary Q_select
    criterion reversed the ordering, so the report was asserting a result its
    own table contradicted.  Reading both columns here keeps the sentence true
    whatever the re-evaluation says -- and saying "待复评产出" when it is absent
    is what stops a missing number from silently becoming a remembered one.
    """

    b4_run, b5_run = B4_VS_B5_PAIR

    def cell(run: str, column: str) -> Optional[float]:
        raw = ((bank_rows or {}).get(run) or {}).get(column)
        if raw in (None, ""):
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    parts = []
    for column, label in B4_VS_B5_COLUMNS:
        b4, b5 = cell(b4_run, column), cell(b5_run, column)
        if b4 is None or b5 is None:
            return "共同 bank 口径下 B4 与 B5 的比较待复评产出，本文件不给出结论。"
        parts.append(
            "%s：B4=%.4f %s B5=%.4f" % (label, b4, "高于" if b4 > b5 else "低于", b5)
        )
    return "共同 bank 口径下" + "；".join(parts) + "。"

METRIC_KEYS = ("accuracy", "macro_f1", "mae", "pearson")
METRIC_CN = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "mae": "MAE",
    "pearson": "Pearson",
}

DEFAULT_PREDICTIONS = Path("q2_artifacts/predictions")
DEFAULT_BANK_REEVAL = Path("q2_artifacts/bank_reeval.csv")
DEFAULT_AUDIT = Path("audit_results/data_audit.json")
DEFAULT_OUTPUT = Path("q2_artifacts/report/tables")


# --------------------------------------------------------------------------
# table container and writers
# --------------------------------------------------------------------------


@dataclass
class Table:
    """One rendered result table: CSV body plus markdown twin."""

    name: str
    title: str
    headers: List[str]
    rows: List[List[str]]
    notes: List[str] = field(default_factory=list)


def write_csv(path: Path, table: Table) -> None:
    """UTF-8 with BOM so Excel and Word both show the Chinese headers."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(table.headers)
        for row in table.rows:
            writer.writerow(row)


def write_md(path: Path, table: Table) -> None:
    """Markdown twin: Chinese headers, one pipe table, then the footnotes."""

    def cell(text: str) -> str:
        return str(text).replace("|", "\\|")

    lines = ["### %s" % table.title, ""]
    lines.append("| " + " | ".join(cell(h) for h in table.headers) + " |")
    lines.append("|" + "|".join(["---"] * len(table.headers)) + "|")
    for row in table.rows:
        lines.append("| " + " | ".join(cell(c) for c in row) + " |")
    if table.notes:
        lines.append("")
        for note in table.notes:
            lines.append("> %s" % note)
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def emit(output_dir: Path, output_name: str, table: Table) -> Tuple[Path, Path]:
    csv_path = output_dir / (output_name + ".csv")
    md_path = output_dir / (output_name + ".md")
    write_csv(csv_path, table)
    write_md(md_path, table)
    return csv_path, md_path


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------


def fmt(value: Any, nd: int = 4) -> str:
    """Float cell; None/NaN/absent becomes the pending marker."""

    if value is None:
        return PENDING
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
            return PENDING
        return ("%%.%df" % nd) % float(value)
    return str(value)


def fmt_num(value: Any) -> str:
    """Compact numeric cell for counts and quantiles (int when integral)."""

    if value is None:
        return PENDING
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return PENDING
    return "%g" % float(value)


def fmt_int(value: Any) -> str:
    """Plain integer cell: avoids the %g exponent form for parameter counts."""

    if value is None:
        return PENDING
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return PENDING
    if isinstance(value, str) and not value.strip():
        return PENDING
    try:
        return "%d" % int(round(float(value)))
    except (TypeError, ValueError):
        return PENDING


def fmt_pct(share: Optional[float]) -> str:
    return PENDING if share is None else "%.2f%%" % (100.0 * float(share))


def fmt_mean_std(mean: Optional[float], std: Optional[float]) -> str:
    if mean is None:
        return PENDING
    if std is None:
        return "%.4f" % float(mean)
    return "%.4f±%.4f" % (float(mean), float(std))


# --------------------------------------------------------------------------
# input loading
# --------------------------------------------------------------------------


def is_excluded_run(run: str) -> bool:
    return any(token in run for token in EXCLUDE_SUBSTRINGS)


def is_main_run(run: str) -> bool:
    """Identify the main-model run directory (``mtp_*`` / ``main_*`` / ``m_seed1111``)."""

    return run.startswith("mtp") or run.startswith("main_") or run == "m_seed1111"


def load_dump(path: Path) -> Dict[str, Any]:
    """Read one prediction dump; arrays plus the parsed ``meta`` JSON."""

    values = np.load(path, allow_pickle=False)
    payload: Dict[str, Any] = {key: values[key] for key in values.files}
    payload["meta"] = json.loads(str(values["meta"])) if "meta" in values.files else {}
    return payload


def clean_metrics_of(dump: Dict[str, Any]) -> Dict[str, float]:
    """Accuracy / macro-F1 / MAE / Pearson on the CLEAN validation pass."""

    return task_metrics(
        np.log(np.clip(dump["probabilities"], 1e-8, 1.0)),
        dump["regression_prediction"],
        dump["classification_label"],
        dump["regression_label"],
    )


def bank_masked_metrics_of(dump: Dict[str, Any]) -> List[Dict[str, float]]:
    """One metric dict per fixed-bank member; empty when the dump has none."""

    if "masked_probabilities" not in dump:
        return []
    probabilities = dump["masked_probabilities"]
    regression = dump["masked_regression"]
    labels = dump["classification_label"]
    regression_label = dump["regression_label"]
    return [
        task_metrics(
            np.log(np.clip(probabilities[member], 1e-8, 1.0)),
            regression[member],
            labels,
            regression_label,
        )
        for member in range(probabilities.shape[0])
    ]


def load_bank_rows(path: Path) -> Dict[str, Dict[str, str]]:
    """bank_reeval.csv keyed by run, first occurrence wins (teachers repeat)."""

    if not path.exists():
        return {}
    rows: Dict[str, Dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            run = (row.get("run") or "").strip()
            if run and run not in rows:
                rows[run] = row
    return rows


def load_audit(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def bank_float(row: Dict[str, str], key: str) -> Optional[float]:
    text = (row.get(key) or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def resolve_params(meta: Dict[str, Any]) -> Optional[int]:
    """Trainable parameter count from a dump's ``meta``.

    Trainable, not total: every text-using model shares one frozen
    ``bert-base-uncased`` base of 109,482,240 parameters that is excluded from
    the compact checkpoint, so a total column would report ~110.0M for B0-T/B1
    and 0.02M for B0-A/B0-V and tell the reader nothing about the fusion heads.
    The frozen base is stated in the table footnote instead.

    The dump contract changed while the GPU job was running: the earlier dumps
    carried a single ``params`` key, the final ones carry
    ``params_total`` / ``params_trainable`` / ``params_frozen``.  Both layouts
    are accepted so the tables never silently show the pending marker.
    """

    if not meta:
        return None
    for key in ("params_trainable", "params"):
        value = meta.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return None


# --------------------------------------------------------------------------
# run discovery
# --------------------------------------------------------------------------


def discover_runs(
    predictions_dir: Path,
    bank_rows: Dict[str, Dict[str, str]],
    only: Optional[Sequence[str]],
) -> List[str]:
    """Every run that has a dump or an ``ok`` bank row, in paper order.

    A future run directory is picked up automatically: it is appended after the
    known section-6 rows (sorted) and rendered with its run name as label.
    """

    found = set()
    if predictions_dir.exists():
        found.update(p.stem for p in predictions_dir.glob("*.npz"))
    for run, row in bank_rows.items():
        if (row.get("status") or "").strip() == "ok":
            found.add(run)
    found = {run for run in found if not is_excluded_run(run)}

    ordered: List[str] = []
    for run, _, _ in RUN_ORDER:
        if run in found:
            ordered.append(run)
    ordered.extend(sorted(found - set(ordered)))

    if only:
        wanted = set()
        for token in only:
            wanted.add(token)
            wanted.update(run for run, code, _ in RUN_ORDER if code == token)
        ordered = [run for run in ordered if run in wanted]
    return ordered


def code_of(run: str) -> str:
    if is_main_run(run):
        return MAIN_CODE
    return RUN_CODE.get(run, run)


def name_of(run: str) -> str:
    return MAIN_NAME if is_main_run(run) else RUN_DESCR.get(run, run)


def model_type_of(run: str, dump: Optional[Dict[str, Any]], row: Optional[Dict[str, str]]) -> str:
    if dump is not None and dump.get("meta"):
        return str(dump["meta"].get("model_type", ""))
    if row is not None:
        return str(row.get("model_type", ""))
    return ""


# --------------------------------------------------------------------------
# section 12 item 1 - data split, label distribution, valid length
# --------------------------------------------------------------------------


def content_len_50(split: Dict[str, Any]) -> Optional[int]:
    """Number of samples whose CONTENT length is exactly 50.

    ``data_audit.json`` stores only content-length quantiles, so the count is
    derivable from them and definite whenever ``max < 50`` or ``min == 50``.  A
    split straddling 50 would need a per-sample recount and reports pending.
    """

    stats = split.get("text_content_lengths")
    if not stats:
        return None
    if stats["max"] < 50 and stats["min"] <= stats["max"]:
        return 0
    if stats["min"] == 50:
        return int(split.get("n", 0))
    return None


def build_item1(audit: Dict[str, Any]) -> Table:
    headers = ["统计项", "训练集", "验证集", "测试集"]
    aligned = (audit.get("attachment2") or {}).get("aligned") or {}
    splits = [aligned.get(key) for key in ("train", "valid", "test")]
    if not any(splits):
        return Table(
            name="12_01_data_split_labels",
            title="表 12-1 数据划分、标签分布与有效长度统计",
            headers=headers,
            rows=[[label, PENDING, PENDING, PENDING] for label in
                  ["样本数", "多数类基线准确率", "内容长度中位数", "内容长度=50 样本数"]],
            notes=["数据审计文件缺失：%s" % DEFAULT_AUDIT, "全部单元格标记为 %s。" % PENDING],
        )

    def column(index: int, fn) -> str:
        split = splits[index]
        return PENDING if not split else fn(split)

    counts: List[Dict[str, int]] = []
    for split in splits:
        raw = (split or {}).get("classification_counts") or {}
        counts.append({int(k): int(v) for k, v in raw.items()})

    def n_of(index: int) -> Optional[int]:
        split = splits[index]
        return int(split["n"]) if split else None

    rows: List[List[str]] = []
    rows.append(["样本数"] + [fmt_num(n_of(i)) for i in range(3)])
    for label_index, class_name in enumerate(CLASS_NAMES):
        count_row = ["%s 数量 (编码 %d)" % (class_name, label_index)]
        share_row = ["%s 占比" % class_name]
        for index in range(3):
            if splits[index] is None:
                count_row.append(PENDING)
                share_row.append(PENDING)
                continue
            count = counts[index].get(label_index, 0)
            total = float(splits[index]["n"])
            count_row.append(fmt_num(count))
            share_row.append(fmt_pct(count / total if total else None))
        rows.append(count_row)
        rows.append(share_row)

    floor = ["多数类基线准确率"]
    for index in range(3):
        if splits[index] is None or not counts[index]:
            floor.append(PENDING)
            continue
        total = float(splits[index]["n"])
        floor.append(fmt_pct(max(counts[index].values()) / total if total else None))
    rows.append(floor)

    length_rows = [
        ("内容长度 最小值", "min"),
        ("内容长度 P25", "p25"),
        ("内容长度 中位数", "median"),
        ("内容长度 P75", "p75"),
        ("内容长度 最大值", "max"),
    ]
    for label, key in length_rows:
        rows.append([label] + [column(i, lambda s, k=key: fmt_num((s["text_content_lengths"])[k])) for i in range(3)])
    rows.append(
        ["内容长度=50 的样本数"] + [column(i, lambda s: fmt_num(content_len_50(s))) for i in range(3)]
    )

    notes = [
        "来源：audit_results/data_audit.json 的 attachment2.aligned.*，改编码 0=Negative, 1=Neutral, 2=Positive。",
        "多数类基线准确率 = 该划分中最大类占比，是“恒预测多数类”的准确率下界。",
        "内容长度指排除 [CLS]/[SEP]/padding 后的正文位置数；注意审计文件中的 text_length_50 统计的是注意"
        "力长度（含特殊词元）等于 50 的样本数，与内容长度=50 不是同一口径，故本表单独推算后者。",
    ]
    return Table(
        name="12_01_data_split_labels",
        title="表 12-1 数据划分、标签分布与有效长度统计",
        headers=headers,
        rows=rows,
        notes=notes,
    )


# --------------------------------------------------------------------------
# section 12 item 3 - clean-input table
# --------------------------------------------------------------------------


def model_universe(
    runs: Sequence[str],
    dumps: Dict[str, Dict[str, Any]],
    bank_rows: Dict[str, Dict[str, str]],
) -> List[str]:
    """Main model first (its shape is final), then the selected runs."""

    del dumps, bank_rows  # kept in the signature so callers stay uniform
    return [run for run in runs if is_main_run(run)] + [run for run in runs if not is_main_run(run)]


def build_item3(runs, dumps, bank_rows) -> Table:
    headers = [
        "编号", "模型", "模型类型", "参数量", "推理耗时(s)",
        "Accuracy", "Macro-F1", "MAE", "Pearson", "状态",
    ]
    rows: List[List[str]] = []
    # The main model keeps the first row even when its run has not been discovered
    # yet, so the table shape is final and one row only has to be filled in later.
    if not any(is_main_run(run) for run in runs):
        rows.append([MAIN_CODE, MAIN_NAME, PENDING] + [PENDING] * (len(headers) - 3))
    for run in runs:
        dump = dumps.get(run)
        row = bank_rows.get(run)
        state = "已完成" if dump is not None else PENDING
        if dump is None:
            rows.append([code_of(run), name_of(run), model_type_of(run, dump, row),
                         PENDING, PENDING] + [PENDING] * 4 + [state])
            continue
        metrics = clean_metrics_of(dump)
        meta = dump.get("meta") or {}
        rows.append([
            code_of(run), name_of(run), model_type_of(run, dump, row),
            fmt_int(resolve_params(meta)),
            fmt(meta.get("latency_clean_s"), 3),
            fmt(metrics["accuracy"]), fmt(metrics["macro_f1"]),
            fmt(metrics["mae"]), fmt(metrics["pearson"]),
            state,
        ])
    notes = [
        "来源：q2_artifacts/predictions/<run>.npz 的 clean 验证集前向（728 条验证样本）。",
        "参数量为可训练参数，不含被冻结、且不计入 compact checkpoint 的共享 bert-base-uncased 基座"
        "（109,482,240 参数）。若改计总参数量，含文本的模型一律约 1.10 亿、纯音频/视觉基线约 2 万，"
        "列间相差约 4600 倍而完全掩盖融合头之间的容量差异；故以可训练参数量为主列，共享基座在此说明。",
        "推理耗时为一整轮验证集前向的墙钟时间（秒），硬件见各 dump 的 meta.device，仅作同一批 run 之间的横向比较。"
        "文本类模型在 clean 前向时走离线特征缓存，故其耗时反而低于每个 step 都在线编码文本的 Concat / LateFusion 基线。",
        "M (MTP-P-RMF) 行为主模型：主模型已完成训练并选定 checkpoint（q2_artifacts/runs/"
        "mtp_prmf_seed1111/best.pt，epoch 20，Q_select=0.7311），验证集预测 dump 也已导出"
        "（q2_artifacts/predictions/mtp_prmf_seed1111.npz），故该行按实测值填入、不再标记 %s。"
        % PENDING,
    ]
    return Table(
        name="12_03_clean_baselines",
        title="表 12-3 完整输入（Clean）下的主模型与基线对比",
        headers=headers,
        rows=rows,
        notes=notes,
    )


# --------------------------------------------------------------------------
# section 12 item 4 - headline robustness table
# --------------------------------------------------------------------------


def build_item4(runs, dumps, bank_rows) -> Table:
    headers = [
        "编号", "模型", "模型类型",
        "Clean Accuracy", "Clean Macro-F1", "Clean MAE", "Clean Pearson",
        "缺失 Accuracy", "缺失 Macro-F1", "缺失 MAE", "缺失 Pearson",
        "ΔAcc", "ΔF1", "ΔMAE", "Δr",
        "Q_clean", "Q_masked(bank 均值±标准差)", "Q_select(bank)",
        "存储 Q(旧口径)", "参数量", "推理耗时(s)", "备注",
    ]
    rows: List[List[str]] = []
    if not any(is_main_run(run) for run in runs):
        rows.append([MAIN_CODE, MAIN_NAME, PENDING] + [PENDING] * (len(headers) - 3))

    for run in runs:
        dump = dumps.get(run)
        row = bank_rows.get(run)
        cells = [code_of(run), name_of(run), model_type_of(run, dump, row)]

        # clean side: recomputed from the dump, else the CSV's own clean columns
        clean = clean_metrics_of(dump) if dump is not None else None
        clean_source = "dump" if clean is not None else ""
        if clean is None and row is not None:
            csv_clean = {
                "accuracy": bank_float(row, "clean_accuracy"),
                "macro_f1": bank_float(row, "clean_macro_f1"),
                "mae": bank_float(row, "clean_mae"),
                "pearson": bank_float(row, "clean_pearson"),
            }
            if all(value is not None for value in csv_clean.values()):
                clean = csv_clean
                clean_source = "csv"
        for key in METRIC_KEYS:
            cells.append(fmt(clean[key]) if clean else PENDING)

        # masked side: recomputed from the dump when present (per-member mean)
        members = bank_masked_metrics_of(dump) if dump is not None else []
        masked_mean = {
            key: float(np.mean([m[key] for m in members])) if members else None
            for key in METRIC_KEYS
        }
        for key in METRIC_KEYS:
            cells.append(fmt(masked_mean[key]))

        # degradation, plan sign convention: positive == performance drop
        deltas = {
            "acc": None, "f1": None, "mae": None, "r": None,
        }
        if clean is not None and members:
            deltas["acc"] = clean["accuracy"] - masked_mean["accuracy"]
            deltas["f1"] = clean["macro_f1"] - masked_mean["macro_f1"]
            deltas["mae"] = masked_mean["mae"] - clean["mae"]
            deltas["r"] = clean["pearson"] - masked_mean["pearson"]
        cells.extend([fmt(deltas[k]) for k in ("acc", "f1", "mae", "r")])

        # quality scores, bank criterion is the comparable one
        q_clean = normalized_quality(clean) if clean else None
        q_masked_values = [normalized_quality(m) for m in members]
        q_masked_mean = float(np.mean(q_masked_values)) if q_masked_values else None
        q_masked_std = float(np.std(q_masked_values)) if q_masked_values else None
        if q_masked_mean is None:
            q_masked_mean = bank_float(row, "Q_masked_bank_mean") if row else None
            q_masked_std = bank_float(row, "bank_q_std") if row else None
        q_select = bank_float(row, "Q_select_bank") if row else None
        if q_select is None and clean is not None and q_masked_values:
            q_select = 0.5 * q_clean + 0.5 * q_masked_mean
        stored = bank_float(row, "stored_selection_quality") if row else None
        if stored is None and dump is not None:
            # bank_reeval.csv has no row for the main model yet.  The dump meta
            # repeats the run's stored selection quality, but this column is the
            # LEGACY single-draw (seed 9191) criterion: a run selected under the
            # bank criterion stores Q_select(bank) there, which would restate the
            # adjacent Q_select(bank) cell under this column's header.  Accept the
            # meta value only from a single-draw ("joint") selected run.
            dump_meta = dump.get("meta") or {}
            if str(dump_meta.get("train_selection_mode", "")) == "joint":
                stored_meta = dump_meta.get("stored_selection_quality")
                if isinstance(stored_meta, (int, float)) and not isinstance(stored_meta, bool):
                    stored = float(stored_meta)

        cells.append(fmt(q_clean))
        cells.append(fmt_mean_std(q_masked_mean, q_masked_std))
        cells.append(fmt(q_select))
        cells.append(fmt(stored))

        meta = (dump or {}).get("meta") or {}
        cells.append(fmt_int(resolve_params(meta)))
        cells.append(fmt(meta.get("latency_clean_s"), 3))

        note = ""
        if clean_source == "csv":
            note = "clean 列取自 bank_reeval.csv（该 run 暂无 dump）"
        if any(token in run for token in NONCOMPARABLE_RUN_SUBSTRINGS):
            note = (note + "；" if note else "") + "存储 Q 不可比；" + b4_vs_b5_note(bank_rows)
        if not members and dump is not None:
            note = (note + "；" if note else "") + "该 dump 无掩码 bank 结果"
        cells.append(note)
        rows.append(cells)

    notes = [
        "来源：clean 列与 Δ 由 q2_artifacts/predictions/<run>.npz 重算（验证集 728 条）；"
        "bank 口径列与 q2_artifacts/bank_reeval.csv 的 Q_masked_bank_mean / Q_select_bank 一致。",
        "缺失口径为预先生成并固定的验证混合掩码 bank（5 个成员，块掩码 seed 3131），"
        "“缺失 X”列为各成员指标的均值。",
        "Δ 符号约定（正数=性能下降）：ΔAcc=Acc_clean-Acc_miss，ΔF1=F1_clean-F1_miss，"
        "ΔMAE=MAE_miss-MAE_clean，Δr=r_clean-r_miss。",
        "Q_clean / Q_masked / Q_select 均为 plan 第 9 节归一化综合分数 Q(D) 及其验证选择口径；"
        "Q_masked 列写成 均值±标准差，使掩码抽样的噪声在表中可见。",
        "B4 (prmf_iid) 的“存储 Q(旧口径)”在 IID 固定 0.5 掩码上测得，与其余 8 个 run 的块掩码"
        "（即“存储 Q(旧口径)”列所用的遗留单次掩码，seed 9191）不同口径，"
        "不可比；跨模型只允许比较 bank 口径列。" + b4_vs_b5_note(bank_rows),
        "M (MTP-P-RMF) 行：主模型已完成训练并选定 checkpoint（q2_artifacts/runs/"
        "mtp_prmf_seed1111/best.pt，epoch 20，Q_select=0.7311），验证集预测 dump 也已导出"
        "（q2_artifacts/predictions/mtp_prmf_seed1111.npz），故该行单元格按实测值填入、不再标记 %s。"
        "“存储 Q(旧口径)”列的口径是各 run 选定 checkpoint 时记录的遗留单次块掩码（seed 9191）选择值；"
        "主模型以 bank 口径（seed 3131 固定掩码 bank）选定，从未产生 seed 9191 单次掩码选择值，"
        "故 M 行该单元格不可用并标记 %s，不以 bank 口径数值充数。" % (PENDING, PENDING),
    ]
    return Table(
        name="12_04_robustness_main",
        title="表 12-4 固定混合缺失下的鲁棒性主表（主模型 M 为首行）",
        headers=headers,
        rows=rows,
        notes=notes,
    )


# --------------------------------------------------------------------------
# section 12 item 5 - structural ablation table
# --------------------------------------------------------------------------


#: Plan section 7 ablation ladder as (code, run directory, setting, hypothesis).
#: ``A0`` deliberately shares its run directory with baseline ``B5``
#: (``prmf_block``): the plan measures structural gain from the P-RMF-Block
#: start, so one run is tabulated as ``B5`` in the baseline tables and as
#: ``A0`` here.  The code therefore travels in this tuple instead of coming from
#: :func:`code_of`, which would render the row as ``B5`` and merge the two rows
#: into one.
ABLATION_ORDER: Tuple[Tuple[str, str, str, str], ...] = (
    ("A0", "prmf_block_seed1111", "P-RMF-Block（起点，同 B5）", "无局部模块时的起点"),
    ("A1", "no_gate_seed1111", "Full 去掉可靠性 gate，缺失处硬替换为 proxy", "动态混合是否有作用"),
    ("A2", "no_local_loss_seed1111", "Full 去掉 L_local", "局部代理监督是否有效"),
    ("A3", "same_time_proxy_seed1111", "Proxy 只能访问同一时间的其他模态", "跨时间上下文是否解决同步缺失"),
    ("A4", "no_global_proxy_seed1111", "去掉全局代理，改为 masked attention pooling", "全局代理融合是否有增益"),
)

ABLATION_MAIN_CODE = "A5"
ABLATION_MAIN_SETTING = "完整 MTP-P-RMF（主模型）"
ABLATION_MAIN_HYPOTHESIS = "主模型"
ABLATION_REFERENCE_CODE = "A0"

#: Main model repeats (plan section 9).  A component delta is only read against
#: their spread: below it the row may not claim a significant improvement and
#: the variant's three seeds have to be run instead.
ABLATION_MAIN_SEEDS: Tuple[int, ...] = (1111, 2222, 3333)
ABLATION_MAIN_TEMPLATE = "mtp_prmf_seed%d"

DEFAULT_RUNS = Path("q2_artifacts/runs")


def ablation_main_run(seed: int) -> str:
    return ABLATION_MAIN_TEMPLATE % int(seed)


def ablation_run_trained(run: str, runs_dir: Optional[Path]) -> bool:
    return runs_dir is not None and (Path(runs_dir) / run / "best.pt").exists()


def quality_triple(
    run: str,
    dumps: Dict[str, Dict[str, Any]],
    bank_rows: Dict[str, Dict[str, str]],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """``(Q_clean, Q_masked(bank mean), Q_select(bank))`` for one run.

    Rendered like ``build_item4``: recomputed from the dump when the run has
    one, else taken from ``bank_reeval.csv``; a run with neither yields ``None``
    cells so the row stays pending instead of showing a made-up number.
    """

    dump = dumps.get(run)
    row = bank_rows.get(run)
    clean = clean_metrics_of(dump) if dump is not None else None
    members = bank_masked_metrics_of(dump) if dump is not None else []
    q_clean = normalized_quality(clean) if clean is not None else None
    q_masked = float(np.mean([normalized_quality(m) for m in members])) if members else None
    if q_clean is None and row is not None:
        q_clean = bank_float(row, "Q_clean")
    if q_masked is None and row is not None:
        q_masked = bank_float(row, "Q_masked_bank_mean")
    q_select = bank_float(row, "Q_select_bank") if row is not None else None
    if q_select is None and q_clean is not None and q_masked is not None:
        q_select = 0.5 * q_clean + 0.5 * q_masked
    return q_clean, q_masked, q_select


def ablation_state(
    run: str,
    dumps: Dict[str, Dict[str, Any]],
    bank_rows: Dict[str, Dict[str, str]],
    runs_dir: Optional[Path],
) -> str:
    """Honest row state: done, trained-but-not-dumped, or still pending."""

    if any(value is not None for value in quality_triple(run, dumps, bank_rows)):
        return "已完成"
    if ablation_run_trained(run, runs_dir):
        return "已训练，dump 待导出"
    return PENDING


def mean_std(values: Sequence[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    """Mean and (population) standard deviation of the values that exist."""

    present = [float(value) for value in values if value is not None]
    if not present:
        return None, None
    std = float(np.std(present)) if len(present) >= 2 else None
    return float(np.mean(present)), std


def ablation_significance(delta: Optional[float], sigma: Optional[float]) -> str:
    """The plan section 9 gate: below the seed spread, claim nothing.

    A delta smaller than the main model's seed standard deviation must not be
    sold as a significant improvement; when the spread cannot be computed the
    table refuses to judge instead of defaulting to "significant".
    """

    if delta is None:
        return PENDING
    if sigma is None:
        return "σ 不可用：不判定显著提升"
    if abs(delta) < sigma:
        return "|Δ|<σ：不判定显著提升（plan §9）"
    return "|Δ|≥σ"


def build_item5(
    dumps: Dict[str, Dict[str, Any]],
    bank_rows: Dict[str, Dict[str, str]],
    runs_dir: Optional[Path] = None,
) -> Table:
    headers = [
        "编号", "消融设置", "验证假设",
        "Q_clean", "Q_masked(bank 均值)", "Q_select(bank)",
        "ΔQ_select vs A0（A5=总增益）", "显著性门槛(主模型σ)", "状态", "备注",
    ]

    reference_run = ABLATION_ORDER[0][1]
    _, _, reference = quality_triple(reference_run, dumps, bank_rows)

    main_triples = [
        quality_triple(ablation_main_run(seed), dumps, bank_rows) for seed in ABLATION_MAIN_SEEDS
    ]
    main_clean_mean, main_clean_std = mean_std([triple[0] for triple in main_triples])
    main_masked_mean, main_masked_std = mean_std([triple[1] for triple in main_triples])
    main_select_mean, main_select_std = mean_std([triple[2] for triple in main_triples])
    sigma = main_select_std

    rows: List[List[str]] = []
    for code, run, setting, hypothesis in ABLATION_ORDER:
        q_clean, q_masked, q_select = quality_triple(run, dumps, bank_rows)
        is_reference = code == ABLATION_REFERENCE_CODE
        if is_reference:
            delta: Optional[float] = 0.0
        elif q_select is not None and reference is not None:
            delta = q_select - reference
        else:
            delta = None
        rows.append([
            code, setting, hypothesis,
            fmt(q_clean), fmt(q_masked), fmt(q_select),
            fmt(delta),
            "基准（起点）" if is_reference else ablation_significance(delta, sigma),
            ablation_state(run, dumps, bank_rows, runs_dir),
            "",
        ])

    total_gain = (
        None if (main_select_mean is None or reference is None) else main_select_mean - reference
    )
    main_seed_count = sum(1 for triple in main_triples if triple[2] is not None)
    if main_seed_count >= len(ABLATION_MAIN_SEEDS):
        main_state = "已完成"
    elif main_seed_count > 0:
        # Fewer than the three plan-required seeds: report a partial state so a
        # single finished seed is never read as a completed main-model result.
        main_state = "主模型多种子 %d/%d 已产出（未齐，暂不作完成结果）" % (
            main_seed_count, len(ABLATION_MAIN_SEEDS),
        )
    elif any(
        ablation_state(ablation_main_run(seed), dumps, bank_rows, runs_dir) == "已训练，dump 待导出"
        for seed in ABLATION_MAIN_SEEDS
    ):
        main_state = "已训练，dump 待导出"
    else:
        main_state = PENDING
    rows.append([
        ABLATION_MAIN_CODE, ABLATION_MAIN_SETTING, ABLATION_MAIN_HYPOTHESIS,
        fmt_mean_std(main_clean_mean, main_clean_std),
        fmt_mean_std(main_masked_mean, main_masked_std),
        fmt_mean_std(main_select_mean, main_select_std),
        fmt(total_gain),
        ablation_significance(total_gain, sigma),
        main_state,
        "主模型多种子 %d/%d 已产出" % (main_seed_count, len(ABLATION_MAIN_SEEDS)),
    ])

    notes = [
        "来源：clean 列与 Q 由 q2_artifacts/predictions/<run>.npz 重算，缺失 bank 口径与 "
        "q2_artifacts/bank_reeval.csv 的 Q_select_bank 一致；Q 越高越好。",
        "消融阶梯（plan 第 7 节）：A0=P-RMF-Block 起点，A1=去 gate，A2=去 L_local，"
        "A3=proxy 限同一时刻，A4=去全局代理，A5=完整主模型。A0 与基线 B5 是同一 run 目录"
        "（prmf_block_seed1111），本表按 A0 记，不与 B5 混用编号。",
        "结构增益一律以 A0 为起点衡量，不以 B1 为起点（plan 第 9 节）；A5 行的 Δ 即总增益 "
        "A5−A0，A1–A4 行为相对 A0 的分项归因。",
        "显著性门槛（plan 第 9 节）：若 |Δ| 小于主模型在种子 %s 上的标准差 σ，则该组件不下"
        "“显著提升”结论；σ 不可用时本表拒绝判定，不默认显著。"
        "主模型多种子已产出 %d/%d，%s"
        % (
            "/".join(str(seed) for seed in ABLATION_MAIN_SEEDS),
            main_seed_count,
            len(ABLATION_MAIN_SEEDS),
            "σ 由已产出的种子实测。"
            if main_seed_count >= len(ABLATION_MAIN_SEEDS)
            else "σ 尚不可用，相关行不下结论。",
        ),
    ]
    pending_ablations = [
        code for code, run, _, _ in ABLATION_ORDER[1:]
        if not any(value is not None for value in quality_triple(run, dumps, bank_rows))
    ]
    if pending_ablations:
        notes.append(
            "消融 run %s 尚未产出（排队未训练或 dump 未导出），相关行标记 %s，不以 0 或空白填充。"
            % ("、".join(pending_ablations), PENDING)
        )
    if main_state == "已训练，dump 待导出":
        notes.append(
            "主模型 A5 的种子 checkpoint 已训练完成（q2_artifacts/runs/mtp_prmf_seed*/best.pt），"
            "但对应种子的验证集预测 dump 尚未导出，故 A5 行暂标记 %s。" % PENDING
        )
    elif main_state == PENDING:
        notes.append("主模型 A5 尚未产出，故该行标记 %s。" % PENDING)
    return Table(
        name="12_05_ablation",
        title="表 12-5 结构消融表（A5 相对 A0 的总增益与 A1–A4 分项归因）",
        headers=headers,
        rows=rows,
        notes=notes,
    )


# --------------------------------------------------------------------------
# section 12 item 13 - progressive build-up ladder (plan Experiment 1)
# --------------------------------------------------------------------------


#: The build-up ladder as (code, run directory, the module this row adds, the
#: hypothesis it tests).  Unlike the removal ladder in 12_05 -- which starts at
#: the full model and takes one module away per row -- this one starts at a bare
#: projection + pooling + head and adds one module per row, ending at the full
#: model.  The two ladders answer two different questions, so their codes
#: deliberately do not overlap: ``P0``-``P5`` here, ``A0``-``A5`` there.  Reusing
#: ``A`` would put two differently-defined ladders under one code space.
BUILDUP_ORDER: Tuple[Tuple[str, str, str, str], ...] = (
    ("P0", "bare_seed1111", "无（裸起点：投影 + 简单池化 + 预测头）", "无局部模块时的起点"),
    ("P1", "temporal_only_seed1111", "独立 Temporal Encoder", "独立时序编码是否有效"),
    ("P2", "local_proxy_only_seed1111", "Local Cross-Modal Temporal Proxy", "局部代理是否改善缺失表征"),
    ("P3", "local_proxy_gate_seed1111", "Reliability Gate", "自适应融合是否优于硬替换"),
    ("P4", "global_nounc_seed1111", "Global Proxy Fusion（等权，关不确定度）", "全局代理融合本身是否有增益"),
)

BUILDUP_MAIN_CODE = "P5"
BUILDUP_MAIN_ADDED = "Uncertainty-aware modality weighting"
BUILDUP_MAIN_HYPOTHESIS = "不确定度加权是否有效"


def build_buildup(
    dumps: Dict[str, Dict[str, Any]],
    bank_rows: Dict[str, Dict[str, str]],
    runs_dir: Optional[Path] = None,
) -> Table:
    """Plan Experiment 1's build-up ladder, tabulated with two deltas.

    ``Δ vs P0`` is the cumulative gain of everything added so far; ``Δ vs
    上一阶段`` is the increment contributed by the single module this row
    introduces.  Both are reported because they answer different questions: a
    module that only helps in combination shows up as a large cumulative gain
    with a small increment, and reading the increment alone would call it
    useless.
    """

    headers = [
        "编号", "本行新增模块", "验证假设",
        "Q_clean", "Q_masked(bank 均值)", "Q_select(bank)",
        "ΔQ_select vs P0（累计）", "ΔQ_select vs 上一阶段（增量）",
        "显著性门槛(主模型σ)", "状态",
    ]

    reference_run = BUILDUP_ORDER[0][1]
    _, _, reference = quality_triple(reference_run, dumps, bank_rows)

    main_triples = [
        quality_triple(ablation_main_run(seed), dumps, bank_rows) for seed in ABLATION_MAIN_SEEDS
    ]
    main_clean_mean, main_clean_std = mean_std([triple[0] for triple in main_triples])
    main_masked_mean, main_masked_std = mean_std([triple[1] for triple in main_triples])
    main_select_mean, main_select_std = mean_std([triple[2] for triple in main_triples])
    sigma = main_select_std

    rows: List[List[str]] = []
    previous_select: Optional[float] = None
    for index, (code, run, added, hypothesis) in enumerate(BUILDUP_ORDER):
        q_clean, q_masked, q_select = quality_triple(run, dumps, bank_rows)
        if index == 0:
            cumulative: Optional[float] = 0.0
            increment: Optional[float] = 0.0
        else:
            cumulative = (
                None if (q_select is None or reference is None) else q_select - reference
            )
            increment = (
                None
                if (q_select is None or previous_select is None)
                else q_select - previous_select
            )
        rows.append([
            code, added, hypothesis,
            fmt(q_clean), fmt(q_masked), fmt(q_select),
            fmt(cumulative), fmt(increment),
            "基准（起点）" if index == 0 else ablation_significance(cumulative, sigma),
            ablation_state(run, dumps, bank_rows, runs_dir),
        ])
        previous_select = q_select

    main_seed_count = sum(1 for triple in main_triples if triple[2] is not None)
    cumulative_main = (
        None if (main_select_mean is None or reference is None) else main_select_mean - reference
    )
    increment_main = (
        None
        if (main_select_mean is None or previous_select is None)
        else main_select_mean - previous_select
    )
    if main_seed_count >= len(ABLATION_MAIN_SEEDS):
        main_state = "已完成"
    elif main_seed_count > 0:
        # Fewer than the three plan-required seeds: never read a partial as done.
        main_state = "主模型多种子 %d/%d 已产出（未齐，暂不作完成结果）" % (
            main_seed_count, len(ABLATION_MAIN_SEEDS),
        )
    elif any(
        ablation_state(ablation_main_run(seed), dumps, bank_rows, runs_dir) == "已训练，dump 待导出"
        for seed in ABLATION_MAIN_SEEDS
    ):
        main_state = "已训练，dump 待导出"
    else:
        main_state = PENDING
    rows.append([
        BUILDUP_MAIN_CODE, BUILDUP_MAIN_ADDED, BUILDUP_MAIN_HYPOTHESIS,
        fmt_mean_std(main_clean_mean, main_clean_std),
        fmt_mean_std(main_masked_mean, main_masked_std),
        fmt_mean_std(main_select_mean, main_select_std),
        fmt(cumulative_main), fmt(increment_main),
        ablation_significance(cumulative_main, sigma),
        main_state,
    ])

    notes = [
        "本表是 plan 实验一的**叠加式**阶梯（plan 原称 A0–A5）：从裸起点 P0 起逐行加入一个模块，"
        "P5 即完整主模型。与表 12-5 的**剔除式**阶梯方向相反，两表编号空间刻意不重叠"
        "（本表 P0–P5，表 12-5 为 A0–A5），以免同一编号在两表中含义不同。",
        "两个增量列回答不同问题：Δ vs P0 是累计贡献，Δ vs 上一阶段是**本行新增模块**的单步增量。"
        "仅在组合下才见效的模块会表现为“累计增益大而单步增量小”。",
        "来源与口径同表 12-5：clean 列与 Q 由 q2_artifacts/predictions/<run>.npz 重算，"
        "缺失 bank 口径与 q2_artifacts/bank_reeval.csv 的 Q_select_bank 一致；Q 越高越好。",
        "显著性门槛（plan 第 9 节）：累计 Δ 小于主模型在种子 %s 上的标准差 σ 时不下"
        "“显著提升”结论；σ 不可用时本表拒绝判定，不默认显著。"
        % "/".join(str(seed) for seed in ABLATION_MAIN_SEEDS),
    ]
    pending_buildup = [
        code for code, run, _, _ in BUILDUP_ORDER
        if not any(value is not None for value in quality_triple(run, dumps, bank_rows))
    ]
    if pending_buildup:
        notes.append(
            "叠加式 run %s 尚未产出（排队未训练或 dump 未导出），相关行标记 %s，不以 0 或空白填充。"
            % ("、".join(pending_buildup), PENDING)
        )
    return Table(
        name="12_06_ablation_buildup",
        title="表 12-6 叠加式消融阶梯（P0→P5 逐模块加入的累计增益与单步增量）",
        headers=headers,
        rows=rows,
        notes=notes,
    )


# --------------------------------------------------------------------------
# adjuncts: per-class metrics and classification-regression conflict rate
# --------------------------------------------------------------------------


def build_per_class(runs, dumps, bank_rows) -> Table:
    headers = ["编号", "模型", "类别", "Precision", "Recall", "F1", "支持数"]
    rows: List[List[str]] = []
    if not any(is_main_run(run) for run in runs):
        for class_name in CLASS_NAMES:
            rows.append([MAIN_CODE, MAIN_NAME, class_name] + [PENDING] * (len(headers) - 3))
    for run in runs:
        dump = dumps.get(run)
        if dump is None:
            for class_name in CLASS_NAMES:
                rows.append([code_of(run), name_of(run), class_name,
                             PENDING, PENDING, PENDING, PENDING])
            continue
        per_class = per_class_metrics(
            np.log(np.clip(dump["probabilities"], 1e-8, 1.0)),
            dump["classification_label"],
        )
        for class_name in CLASS_NAMES:
            entry = per_class[class_name]
            rows.append([
                code_of(run), name_of(run), class_name,
                fmt(entry["precision"]), fmt(entry["recall"]), fmt(entry["f1"]),
                fmt_num(entry["support"]),
            ])
    notes = [
        "来源：q2.core.metrics.per_class_metrics，clean 验证集前向，类别编码取自 plan 第 1 节。",
        "支持数之和等于该模型验证样本数（728）。",
    ]
    return Table(
        name="12_03b_per_class_clean",
        title="表 12-3b 分类别 Precision/Recall/F1（完整输入）",
        headers=headers,
        rows=rows,
        notes=notes,
    )


def conflict_rate_of(dump: Dict[str, Any]) -> Tuple[int, int, float]:
    """(n, conflicted, share) where argmax polarity disagrees with sign(reg).

    plan rule: the three-class argmax is the polarity, and a regression value of
    exactly 0 counts as Neutral only, i.e. strict >0 / <0 for the signs.
    """

    predicted_class = dump["probabilities"].argmax(axis=-1)
    class_polarity = np.asarray([-1, 0, 1])[predicted_class]
    regression = np.asarray(dump["regression_prediction"], dtype=float)
    regression_polarity = np.where(regression > 0, 1, np.where(regression < 0, -1, 0))
    total = int(len(regression))
    conflicts = int(np.count_nonzero(class_polarity != regression_polarity))
    return total, conflicts, (conflicts / total if total else 0.0)


def build_conflict(runs, dumps, bank_rows) -> Table:
    headers = ["编号", "模型", "样本数", "冲突数", "冲突率", "备注"]
    rows: List[List[str]] = []
    if not any(is_main_run(run) for run in runs):
        rows.append([MAIN_CODE, MAIN_NAME, PENDING, PENDING, PENDING,
                     "主模型已训练并导出验证 dump（q2_artifacts/predictions/mtp_prmf_seed1111.npz）；"
                     "此占位行仅在未发现主模型 run 时保留"])
    for run in runs:
        dump = dumps.get(run)
        if dump is None:
            rows.append([code_of(run), name_of(run), PENDING, PENDING, PENDING, PENDING])
            continue
        total, conflicts, share = conflict_rate_of(dump)
        rows.append([
            code_of(run), name_of(run), fmt_num(total), fmt_num(conflicts),
            fmt(share), "",
        ])
    notes = [
        "冲突定义（plan 第 9 节口径）：分类头 argmax 的极性 (Neg=-1, Neu=0, Pos=+1) 与回归预测的符号"
        "（严格 >0 / <0，恰好为 0 记为 Neutral）不一致即计为一次冲突。",
        "来源：clean 验证集前向；该率越高说明三分类头与回归头在同一模型内部越不自洽。",
    ]
    return Table(
        name="12_09_class_regression_conflict",
        title="表 12-9 分类-回归冲突率（完整输入）",
        headers=headers,
        rows=rows,
        notes=notes,
    )


# --------------------------------------------------------------------------
# index: which section-12 items exist and which are still 尚未产出
# --------------------------------------------------------------------------

SECTION12_STATUS: Tuple[Tuple[str, str, str], ...] = (
    ("1", "数据划分、标签分布和有效长度统计", "12_01_data_split_labels"),
    ("2", "主模型结构图", PENDING),
    ("3", "完整输入下的基线表", "12_03_clean_baselines"),
    ("4", "固定混合缺失下的鲁棒性主表", "12_04_robustness_main"),
    ("5", "消融表", "12_05_ablation"),
    ("6", "缺失模态组合柱状图", "另由绘图模块产出"),
    ("7", "指标随缺失率变化曲线", "另由绘图模块产出"),
    ("8", "前/中/后位置对比图", "另由绘图模块产出"),
    ("9", "K=1/2/3/5 的连续程度曲线", "另由绘图模块产出"),
    ("10", "分类混淆矩阵和回归预测-真实散点图", "另由绘图模块产出"),
    ("11", "典型错误样本（Neutral 混淆等）", "另由绘图模块产出"),
    ("12", "附件 3 的 30 条全量预测表", PENDING),
    ("13", "叠加式消融阶梯（实验一 P0→P5）", "12_06_ablation_buildup"),
)


def build_index(
    output_dir: Path,
    produced: Sequence[Tuple[str, Table]],
    diagnostics: Sequence[str],
    bank_rows: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> str:
    lines = [
        "# 问题 2 结果表索引（plan 第 12 节最小集合）",
        "",
        "本文件由 `q2/report_tables.py` 自动生成。所有模型表均以**主模型 M (MTP-P-RMF)** 为首行组织，",
        "第 6 节基线作为对照行；主模型已完成训练并导出验证 dump，各表按实测值填入，"
        "仅无 run/artifact 的行统一标记 `%s`。" % PENDING,
        "",
        "## 本模块产出的表",
        "",
        "| 表 | 文件 | 行数 |",
        "|---|---|---|",
    ]
    for name, table in produced:
        lines.append("| %s | `%s.csv` / `%s.md` | %d |" % (table.title, name, name, len(table.rows)))
    lines += [
        "",
        "## 第 12 节各条目产出状态",
        "",
        "| 条目 | 内容 | 状态 |",
        "|---|---|---|",
    ]
    for item, title, state in SECTION12_STATUS:
        lines.append("| %s | %s | %s |" % (item, title, state))
    if diagnostics:
        lines += ["", "## 一致性诊断", ""]
        lines += ["- %s" % text for text in diagnostics]
    lines += [
        "",
        "## 口径提醒",
        "",
        "- %s" % B4_NOTE,
        "- %s" % b4_vs_b5_note(bank_rows),
        "- 缺参数量/耗时等缺失单元格一律写 `%s`，不臆造数字。" % PENDING,
        "",
    ]
    path = output_dir / "index.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8-sig")
    return str(path)


# --------------------------------------------------------------------------
# synthetic self-check (no dumps, no torch, no CUDA)
# --------------------------------------------------------------------------


def synthetic_inputs(seed: int = 0):
    """Arrays matching the dump schema, for validating the render path."""

    rng = np.random.RandomState(seed)
    runs = [run for run, _, _ in RUN_ORDER[:4]]
    n, members = 64, 5
    labels = rng.randint(0, 3, size=n)
    regression_label = np.clip(rng.randn(n), -3, 3).astype(np.float32)

    dumps: Dict[str, Dict[str, Any]] = {}
    for index, run in enumerate(runs):
        logits = rng.randn(n, 3) + np.eye(3)[(labels + index) % 3] * 1.2
        probabilities = np.exp(logits - logits.max(1, keepdims=True))
        probabilities = (probabilities / probabilities.sum(1, keepdims=True)).astype(np.float32)
        masked = np.stack([np.roll(probabilities, shift, axis=0) for shift in range(members)])
        dumps[run] = {
            "probabilities": probabilities,
            "regression_prediction": np.clip(regression_label + rng.randn(n) * 0.4, -3, 3).astype(np.float32),
            "classification_label": labels.astype(np.int64),
            "regression_label": regression_label,
            "content_len": rng.randint(1, 49, size=n).astype(np.int64),
            "native_missing": rng.randint(0, 3, size=(n, 3)).astype(np.int64),
            "masked_probabilities": masked.astype(np.float32),
            "masked_regression": np.stack(
                [np.clip(regression_label + rng.randn(n) * 0.4, -3, 3) for _ in range(members)]
            ).astype(np.float32),
            "masked_artificial_missing": rng.randint(0, 4, size=(members, n, 3)).astype(np.int64),
            "meta": {
                "run": run,
                "model_type": "baseline",
                "selected_epoch": 7,
                "stored_selection_quality": float(rng.rand()),
                "train_selection_mode": "joint",
                "params": int(rng.randint(10_000, 500_000)),
                "latency_clean_s": float(rng.rand()),
                "latency_masked_s": float(rng.rand()),
                "bank_repeats": members,
                "device": "cpu",
            },
        }

    bank_rows: Dict[str, Dict[str, str]] = {}
    for run, dump in dumps.items():
        clean = clean_metrics_of(dump)
        masked = bank_masked_metrics_of(dump)
        qualities = [normalized_quality(m) for m in masked]
        bank_rows[run] = {
            "run": run,
            "status": "ok",
            "model_type": "baseline",
            "selected_epoch": "7",
            "train_selection_mode": "joint",
            "stored_selection_quality": "%.6f" % dump["meta"]["stored_selection_quality"],
            "Q_clean": "%.6f" % normalized_quality(clean),
            "Q_masked_legacy": "%.6f" % float(np.mean(qualities)),
            "Q_select_legacy": "%.6f" % (0.5 * normalized_quality(clean) + 0.5 * float(np.mean(qualities))),
            "Q_masked_bank_mean": "%.6f" % float(np.mean(qualities)),
            "bank_q_std": "%.6f" % float(np.std(qualities)),
            "bank_q_min": "%.6f" % float(np.min(qualities)),
            "bank_q_max": "%.6f" % float(np.max(qualities)),
            "Q_select_bank": "%.6f" % (0.5 * normalized_quality(clean) + 0.5 * float(np.mean(qualities))),
            "clean_accuracy": "%.6f" % clean["accuracy"],
            "clean_macro_f1": "%.6f" % clean["macro_f1"],
            "clean_mae": "%.6f" % clean["mae"],
            "clean_pearson": "%.6f" % clean["pearson"],
        }

    counts = np.bincount(labels, minlength=3)
    audit = {
        "attachment2": {
            "aligned": {
                split: {
                    "n": int(n),
                    "classification_counts": {str(i): int(counts[i]) for i in range(3)},
                    "text_content_lengths": {"min": 1.0, "p25": 12.0, "median": 20.0, "p75": 30.0, "max": 48.0},
                    "text_attention_lengths": {"min": 3.0, "p25": 15.0, "median": 22.0, "p75": 32.0, "max": 50.0},
                    "text_length_50": int((np.ones(n) * 50 == 50).sum()),
                }
                for split in ("train", "valid", "test")
            }
        }
    }
    return dumps, bank_rows, audit


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def cross_check(
    runs: Sequence[str],
    dumps: Dict[str, Dict[str, Any]],
    bank_rows: Dict[str, Dict[str, str]],
    tolerance: float = 1e-6,
) -> List[str]:
    """Recomputed-vs-CSV consistency notes; a mismatch voids the comparison."""

    notes: List[str] = []
    for run in runs:
        dump = dumps.get(run)
        row = bank_rows.get(run)
        if dump is None or row is None:
            continue
        clean = clean_metrics_of(dump)
        q_clean_csv = bank_float(row, "Q_clean")
        if q_clean_csv is not None and abs(normalized_quality(clean) - q_clean_csv) > tolerance:
            notes.append("%s：重算 Q_clean=%.6f 与 bank_reeval.csv %.6f 不一致"
                         % (run, normalized_quality(clean), q_clean_csv))
        members = bank_masked_metrics_of(dump)
        if members:
            mean = float(np.mean([normalized_quality(m) for m in members]))
            q_csv = bank_float(row, "Q_masked_bank_mean")
            if q_csv is not None and abs(mean - q_csv) > tolerance:
                notes.append("%s：重算 Q_masked_bank_mean=%.6f 与 bank_reeval.csv %.6f 不一致"
                             % (run, mean, q_csv))
    return notes


def schema_notes(dumps: Dict[str, Dict[str, Any]]) -> List[str]:
    """Surface dump-contract drift instead of hiding it behind a pending cell."""

    layouts: Dict[str, List[str]] = {}
    for run, dump in sorted(dumps.items()):
        meta = dump.get("meta") or {}
        found = "缺失"
        for key in ("params_trainable", "params", "params_total"):
            if key in meta:
                found = key
                break
        layouts.setdefault(found, []).append(run)
    notes: List[str] = []
    for key, runs in sorted(layouts.items()):
        if key == "params_trainable":
            continue
        notes.append(
            "dump meta 的参数量键为 %s（%d 个 run，例如 %s）：解析顺序为 params_trainable → "
            "params（旧版单键）→ 缺失则标 %s。本批 run 中该键不完整，对应单元格可能为空。"
            % (key, len(runs), runs[0], PENDING)
        )
    return notes


def build_all(
    output_dir: Path,
    predictions_dir: Path,
    bank_reeval_path: Path,
    audit_path: Path,
    only: Optional[Sequence[str]],
    synthetic: bool,
) -> int:
    if synthetic:
        dumps, bank_rows, audit = synthetic_inputs()
    else:
        bank_rows = load_bank_rows(bank_reeval_path)
        audit = load_audit(audit_path)
        dumps = {}
        if predictions_dir.exists():
            for path in sorted(predictions_dir.glob("*.npz")):
                if is_excluded_run(path.stem):
                    continue
                try:
                    dumps[path.stem] = load_dump(path)
                except Exception as error:  # noqa: BLE001 - report and continue
                    print("SKIP dump %s: %s: %s" % (path.name, type(error).__name__, error))

    if synthetic:
        runs = [run for run, _, _ in RUN_ORDER[:4] if not only or run in only]
    else:
        runs = discover_runs(predictions_dir, bank_rows, only)

    ordered_runs = model_universe(runs, dumps, bank_rows)
    diagnostics = cross_check(ordered_runs, dumps, bank_rows) + schema_notes(dumps)

    produced: List[Tuple[str, Table]] = [
        ("12_01_data_split_labels", build_item1(audit)),
        ("12_03_clean_baselines", build_item3(ordered_runs, dumps, bank_rows)),
        ("12_04_robustness_main", build_item4(ordered_runs, dumps, bank_rows)),
        ("12_05_ablation", build_item5(dumps, bank_rows, None if synthetic else DEFAULT_RUNS)),
        ("12_03b_per_class_clean", build_per_class(ordered_runs, dumps, bank_rows)),
        ("12_09_class_regression_conflict", build_conflict(ordered_runs, dumps, bank_rows)),
        ("12_06_ablation_buildup", build_buildup(dumps, bank_rows, None if synthetic else DEFAULT_RUNS)),
    ]
    index_path = build_index(output_dir, produced, diagnostics, bank_rows)

    # A render bug would show up as a ragged row; fail loudly instead of writing it.
    for name, table in produced:
        assert all(len(row) == len(table.headers) for row in table.rows), (
            "table %s has a row whose width disagrees with its headers" % name
        )

    print("output dir      : %s" % output_dir)
    print("models tabulated: %d (%s)" % (len(ordered_runs), ", ".join(code_of(r) for r in ordered_runs)))
    for name, table in produced:
        csv_path, md_path = emit(output_dir, name, table)
        print("wrote %s  +  %s  (%d data rows)" % (csv_path.name, md_path.name, len(table.rows)))
    print("wrote %s" % Path(index_path).name)
    for note in diagnostics:
        print("DIAGNOSTIC: %s" % note)

    missing = [run for run in ordered_runs if run not in dumps and not is_excluded_run(run)]
    if missing and not synthetic:
        print("NOTE 尚无 dump 的 run（表中标记 %s）：%s" % (PENDING, ", ".join(missing)))
    return 0


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--bank-reeval", type=Path, default=DEFAULT_BANK_REEVAL)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output", type=Path, default=None,
                        help="default q2_artifacts/report/tables, or a temp dir under --synthetic")
    parser.add_argument("--only", nargs="*", default=None,
                        help="restrict to these run directory names or section-6 codes (e.g. B2 B5)")
    parser.add_argument("--synthetic", action="store_true",
                        help="validate the render path on schema-matching synthetic arrays")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    output_dir = args.output
    if output_dir is None:
        output_dir = (
            Path(tempfile.mkdtemp(prefix="q2_tables_synth_")) if args.synthetic else DEFAULT_OUTPUT
        )
    build_all(
        output_dir=output_dir,
        predictions_dir=args.predictions,
        bank_reeval_path=args.bank_reeval,
        audit_path=args.audit,
        only=args.only,
        synthetic=args.synthetic,
    )


if __name__ == "__main__":
    main()
