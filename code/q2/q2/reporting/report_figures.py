"""Plan section 12, items 1 and 10: the report figures.

Section-12 items are centred on the **main model MTP-P-RMF** (plan section 0,
section 6 row ``M``).  The main model's checkpoint now exists
(``q2_artifacts/runs/mtp_prmf_seed1111/best.pt``, run complete), so the module
resolves it and every item-10 figure renders the real prediction dump once that
dump is present, keeping the explicit "尚未产出" slot only as the fallback
rather than quietly substituting a baseline as if it were the headline.
Baselines appear only as clearly labelled comparison panels, and the
one non-main two-panel figure is named ``..._reference_...`` and titled as a
reference so it can never be mistaken for the main-model result.

Comparability caveat surfaced in the emitted figures
---------------------------------------------------
B4 (``prmf_iid_seed1111``) stored masked score was measured on a *different*
validation mask (IID fixed-rate 0.5) than the other eight runs (block mask,
seed 9191), so it is not comparable; under the common bank criterion
``Q_select_bank`` B4 sits **above** B5.  Every panel here uses the clean pass,
so the figures themselves are comparable across models; the grid footnote still
states the caveat, quoting the numbers straight from ``bank_reeval.csv``.

Section-12 items 6-9 (missing-modality combination, missing rate, missing
location, segment count) come from the controlled-bank CSV that
``python -m q2.evaluate_controlled`` writes.  That CSV does not exist yet either,
so those four figures reserve the same explicit "尚未产出" placeholder and keep
their panel structure; no controlled number is ever invented, and a scenario
missing from the CSV leaves a gap in the axis rather than a zero bar.  Each
figure carries the four absolute metrics **and** the drop from the clean pass
(``rate_00``), with the plan's sign convention (``ΔMAE`` is ``missing - clean``,
the other three are ``clean - missing``), so a positive Δ always reads as worse.

Inputs (frozen contracts, opened read-only)
-------------------------------------------``q2_artifacts/predictions/<run>.npz``   per-sample clean + bank passes
``q2_artifacts/bank_reeval.csv``         comparable bank criterion per checkpoint
``audit_results/data_audit.json``        per-split class counts, length stats
``E题数据/.../aligned_50.pkl``           exact per-split content lengths (opt.)

Run::

    python -m q2.report_figures
    python -m q2.report_figures --synthetic-check     # no dumps needed
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter

from q2.core.metrics import CLASS_NAMES, confusion_counts, task_metrics
from q2.reporting.report_style import (
    AXIS,
    FIGURE_DPI,
    GRID,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    LINE_WIDTH,
    MARKER_SIZE,
    PAGE_PLANE,
    PLACEHOLDER_TEXT,
    SURFACE,
    SURFACE_GAP_WIDTH,
    apply_headroom,
    categorical_color,
    configure_matplotlib,
    curve_labels,
    draw_placeholder,
    figure_note,
    grouped_bars,
    label_columns,
    save_figure,
    sequential_cmap,
    style_axes,
)


# --------------------------------------------------------------------------
# frozen vocabulary
# --------------------------------------------------------------------------

#: Chinese class names for the three plan-section-1 classes, keyed by the
#: English names that ``q2.core.metrics.CLASS_NAMES`` fixes, so the two cannot drift.
CLASS_NAMES_ZH: Dict[str, str] = {
    "Negative": "负向",
    "Neutral": "中性",
    "Positive": "正向",
}
CLASS_ORDER_ZH: Tuple[str, ...] = tuple(CLASS_NAMES_ZH[name] for name in CLASS_NAMES)

SPLIT_ORDER: Tuple[Tuple[str, str], ...] = (
    ("train", "训练集"),
    ("valid", "验证集"),
    ("test", "测试集"),
)
SPLIT_ZH: Dict[str, str] = dict(SPLIT_ORDER)

#: Plan section 6 rows, in the order the plan lists them.  ``code`` is the
#: display name the paper uses; ``label`` is the Chinese description.
RUN_TABLE: Tuple[Tuple[str, str, str], ...] = (
    ("b0_text_seed1111", "B0-T", "仅文本 BiGRU"),
    ("b0_audio_seed1111", "B0-A", "仅音频 BiGRU"),
    ("b0_vision_seed1111", "B0-V", "仅视觉 BiGRU"),
    ("b1_concat_seed1111", "B1", "拼接-BiGRU（完整）"),
    ("b2_concat_mask_seed1111", "B2", "拼接-BiGRU + 分块掩码"),
    ("b3_late_fusion_seed1111", "B3", "晚期融合-Avg + 分块掩码"),
    ("prmf_iid_seed1111", "B4", "P-RMF-IID"),
    ("prmf_block_seed1111", "B5", "P-RMF-Block（强基线）"),
    ("cmad_student_seed1111", "B6", "CMAD-Local（适配）"),
)

MAIN_CODE = "M"
MAIN_LABEL = "MTP-P-RMF（主模型）"
#: Run-directory prefixes that identify a trained main model once it exists.
MAIN_RUN_PREFIXES: Tuple[str, ...] = ("mtp_prmf", "prmf_mtp")
MAIN_RUN_MISSING_NOTE = "主模型 MTP-P-RMF 已训练完成，缺的是预测转储而非 checkpoint"

B4_RUN = "prmf_iid_seed1111"
B5_RUN = "prmf_block_seed1111"

DATA_PICKLE = Path("E题数据/附件2-数据集特征文件/aligned_50.pkl")

#: Default ``--output`` of the controlled-missing evaluation
#: (``python -m q2.evaluate_controlled``).  The controlled bank is a frozen
#: artifact of the locked model, so section-12 items 6-9 render an explicit
#: placeholder until it exists - never a substituted baseline run.
CONTROLLED_CSV = Path("q2_artifacts/report/controlled_scenarios.csv")

#: Plan section 8 fixes 0% as the clean point of the rate sweep ("缺失率为 0 的
#: 场景就是 clean 点"), so ``rate_00`` doubles as the baseline every drop is
#: measured against.
CONTROLLED_CLEAN_SCENARIO = "rate_00"

#: Columns written by ``q2.evaluate_controlled``.  Its ``csv.DictWriter`` keys the
#: header on the first row: ``scenario`` + the four ``q2.core.metrics.task_metrics``
#: keys + the three observed rates, in that order.  The metric half is pinned
#: against ``task_metrics`` by ``test_report_figures_controlled.py`` so the two
#: cannot drift apart silently.
CONTROLLED_SCENARIO_COLUMN = "scenario"
CONTROLLED_METRIC_COLUMNS: Tuple[str, ...] = ("accuracy", "macro_f1", "mae", "pearson")
CONTROLLED_RATE_COLUMNS: Tuple[str, ...] = (
    "text_observed_rate",
    "audio_observed_rate",
    "vision_observed_rate",
)
CONTROLLED_COLUMNS: Tuple[str, ...] = (
    (CONTROLLED_SCENARIO_COLUMN,) + CONTROLLED_METRIC_COLUMNS + CONTROLLED_RATE_COLUMNS
)

#: Shown in every placeholder panel of items 6-9 while the CSV is absent.
CONTROLLED_MISSING_NOTE = "控制实验 CSV 尚未产出"

#: Plan section 8 delta definitions, as ``Δ = sign * (完整 - 缺失)``.  Only MAE
#: flips: a worse model raises MAE but lowers Accuracy, Macro-F1 and Pearson,
#: so flipping MAE keeps "positive Δ = worse" true for all four.
DELTA_SIGN: Dict[str, float] = {
    "accuracy": 1.0,
    "macro_f1": 1.0,
    "mae": -1.0,
    "pearson": 1.0,
}

#: The four metrics every controlled figure carries: ``(key, panel name, Δ name)``.
METRIC_PANELS: Tuple[Tuple[str, str, str], ...] = (
    ("accuracy", "Accuracy", "ΔAcc"),
    ("macro_f1", "Macro-F1", "ΔF1"),
    ("mae", "MAE", "ΔMAE"),
    ("pearson", "Pearson r", "Δr"),
)

#: Plan section 8 row 1 (modality type): the seven non-empty combinations, in the
#: ``q2.core.masking.ALL_NONEMPTY_SUBSETS`` order, with the paper's letter codes.
MODALITY_COMBOS: Tuple[Tuple[str, str], ...] = (
    ("modalities_text", "T"),
    ("modalities_audio", "A"),
    ("modalities_vision", "V"),
    ("modalities_text_audio", "TA"),
    ("modalities_text_vision", "TV"),
    ("modalities_audio_vision", "AV"),
    ("modalities_text_audio_vision", "TAV"),
)

#: Plan section 8 rows 2-4, in the order ``controlled_scenarios`` emits them.
#: ``rate_00`` stays on the axis: it is the clean point, not a masked scenario.
RATE_SCENARIOS: Tuple[Tuple[str, str], ...] = tuple(
    ("rate_%02d" % percent, "%d%%" % percent) for percent in (0, 10, 20, 30, 40, 50, 60, 70)
)
LOCATION_SCENARIOS: Tuple[Tuple[str, str], ...] = (
    ("location_early", "前部"),
    ("location_middle", "中部"),
    ("location_late", "后部"),
)
SEGMENT_SCENARIOS: Tuple[Tuple[str, str], ...] = (
    ("segments_1", "K=1"),
    ("segments_2", "K=2"),
    ("segments_3", "K=3"),
    ("segments_5", "K=5"),
)

#: Plan section 8 row 5 (synchrony).  It is in the CSV but section 12 lists no
#: figure for it, so the four items here ignore it and merely report it as
#: "present but not drawn" instead of dropping it silently.
EXTRA_SCENARIOS: Tuple[str, ...] = ("sync", "async")


@dataclass(frozen=True)
class ControlledItem:
    """One section-12 controlled figure: which scenarios, and how they are drawn.

    ``mode`` picks the chart family: ``bars`` for a categorical axis (modality
    combination, missing location) and ``curves`` for a numeric one (missing
    rate, number of segments).
    """

    item: str
    stem: str
    title: str
    xlabel: str
    mode: str
    scenarios: Tuple[Tuple[str, str], ...]

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(name for name, _ in self.scenarios)

    @property
    def labels(self) -> Tuple[str, ...]:
        return tuple(label for _, label in self.scenarios)

    @property
    def x_values(self) -> np.ndarray:
        """Categorical slots for ``bars``; the numeric condition for ``curves``."""

        if self.mode != "curves":
            return np.arange(len(self.scenarios), dtype=float)
        return np.asarray(
            [float(label.split("=")[-1].rstrip("%")) for label in self.labels], dtype=float
        )


#: Plan section 12 items 6-9, in the plan's own order.
CONTROLLED_ITEMS: Tuple[ControlledItem, ...] = (
    ControlledItem(
        item="6",
        stem="fig06_modality_combinations",
        title="图 6　缺失模态组合对比（单区间、随机位置、缺失率 30%）",
        xlabel="缺失模态组合",
        mode="bars",
        scenarios=MODALITY_COMBOS,
    ),
    ControlledItem(
        item="7",
        stem="fig07_missing_rate_curves",
        title="图 7　指标随缺失率变化（TAV 同步、单区间、随机位置）",
        xlabel="缺失率",
        mode="curves",
        scenarios=RATE_SCENARIOS,
    ),
    ControlledItem(
        item="8",
        stem="fig08_location_comparison",
        title="图 8　缺失位置对比（前/中/后，TAV 同步、单区间、缺失率 30%）",
        xlabel="缺失位置",
        mode="bars",
        scenarios=LOCATION_SCENARIOS,
    ),
    ControlledItem(
        item="9",
        stem="fig09_segment_curves",
        title="图 9　连续程度影响（K=1/2/3/5，TAV 同步、总缺失率 30%）",
        xlabel="缺失区间数 K（K 越小单段越长）",
        mode="curves",
        scenarios=SEGMENT_SCENARIOS,
    ),
)


def controlled_item(item: str) -> ControlledItem:
    """The items-6..9 spec for a ``--figures`` id."""

    for spec in CONTROLLED_ITEMS:
        if spec.item == item:
            return spec
    raise KeyError("未知控制实验图编号：%s" % item)


def declared_scenario_names() -> Tuple[str, ...]:
    """Every scenario name these figures know about, in ``controlled_scenarios`` order.

    Ordering matters only for the synthetic self-check; the contract test pins
    this tuple against ``q2.core.masking.controlled_scenarios()``.
    """

    names: List[str] = []
    for spec in CONTROLLED_ITEMS:
        names.extend(spec.names)
    names.extend(EXTRA_SCENARIOS)
    return tuple(names)


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------


@dataclass
class PredictionView:
    """One checkpoint's validation pass, ready to plot."""

    run: str
    code: str
    label: str
    probabilities: np.ndarray
    regression_prediction: np.ndarray
    classification_label: np.ndarray
    regression_label: np.ndarray
    content_len: Optional[np.ndarray] = None
    meta: Dict[str, object] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.regression_label))


def load_dump(path: Path):
    """Read one ``.npz`` dump; never raise on a partial or newer file."""

    try:
        with np.load(path, allow_pickle=False) as archive:
            payload = {key: archive[key] for key in archive.files}
    except Exception as error:  # noqa: BLE001 - a dump may still be mid-write
        return None, "读取失败：%s" % error
    required = (
        "probabilities",
        "regression_prediction",
        "classification_label",
        "regression_label",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        return None, "缺少字段：%s" % ", ".join(missing)
    return payload, None


def dump_meta(payload) -> Dict[str, object]:
    raw = payload.get("meta")
    if raw is None:
        return {}
    try:
        return json.loads(str(raw))
    except Exception:  # noqa: BLE001
        return {}


def view_from_payload(payload, run: str, code: str, label: str) -> PredictionView:
    return PredictionView(
        run=run,
        code=code,
        label=label,
        probabilities=np.asarray(payload["probabilities"], dtype=np.float64),
        regression_prediction=np.asarray(payload["regression_prediction"], dtype=np.float64).reshape(-1),
        classification_label=np.asarray(payload["classification_label"], dtype=np.int64).reshape(-1),
        regression_label=np.asarray(payload["regression_label"], dtype=np.float64).reshape(-1),
        content_len=(
            np.asarray(payload["content_len"], dtype=np.int64).reshape(-1)
            if "content_len" in payload
            else None
        ),
        meta=dump_meta(payload),
    )


def collect_views(predictions_dir: Path, specs: Sequence[Tuple[str, str, str]]):
    """Load every spec that has a readable dump.  Returns (views, statuses)."""

    views: List[PredictionView] = []
    statuses: List[Tuple[str, str, Optional[str]]] = []
    for run, code, label in specs:
        path = Path(predictions_dir) / ("%s.npz" % run)
        if not path.exists():
            statuses.append((code, run, "预测转储缺失"))
            continue
        payload, reason = load_dump(path)
        if payload is None:
            statuses.append((code, run, reason))
            continue
        views.append(view_from_payload(payload, run, code, label))
        statuses.append((code, run, None))
    return views, statuses


def resolve_main_run(predictions_dir: Path, runs_dir: Path, override: Optional[str] = None) -> Optional[str]:
    """The main model's run directory, once it exists; ``None`` while it does not."""

    if override:
        return override
    names = set()
    names.update(path.stem for path in Path(predictions_dir).glob("*.npz"))
    names.update(path.parent.name for path in Path(runs_dir).glob("*/best.pt"))
    for prefix in MAIN_RUN_PREFIXES:
        hits = sorted(name for name in names if name.startswith(prefix))
        if hits:
            return hits[0]
    return None


def load_bank_reeval(path: Path) -> Dict[str, Dict[str, str]]:
    rows: Dict[str, Dict[str, str]] = {}
    if not Path(path).exists():
        return rows
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            run = str(row.get("run", "")).strip()
            if run and run not in rows:
                rows[run] = row
    return rows


def load_json(path: Path) -> Optional[dict]:
    if not Path(path).exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:  # noqa: BLE001
        return None


def row_float(row: Optional[Dict[str, str]], key: str) -> float:
    if not row:
        return float("nan")
    raw = str(row.get(key, "")).strip()
    if not raw:
        return float("nan")
    try:
        return float(raw)
    except ValueError:
        return float("nan")


def bank_criterion(row: Optional[Dict[str, str]]) -> float:
    """The comparable column: Q_select_bank, falling back to Q_clean."""

    value = row_float(row, "Q_select_bank")
    if math.isfinite(value):
        return value
    return row_float(row, "Q_clean")


def content_lengths_from_pickle(path: Path) -> Dict[str, np.ndarray]:
    """Exact per-split content lengths, using the canonical mask definition."""

    import pickle

    from q2.core.data import content_mask_from_bert

    with Path(path).open("rb") as handle:
        raw = pickle.load(handle)
    lengths: Dict[str, np.ndarray] = {}
    for split in ("train", "valid", "test"):
        text_bert = np.asarray(raw[split]["text_bert"])
        lengths[split] = content_mask_from_bert(text_bert).sum(axis=1).astype(np.int64)
    return lengths


# --------------------------------------------------------------------------
# controlled-experiment CSV (plan section 8, consumed by items 6-9)
# --------------------------------------------------------------------------


@dataclass
class ControlledRow:
    """One scenario row of the ``evaluate_controlled`` CSV."""

    scenario: str
    metrics: Dict[str, float] = field(default_factory=dict)
    observed_rate: Dict[str, float] = field(default_factory=dict)


@dataclass
class ControlledData:
    """Every scenario row that could be read, keyed by scenario name."""

    rows: Dict[str, ControlledRow] = field(default_factory=dict)
    source: str = ""

    def metric(self, scenario: str, key: str) -> float:
        """A scenario metric, or NaN when the row or the cell is absent."""

        row = self.rows.get(scenario)
        return float("nan") if row is None else row.metrics.get(key, float("nan"))

    def clean(self, key: str) -> float:
        return self.metric(CONTROLLED_CLEAN_SCENARIO, key)


def load_controlled_metrics(path: Path):
    """Read the controlled CSV.  Returns ``(ControlledData, None)`` or ``(None, reason)``.

    Never raises and never guesses: a missing, truncated or foreign file has to
    degrade to the explicit placeholder panel, because a fabricated controlled
    curve would be indistinguishable from a measured one once it is in the paper.
    """

    path = Path(path)
    if not path.exists():
        return None, "文件不存在：%s" % path
    try:
        # ``evaluate_controlled`` writes utf-8-sig, like the report tables do.
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            header = tuple(reader.fieldnames or ())
            if CONTROLLED_SCENARIO_COLUMN not in header:
                return None, "缺少场景列 %s（表头：%s）" % (
                    CONTROLLED_SCENARIO_COLUMN,
                    ", ".join(header) or "空",
                )
            missing = [key for key in CONTROLLED_METRIC_COLUMNS if key not in header]
            if missing:
                return None, "缺少指标列：%s" % ", ".join(missing)
            rows: Dict[str, ControlledRow] = {}
            for raw in reader:
                name = str(raw.get(CONTROLLED_SCENARIO_COLUMN, "")).strip()
                if not name:
                    continue
                rows[name] = ControlledRow(
                    scenario=name,
                    metrics={key: row_float(raw, key) for key in CONTROLLED_METRIC_COLUMNS},
                    observed_rate={key: row_float(raw, key) for key in CONTROLLED_RATE_COLUMNS},
                )
    except Exception as error:  # noqa: BLE001 - a half-written CSV must not abort the run
        return None, "读取失败：%s" % error
    if not rows:
        return None, "文件中没有场景行"
    return ControlledData(rows=rows, source=str(path)), None


def write_controlled_csv(path: Path, rows: Sequence[Dict[str, object]]) -> Path:
    """Write rows in the exact ``evaluate_controlled`` layout (utf-8-sig + BOM).

    Only the synthetic self-check and the tests use this; the real CSV comes
    from the evaluation script.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(CONTROLLED_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


# --------------------------------------------------------------------------
# item 1 - class distribution and content-length statistics
# --------------------------------------------------------------------------


@dataclass
class Item01Data:
    counts: Dict[str, List[int]] = field(default_factory=dict)
    counts_source: str = ""
    lengths: Dict[str, np.ndarray] = field(default_factory=dict)
    lengths_source: str = ""


def collect_item01(
    audit_path: Path,
    data_path: Optional[Path],
    views: Sequence[PredictionView],
) -> Item01Data:
    audit = load_json(audit_path)
    counts: Dict[str, List[int]] = {}
    counts_source = ""
    if audit:
        aligned = (audit.get("attachment2") or {}).get("aligned") or {}
        for split, _ in SPLIT_ORDER:
            raw = (aligned.get(split) or {}).get("classification_counts")
            if raw:
                counts[split] = [int(raw.get(str(index), 0)) for index in range(len(CLASS_NAMES))]
        if counts:
            counts_source = str(audit_path)
    if not counts:
        for view in views:
            if len(view) and view.run:
                counts = {"valid": [int((view.classification_label == index).sum()) for index in range(len(CLASS_NAMES))]}
                counts_source = "预测转储 classification_label（仅验证集）"
                break

    lengths: Dict[str, np.ndarray] = {}
    lengths_source = ""
    if data_path is not None and Path(data_path).exists():
        try:
            lengths = content_lengths_from_pickle(Path(data_path))
            lengths_source = "%s（正文内容长度，与数据审计口径一致）" % Path(data_path).name
        except Exception as error:  # noqa: BLE001
            lengths_source = "读取 %s 失败：%s" % (Path(data_path).name, error)
    if not lengths:
        for view in views:
            if view.content_len is not None and len(view.content_len):
                lengths = {"valid": np.asarray(view.content_len)}
                lengths_source = (
                    "预测转储 content_len（仅验证集）；训练/测试集分布需 --data 传入 aligned_50.pkl"
                )
                break
    return Item01Data(
        counts=counts,
        counts_source=counts_source,
        lengths=lengths,
        lengths_source=lengths_source,
    )


def _axes_width_inches(fig_width, left, right, ratios, wspace, index) -> float:
    """Rendered width of one gridspec column, for physical bar-gap sizing."""

    usable = fig_width * (right - left)
    ncols = len(ratios)
    average = usable / (ncols + wspace * (ncols - 1))
    total = usable - wspace * average * (ncols - 1)
    return total * ratios[index] / float(sum(ratios))


def figure_item01(outdir: Path, data: Item01Data) -> List[Path]:
    """Plan section 12 item 1: label distribution and effective-length statistics."""

    fig_width, fig_height = 8.2, 3.7
    left, right, top, bottom, wspace = 0.075, 0.855, 0.86, 0.175, 0.32
    ratios = [1.0, 1.45]
    fig = plt.figure(figsize=(fig_width, fig_height))
    grid = fig.add_gridspec(1, 2, width_ratios=ratios, wspace=wspace)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    ax_counts = fig.add_subplot(grid[0, 0])
    ax_length = fig.add_subplot(grid[0, 1])

    # (a) per-split class counts ------------------------------------------
    splits = [split for split, _ in SPLIT_ORDER if split in data.counts]
    positions = list(range(len(splits)))
    series = [[data.counts[split][index] for split in splits] for index in range(len(CLASS_NAMES))]
    colors = [categorical_color(index) for index in range(len(CLASS_NAMES))]
    panel_a_inches = _axes_width_inches(fig_width, left, right, ratios, wspace, 0)
    handles = grouped_bars(
        ax_counts,
        positions,
        series,
        colors,
        axes_width_inches=panel_a_inches,
        labels=CLASS_ORDER_ZH,
    )
    ax_counts.set_xticks(positions)
    ax_counts.set_xticklabels([SPLIT_ZH[split] for split in splits])
    ax_counts.set_ylabel("样本数")
    ax_counts.set_title("(a) 各划分的类别样本数", loc="left", color=INK)
    ax_counts.set_ylim(bottom=0)
    label_columns(ax_counts, handles, series)
    style_axes(ax_counts, grid_axis="y")
    legend_a = ax_counts.legend(loc="upper right", title="类别", title_fontsize=9.0)
    legend_a.get_title().set_color(INK_SECONDARY)
    for text in legend_a.get_texts():
        text.set_color(INK_SECONDARY)

    # (b) content-length ECDF per split ----------------------------------
    panel_entries = []
    for index, (split, _) in enumerate(SPLIT_ORDER):
        values = data.lengths.get(split)
        if values is None or len(values) == 0:
            continue
        ordered = np.sort(np.asarray(values, dtype=float))
        cumulative = np.arange(1, ordered.size + 1) / float(ordered.size)
        # Offset past the class slots that panel (a) occupies: the same three
        # hues must not mean "class" in one panel and "split" in the other.
        color = categorical_color(index + len(CLASS_NAMES))
        ax_length.plot(
            ordered,
            cumulative,
            color=color,
            linewidth=LINE_WIDTH,
            drawstyle="steps-post",
            solid_capstyle="round",
            label=SPLIT_ZH[split],
            zorder=3,
        )
        median = float(np.median(ordered))
        anchor_y = float(cumulative[np.searchsorted(ordered, median, side="left")])
        panel_entries.append((median, min(anchor_y, 0.9), SPLIT_ZH[split], color))

    ax_length.set_xlim(0, 50)
    ax_length.set_ylim(0, 1.0)
    ax_length.set_xticks(range(0, 51, 10))
    ax_length.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_length.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_length.set_xlabel("正文有效长度（有效位置数）")
    ax_length.set_ylabel("累积比例")
    ax_length.set_title("(b) 正文有效长度分布（ECDF）", loc="left", color=INK)
    style_axes(ax_length, grid_axis="y")
    if panel_entries:
        legend_b = ax_length.legend(loc="lower right", title="划分", title_fontsize=9.0)
        legend_b.get_title().set_color(INK_SECONDARY)
        for text in legend_b.get_texts():
            text.set_color(INK_SECONDARY)
        curve_labels(ax_length, panel_entries)

    if not panel_entries:
        draw_placeholder(
            ax_length,
            title="(b) 正文有效长度分布（ECDF）",
            detail=("缺少正文长度数据", "请以 --data 传入 aligned_50.pkl"),
        )

    fig.suptitle("图 1　数据划分、标签分布与有效长度统计", y=0.985, fontsize=12.5, color=INK)
    sources = []
    if data.counts_source:
        sources.append("类别计数：%s" % data.counts_source)
    if data.lengths_source:
        sources.append("正文长度：%s" % data.lengths_source)
    if sources:
        figure_note(fig, "；".join(sources))
    return save_figure(fig, "fig01_label_length", outdir)


# --------------------------------------------------------------------------
# item 10 - confusion matrix + regression scatter
# --------------------------------------------------------------------------


def confusion_panel(ax, view: PredictionView, title: str, annotate_fontsize: float = 9.0):
    """Single-hue sequential heatmap; each cell prints count and row share."""

    # ``confusion_counts`` takes logits; argmax over probabilities is identical.
    matrix = confusion_counts(view.probabilities, view.classification_label)
    totals = matrix.sum(axis=1, keepdims=True)
    shares = np.divide(
        matrix.astype(float),
        totals,
        out=np.zeros(matrix.shape, dtype=float),
        where=totals > 0,
    )

    cmap = sequential_cmap()
    ax.imshow(shares, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest", zorder=0)

    # A 2px surface gap between the touching cells, drawn as marks not borders.
    for boundary in (0.5, 1.5):
        ax.axhline(boundary, color=SURFACE, linewidth=SURFACE_GAP_WIDTH, zorder=5)
        ax.axvline(boundary, color=SURFACE, linewidth=SURFACE_GAP_WIDTH, zorder=5)

    positions = np.arange(len(CLASS_NAMES))
    ax.set_xticks(positions)
    ax.set_yticks(positions)
    ax.set_xticklabels(CLASS_ORDER_ZH)
    ax.set_yticklabels(CLASS_ORDER_ZH)
    ax.tick_params(which="major", length=0.0, colors=INK_SECONDARY)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            share = shares[row, column]
            text_color = "#ffffff" if share >= 0.55 else INK
            ax.text(
                column,
                row,
                "%d\n%.1f%%" % (matrix[row, column], share * 100.0),
                ha="center",
                va="center",
                color=text_color,
                fontsize=annotate_fontsize,
                linespacing=1.2,
                zorder=6,
            )

    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title, loc="left", color=INK, fontsize=10.0)
    return matrix, shares


def scatter_panel(ax, view: PredictionView, title: str):
    """Prediction-vs-truth scatter with the y=x reference and r/MAE annotated."""

    truth = np.asarray(view.regression_label, dtype=float)
    predicted = np.asarray(view.regression_prediction, dtype=float)

    limit = 3.25
    ax.plot([-3.0, 3.0], [-3.0, 3.0], color=AXIS, linewidth=1.2, zorder=1)
    ax.annotate(
        "y = x",
        xy=(0.865, 0.865),
        xycoords="axes fraction",
        xytext=(5, -13),
        textcoords="offset points",
        color=INK_MUTED,
        fontsize=8.5,
        zorder=6,
    )
    ax.scatter(
        truth,
        predicted,
        s=26.0,
        color=categorical_color(0),
        alpha=0.35,
        linewidths=0.0,
        zorder=3,
    )

    metrics = task_metrics(
        view.probabilities,
        predicted,
        view.classification_label,
        truth,
    )
    box = "Pearson r = %.3f\nMAE = %.3f\nN = %d" % (
        metrics["pearson"],
        metrics["mae"],
        len(truth),
    )
    ax.text(
        0.03,
        0.97,
        box,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=INK,
        fontsize=9.0,
        linespacing=1.35,
        zorder=6,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor=SURFACE,
            edgecolor=GRID,
            linewidth=0.8,
            alpha=0.92,
        ),
    )

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlabel("真实强度")
    ax.set_ylabel("预测强度")
    ax.set_title(title, loc="left", color=INK, fontsize=10.0)
    style_axes(ax, grid_axis="both")
    return metrics


def _run_note(view: Optional[PredictionView], reason: Optional[str]) -> str:
    if view is None:
        return "数据源：无；%s" % (reason or "预测转储缺失")
    parts = ["数据源：q2_artifacts/predictions/%s.npz" % view.run]
    epoch = view.meta.get("selected_epoch")
    params = view.meta.get("params_trainable", view.meta.get("params"))
    if isinstance(epoch, int) and epoch >= 0:
        parts.append("epoch %d" % epoch)
    if isinstance(params, int) and params > 0:
        parts.append("参数 %.1fM" % (params / 1e6))
    return "；".join(parts)


def figure_item10_pair(
    outdir: Path,
    stem: str,
    heading: str,
    view: Optional[PredictionView],
    reason: Optional[str],
    code: str,
    label: str,
    note: str,
    reference_warning: Optional[str] = None,
) -> List[Path]:
    """The two-panel confusion + scatter figure, real or reserved placeholder."""

    fig_width, fig_height = 8.4, 4.35
    # Two stacked footnotes need real estate under the x-axis labels.
    bottom = 0.205 if reference_warning else 0.165
    left, right, top, wspace = 0.075, 0.965, 0.83, 0.34
    ratios = [1.0, 1.15]
    fig = plt.figure(figsize=(fig_width, fig_height))
    grid = fig.add_gridspec(1, 2, width_ratios=ratios, wspace=wspace)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    ax_confusion = fig.add_subplot(grid[0, 0])
    ax_scatter = fig.add_subplot(grid[0, 1])

    if view is None:
        details = [MAIN_RUN_MISSING_NOTE]
        if reason:
            details.append(reason)
        for ax, panel in ((ax_confusion, "(a) 分类混淆矩阵"), (ax_scatter, "(b) 回归预测-真实散点图")):
            draw_placeholder(
                ax,
                title=panel,
                detail=tuple(details),
                note="本图为主模型预测转储不可用时的占位图；转储可用后重新生成本图即可",
            )
        fig.suptitle(heading, y=0.975, fontsize=12.5, color=INK)
        figure_note(fig, note)
        return save_figure(fig, stem, outdir)

    size = len(view)
    matrix, _ = confusion_panel(
        ax_confusion,
        view,
        "(a) 分类混淆矩阵（%s，N=%d）" % (SPLIT_ZH["valid"], size),
    )
    scatter_panel(ax_scatter, view, "(b) 回归预测-真实散点图")

    image = ax_confusion.images[0]
    colorbar = fig.colorbar(image, ax=ax_confusion, fraction=0.045, pad=0.045)
    colorbar.set_label("行归一化比例（各类召回）", color=INK_SECONDARY, fontsize=9.0)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    colorbar.ax.tick_params(colors=INK_MUTED, labelsize=8.5, length=3.0, width=0.8)
    colorbar.outline.set_visible(False)

    fig.suptitle(heading, y=0.975, fontsize=12.5, color=INK)
    if reference_warning:
        figure_note(fig, reference_warning, y=0.088, fontsize=8.5)
        figure_note(fig, note, y=0.022, fontsize=8.5)
    else:
        figure_note(fig, note, y=0.015)
    del matrix
    return save_figure(fig, stem, outdir)


def b4_comparability_note(bank_rows: Dict[str, Dict[str, str]]) -> Optional[str]:
    """Quote the B4/B5 mask mismatch straight from ``bank_reeval.csv``."""

    b4, b5 = bank_rows.get(B4_RUN), bank_rows.get(B5_RUN)
    stored = row_float(b4, "stored_selection_quality")
    b4_bank = bank_criterion(b4)
    b5_bank = bank_criterion(b5)
    if not (math.isfinite(b4_bank) and math.isfinite(b5_bank)):
        return None
    return (
        "可比较性提示：B4 的存储掩码分数 %.4f 与其余运行所用缺失掩码不同，不可直接比较；"
        "按共同掩码库准则 Q_select_bank，B4=%.4f 高于 B5=%.4f。本图均为完整输入（clean），不受该差异影响。"
        % (stored, b4_bank, b5_bank)
    )


def figure_item10_grid(
    outdir: Path,
    entries: Sequence[Tuple[str, str, Optional[PredictionView], Optional[str]]],
    note: str,
    ncols: int = 5,
) -> List[Path]:
    """One confusion-matrix panel per model, main model first, so the paper can choose."""

    total = len(entries)
    nrows = int(math.ceil(total / float(ncols)))
    fig_width = 2.8 * ncols
    fig_height = 3.05 * nrows
    fig = plt.figure(figsize=(fig_width, fig_height))
    axes = []
    for index, (code, label, view, reason) in enumerate(entries):
        ax = fig.add_subplot(nrows, ncols, index + 1)
        axes.append(ax)
        title = "%s　%s" % (code, label)
        if view is None:
            if code == MAIN_CODE:
                detail = (MAIN_RUN_MISSING_NOTE, reason or "")
            else:
                detail = (reason or "预测转储缺失",)
            draw_placeholder(ax, title=title, detail=tuple(line for line in detail if line))
        else:
            confusion_panel(
                ax,
                view,
                title,
                annotate_fontsize=8.0,
            )

    # Bottom band holds the x-axis labels plus the two-line footnote.
    fig.subplots_adjust(left=0.032, right=0.925, top=0.90, bottom=0.145, wspace=0.26, hspace=0.34)
    colorbar_axis = fig.add_axes([0.945, 0.20, 0.010, 0.58])
    colorbar = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap=sequential_cmap()),
        cax=colorbar_axis,
    )
    colorbar.set_label("行归一化比例（各类召回）", color=INK_SECONDARY, fontsize=9.0)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    colorbar.ax.tick_params(colors=INK_MUTED, labelsize=8.5, length=3.0, width=0.8)
    colorbar.outline.set_visible(False)

    fig.suptitle(
        "图 10(b)　各模型在验证集上的分类混淆矩阵（完整输入，主模型居首）",
        y=0.975,
        fontsize=13.0,
        color=INK,
    )
    figure_note(fig, note, y=0.022, fontsize=8.0)
    return save_figure(fig, "fig10_confusion_grid", outdir)


# --------------------------------------------------------------------------
# items 6-9 - controlled missing-mechanism figures
# --------------------------------------------------------------------------


#: Panel letters for the four absolute-metric panels, then the delta panel.
PANEL_LETTERS: Tuple[str, ...] = ("a", "b", "c", "d")
DELTA_PANEL_LETTER = "e"

#: Items whose scenarios repeat another item's setting under a different name:
#: ``modalities_text_audio_vision`` and ``rate_30`` are both TAV, 30%, one block,
#: random location.  The mask seed is derived from the scenario name, so the two
#: rows are *not* bit-identical and must not be merged or cross-substituted.
SAME_SETTING_ITEMS: Tuple[str, ...] = ("6", "7")


@dataclass
class ControlledSeries:
    """One controlled figure as plotted values: absolute and drop-from-clean.

    A scenario missing from the CSV stays ``NaN`` so the axis keeps its full
    extent: an absent row has to leave a visible hole plus a footnote, never a
    zero bar that would read as "this condition costs nothing".
    """

    item: ControlledItem
    x: np.ndarray
    absolute: Dict[str, List[float]] = field(default_factory=dict)
    delta: Dict[str, List[float]] = field(default_factory=dict)
    clean: Dict[str, float] = field(default_factory=dict)
    present: Tuple[str, ...] = ()
    absent: Tuple[str, ...] = ()

    @property
    def has_clean(self) -> bool:
        """True only when all four clean baselines are finite."""

        return bool(self.clean) and all(math.isfinite(value) for value in self.clean.values())


def build_controlled_series(item: ControlledItem, data: ControlledData) -> Optional[ControlledSeries]:
    """Extract one item's rows; ``None`` when not one of its scenarios exists."""

    names = item.names
    if not any(name in data.rows for name in names):
        return None
    clean = {key: data.clean(key) for key, _, _ in METRIC_PANELS}
    series = ControlledSeries(item=item, x=item.x_values, clean=clean)
    for key, _, _ in METRIC_PANELS:
        absolute = [data.metric(name, key) for name in names]
        series.absolute[key] = absolute
        series.delta[key] = [
            DELTA_SIGN[key] * (clean[key] - value)
            if math.isfinite(clean[key]) and math.isfinite(value)
            else float("nan")
            for value in absolute
        ]
    series.present = tuple(name for name in names if name in data.rows)
    series.absent = tuple(name for name in names if name not in data.rows)
    return series


def _bar_value_labels(ax, bars, values: Sequence[float], fontsize: float):
    """Direct labels on bar caps; an absent (NaN) bar is skipped, not zeroed."""

    for bar, value in zip(bars, values):
        if not math.isfinite(value):
            continue
        ax.annotate(
            "%.3f" % float(value),
            xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 2.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=fontsize,
            zorder=4,
        )
    return ax


def _finite_points(x: np.ndarray, values: Sequence[float]):
    """Finite ``(x, y)`` pairs only, so a gap stays a gap in the polyline."""

    y = np.asarray(values, dtype=float)
    finite = np.isfinite(y)
    return np.asarray(x, dtype=float)[finite], y[finite]


def _controlled_axis(ax, series: ControlledSeries, title: str, bottom_at_zero: bool):
    """Axis furniture shared by the absolute panels: ticks, grid, title, headroom.

    Called *after* the marks, so the automatic y-limits already contain the clean
    baseline line; otherwise a baseline above every bar would be drawn off-axes.
    """

    x = np.asarray(series.x, dtype=float)
    ax.set_xticks(x)
    ax.set_xticklabels(series.item.labels)
    if series.item.mode == "curves":
        padding = max(0.08 * float(x.max() - x.min()), 0.3)
        ax.set_xlim(float(x.min()) - padding, float(x.max()) + padding)
    if bottom_at_zero:
        ax.set_ylim(bottom=0.0)
    style_axes(ax, grid_axis="y")
    ax.set_title(title, loc="left", color=INK, fontsize=9.5)
    apply_headroom(ax, 0.18)
    return ax


def _set_delta_limits(ax, grouped: Sequence[Sequence[float]]) -> None:
    """Room for the zero line and the legend, over the finite deltas only."""

    finite = [value for values in grouped for value in values if math.isfinite(value)]
    if not finite:
        ax.set_ylim(0.0, 1.0)
        return
    low = min(min(finite), 0.0)
    high = max(max(finite), 0.0)
    span = max(high - low, 1e-6)
    ax.set_ylim(low - 0.12 * span, high + 0.26 * span)


def _controlled_delta_panel(ax, series: ControlledSeries, panel_width_inches: float):
    """Bottom panel: the four drops on one comparable scale, zero line marked."""

    spec = series.item
    colors = [categorical_color(index) for index in range(len(METRIC_PANELS))]
    grouped = [series.delta[key] for key, _, _ in METRIC_PANELS]
    if spec.mode == "bars":
        # No per-bar value labels here: seven groups times four series leaves
        # ~0.08in per bar at this width, far less than one "0.312" label.
        grouped_bars(
            ax,
            list(np.asarray(series.x, dtype=float)),
            grouped,
            colors,
            axes_width_inches=panel_width_inches,
            labels=[delta for _, _, delta in METRIC_PANELS],
        )
    else:
        for index, (key, _, delta) in enumerate(METRIC_PANELS):
            x_draw, y_draw = _finite_points(series.x, series.delta[key])
            ax.plot(
                x_draw,
                y_draw,
                color=colors[index],
                linewidth=LINE_WIDTH,
                marker="o",
                markersize=MARKER_SIZE,
                markeredgecolor=SURFACE,
                markeredgewidth=0.8,
                zorder=4,
                label=delta,
            )
    ax.axhline(0.0, color=AXIS, linewidth=1.2, zorder=2)
    ax.set_xticks(np.asarray(series.x, dtype=float))
    ax.set_xticklabels(spec.labels)
    ax.set_xlabel(spec.xlabel)
    if spec.mode == "curves":
        x = np.asarray(series.x, dtype=float)
        padding = max(0.08 * float(x.max() - x.min()), 0.3)
        ax.set_xlim(float(x.min()) - padding, float(x.max()) + padding)
    _set_delta_limits(ax, grouped)
    style_axes(ax, grid_axis="y")
    ax.set_ylabel("Δ（正值为性能下降）")
    ax.set_title(
        "(%s) 相对完整输入（%s）的下降量" % (DELTA_PANEL_LETTER, CONTROLLED_CLEAN_SCENARIO),
        loc="left",
        color=INK,
        fontsize=10.0,
    )
    legend = ax.legend(loc="best", ncol=len(METRIC_PANELS), fontsize=8.5)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    return ax


def controlled_note(
    spec: ControlledItem,
    series: Optional[ControlledSeries],
    source: str,
    surplus: Sequence[str] = (),
) -> str:
    """Footnote for one controlled figure: source, sign convention, caveats."""

    lines = []
    if series is None:
        lines.append("数据源：%s（尚未产出）" % (source or CONTROLLED_CSV))
    else:
        lines.append(
            "数据源：%s（%d/%d 个场景已产出）"
            % (source or CONTROLLED_CSV, len(series.present), len(series.item.names))
        )
    lines.append(
        "虚线为完整输入基准（%s）；ΔAcc/ΔF1/Δr = 完整 - 缺失，ΔMAE = 缺失 - 完整，正值一律表示性能下降。"
        % CONTROLLED_CLEAN_SCENARIO
    )
    if series is not None and series.absent:
        lines.append("CSV 缺少场景：%s（保留刻度，不以 0 补零）。" % "、".join(series.absent))
    if series is not None and not series.has_clean:
        lines.append("CSV 缺少完整输入基准行 %s，下降量面板以占位符呈现。" % CONTROLLED_CLEAN_SCENARIO)
    if surplus and spec.item == CONTROLLED_ITEMS[0].item:
        # Reported once, on the first controlled figure, instead of four times.
        lines.append("CSV 中另有未纳入本节各图的场景：%s。" % "、".join(surplus))
    if spec.item in SAME_SETTING_ITEMS:
        lines.append(
            "提示：掩码种子取自场景名，故参数相同而名称不同的场景（如 TAV@30% 与 rate_30）并不严格相等，本图不合并。"
        )
    return "\n".join(lines)


def figure_controlled_item(
    outdir: Path,
    item_id: str,
    data: Optional[ControlledData],
    note: str,
    reason: Optional[str] = None,
    synthetic: bool = False,
    stem: Optional[str] = None,
) -> List[Path]:
    """Plan section 12 items 6-9: absolute metrics plus the drop from clean input.

    Layout: four absolute panels (one per metric, clean baseline marked) over one
    wide delta panel, so the reader sees both the level and how far it fell.  The
    drop keeps the plan's sign convention, so a positive Δ always means worse.
    """

    spec = controlled_item(item_id)
    series = build_controlled_series(spec, data) if data is not None else None
    if synthetic:
        heading = spec.title + "（合成自检）"
    elif series is None:
        heading = spec.title + "（尚未产出）"
    else:
        heading = spec.title

    fig_width, fig_height = 10.2, 6.6
    left, right, top, bottom = 0.058, 0.985, 0.875, 0.155
    wspace, hspace = 0.30, 0.44
    ratios = [1.0, 1.0, 1.0, 1.0]
    fig = plt.figure(figsize=(fig_width, fig_height))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.08], hspace=hspace, wspace=wspace)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    absolute_axes = [fig.add_subplot(grid[0, index]) for index in range(len(METRIC_PANELS))]
    ax_delta = fig.add_subplot(grid[1, :])

    if series is None:
        # The panels are ~1.9in wide, so the command and the failure reason go on
        # the full-width footnote instead of overflowing their placeholder box.
        for index, (_, panel, _) in enumerate(METRIC_PANELS):
            draw_placeholder(
                absolute_axes[index],
                title="(%s) %s" % (PANEL_LETTERS[index], panel),
                detail=(CONTROLLED_MISSING_NOTE,),
            )
        draw_placeholder(
            ax_delta,
            title="(%s) 相对完整输入的下降量（Δ）" % DELTA_PANEL_LETTER,
            detail=("ΔAcc/ΔF1/Δr = 完整 - 缺失；ΔMAE = 缺失 - 完整",),
        )
        lines = [
            note,
            "生成方式：python -m q2.evaluate_controlled --data %s --normalizer %s "
            "--bert %s --checkpoint %s --output %s"
            % (
                DATA_PICKLE.as_posix(),
                "q2_artifacts/normalizer.npz",
                "q2_artifacts/bert-base-uncased",
                "q2_artifacts/runs/mtp_prmf_seed1111/best.pt",
                CONTROLLED_CSV.as_posix(),
            ),
        ]
        if reason:
            lines.append(reason)
        fig.suptitle(heading, y=0.978, fontsize=12.5, color=INK)
        figure_note(fig, "\n".join(lines), y=0.012, fontsize=8.0)
        return save_figure(fig, stem or spec.stem, outdir)

    panel_inches = _axes_width_inches(fig_width, left, right, ratios, wspace, 0)
    delta_inches = _axes_width_inches(fig_width, left, right, [float(len(METRIC_PANELS))], 0.0, 0)
    # Seven categorical groups in a ~1.9in panel leave ~0.27in per bar, so the
    # cap label shrinks rather than colliding with its neighbour's.
    cap_fontsize = 6.8 if len(spec.scenarios) >= 6 else 8.0

    for index, (key, panel, _) in enumerate(METRIC_PANELS):
        ax = absolute_axes[index]
        values = series.absolute[key]
        color = categorical_color(index)
        if spec.mode == "bars":
            handles = grouped_bars(
                ax,
                list(np.asarray(series.x, dtype=float)),
                [values],
                [color],
                axes_width_inches=panel_inches,
            )
            _bar_value_labels(ax, handles[0], values, cap_fontsize)
        else:
            x_draw, y_draw = _finite_points(series.x, values)
            ax.plot(
                x_draw,
                y_draw,
                color=color,
                linewidth=LINE_WIDTH,
                marker="o",
                markersize=MARKER_SIZE,
                markeredgecolor=SURFACE,
                markeredgewidth=0.8,
                zorder=4,
            )
        # The clean baseline is carried by the dashed line *and* by the panel
        # title: an in-axes legend would land on the cap labels, which the
        # legend's overlap search cannot see because they are annotations.
        baseline = ""
        if series.has_clean:
            baseline = "｜完整输入 %.3f" % series.clean[key]
            ax.axhline(
                series.clean[key],
                color=INK_MUTED,
                linewidth=1.2,
                linestyle=(0, (4.0, 2.5)),
                zorder=5,
            )
        _controlled_axis(
            ax,
            series,
            "(%s) %s%s" % (PANEL_LETTERS[index], panel, baseline),
            spec.mode == "bars",
        )

    if series.has_clean:
        _controlled_delta_panel(ax_delta, series, delta_inches)
    else:
        draw_placeholder(
            ax_delta,
            title="(%s) 相对完整输入的下降量（Δ）" % DELTA_PANEL_LETTER,
            detail=(
                "缺少完整输入基准行 %s" % CONTROLLED_CLEAN_SCENARIO,
                "没有基准就无法计算下降量，不以 0 代替",
            ),
        )

    fig.suptitle(heading, y=0.978, fontsize=12.5, color=INK)
    figure_note(fig, note, y=0.012, fontsize=8.0)
    return save_figure(fig, stem or spec.stem, outdir)


def figure_item06_modalities(
    outdir: Path,
    data: Optional[ControlledData],
    note: str,
    reason: Optional[str] = None,
    synthetic: bool = False,
) -> List[Path]:
    """Plan section 12 item 6: bar chart over the seven modality combinations."""

    return figure_controlled_item(outdir, "6", data, note, reason, synthetic)


def figure_item07_rate_curves(
    outdir: Path,
    data: Optional[ControlledData],
    note: str,
    reason: Optional[str] = None,
    synthetic: bool = False,
) -> List[Path]:
    """Plan section 12 item 7: curves over the 0%-50% missing-rate sweep."""

    return figure_controlled_item(outdir, "7", data, note, reason, synthetic)


def figure_item08_locations(
    outdir: Path,
    data: Optional[ControlledData],
    note: str,
    reason: Optional[str] = None,
    synthetic: bool = False,
) -> List[Path]:
    """Plan section 12 item 8: early / middle / late missing-position bars."""

    return figure_controlled_item(outdir, "8", data, note, reason, synthetic)


def figure_item09_segments(
    outdir: Path,
    data: Optional[ControlledData],
    note: str,
    reason: Optional[str] = None,
    synthetic: bool = False,
) -> List[Path]:
    """Plan section 12 item 9: curves over the segment count K = 1, 2, 3, 5."""

    return figure_controlled_item(outdir, "9", data, note, reason, synthetic)


# --------------------------------------------------------------------------
# synthetic self-check
# --------------------------------------------------------------------------


def _synthetic_severity(name: str) -> float:
    """A monotone stand-in severity for the synthetic self-check (never measured)."""

    if name == CONTROLLED_CLEAN_SCENARIO:
        return 0.0
    if name.startswith("rate_"):
        return 0.004 * float(name.split("_")[1])
    if name.startswith("modalities_"):
        return 0.02 * (len(name.split("_")) - 2)
    if name.startswith("location_"):
        return {"location_early": 0.05, "location_middle": 0.03, "location_late": 0.07}[name]
    if name.startswith("segments_"):
        return {"segments_1": 0.02, "segments_2": 0.03, "segments_3": 0.04, "segments_5": 0.06}[name]
    return 0.05


def synthetic_controlled_rows(seed: int = 20260925) -> List[Dict[str, object]]:
    """Schema-accurate rows for the ``evaluate_controlled`` CSV (self-check only).

    Nothing here is a measurement: the numbers exist so the items-6..9 plotting
    path can be exercised without a locked checkpoint, and they reach a figure
    only through ``run_synthetic_check``, whose headings say 合成自检.
    """

    rng = np.random.RandomState(seed)
    clean = {"accuracy": 0.620, "macro_f1": 0.580, "mae": 0.950, "pearson": 0.410}
    rows: List[Dict[str, object]] = []
    for name in declared_scenario_names():
        severity = _synthetic_severity(name)
        rows.append(
            {
                "scenario": name,
                "accuracy": clean["accuracy"] - severity + rng.normal(0.0, 0.004),
                "macro_f1": clean["macro_f1"] - 1.1 * severity + rng.normal(0.0, 0.004),
                "mae": clean["mae"] + 0.9 * severity + rng.normal(0.0, 0.004),
                "pearson": clean["pearson"] - 1.3 * severity + rng.normal(0.0, 0.004),
                "text_observed_rate": 0.75,
                "audio_observed_rate": 0.78,
                "vision_observed_rate": 0.80,
            }
        )
    return rows


def synthetic_controlled_data(directory: Optional[Path] = None, seed: int = 20260925) -> ControlledData:
    """The synthetic rows, round-tripped through the real writer *and* reader."""

    if directory is None:
        import tempfile

        directory = Path(tempfile.mkdtemp(prefix="gmcm_controlled_synthetic_"))
    path = write_controlled_csv(
        Path(directory) / "synthetic_controlled_scenarios.csv", synthetic_controlled_rows(seed)
    )
    data, reason = load_controlled_metrics(path)
    if data is None:
        raise RuntimeError("合成控制实验 CSV 无法回读：%s" % reason)
    return data


def synthetic_payload(seed: int = 20260925, size: int = 240) -> Dict[str, np.ndarray]:
    """Arrays matching the dump schema, for validating the no-dump path."""

    rng = np.random.RandomState(seed)
    labels = rng.randint(0, len(CLASS_NAMES), size=size).astype(np.int64)
    regression_label = np.clip(rng.normal(0.4, 1.4, size=size), -3.0, 3.0).astype(np.float32)
    logits = rng.normal(0.0, 1.0, size=(size, len(CLASS_NAMES)))
    logits[np.arange(size), labels] += rng.normal(2.0, 1.0, size=size)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    regression_prediction = np.clip(
        regression_label + rng.normal(0.0, 0.9, size=size), -3.0, 3.0
    ).astype(np.float32)
    return {
        "probabilities": probabilities.astype(np.float32),
        "regression_prediction": regression_prediction,
        "classification_label": labels,
        "regression_label": regression_label,
        "content_len": np.clip(rng.normal(21, 9, size=size), 1, 48).astype(np.int64),
        "meta": np.asarray(json.dumps({"run": "synthetic", "selected_epoch": 7, "params": 1234567})),
    }


def run_synthetic_check(outdir: Path) -> List[Path]:
    """Exercise every figure with schema-accurate synthetic arrays.

    The items-6..9 figures are driven by a synthetic controlled CSV written and
    read back in the real layout, plus one forced placeholder pass of item 6.
    """

    written: List[Path] = []
    payload = synthetic_payload()
    view = view_from_payload(payload, "synthetic_run", "M", MAIN_LABEL)

    lengths = {
        "train": np.clip(np.random.RandomState(1).normal(21, 9, 900), 1, 48).astype(np.int64),
        "valid": np.asarray(payload["content_len"]),
        "test": np.clip(np.random.RandomState(2).normal(21, 9, 400), 1, 48).astype(np.int64),
    }
    data = Item01Data(
        counts={split: [120, 90, 150] for split, _ in SPLIT_ORDER},
        counts_source="synthetic",
        lengths=lengths,
        lengths_source="synthetic",
    )
    written += figure_item01(outdir, data)
    written += figure_item10_pair(
        outdir,
        "synthetic_item10_main",
        "图 10(a)　主模型 %s（合成自检）" % MAIN_LABEL,
        view,
        None,
        MAIN_CODE,
        MAIN_LABEL,
        "合成自检：数组结构与预测转储 schema 一致，非真实结果",
    )
    written += figure_item10_pair(
        outdir,
        "synthetic_item10_placeholder",
        "图 10(a)　主模型 %s（合成自检：缺席路径）" % MAIN_LABEL,
        None,
        "合成自检强制缺席",
        MAIN_CODE,
        MAIN_LABEL,
        "合成自检：验证主模型缺席时的占位渲染",
    )
    written += figure_item10_grid(
        outdir,
        [
            (MAIN_CODE, MAIN_LABEL, None, "合成自检强制缺席"),
            ("B0-T", "仅文本 BiGRU", view, None),
            ("B0-A", "仅音频 BiGRU", None, "合成自检强制缺席"),
        ],
        "合成自检：混淆矩阵网格",
    )

    controlled = synthetic_controlled_data(Path(outdir))
    for spec in CONTROLLED_ITEMS:
        written += figure_controlled_item(
            outdir,
            spec.item,
            controlled,
            controlled_note(spec, build_controlled_series(spec, controlled), controlled.source),
            synthetic=True,
            stem="synthetic_%s" % spec.stem,
        )
    # The absent-CSV path needs exercising too, so the items-6..9 placeholder
    # branch is covered by the self-check and not only by the tests.
    written += figure_controlled_item(
        outdir,
        "6",
        None,
        "合成自检：验证控制实验 CSV 缺席时的占位渲染",
        reason="合成自检强制缺席",
        synthetic=True,
        stem="synthetic_fig06_modality_combinations_placeholder",
    )
    return written


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------


#: ``--figures`` ids that predate the controlled experiments (plan section 12
#: items 1 and 10).  The controlled ids are the items-6..9 numbers.
BASE_FIGURE_IDS: Tuple[str, ...] = ("1", "10main", "10reference", "10grid")

#: ``--figures`` id -> the thin wrapper that renders that controlled figure.
CONTROLLED_RENDERERS: Dict[str, object] = {
    "6": figure_item06_modalities,
    "7": figure_item07_rate_curves,
    "8": figure_item08_locations,
    "9": figure_item09_segments,
}


def figure_ids() -> Tuple[str, ...]:
    """Every accepted ``--figures`` id, the pre-existing ones first."""

    return BASE_FIGURE_IDS + tuple(spec.item for spec in CONTROLLED_ITEMS)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("q2_artifacts/predictions"))
    parser.add_argument("--runs", type=Path, default=Path("q2_artifacts/runs"))
    parser.add_argument("--bank-reeval", type=Path, default=Path("q2_artifacts/bank_reeval.csv"))
    parser.add_argument("--audit", type=Path, default=Path("audit_results/data_audit.json"))
    parser.add_argument("--data", type=Path, default=DATA_PICKLE, help="aligned_50.pkl for per-split lengths")
    parser.add_argument("--no-data", action="store_true", help="never open the PKL")
    parser.add_argument("--outdir", type=Path, default=Path("q2_artifacts/report/figures"))
    parser.add_argument("--main-run", default=None, help="run directory of the trained main model")
    parser.add_argument(
        "--controlled",
        type=Path,
        default=CONTROLLED_CSV,
        help="evaluate_controlled 输出的控制实验 CSV（第 12 节第 6~9 条）",
    )
    parser.add_argument(
        "--figures",
        nargs="*",
        default=list(figure_ids()),
        choices=list(figure_ids()),
    )
    parser.add_argument(
        "--grid-only-available",
        action="store_true",
        help="drop placeholder panels from the confusion grid",
    )
    parser.add_argument(
        "--synthetic-check",
        action="store_true",
        help="validate on synthetic arrays matching the dump schema instead of the dumps",
    )
    return parser.parse_args()


def main() -> int:
    args = arguments()
    style = configure_matplotlib()
    print("字体：%s%s" % (style["font"] or "未找到中文字体", "（已启用回退）" if style["fallback_engaged"] else ""))
    print("字体栈：%s" % ", ".join(style["font_stack"]))

    if args.synthetic_check:
        import tempfile

        outdir = Path(tempfile.mkdtemp(prefix="gmcm_report_synthetic_"))
        written = run_synthetic_check(outdir)
        print("合成自检输出目录：%s" % outdir)
        for path in written:
            print("  %s" % path)
        print("写图 %d 个文件（合成自检，非真实结果）" % len(written))
        return 0

    outdir = Path(args.outdir)
    data_path = None if args.no_data else args.data
    bank_rows = load_bank_reeval(args.bank_reeval)

    specs: List[Tuple[str, str, str]] = []
    main_run = resolve_main_run(args.predictions, args.runs, args.main_run)
    if main_run:
        specs.append((main_run, MAIN_CODE, MAIN_LABEL))
    specs.extend(RUN_TABLE)

    views, statuses = collect_views(args.predictions, specs)
    by_run = {view.run: view for view in views}
    print("可用预测转储：%d / %d" % (len(views), len(specs)))
    for code, run, reason in statuses:
        if reason:
            print("  尚未产出 %-4s %-34s %s" % (code, run, reason))

    written: List[Path] = []

    if "1" in args.figures:
        item01 = collect_item01(args.audit, data_path, views)
        if item01.counts or item01.lengths:
            written += figure_item01(outdir, item01)
        else:
            print("图 1：缺少类别计数与长度数据，跳过")

    main_view = by_run.get(main_run) if main_run else None
    main_reason = "未找到主模型预测转储（mtp_prmf*.npz）"
    if main_view is None:
        for code, run, reason in statuses:
            if code == MAIN_CODE and reason:
                main_reason = reason

    if "10main" in args.figures:
        written += figure_item10_pair(
            outdir,
            "fig10_main_confusion_scatter",
            "图 10(a)　主模型 %s：分类混淆矩阵与回归预测-真实散点图%s"
            % (MAIN_LABEL, "" if main_view is not None else "（尚未产出）"),
            main_view,
            main_reason,
            MAIN_CODE,
            MAIN_LABEL,
            _run_note(main_view, main_reason),
        )

    if "10reference" in args.figures:
        candidates = [
            view
            for view in views
            if view.code != MAIN_CODE
        ]
        if candidates:
            ranked = sorted(
                candidates,
                key=lambda item: bank_criterion(bank_rows.get(item.run)),
                reverse=True,
            )
            best = ranked[0]
            written += figure_item10_pair(
                outdir,
                "fig10_reference_confusion_scatter_%s" % best.run,
                "图 10(a-参考)　%s　%s（非主模型结果，此图仅作参考）" % (best.code, best.label),
                best,
                None,
                best.code,
                best.label,
                _run_note(best, None) + "；按 Q_select_bank 选取当前可用最优模型",
                reference_warning="参考图：非主模型结果；主模型 MTP-P-RMF 已训练完成，正式结果以 fig10_main_confusion_scatter 为准。",
            )
        else:
            print("图 10(a-参考)：无可用基线转储，跳过")

    if "10grid" in args.figures:
        entries: List[Tuple[str, str, Optional[PredictionView], Optional[str]]] = []
        main_reserved = False
        for run, code, label in specs:
            view = by_run.get(run)
            reason = next((reason for entry_code, entry_run, reason in statuses if entry_run == run), None)
            if code == MAIN_CODE:
                main_reserved = True
            if view is None and args.grid_only_available:
                continue
            entries.append((code, label, view, reason))
        # The main model keeps the leading slot even while its prediction dump is
        # pending, so the grid is never mistaken for a baseline-only comparison.
        if not main_reserved and not args.grid_only_available:
            entries.insert(0, (MAIN_CODE, MAIN_LABEL, None, main_reason))
        note = "数据源：q2_artifacts/predictions/*.npz（完整输入验证集，728 条）；各面板均为 clean 输入，模型之间可直接比较。"
        caveat = b4_comparability_note(bank_rows)
        if caveat:
            note = note + "\n" + caveat
        written += figure_item10_grid(outdir, entries, note)

    requested_controlled = [spec.item for spec in CONTROLLED_ITEMS if spec.item in args.figures]
    if requested_controlled:
        controlled_data, controlled_reason = load_controlled_metrics(args.controlled)
        if controlled_data is None:
            print(
                "控制实验 CSV 尚未产出：%s（%s）；第 6~9 条渲染占位面板"
                % (args.controlled, controlled_reason)
            )
        else:
            print(
                "控制实验 CSV：%s（%d 个场景）"
                % (controlled_data.source, len(controlled_data.rows))
            )
        surplus: Tuple[str, ...] = ()
        if controlled_data is not None:
            known = set(declared_scenario_names())
            surplus = tuple(sorted(name for name in controlled_data.rows if name not in known))
        for item_id in requested_controlled:
            spec = controlled_item(item_id)
            series = build_controlled_series(spec, controlled_data) if controlled_data else None
            source = controlled_data.source if controlled_data else str(args.controlled)
            written += CONTROLLED_RENDERERS[item_id](
                outdir,
                controlled_data,
                controlled_note(spec, series, source, surplus),
                reason=controlled_reason,
            )

    print("输出目录：%s" % outdir.resolve())
    for path in written:
        print("  %s" % path)
    print("写图 %d 个文件" % len(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
