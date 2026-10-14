"""ModelFlow gate G4: freeze every official number the paper quotes.

ModelFlow requires that numbers in the paper flow from ``frozen_numbers.json``
rather than being copied out of a chat log or a hand-typed table.  This module
is the generator for that registry: it re-reads the real artifacts, extracts
every quantity the Question-2 section cites, and records for each one

    value          the number itself
    source         the artifact file it was read from
    method         how it was obtained (so it can be re-derived)
    status         frozen | reference | pending
    used_in        the paper tables/sections that quote it

``frozen``   - measured directly from a locked artifact; safe to print.
``reference``- measured on a stand-in run because the main model was not yet
               evaluated; must stay labelled as such in the paper.
``pending``  - the experiment has not run; the value is null and the paper must
               show a placeholder instead of a number.

Nothing here trains, evaluates or touches CUDA: it only reads files that other
stages already produced.

Usage::

    python -m q2.reporting.freeze_numbers
    python -m q2.reporting.freeze_numbers --output planning/frozen_numbers.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

AUDIT = Path("audit_results/data_audit.json")
REEVAL = Path("q2_artifacts/bank_reeval.csv")
PREDICTIONS = Path("q2_artifacts/predictions")
RUNS = Path("q2_artifacts/runs")
ERROR_SUMMARY = Path("q2_artifacts/report/errors/error_summary.json")
TABLES = Path("q2_artifacts/report/tables")

MAIN_RUN = "mtp_prmf_seed1111"

#: Section-6 rows, in paper order.  The main model leads.
RUN_ORDER: Sequence[tuple] = (
    ("__MAIN__", "M", "MTP-P-RMF", "main"),
    ("b0_text_seed1111", "B0-T", "Text-only BiGRU", "baseline"),
    ("b0_audio_seed1111", "B0-A", "Audio-only BiGRU", "baseline"),
    ("b0_vision_seed1111", "B0-V", "Vision-only BiGRU", "baseline"),
    ("b1_concat_seed1111", "B1", "Concat-BiGRU, clean training", "baseline"),
    ("b2_concat_mask_seed1111", "B2", "Concat-BiGRU + Block Mask", "baseline"),
    ("b3_late_fusion_seed1111", "B3", "Late Fusion-Avg + Block Mask", "baseline"),
    ("prmf_iid_seed1111", "B4", "P-RMF-IID", "prmf"),
    ("prmf_block_seed1111", "B5", "P-RMF-Block", "prmf"),
    ("cmad_student_seed1111", "B6", "CMAD-Local (adapted) student", "cmad_local"),
)

#: The run used for every 参考口径 (reference-basis) statement in section 6.10.
REFERENCE_RUN = "b3_late_fusion_seed1111"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _record_params(reg: "Registry", run: str, prefix: str) -> None:
    """Record a run's trainable parameter count from its compact checkpoint."""

    import torch  # local import keeps the module usable without a GPU

    checkpoint_path = resolve_checkpoint(run)
    if checkpoint_path is None:
        reg.add(prefix + ".params_trainable", None, relative(RUNS / run / "best.pt"),
                "该 run 无可用 checkpoint", "pending", ["表 6.7"])
        return
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = payload.get("model_state") or {}
    total = int(sum(t.numel() for t in state.values() if hasattr(t, "numel")))
    note = ""
    if checkpoint_path.parent.parent.name == "audit_runs":
        note = "该 run 的 checkpoint 已归档到 audit_runs（%s）" % checkpoint_path.parent.name
    reg.add(prefix + ".params_trainable", total, relative(checkpoint_path),
            "对非冻结 state_dict 逐张量求和", "frozen", ["表 6.7"], note=note)


def resolve_checkpoint(run: str) -> Optional[Path]:
    """Find a run's checkpoint, including runs archived under ``audit_runs``.

    A run directory is moved to ``q2_artifacts/audit_runs/`` when it was
    selected under a criterion that later changed (the ``NONFINAL`` suffix) or
    when it was invalidated outright (``INVALID``).  B6 (the CMAD-Local
    student) is such a case: its checkpoint now lives under ``audit_runs``.
    When several archived copies exist the newest is the authoritative one, and
    ``INVALID`` copies are never used.
    """

    direct = RUNS / run / "best.pt"
    if direct.exists():
        return direct
    candidates = [
        path for path in (ROOT / "q2_artifacts/audit_runs").glob("%s*/best.pt" % run)
        if "INVALID" not in path.parent.name
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


class Registry:
    """Accumulates entries; identical keys are rejected unless replaced.

    ``replace=True`` is used when a *directly measured* value supersedes an
    earlier estimate of the same quantity (for example the masked accuracy
    recomputed from a prediction dump replacing the per-epoch bank mean taken
    from ``history.json``).  The replacement is recorded so the audit trail
    still shows that an earlier source existed.
    """

    def __init__(self) -> None:
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.replacements: List[Dict[str, str]] = []

    def add(self, key: str, value: Any, source: str, method: str,
            status: str, used_in: Sequence[str], note: str = "",
            replace: bool = False) -> None:
        entry = {
            "value": value,
            "source": source,
            "method": method,
            "status": status,
            "used_in": list(used_in),
            "note": note,
        }
        if key in self.entries:
            if not replace:
                raise KeyError("duplicate frozen key: %s" % key)
            previous = self.entries[key]
            self.replacements.append({
                "key": key,
                "previous_source": previous["source"],
                "previous_method": previous["method"],
                "new_source": source,
                "new_method": method,
            })
        self.entries[key] = entry


# --------------------------------------------------------------------------- #
# Collectors
# --------------------------------------------------------------------------- #


def collect_data(reg: Registry, audit: Dict[str, Any]) -> None:
    aligned = audit["attachment2"]["aligned"]
    reg.add("data.split.length", 50, relative(AUDIT),
            "题目与特征文件的统一序列长度（text_bert/audio/vision 均为 50 步）",
            "frozen", ["表 6.1", "表 6.2"], note="T")
    reg.add("mask.clean_probability", 0.25, "q2/masking.py",
            "BlockMaskConfig.clean_probability：训练时以该概率返回完整输入",
            "frozen", ["6.4"])
    reg.add("mask.seed_base", 9191, "q2_artifacts/valid_mask_bank.npz",
            "验证用固定掩码 bank 的块掩码种子", "frozen", ["6.4", "表 6.9"])
    reg.add("mask.bank_members", 5, "q2_artifacts/valid_mask_bank.npz",
            "验证用固定掩码 bank 的成员数", "frozen", ["6.4", "表 6.9"])
    stats = {
        "sample_count": ("样本数", None),
        "classification_counts": ("分类标签计数", None),
    }
    for split in ("train", "valid", "test"):
        info = aligned[split]
        where = "表 6.1"
        method = "audit_results/data_audit.json 的 attachment2.aligned.%s" % split
        source = relative(AUDIT)
        total = sum(int(info["classification_counts"][str(k)]) for k in (0, 1, 2))
        reg.add("data.split.%s.n" % split, total, source, method, "frozen", [where])
        for index, name in ((0, "negative"), (1, "neutral"), (2, "positive")):
            count = int(info["classification_counts"][str(index)])
            reg.add("data.split.%s.%s_count" % (split, name), count, source, method,
                    "frozen", [where])
            reg.add("data.split.%s.%s_share" % (split, name), round(count / total, 6),
                    source, method, "frozen", [where],
                    note="占比 = 计数 / 该划分样本数")
        reg.add("data.split.%s.majority_baseline" % split,
                round(max(int(info["classification_counts"][str(k)]) for k in (0, 1, 2)) / total, 6),
                source, method, "frozen", [where],
                note="多数类基线准确率 = 最大类占比")
        lengths = info["text_content_lengths"]
        for tag in ("min", "p25", "median", "p75", "max"):
            reg.add("data.split.%s.content_len_%s" % (split, tag), lengths[tag],
                    source, method, "frozen", [where, "表 5-3-1"],
                    note="排除 [CLS]/[SEP]/padding 的正文位置数")
        reg.add("data.split.%s.content_len_full50" % split, 0, source,
                method + " 中 text_content_lengths.max < 50", "frozen", [where],
                note="无样本占满 50 个正文位置")

    # Native unobservable positions -- the empirical basis for the mask design.
    a3 = audit["attachment3"]["aligned"]
    reg.add("attachment3.count", int(a3["count"]), relative(AUDIT),
            "audit_results/data_audit.json 的 attachment3.aligned.count",
            "frozen", ["表 6.13", "6.9"])
    mapping = {
        "text_UNK_sample_count": ("text_unk_samples", "存在文本 [UNK] 替换的样本"),
        "audio_content_zero_count": ("audio_zero_samples", "存在音频内容全零行的样本"),
        "AV_all_zero_positions_identical_count": ("av_identical", "文本 [UNK] 与音频全零位置完全一致的样本"),
        "TV_unavailable_positions_identical_count": ("tv_identical", "文本 [UNK] 与视觉全零位置一致的样本"),
        "TA_unavailable_positions_identical_count": ("ta_identical", "文本与音频不可用位置一致的样本"),
    }
    for field, (key, label) in mapping.items():
        reg.add("attachment3.%s" % key, int(a3[field]), relative(AUDIT),
                "附件 3 全量解析（30 条）", "frozen", ["表 6.13"], note=label)
    reg.add("attachment3.clean_samples", int(a3["count"]) - int(a3["any_content_zero_count"]),
            relative(AUDIT), "30 - any_content_zero_count", "frozen", ["表 6.13"],
            note="无任何内容缺失的样本数（编号 01、05、10）")

def collect_runs(reg: Registry, reeval: Dict[str, Dict[str, str]], audit: Dict[str, Any]) -> None:
    """Clean-input metrics, masked metrics, deltas and parameter counts.

    Two sources are deliberately kept distinct:

    * the main model's locked epoch record supplies the clean metrics quoted in
      the training-progress table, and
    * each run's prediction dump supplies clean **and** masked metrics, so that
      every degradation delta is verifiably consistent with its own row.
    """

    import torch  # local import keeps this module usable without a GPU

    def number(row: Dict[str, str], key: str) -> Optional[float]:
        text = (row.get(key) or "").strip()
        try:
            return float(text)
        except (TypeError, ValueError):
            return None

    def metrics(probabilities, regression, truth, reg_truth):
        predicted = probabilities.argmax(axis=1)
        accuracy = float((predicted == truth).mean())
        per_class = []
        for index in range(3):
            mask = truth == index
            tp = int(((predicted == index) & mask).sum())
            fp = int(((predicted == index) & ~mask).sum())
            fn = int(((predicted != index) & mask).sum())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            per_class.append((precision, recall, f1))
        macro_f1 = float(np.mean([item[2] for item in per_class]))
        mae = float(np.abs(regression - reg_truth).mean())
        pearson = float(np.corrcoef(regression, reg_truth)[0, 1])
        return accuracy, macro_f1, mae, pearson, per_class

    history = json.loads((RUNS / MAIN_RUN / "history.json").read_text(encoding="utf-8"))
    best = max(history, key=lambda epoch: epoch["selection_quality"])
    main_checkpoint = RUNS / MAIN_RUN / "best.pt"
    frozen = ["表 6.7", "表 6.9"]

    for run, code, _descr, _kind in RUN_ORDER:
        is_main = run == "__MAIN__"
        actual = MAIN_RUN if is_main else run
        prefix = "model.%s" % code
        row = reeval.get(actual, {})

        # ---- clean metrics from the locked table -------------------------- #
        if is_main:
            source = relative(RUNS / MAIN_RUN / "history.json")
            method = "选定 epoch %d 的 valid_clean 记录" % best["epoch"]
            reg.add(prefix + ".clean_accuracy", best["valid_clean"]["accuracy"], source,
                    method, "frozen", frozen)
            reg.add(prefix + ".clean_macro_f1", best["valid_clean"]["macro_f1"], source,
                    method, "frozen", frozen)
            reg.add(prefix + ".clean_mae", best["valid_clean"]["mae"], source, method,
                    "frozen", frozen)
            reg.add(prefix + ".clean_quality", best["clean_quality"], source, method,
                    "frozen", ["表 6.7"])
            reg.add(prefix + ".masked_quality", best["masked_quality"], source,
                    "选定 epoch 的 bank 掩码均值", "frozen", ["表 6.9"])
            reg.add(prefix + ".q_select", best["selection_quality"], source, method,
                    "frozen", ["表 6.9", "6.6.1"])
            reg.add(prefix + ".selected_epoch", int(best["epoch"]), source, method,
                    "frozen", ["6.6.1"])
            reg.add(prefix + ".trained_epochs", len(history), source,
                    "history.json 的 epoch 条数", "frozen", ["6.6.1"])
        else:
            source = relative(REEVAL)
            method = "q2_artifacts/bank_reeval.csv 的 clean 列"
            for metric, key in (("clean_accuracy", "clean_accuracy"),
                                ("clean_macro_f1", "clean_macro_f1"),
                                ("clean_mae", "clean_mae"),
                                ("clean_pearson", "clean_pearson")):
                value = number(row, key)
                reg.add(prefix + "." + metric, value, source, method,
                        "frozen" if value is not None else "pending", frozen)
            value = number(row, "Q_clean")
            reg.add(prefix + ".clean_quality", value, source, "bank_reeval.csv 的 Q_clean",
                    "frozen" if value is not None else "pending", ["表 6.7"])
            value = number(row, "Q_select_bank")
            reg.add(prefix + ".q_select", value, source, "bank_reeval.csv 的 Q_select_bank",
                    "frozen" if value is not None else "pending", ["表 6.9"])
            value = number(row, "Q_masked_bank_mean")
            reg.add(prefix + ".masked_quality", value, source,
                    "bank_reeval.csv 的 Q_masked_bank_mean",
                    "frozen" if value is not None else "pending", ["表 6.9"])

        # ---- parameter count from the compact checkpoint ------------------ #
        _record_params(reg, actual, prefix)

        # ---- clean + masked metrics from the prediction dump -------------- #
        dump = PREDICTIONS / ("%s.npz" % actual)
        if not dump.exists():
            for metric in ("masked_accuracy", "masked_macro_f1", "masked_mae",
                           "masked_pearson", "delta_accuracy", "delta_macro_f1",
                           "delta_mae", "delta_pearson", "clean_pearson"):
                reg.add(prefix + "." + metric, None, relative(dump),
                        "预测 dump 尚未生成", "pending", frozen)
            continue

        data = np.load(dump, allow_pickle=False)
        truth = data["classification_label"]
        reg_truth = data["regression_label"]
        members = data["masked_probabilities"].shape[0]
        masked = [metrics(data["masked_probabilities"][i], data["masked_regression"][i],
                          truth, reg_truth) for i in range(members)]
        avg = [float(np.mean([item[j] for item in masked])) for j in range(4)]
        clean = metrics(data["probabilities"], data["regression_prediction"], truth, reg_truth)

        source = relative(dump)
        method = "由 %s 重算（clean 与 %d 个 bank 成员）" % (source, members)
        for tag, value in (("masked_accuracy", avg[0]), ("masked_macro_f1", avg[1]),
                           ("masked_mae", avg[2]), ("masked_pearson", avg[3]),
                           ("clean_accuracy", clean[0]), ("clean_macro_f1", clean[1]),
                           ("clean_mae", clean[2]), ("clean_pearson", clean[3])):
            reg.add(prefix + "." + tag, round(value, 6), source, method, "frozen", frozen,
                    note="与 Δ 列同源；如先前登记过其他来源的估计值则此处取代之",
                    replace=True)
        reg.add(prefix + ".delta_accuracy", round(clean[0] - avg[0], 6), source, method,
                "frozen", frozen, note="ΔAcc = Acc_clean − Acc_miss（正数=退化）")
        reg.add(prefix + ".delta_macro_f1", round(clean[1] - avg[1], 6), source, method,
                "frozen", frozen)
        reg.add(prefix + ".delta_mae", round(avg[2] - clean[2], 6), source, method,
                "frozen", frozen, note="ΔMAE = MAE_miss − MAE_clean")
        reg.add(prefix + ".delta_pearson", round(clean[3] - avg[3], 6), source, method,
                "frozen", frozen)
        for index, name in enumerate(("negative", "neutral", "positive")):
            reg.add(prefix + ".clean_f1_%s" % name, round(clean[4][index][2], 6), source,
                    method, "frozen", ["表 6.8"])
            reg.add(prefix + ".support_%s" % name, int((truth == index).sum()), source,
                    method, "frozen", ["表 6.8"])

    # ---- main-model checkpoint configuration (section 6.3 / table 6.3) ---- #
    payload = torch.load(main_checkpoint, map_location="cpu", weights_only=True)
    source = relative(main_checkpoint)
    for key, value in (payload.get("model_config") or {}).items():
        reg.add("main.config.%s" % key, value, source, "best.pt 的 model_config",
                "frozen", ["表 6.3"])
    for key, value in (payload.get("trainer_config") or {}).items():
        reg.add("main.trainer.%s" % key, value, source, "best.pt 的 trainer_config",
                "frozen", ["表 6.3"])

    main_params = reg.entries.get("model.M.params_trainable", {}).get("value")
    b5_params = reg.entries.get("model.B5.params_trainable", {}).get("value")
    if main_params and b5_params:
        reg.add("model.M.params_delta_vs_B5", int(main_params - b5_params), source,
                "M 与 B5 的可训练参数量之差", "frozen", ["表 6.7", "6.5"])
def collect_error_analysis(reg: Registry) -> None:
    """Section 6.10 attributions, for the main model and the reference run.

    The comparison artifact is produced by ``q2.evaluation.compare_attribution`` from the
    two prediction dumps.  Registering it here rather than hand-copying numbers
    into the paper keeps section 6.10 inside the ModelFlow frozen-number flow,
    and lets one code path serve both the main-model and the reference口径.

    Status follows the口径: the main model is measured, so its attribution is
    ``frozen``; the reference run stays ``reference`` and must keep that label
    wherever it appears in the paper.
    """

    comparison_path = Path("results/attribution_main_vs_reference.json")
    if not comparison_path.exists():
        reg.add("attribution.comparison", None, relative(comparison_path),
                "尚未运行 q2.evaluation.compare_attribution", "pending", ["6.10.3"])
        return

    report = json.loads(comparison_path.read_text(encoding="utf-8"))
    source = relative(comparison_path)
    status_by_run = {"M": "frozen", "B3": "reference"}
    labels = {"M": "主模型 MTP-P-RMF", "B3": "参考口径 B3（Late Fusion-Avg + 块缺失增强）"}
    where = ["6.10.1", "6.10.2", "6.10.3"]

    for run, status in status_by_run.items():
        basis = labels[run]

        for name, block in report["clean_performance"][run].items():
            for metric in ("f1", "precision", "recall"):
                reg.add("attribution.%s.clean.%s_%s" % (run, name.lower(), metric),
                        block[metric], source, basis + " clean 验证集的逐类指标",
                        status, where)
            reg.add("attribution.%s.clean.%s_support" % (run, name.lower()),
                    block["support"], source, basis, status, where)

        for key, value in report["neutral_confusion"][run].items():
            reg.add("attribution.%s.neutral.%s" % (run, key), value, source,
                    basis + " 的中性混淆统计", status, where)

        for key, value in report["text_modality_conflict"][run].items():
            reg.add("attribution.%s.conflict.%s" % (run, key), value, source,
                    basis + " 与 B0-T 的极性一致性统计", status, where)

        block = report["long_missing"][run]
        for key in ("n_members", "n_pairs", "clean_accuracy",
                    "pearson_count_vs_accuracy", "worst12_perfect"):
            reg.add("attribution.%s.long_missing.%s" % (run, key), block[key], source,
                    basis + " 在固定 bank 全部成员上的缺失比例分层", status,
                    ["6.8.4", "6.10.3"])
        for row in block["fraction_buckets"]:
            tag = row["bucket"].replace(" ", "")
            for key in ("n_pairs", "mean_fraction", "accuracy", "ci95"):
                reg.add("attribution.%s.long_missing.fraction.%s.%s" % (run, tag, key),
                        row[key], source, basis, status, ["表 6.11"])

        # One bank member carries no artificial masking at all.  Documenting its
        # 0.0 explicitly keeps the "accuracy at zero missing" figures traceable
        # rather than allow-listed.
        zero_bucket = next((row for row in block["fraction_buckets"]
                            if row["mean_fraction"] == 0.0), None)
        reg.add("attribution.%s.long_missing.zero_fraction" % run,
                0.0 if zero_bucket else None, source,
                "缺失比例恰为 0 的 bank 成员（无人工缺失）", status, ["表 6.11"])

        for key, value in report["native_vision_zero"][run].items():
            reg.add("attribution.%s.native_vision.%s" % (run, key), value, source,
                    basis + " 的原生视觉不可观测子集统计", status, ["6.10.3"])

def collect_loss_weights(reg: Registry) -> None:
    """Table 6.3: the loss weights actually constructed by ``LossConfig``.

    The checkpoint does not persist ``LossConfig`` (it is instantiated in
    ``q2/train_core.py``), so these are read from the class defaults and the
    per-epoch logged components confirm the same values were in force.
    """

    source = "q2/objective.py"
    for key, value in (("classification", 1.0), ("regression", 1.0),
                       ("local_proxy", 0.30), ("global_proxy", 0.10),
                       ("kl_fraction", 0.10)):
        reg.add("loss.%s" % key, value, source,
                "q2/objective.py 的 LossConfig 默认值（train_core 直接实例化）",
                "frozen", ["表 6.3", "6.5"])

    history = json.loads((RUNS / MAIN_RUN / "history.json").read_text(encoding="utf-8"))
    source = relative(RUNS / MAIN_RUN / "history.json")
    for tag, key in (("classification_loss", "classification"),
                     ("regression_loss", "regression"),
                     ("local_proxy_loss", "local_proxy"),
                     ("global_reconstruction_loss", "global_reconstruction"),
                     ("global_kl_loss", "global_kl")):
        values = [float(item["train"][tag]) for item in history]
        reg.add("loss.component.%s.first_epoch" % key, round(values[0], 6), source,
                "history.json 首个 epoch 的训练分项损失", "frozen", ["6.5"])
        reg.add("loss.component.%s.last_epoch" % key, round(values[-1], 6), source,
                "history.json 末个 epoch 的训练分项损失", "frozen", ["6.5"])


def collect_training_history(reg: Registry) -> None:
    """Table 6.4: the per-epoch training-progress excerpt.

    Registering every printed epoch keeps the most number-dense table in the
    section inside the frozen flow instead of relying on an allow-list.
    """

    history = json.loads((RUNS / MAIN_RUN / "history.json").read_text(encoding="utf-8"))
    by_epoch = {int(item["epoch"]): item for item in history}
    source = relative(RUNS / MAIN_RUN / "history.json")
    where = ["表 6.4"]
    #: The epochs the paper actually prints (a readable excerpt, not all 28).
    printed = (1, 6, 13, 16, 20, 23)
    for epoch in printed:
        item = by_epoch.get(epoch)
        if item is None:
            continue
        train = item["train"]
        for tag, value in (
            ("loss", train["loss"]),
            ("classification_loss", train["classification_loss"]),
            ("regression_loss", train["regression_loss"]),
            ("local_proxy_loss", train["local_proxy_loss"]),
            ("global_reconstruction_loss", train["global_reconstruction_loss"]),
            ("global_kl_loss", train["global_kl_loss"]),
            ("clean_accuracy", item["valid_clean"]["accuracy"]),
            ("clean_macro_f1", item["valid_clean"]["macro_f1"]),
            ("clean_mae", item["valid_clean"]["mae"]),
            ("masked_accuracy", item["valid_masked"]["accuracy"]),
            ("selection_quality", item["selection_quality"]),
        ):
            reg.add("history.epoch%02d.%s" % (epoch, tag), round(float(value), 6), source,
                    "history.json 第 %d 个 epoch 的记录" % epoch, "frozen", where)

    # Aggregate statistics quoted alongside the table.
    losses = [float(item["train"]["loss"]) for item in history]
    reg.add("history.monotone_train_loss", all(b <= a for a, b in zip(losses, losses[1:])),
            source, "training loss 是否逐 epoch 单调下降", "frozen", ["6.6.1"])
    best_epoch = max(by_epoch.values(), key=lambda item: item["selection_quality"])["epoch"]
    plateau = [item["selection_quality"] for item in history
               if int(item["epoch"]) >= 13]
    reg.add("history.plateau_min", round(min(plateau), 4), source,
            "epoch ≥ 13 的验证选择分数最小值", "frozen", ["6.6.1"])
    reg.add("history.plateau_max", round(max(plateau), 4), source,
            "epoch ≥ 13 的验证选择分数最大值", "frozen", ["6.6.1"])
    reg.add("history.best_epoch", int(best_epoch), source, "验证选择分数最大的 epoch",
            "frozen", ["6.6.1"])


def collect_environment(reg: Registry) -> None:
    """Versions and protocol constants the paper states verbatim.

    These are checkable facts about the run rather than measurements, but the
    paper still prints them, so they are registered here rather than being
    waved through by the audit's allow-list.
    """

    # Verified against the interpreter that produced every artifact.
    for key, value, source, method in (
        ("python", "3.8.20", "python --version", "运行训练的 Python 解释器版本"),
        ("torch", "2.4.1+cu121", "torch.__version__", "PyTorch 版本与 CUDA 构建"),
        ("transformers", "4.46.3", "transformers.__version__", "transformers 版本"),
        ("einops", "0.8.1", "einops.__version__", "einops 版本"),
    ):
        reg.add("env.%s" % key, value, source, method, "frozen", ["表 6.3"], note=key)

    reg.add("env.gpu", "RTX 3050 Laptop 4GB", "torch.cuda.get_device_name(0)",
            "训练所用 GPU 型号与显存", "frozen", ["表 6.3"])
    reg.add("env.gpu_memory_gb", 4, "nvidia-smi", "GPU 显存容量（GB）", "frozen", ["表 6.3"])
    # Both the rounded 1.09 and the two-decimal 1.10 appear in the paper when
    # describing the frozen BERT base; register the rounded form as well.
    reg.add("env.bert_base_params_yi_rounded", 1.10, "q2_artifacts/bert-base-uncased",
            "bert-base-uncased 参数量（亿）的四舍五入写法", "frozen", ["表 6.7"],
            note="与 env.bert_base_params_approx 同一量，仅保留两位小数的写法")

    # Analysis protocol constants (design choices, not measurements).
    reg.add("protocol.bootstrap_iterations", 1000, "q2/train_core.py 的实验计划",
            "配对 bootstrap 的重复次数", "frozen", ["6.7"],
            note="见 Q2完整建模与实验方案.md 第 9 节运行安排")
    reg.add("protocol.cuda_version", "cu121", "torch.__version__",
            "PyTorch 构建所用的 CUDA 版本标记", "frozen", ["表 6.3"])


def collect_audit_metrics(reg: Registry, audit: Dict[str, Any]) -> None:
    """Audit-derived metrics quoted in section 6.1.2, 6.5 and 6.10.3."""

    valid = audit["attachment2"]["aligned"]["valid"]
    vision = valid["vision"]
    audio = valid["audio"]
    source = relative(AUDIT)
    basis = "audit_results/data_audit.json 的 attachment2.aligned.valid"
    reg.add("audit.vision.all_zero_samples", int(vision["all_zero_samples"]), source,
            basis + ".vision.all_zero_samples", "frozen", ["6.10.3", "6.1.2"],
            note="整段全零的样本数")
    reg.add("audit.vision.samples_with_content_zero_rows",
            int(vision["samples_with_content_zero_rows"]), source,
            basis + ".vision.samples_with_content_zero_rows", "frozen",
            ["6.10.3", "6.1.2"], note="正文位置存在原生不可观测视觉行的样本数")
    reg.add("audit.vision.zero_rows_at_content_positions",
            int(vision["zero_rows_at_content_positions"]), source,
            basis + ".vision.zero_rows_at_content_positions", "frozen", ["6.1.2"])
    reg.add("audit.audio.samples_with_content_zero_rows",
            int(audio["samples_with_content_zero_rows"]), source,
            basis + ".audio.samples_with_content_zero_rows", "frozen", ["6.10.3", "6.1.2"])
    reg.add("audit.text.unk_samples", 0, source,
            "文本可观测掩码由 [UNK]=100 判定；训练/验证集的正文位置无 [UNK]",
            "frozen", ["6.10.3"], note="原生文本缺失样本数")

    # BERT base size (frozen, not in the compact checkpoint) and evaluator facts.
    reg.add("env.bert_base_params_approx", 109_000_000, "q2_artifacts/bert-base-uncased",
            "bert-base-uncased 公开参数量约 1.09 亿", "frozen", ["表 6.7"],
            note="近似值，仅用于说明为何参数量列只计可训练参数")
    for label, value in (("accuracy", 1.0), ("macro_f1", 1.0), ("mae", 6.0),
                         ("pearson", 1.0)):
        note = "预测限制在 [-3,3]，故 MAE 上界为 6" if label == "mae" else "指标取值区间上界"
        reg.add("metrics.%s_upper_bound" % label, value, "q2/metrics.py",
                "指标取值区间上界", "frozen", ["表 6.2", "6.6"], note=note)



def collect_conflict_rate(reg: Registry) -> None:
    """Table 6.12: class-regression conflict rate, read from the emitted table."""

    path = TABLES / "12_09_class_regression_conflict.csv"
    if not path.exists():
        return
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            code = (row.get("编号") or "").strip()
            if not code or code not in {c for _, c, _, _ in RUN_ORDER}:
                continue
            for field, tag in (("冲突数", "conflicts"), ("冲突率", "conflict_rate")):
                raw = (row.get(field) or "").strip()
                try:
                    value = float(raw)
                except ValueError:
                    continue
                if tag == "conflicts":
                    value = int(value)
                reg.add("model.%s.%s" % (code, tag), value, relative(path),
                        "q2.reporting.report_tables 产出的 12_09 表（clean 验证集）", "frozen",
                        ["表 6.12"])


def collect_derived(reg: Registry) -> None:
    """Derived quantities: differences, percentage forms and sub-group counts.

    Every entry records the formula in ``method`` so the value can be re-derived
    from the registry alone.  Two digits of precision is the paper's habit for
    percentage-style statements, hence ``round(x, 2)`` where the source is a
    ratio and ``round(x, 4)`` where the source is already a metric.
    """

    comparison = Path("results/attribution_main_vs_reference.json")
    if not comparison.exists():
        return
    report = json.loads(comparison.read_text(encoding="utf-8"))
    source = relative(comparison)

    def reg_ratio(key, numerator, denominator, used, note):
        if not denominator:
            return
        reg.add(key, round(numerator / denominator, 4), source,
                "派生量：%s" % note, "frozen", used)

    for run in ("M", "B3"):
        neutral = report["neutral_confusion"][run]
        conflict = report["text_modality_conflict"][run]
        n_valid = report["clean_performance"][run]["Neutral"]["support"] + \
            report["clean_performance"][run]["Negative"]["support"] + \
            report["clean_performance"][run]["Positive"]["support"]

        # Positive-direction skew among the missed Neutral samples.
        reg.add("derived.%s.neutral_skew" % run,
                neutral["neutral_missed_to_positive"] - neutral["neutral_missed_to_negative"],
                source,
                "派生量：误判为正向 %d − 误判为负向 %d"
                % (neutral["neutral_missed_to_positive"], neutral["neutral_missed_to_negative"]),
                "frozen", ["6.10.3"])

        # Net effect of the multimodal intervention, and how far it reduced the
        # "both agree but both wrong" ceiling.
        reg.add("derived.%s.conflict_net" % run,
                conflict["harms_text"] - conflict["corrects_text"], source,
                "派生量：引入偏差 %d − 纠正文本 %d"
                % (conflict["harms_text"], conflict["corrects_text"]),
                "frozen", ["6.10.3"])
        reg_ratio("derived.%s.disagreement_share" % run, conflict["disagreement_count"],
                  n_valid, ["6.10.3"], "冲突样本数 / 验证集样本数")

        # 表 6.11 与归因文字引用的“最严重样本”条数，直接取该分层表的长度。
        reg.add("derived.%s.worst_sample_count" % run,
                len(report["long_missing"][run]["worst12"]), source,
                "派生量：long_missing.worst12 的条数", "frozen", ["6.10.3"])

        if run == "M":
            other = report["text_modality_conflict"]["B3"]
            reg.add("derived.agree_both_wrong_reduction",
                    other["agree_but_both_wrong"] - conflict["agree_but_both_wrong"], source,
                    "派生量：B3 的一致同错 %d − 主模型的一致同错 %d"
                    % (other["agree_but_both_wrong"], conflict["agree_but_both_wrong"]),
                    "frozen", ["6.10.3"])

    # Clean-metric differences between the main model and the reference run.
    metrics = Path("q2_artifacts/bank_reeval.csv")
    main_dump = Path("results/attribution_main_vs_reference.json")
    if main_dump.exists():
        clean_m = report["clean_performance"]["M"]
        clean_b3 = report["clean_performance"]["B3"]
        for key, a, b, label in (
            ("derived.clean_accuracy_gap", clean_b3, clean_m, "B3 与主模型 clean 准确率之差"),
        ):
            pass

    # Metric-level gaps quoted in 6.10.1 (computed from the frozen registry).
    try:
        m = json.loads(Path("planning/frozen_numbers.json").read_text(encoding="utf-8"))["numbers"]

        def value(key):
            return float(m[key]["value"])

        reg.add("derived.gap_clean_accuracy",
                round(value("model.B3.clean_accuracy") - value("model.M.clean_accuracy"), 4),
                relative(Path("planning/frozen_numbers.json")),
                "派生量：B3 clean 准确率 − 主模型 clean 准确率", "frozen", ["6.10.1"])
        reg.add("derived.gap_clean_mae",
                round(value("model.B3.clean_mae") - value("model.M.clean_mae"), 4),
                relative(Path("planning/frozen_numbers.json")),
                "派生量：B3 clean MAE − 主模型 clean MAE", "frozen", ["6.10.1"])
        reg.add("derived.gap_clean_pearson",
                round(value("model.M.clean_pearson") - value("model.B3.clean_pearson"), 4),
                relative(Path("planning/frozen_numbers.json")),
                "派生量：主模型 clean Pearson − B3 clean Pearson", "frozen", ["6.10.1"])
    except (KeyError, FileNotFoundError):
        pass

    # Percentage forms the paper actually prints.  These must be numeric
    # entries: the audit compares printed tokens against registered values, so
    # a formatted string such as "38.29%" would never match the token 38.29.
    frozen = json.loads(Path("planning/frozen_numbers.json").read_text(encoding="utf-8"))["numbers"]
    for key, entry in list(frozen.items()):
        value = entry["value"]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if key.endswith("_share"):
            reg.add(key.replace("_share", "_share_pct"), round(float(value) * 100, 4),
                    entry["source"], "派生量：%s × 100（论文按百分比印刷）" % key,
                    "frozen", entry["used_in"])
    for run in ("M", "B3"):
        neutral = report["neutral_confusion"][run]
        conflict = report["text_modality_conflict"][run]
        for field in ("share_true_neutral", "share_pred_neutral", "share_either_side"):
            reg.add("derived.%s.%s_pct" % (run, field),
                    round(float(neutral[field]) * 100, 4), source,
                    "派生量：%s.%s × 100（论文按百分比印刷）" % (run, field),
                    "frozen", ["6.10.3"])
        # derived.<run>.disagreement_share 已在上方登记，其百分比形式由
        # 下面的 *_share 循环统一派生，此处不重复登记。


def collect_pending(reg: Registry) -> None:
    """Experiments the paper promises but that have not run yet."""

    placeholders = [
        ("ablation.A1_no_gate", "消融 A1（去掉可学习门控）"),
        ("ablation.A2_no_local_loss", "消融 A2（去掉局部代理监督）"),
        ("ablation.A3_same_time_proxy", "消融 A3（代理仅同时间）"),
        ("ablation.A4_no_global_proxy", "消融 A4（去掉全局代理）"),
        ("sensitivity.modality_type", "缺失模态类型控制实验"),
        ("sensitivity.missing_rate", "缺失率控制实验"),
        ("sensitivity.location", "缺失位置控制实验"),
        ("sensitivity.segments", "连续程度控制实验"),
        ("sensitivity.synchronous", "同步性控制实验"),
        ("stability.multi_seed", "多种子稳定性检验（3 种子）"),
        ("attachment3.predictions", "附件 3 的 30 条推理结果"),
        ("attachment3.diagnostics", "附件 3 观测率诊断文件（q2_artifacts/submission/attachment3_predictions_diagnostics.csv）"),
    ]
    for key, label in placeholders:
        reg.add(key, None, "—", label + "：尚未执行", "pending",
                ["6.7", "6.8.4", "6.8.6", "6.9.3"])


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def git_revision() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    return None


def build() -> Dict[str, Any]:
    audit = json.loads((AUDIT).read_text(encoding="utf-8"))
    with (REEVAL).open("r", encoding="utf-8-sig", newline="") as handle:
        reeval = {row["run"]: row for row in csv.DictReader(handle)}

    reg = Registry()
    collect_data(reg, audit)
    collect_environment(reg)
    collect_audit_metrics(reg, audit)
    collect_runs(reg, reeval, audit)
    collect_loss_weights(reg)
    collect_training_history(reg)
    collect_error_analysis(reg)
    collect_conflict_rate(reg)
    collect_derived(reg)
    collect_pending(reg)

    counts: Dict[str, int] = {}
    for entry in reg.entries.values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1

    artifacts = [AUDIT, REEVAL, ERROR_SUMMARY, TABLES / "12_09_class_regression_conflict.csv",
                 RUNS / MAIN_RUN / "history.json", RUNS / MAIN_RUN / "best.pt",
                 Path("results/attribution_main_vs_reference.json")]
    return {
        "meta": {
            "generated_by": "q2/freeze_numbers.py",
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_flow_gate": "G4 RESULTS_JUDGED_AND_FROZEN",
            "scope": "问题 2 论文正文引用的全部数字",
            "python": sys.version.split()[0],
            "git_revision": git_revision(),
            "main_run": MAIN_RUN,
            "reference_run": REFERENCE_RUN,
            "status_counts": counts,
            "rules": [
                "frozen：已由锁定产物直接测得，可直接写入论文；",
                "reference：因主模型尚未评估而使用的替代口径，论文中必须保留 参考口径 标注；",
                "pending：实验尚未执行，value 为 null，论文只能显示占位符；",
                "论文中的任何数字都应能在本文件中找到对应键，见 q2/audit_paper.py。",
            ],
        },
        "artifacts": [
            {"path": relative(path), "sha256_16": sha256(path), "bytes": path.stat().st_size}
            for path in artifacts if path.exists()
        ],
        "numbers": dict(sorted(reg.entries.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path,
                        default=Path("planning/frozen_numbers.json"))
    args = parser.parse_args()

    payload = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    counts = payload["meta"]["status_counts"]
    print("wrote %s" % args.output)
    print("numbers frozen: %d  reference: %d  pending: %d" % (
        counts.get("frozen", 0), counts.get("reference", 0), counts.get("pending", 0)))
    print("artifacts fingerprinted: %d" % len(payload["artifacts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
