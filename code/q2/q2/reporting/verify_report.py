"""Independently recompute every number in the section-12 report tables.

This deliberately does NOT import ``q2.reporting.report_tables``: each quantity is
recomputed from the prediction dumps, the bank re-evaluation CSV and the data
audit, then compared against what was written.  A paper's numbers should be
confirmed by a second, independent path rather than by the code that produced
them, so a bug in the generator cannot certify itself.

Checks performed, when the corresponding table exists:

* ``12_01`` split sizes, per-class counts, shares and the majority-class floor
* ``12_03`` clean metrics per model, recomputed from the clean dump pass
* ``12_03b`` per-class precision/recall/F1/support, recomputed via sklearn
* ``12_04`` clean metrics, the bank-member mean, every delta, ``Q_clean``,
  ``Q_masked`` mean and standard deviation, and ``Q_select(bank)`` - including a
  check that the delta sign convention matches the plan
* ``12_09`` classification/regression conflict counts and rates under the strict
  ``> 0`` / ``< 0`` rule

Structural checks that do not depend on arithmetic: the main-model row must be
present, its cells must be recomputed from its dump as soon as one exists (each
main-model run gets its own ``M`` row, in run-name order) and must stay
placeholders until then, and the B4 non-comparability note must be present.

Usage::

    python -m q2.reporting.verify_report
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from q2.core.metrics import CLASS_NAMES, normalized_quality, task_metrics


#: Report code -> run directory.  Kept here rather than imported so the check
#: does not inherit a mapping bug from the generator.
CODE_TO_RUN: Dict[str, str] = {
    "B0-T": "b0_text_seed1111",
    "B0-A": "b0_audio_seed1111",
    "B0-V": "b0_vision_seed1111",
    "B1": "b1_concat_seed1111",
    "B2": "b2_concat_mask_seed1111",
    "B3": "b3_late_fusion_seed1111",
    "B4": "prmf_iid_seed1111",
    "B5": "prmf_block_seed1111",
    "B6": "cmad_student_seed1111",
}

METRIC_KEYS = ("accuracy", "macro_f1", "mae", "pearson")
#: The generator writes four decimal places, so agreement to 1e-4 is exact.
TOL = 2e-4
PENDING_TOKENS = ("尚未产出", "N/A", "", "nan")


class Report:
    def __init__(self) -> None:
        self.checks = 0
        self.failures: List[str] = []
        self.skipped: List[str] = []

    def check(self, label: str, ok: bool, detail: str = "") -> None:
        self.checks += 1
        if not ok:
            self.failures.append("%s %s" % (label, detail))
        else:
            print("  ok   %s %s" % (label, detail))

    def close_float(self, label: str, got: Optional[float], want: float, tol: float = TOL) -> None:
        if got is None:
            self.skipped.append(label + " (missing)")
            return
        self.check(label, abs(got - want) <= tol, "csv=%.5f recomputed=%.5f d=%.5f" % (got, want, abs(got - want)))

    def skip(self, label: str, why: str) -> None:
        self.skipped.append("%s (%s)" % (label, why))


def as_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    text = value.strip()
    if text in PENDING_TOKENS:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def as_int(value: Optional[str]) -> Optional[int]:
    number = as_float(value)
    return None if number is None else int(round(number))


def read_table(path: Path) -> List[Dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_dump(predictions: Path, run: str):
    path = Path(predictions) / (run + ".npz")
    if not path.exists():
        return None
    return np.load(path, allow_pickle=False)


#: ``CODE_TO_RUN`` above has no entry for the main model: q2.reporting.report_tables
#: reserves the code ``M`` and emits one row group per main-model run.
MAIN_CODE = "M"

#: Mirrors q2.reporting.report_tables.EXCLUDE_SUBSTRINGS / is_main_run.  Kept as local
#: copies (like CODE_TO_RUN) so a generator mapping bug is not inherited, while
#: the main model is still resolved exactly the way the tables were built.
EXCLUDE_SUBSTRINGS = ("teacher", "INVALID", "NONFINAL")


def is_excluded_run(run: str) -> bool:
    return any(token in run for token in EXCLUDE_SUBSTRINGS)


def is_main_run(run: str) -> bool:
    return run.startswith("mtp") or run.startswith("main_") or run == "m_seed1111"


def resolve_main_runs(predictions: Path) -> List[str]:
    """Main-model runs that have a dump, in the order q2.reporting.report_tables emits them.

    q2.reporting.report_tables writes one ``M`` row group per main-model run found, sorted
    by run name, so extra seeds (mtp_prmf_seed2222 / seed3333) become extra ``M``
    rows rather than replacing the first one.  The verifier therefore resolves
    the whole list and pairs rows by ordinal; it must never assume a single
    main-model dump.
    """

    if not Path(predictions).exists():
        return []
    stems = [
        path.stem
        for path in Path(predictions).glob("*.npz")
        if is_main_run(path.stem) and not is_excluded_run(path.stem)
    ]
    return sorted(stems)


def main_tag(code: str, run: str) -> str:
    """Label fragment naming the checked run, so an ``M`` row's audit line
    reports which main-model dump it was compared against (there can be several)."""

    return "" if code != MAIN_CODE else "[%s]" % run


def dump_meta(dump) -> Dict[str, Any]:
    """Parse a dump's ``meta`` JSON, matching q2.reporting.report_tables.load_dump."""

    if "meta" not in dump:
        return {}
    return json.loads(str(dump["meta"]))


def resolve_params(meta: Dict[str, Any]) -> Optional[int]:
    """Trainable parameter count from a dump's meta; mirrors q2.reporting.report_tables."""

    if not meta:
        return None
    for key in ("params_trainable", "params"):
        value = meta.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return None


def check_main_provenance(prefix: str, run: str, dump, report: "Report") -> None:
    """Fail loudly if a main-model dump is not the run its file name claims."""

    meta_run = dump_meta(dump).get("run")
    report.check(
        "%s %s[%s] dump run 标识一致" % (prefix, MAIN_CODE, run),
        str(meta_run) == run,
        "meta.run=%r file=%r" % (meta_run, run),
    )


def clean_metrics(dump) -> Dict[str, float]:
    return task_metrics(
        np.log(np.clip(dump["probabilities"], 1e-8, 1.0)),
        dump["regression_prediction"],
        dump["classification_label"],
        dump["regression_label"],
    )


def member_metrics(dump) -> List[Dict[str, float]]:
    if "masked_probabilities" not in dump:
        return []
    cls = dump["classification_label"]
    reg = dump["regression_label"]
    out = []
    for member in range(dump["masked_probabilities"].shape[0]):
        out.append(
            task_metrics(
                np.log(np.clip(dump["masked_probabilities"][member], 1e-8, 1.0)),
                dump["masked_regression"][member],
                cls,
                reg,
            )
        )
    return out


def conflict_count(dump) -> int:
    """Plan section 9 rule: argmax polarity vs strict sign of the regression."""

    polarity = dump["probabilities"].argmax(axis=-1) - 1
    value = dump["regression_prediction"]
    regression_polarity = np.where(value > 0, 1, np.where(value < 0, -1, 0))
    return int((polarity != regression_polarity).sum())


def check_item1(tables: Path, audit: Path, report: Report) -> None:
    path = tables / "12_01_data_split_labels.csv"
    if not path.exists():
        report.skip("12_01", "table absent")
        return
    data = json.loads(Path(audit).read_text(encoding="utf-8"))["attachment2"]["aligned"]
    rows = {row["统计项"].strip(): row for row in read_table(path)}
    names = ("训练集", "验证集", "测试集")
    splits = ("train", "valid", "test")
    for name, split in zip(names, splits):
        node = data[split]
        row = rows.get("样本数")
        if row is not None:
            got = as_int(row.get(name))
            report.check("12_01 样本数 %s" % split, got == node["n"], "csv=%s json=%d" % (got, node["n"]))
        counts = {int(k): int(v) for k, v in node["classification_counts"].items()}
        total = sum(counts.values())
        for index, class_name in enumerate(CLASS_NAMES):
            row = rows.get("%s 数量 (编码 %d)" % (class_name, index))
            if row is not None:
                got = as_int(row.get(name))
                want = counts.get(index, 0)
                report.check(
                    "12_01 %s %s" % (split, class_name), got == want, "csv=%s json=%d" % (got, want)
                )
        row = rows.get("多数类基线准确率")
        if row is not None:
            text = (row.get(name) or "").strip().rstrip("%")
            got = as_float(text)
            want = 100.0 * max(counts.values()) / total
            report.close_float("12_01 多数类基线 %s" % split, got, want, tol=0.01)


def check_item3(tables: Path, predictions: Path, report: Report) -> None:
    path = tables / "12_03_clean_baselines.csv"
    if not path.exists():
        report.skip("12_03", "table absent")
        return
    mains = resolve_main_runs(predictions)
    main_row = 0
    for row in read_table(path):
        code = (row.get("编号") or "").strip()
        run = CODE_TO_RUN.get(code)
        if run is None and code == MAIN_CODE:
            # One main-model row group per resolved run, in run-name order.
            if main_row < len(mains):
                run = mains[main_row]
            main_row += 1
        if run is None:
            if code == MAIN_CODE:
                # No dump for this row yet: the cells must stay placeholders.
                for column in ("Accuracy", "Macro-F1", "MAE", "Pearson", "参数量", "推理耗时(s)"):
                    value = (row.get(column) or "").strip()
                    report.check(
                        "12_03 M 不可编造 %s" % column,
                        value in PENDING_TOKENS or value == "尚未产出",
                        "value=%r" % value,
                    )
            continue
        dump = load_dump(predictions, run)
        if dump is None:
            report.skip("12_03 %s" % code, "dump absent")
            continue
        want = clean_metrics(dump)
        got = {key: as_float(row.get({"macro_f1": "Macro-F1", "accuracy": "Accuracy", "mae": "MAE", "pearson": "Pearson"}[key])) for key in METRIC_KEYS}
        for key in METRIC_KEYS:
            report.close_float("12_03 %s%s %s" % (code, main_tag(code, run), key), got[key], want[key])
        if code == MAIN_CODE:
            meta = dump_meta(dump)
            check_main_provenance("12_03", run, dump, report)
            report.check(
                "12_03 M[%s] 参数量" % run,
                as_int(row.get("参数量")) == resolve_params(meta),
                "csv=%s recomputed=%s" % (as_int(row.get("参数量")), resolve_params(meta)),
            )
            report.close_float(
                "12_03 M[%s] 推理耗时(s)" % run,
                as_float(row.get("推理耗时(s)")),
                float(meta.get("latency_clean_s", float("nan"))),
                tol=1e-3,
            )
    report.check(
        "12_03 主模型 dump 均在表中",
        len(mains) <= main_row,
        "表内 M 行=%d 主模型 dump=%d (%s)" % (main_row, len(mains), ", ".join(mains)),
    )


def check_item3b(tables: Path, predictions: Path, report: Report) -> None:
    path = tables / "12_03b_per_class_clean.csv"
    if not path.exists():
        report.skip("12_03b", "table absent")
        return
    from q2.core.metrics import per_class_metrics

    mains = resolve_main_runs(predictions)
    per_run = len(CLASS_NAMES)
    by_code: Dict[str, List[Dict[str, str]]] = {}
    for row in read_table(path):
        by_code.setdefault((row.get("编号") or "").strip(), []).append(row)
    for code, rows in by_code.items():
        if code == MAIN_CODE:
            # ``per_run`` class rows per main-model run, in run-name order.
            runs = mains
        else:
            fixed = CODE_TO_RUN.get(code)
            if fixed is None:
                continue
            runs = [fixed]
        for index, run in enumerate(runs):
            group = rows[index * per_run:(index + 1) * per_run]
            if not group:
                break
            dump = load_dump(predictions, run)
            if dump is None:
                continue
            if code == MAIN_CODE:
                check_main_provenance("12_03b", run, dump, report)
            want = per_class_metrics(
                np.log(np.clip(dump["probabilities"], 1e-8, 1.0)),
                dump["classification_label"],
            )
            for row in group:
                class_name = (row.get("类别") or "").strip()
                if class_name not in want:
                    continue
                for column, key in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")):
                    report.close_float(
                        "12_03b %s%s %s %s" % (code, main_tag(code, run), class_name, key),
                        as_float(row.get(column)),
                        want[class_name][key],
                    )
                support = as_int(row.get("支持数"))
                report.check(
                    "12_03b %s%s %s support" % (code, main_tag(code, run), class_name),
                    support == want[class_name]["support"],
                    "csv=%s recomputed=%d" % (support, want[class_name]["support"]),
                )


def check_item4(tables: Path, predictions: Path, bank_csv: Path, report: Report) -> None:
    path = tables / "12_04_robustness_main.csv"
    if not path.exists():
        report.skip("12_04", "table absent")
        return
    bank_rows = {}
    if Path(bank_csv).exists():
        bank_rows = {row["run"]: row for row in read_table(bank_csv)}
    saw_b4_note = False
    mains = resolve_main_runs(predictions)
    main_row = 0
    for row in read_table(path):
        code = (row.get("编号") or "").strip()
        run = CODE_TO_RUN.get(code)
        if run is None and code == MAIN_CODE:
            # One main-model row group per resolved run, in run-name order.
            if main_row < len(mains):
                run = mains[main_row]
            main_row += 1
        if run is None:
            if code == MAIN_CODE:
                # No dump for this row yet: the cells must stay placeholders.
                for column in ("Clean Accuracy", "缺失 Accuracy", "Q_clean", "参数量"):
                    value = (row.get(column) or "").strip()
                    report.check(
                        "12_04 M 不可编造 %s" % column,
                        value in PENDING_TOKENS or value == "尚未产出",
                        "value=%r" % value,
                    )
                continue
            report.skip("12_04 %s" % code, "unknown code")
            continue
        if code == "B4":
            note = (row.get("备注") or "")
            saw_b4_note = saw_b4_note or ("不可比" in note)
        dump = load_dump(predictions, run)
        if dump is None:
            report.skip("12_04 %s" % code, "dump absent")
            continue
        clean = clean_metrics(dump)
        members = member_metrics(dump)
        tag = main_tag(code, run)
        for key, column in (("accuracy", "Clean Accuracy"), ("macro_f1", "Clean Macro-F1"), ("mae", "Clean MAE"), ("pearson", "Clean Pearson")):
            report.close_float("12_04 %s%s clean %s" % (code, tag, key), as_float(row.get(column)), clean[key])
        if not members:
            continue
        masked_mean = {key: float(np.mean([m[key] for m in members])) for key in METRIC_KEYS}
        for key, column in (("accuracy", "缺失 Accuracy"), ("macro_f1", "缺失 Macro-F1"), ("mae", "缺失 MAE"), ("pearson", "缺失 Pearson")):
            report.close_float("12_04 %s%s 缺失 %s" % (code, tag, key), as_float(row.get(column)), masked_mean[key])

        # delta sign convention from the plan
        want_delta = {
            "ΔAcc": clean["accuracy"] - masked_mean["accuracy"],
            "ΔF1": clean["macro_f1"] - masked_mean["macro_f1"],
            "ΔMAE": masked_mean["mae"] - clean["mae"],
            "Δr": clean["pearson"] - masked_mean["pearson"],
        }
        for column, want in want_delta.items():
            report.close_float("12_04 %s%s %s" % (code, tag, column), as_float(row.get(column)), want)

        report.close_float("12_04 %s%s Q_clean" % (code, tag), as_float(row.get("Q_clean")), normalized_quality(clean))
        qs = [normalized_quality(m) for m in members]
        cell = (row.get("Q_masked(bank 均值±标准差)") or "")
        if "±" in cell:
            left, right = cell.split("±")
            report.close_float("12_04 %s%s Q_masked 均值" % (code, tag), as_float(left), float(np.mean(qs)))
            report.close_float("12_04 %s%s Q_masked 标准差" % (code, tag), as_float(right), float(np.std(qs)))
        else:
            report.skip("12_04 %s Q_masked" % code, "unparsable cell %r" % cell)

        want_select = 0.5 * normalized_quality(clean) + 0.5 * float(np.mean(qs))
        report.close_float("12_04 %s%s Q_select(bank)" % (code, tag), as_float(row.get("Q_select(bank)")), want_select)

        bank_row = bank_rows.get(run)
        if bank_row is not None:
            report.close_float(
                "12_04 %s 与 bank_reeval 一致" % code,
                as_float(row.get("Q_select(bank)")),
                as_float(bank_row.get("Q_select_bank")) or float("nan"),
            )
        if code == MAIN_CODE:
            meta = dump_meta(dump)
            check_main_provenance("12_04", run, dump, report)
            report.check(
                "12_04 M[%s] 参数量" % run,
                as_int(row.get("参数量")) == resolve_params(meta),
                "csv=%s recomputed=%s" % (as_int(row.get("参数量")), resolve_params(meta)),
            )
            report.close_float(
                "12_04 M[%s] 推理耗时(s)" % run,
                as_float(row.get("推理耗时(s)")),
                float(meta.get("latency_clean_s", float("nan"))),
                tol=1e-3,
            )
    report.check(
        "12_04 主模型 dump 均在表中",
        len(mains) <= main_row,
        "表内 M 行=%d 主模型 dump=%d (%s)" % (main_row, len(mains), ", ".join(mains)),
    )
    report.check("12_04 B4 不可比备note 存在", saw_b4_note, "")


def check_item9(tables: Path, predictions: Path, report: Report) -> None:
    path = tables / "12_09_class_regression_conflict.csv"
    if not path.exists():
        report.skip("12_09", "table absent")
        return
    mains = resolve_main_runs(predictions)
    main_row = 0
    for row in read_table(path):
        code = (row.get("编号") or "").strip()
        run = CODE_TO_RUN.get(code)
        if run is None and code == MAIN_CODE:
            # One main-model row group per resolved run, in run-name order.
            if main_row < len(mains):
                run = mains[main_row]
            main_row += 1
        if run is None:
            continue
        dump = load_dump(predictions, run)
        if dump is None:
            continue
        if code == MAIN_CODE:
            check_main_provenance("12_09", run, dump, report)
        want = conflict_count(dump)
        got = as_int(row.get("冲突数"))
        tag = main_tag(code, run)
        report.check("12_09 %s%s 冲突数" % (code, tag), got == want, "csv=%s recomputed=%d" % (got, want))
        n = as_int(row.get("样本数"))
        total = len(dump["sample_id"])
        report.check("12_09 %s%s 样本数" % (code, tag), n == total, "csv=%s dump=%d" % (n, total))
        report.close_float(
            "12_09 %s%s 冲突率" % (code, tag),
            as_float(row.get("冲突率")),
            (want / total) if total else 0.0,
        )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=Path("q2_artifacts/report/tables"))
    parser.add_argument("--predictions", type=Path, default=Path("q2_artifacts/predictions"))
    parser.add_argument("--bank-reeval", type=Path, default=Path("q2_artifacts/bank_reeval.csv"))
    parser.add_argument("--audit", type=Path, default=Path("audit_results/data_audit.json"))
    return parser.parse_args()


def main() -> int:
    args = arguments()
    report = Report()
    print("== 12_01 数据划分与标签 ==")
    check_item1(args.tables, args.audit, report)
    print("== 12_03 完整输入基线表 ==")
    check_item3(args.tables, args.predictions, report)
    print("== 12_03b 分类别指标 ==")
    check_item3b(args.tables, args.predictions, report)
    print("== 12_04 鲁棒性主表 ==")
    check_item4(args.tables, args.predictions, args.bank_reeval, report)
    print("== 12_09 分类-回归冲突率 ==")
    check_item9(args.tables, args.predictions, report)

    print()
    print("checks run : %d" % report.checks)
    print("skipped    : %d" % len(report.skipped))
    for item in report.skipped:
        print("   skip  %s" % item)
    print("failures   : %d" % len(report.failures))
    for item in report.failures:
        print("   FAIL  %s" % item)
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
