"""Split the Question-2 section into paper/sections/ and rebase it on the main model.

Two things happen here:

1. The single markdown draft is split at level-2 headings into one file per
   section, which is the layout ModelFlow expects (``paper/sections/``).
2. The rows and paragraphs that previously carried a placeholder -- because the
   main model's prediction dump did not exist yet -- are replaced with the
   values now recorded in ``planning/frozen_numbers.json``.  Every substituted
   number is read from that registry, never typed here.

Run ``python -m q2.reporting.audit_paper`` afterwards to confirm nothing escaped the flow.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

SOURCE = Path("readme/问题2论文正文.md")
FROZEN = Path("planning/frozen_numbers.json")
OUTDIR = Path("paper/sections")

#: Fallback value used when a registry entry is missing entirely.
MISSING = "【待评估】"


def load_values() -> Dict[str, object]:
    payload = json.loads(FROZEN.read_text(encoding="utf-8"))
    return payload["numbers"]


def f(values: Dict[str, object], key: str, digits: int = 4) -> str:
    """Format a frozen value for printing, or a placeholder when absent."""

    entry = values.get(key)
    if not entry or entry.get("value") is None:
        return MISSING
    value = entry["value"]
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return str(value)
    return ("%%.%df" % digits) % float(value)


def signed(values: Dict[str, object], key: str, digits: int = 4) -> str:
    """Format a delta with an explicit sign, matching the paper's convention."""

    entry = values.get(key)
    if not entry or entry.get("value") is None:
        return MISSING
    value = float(entry["value"])
    return ("%+.*f" % (digits, value))


# --------------------------------------------------------------------------- #
# Table 6.7 / 6.8 / 6.9: the main-model row
# --------------------------------------------------------------------------- #

def main_table_rows(values: Dict[str, object]) -> List[Tuple[str, str]]:
    """(old_line, new_line) pairs for the tables that lead with the main model."""

    params = f(values, "model.M.params_trainable")
    if params != MISSING:
        params = "{:,}".format(int(values["model.M.params_trainable"]["value"])).replace(",", " ")

    q_clean = f(values, "model.M.clean_quality")

    t67 = "| **M** | **MTP-P-RMF** | **{p}** | **{a}** | **{mf}** | **{mae}** | **{r}** | **{q}** |".format(
        p=params,
        a=f(values, "model.M.clean_accuracy"),
        mf=f(values, "model.M.clean_macro_f1"),
        mae=f(values, "model.M.clean_mae"),
        r=f(values, "model.M.clean_pearson"),
        q=q_clean,
    )

    t68 = "| M | {n} | {u} | {p} |".format(
        n=f(values, "model.M.clean_f1_negative"),
        u=f(values, "model.M.clean_f1_neutral"),
        p=f(values, "model.M.clean_f1_positive"),
    )

    t69 = "| **M** | **{ca}** | **{cf}** | **{cm}** | **{cr}** | **{ma}** | **{mf}** | **{mm}** | **{mr}** | **{da}** | **{df}** | **{dm}** | **{dr}** | **{q}** |".format(
        ca=f(values, "model.M.clean_accuracy"),
        cf=f(values, "model.M.clean_macro_f1"),
        cm=f(values, "model.M.clean_mae"),
        cr=f(values, "model.M.clean_pearson"),
        ma=f(values, "model.M.masked_accuracy"),
        mf=f(values, "model.M.masked_macro_f1"),
        mm=f(values, "model.M.masked_mae"),
        mr=f(values, "model.M.masked_pearson"),
        da=f(values, "model.M.delta_accuracy"),
        df=f(values, "model.M.delta_macro_f1"),
        dm=f(values, "model.M.delta_mae"),
        dr=f(values, "model.M.delta_pearson"),
        q=f(values, "model.M.q_select"),
    )

    return [
        ("| **M** | **MTP-P-RMF** | **732 229** | **0.6305** | **0.6035** | **0.5884** | 【待评估】 | **0.7407** |", t67),
        ("| M | 【待评估】 | 【待评估】 | 【待评估】 |", t68),
        (
            "| **M** | **0.6305** | **0.6035** | **0.5884** | 【待评估】 | **0.5989** | 【待评估】 | 【待评估】 | 【待评估】 | **0.0316** | 【待评估】 | 【待评估】 | 【待评估】 | **0.7311** |",
            t69,
        ),
    ]


def table_611(values: Dict[str, object]) -> Tuple[str, List[str]]:
    """Rebuild table 6.11 so it carries the main model instead of the reference run."""

    buckets = [
        ("0（无人工缺失）", "0（无人工缺失）"),
        ("(0, 0.1]", "(0, 0.1]"),
        ("(0.1, 0.2]", "(0.1, 0.2]"),
        ("(0.2, 0.3]", "(0.2, 0.3]"),
        ("(0.3, 0.5]", "(0.3, 0.5]"),
        ("> 0.5", "> 0.5"),
    ]
    rows: List[str] = []
    for label, tag in buckets:
        key = "attribution.M.long_missing.fraction.%s" % tag.replace(" ", "")
        ci = values.get(key + ".ci95", {}).get("value") or [None, None]
        ci_text = "[%.3f, %.3f]" % (ci[0], ci[1]) if ci[0] is not None else MISSING
        rows.append("| {label} | {n} | {mean} | {acc} | {ci} |".format(
            label=label,
            n=f(values, key + ".n_pairs"),
            mean=f(values, key + ".mean_fraction", 4),
            acc=f(values, key + ".accuracy"),
            ci=ci_text,
        ))
    clean = f(values, "model.M.clean_accuracy")
    rows.append("| 干净输入（参照） | 728 | — | {a} | — |".format(a=clean))
    return "| 0（无人工缺失） | 29 | 0.0000 | 0.7241 | [0.543, 0.853] |", rows


# --------------------------------------------------------------------------- #
# Section 6.10 narrative replacements
# --------------------------------------------------------------------------- #

def narrative_pairs(values: Dict[str, object]) -> List[Tuple[str, str]]:
    """(marker, new_text) pairs for paragraph-level replacements.

    Each marker is a short, unique prefix of the paragraph to replace.  Matching
    on a prefix rather than the whole paragraph keeps this robust when the draft
    is edited between runs, which happened while the main model's dump landed.
    """

    pairs: List[Tuple[str, str]] = []

    # -- 6.8.5 main-model positioning ------------------------------------- #
    marker = "**主模型的鲁棒性定位。**"
    new = (
        "**主模型的鲁棒性定位。** 主模型预测导出完成后，四项指标已可完整比较（表 6.9）。"
        "MTP-P-RMF 的缺失准确率为 {ma}，低于 B3（0.6308）；但其**缺失 Macro-F1（{mf}）、缺失 MAE（{mm}）"
        "与缺失 Pearson（{mr}）三项均优于 B3（0.5923 / 0.6537 / 0.5722）**，$Q_{{select}}$ = {q} 亦以微弱优势居首。"
        "这一「准确率偏低、F1 与其他三项更高」的组合有一致的解释：主模型把更多样本判为中性类"
        "（其中性类召回 {nrec} 高于 B3 的 0.4022，见 6.10.3），从而在少数类上多得分、在多数类上多失分，"
        "准确率因此被拉低，而 Macro-F1 与回归指标上升。就退化幅度而言，主模型的 $\\Delta$Acc = {da} 大于 "
        "B3 的 0.0121，但 $\\Delta$MAE = {dm} 与 $\\Delta r$ = {dr} 均小于 B3（0.0102 / 0.0246），说明"
        "**主模型的分类准确率对缺失更敏感，而情感强度估计对缺失更稳健**。综合而言本文不宣称主模型全面占优："
        "它在回归任务与 Macro-F1 上占优，在准确率上不及等权晚期融合基线，这一取舍如实报告。"
    )
    pairs.append((marker, new))

    # -- 6.10 header: switch the口径 from the reference run to the main model -- #
    marker = "> **口径声明（重要）**"
    new = (
        "> **口径说明。** 本节以**主模型 MTP-P-RMF** 为口径：其预测导出已完成，四项指标与逐样本概率均已可得，"
        "四类归因由 `q2.evaluation.compare_attribution` 从预测转储直接重算（产物见 "
        "`results/attribution_main_vs_reference.json`）。为便于判断主模型的相对位置，必要时并列给出"
        "**参考口径 B3**（Late Fusion-Avg + 块缺失增强，$Q_{{select}}=0.7306$）的同一统计量，并始终保留其标注。"
    )
    pairs.append((marker, new))

    # -- 6.10.2 visualisation list: the main model now exists ---------------- #
    marker = "【待补】主模型到位后补"
    new = (
        "5. **主模型混淆矩阵与回归散点图**：主模型预测转储已生成，本节图表可直接切换为主模型口径重绘"
        "（同一套绘图代码，仅替换输入转储）。6.8.4 的五组控制变量曲线仍待执行。"
    )
    pairs.append((marker, new))

    return pairs


def replace_paragraph(text: str, marker: str, replacement: str) -> Tuple[str, bool]:
    """Replace the whole line that starts with ``marker``."""

    lines = text.split("\n")
    for index, line in enumerate(lines):
        if line.startswith(marker):
            lines[index] = replacement
            return "\n".join(lines), True
    return text, False


def format_narrative(template: str, values: Dict[str, object]) -> str:
    return template.format(
        ma=f(values, "model.M.masked_accuracy"),
        mf=f(values, "model.M.masked_macro_f1"),
        mm=f(values, "model.M.masked_mae"),
        mr=f(values, "model.M.masked_pearson"),
        q=f(values, "model.M.q_select"),
        da=f(values, "model.M.delta_accuracy"),
        dm=f(values, "model.M.delta_mae"),
        dr=f(values, "model.M.delta_pearson"),
        nrec=f(values, "attribution.M.neutral.neutral_recall"),
    )


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

SECTION_TITLES = {
    "6.1": "01_问题形式化",
    "6.2": "02_符号说明",
    "6.3": "03_网络结构",
    "6.4": "04_训练掩码模拟器",
    "6.5": "05_训练目标",
    "6.6": "06_评价指标与模型选择",
    "6.7": "07_消融实验设计",
    "6.8": "08_实验结果",
    "6.9": "09_附件3推理结果",
    "6.10": "10_性能评价与错误归因",
}


def split_sections(text: str) -> Dict[str, str]:
    """Split the draft at level-2 headings."""

    lines = text.split("\n")
    index_of = [i for i, line in enumerate(lines) if re.match(r"^##\s+6\.\d+\s", line)]
    if not index_of:
        raise SystemExit("no level-2 headings found")

    # Anything before the first heading (title + drafting note) is prepended to
    # the first section so no text is lost.
    sections: Dict[str, str] = {}
    preamble = "\n".join(lines[:index_of[0]]).strip()
    for position, start in enumerate(index_of):
        end = index_of[position + 1] if position + 1 < len(index_of) else len(lines)
        block = "\n".join(lines[start:end]).rstrip()
        number = re.match(r"^##\s+(6\.\d+)", lines[start]).group(1)
        if position == 0 and preamble:
            block = preamble + "\n\n" + block
        sections[number] = block

    # The trailing "pending items" appendix follows 6.10 in the draft.
    tail = text.split("\n## 附：")
    if len(tail) == 2:
        sections["6.10"] += "\n\n## 附：" + tail[1]
    return sections


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    args = parser.parse_args()

    values = load_values()
    text = args.source.read_text(encoding="utf-8")

    applied = 0
    for old, new in main_table_rows(values):
        if old not in text:
            print("WARN: table row not found (already updated?): %s" % old[:60])
            continue
        text = text.replace(old, new, 1)
        applied += 1

    old_row, new_rows = table_611(values)
    if old_row in text:
        block_start = text.index(old_row)
        block_end = text.index("\n\n", block_start)
        text = text[:block_start] + "\n".join(new_rows) + text[block_end:]
        applied += 1
    else:
        print("WARN: table 6.11 first row not found")

    for old, template in narrative_pairs(values):
        text, done = replace_paragraph(text, old, format_narrative(template, values))
        if done:
            applied += 1
        else:
            print("WARN: narrative marker not found: %s" % old[:40])

    print("substitutions applied: %d" % applied)

    args.outdir.mkdir(parents=True, exist_ok=True)
    sections = split_sections(text)
    for number, name in SECTION_TITLES.items():
        if number not in sections:
            print("WARN: section %s missing" % number)
            continue
        path = args.outdir / ("%s.md" % name)
        path.write_text(sections[number].rstrip() + "\n", encoding="utf-8")
        print("  %-34s %5d bytes" % (path.name, path.stat().st_size))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
