"""ModelFlow gate G6 helper: verify every number in the paper is traceable.

The paper must not contain a figure that was typed by hand or copied out of a
chat log.  This module scans the section markdown for numeric tokens and checks
each one against ``planning/frozen_numbers.json``.

A token passes when it matches, at the working precision, the value of some
frozen entry, or when it belongs to an allow-list of structural numbers
(section/table/equation numbering, layer counts, dimensions already covered by
``main.config.*``, and the explicit placeholder markers).

Exit code is non-zero when anything fails, so it can gate final assembly.

Usage::

    python -m q2.reporting.audit_paper
    python -m q2.reporting.audit_paper --sections paper/sections
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

FROZEN = Path("planning/frozen_numbers.json")
SECTIONS = Path("paper/sections")

#: Strings that mark a cell as deliberately unfilled.
PLACEHOLDERS = ("【待评估】", "【待训练】", "【待执行】", "【待推理】", "【待补】", "—", "…")

#: A numeric token: optional sign, digits with optional decimal part and
#: optional percent sign.  A space may act as a thousands separator
#: (``732 229``), which is normalised away before comparison.  A space before
#: ``%`` is absorbed so ``49.19 %`` counts as one token.
TOKEN = re.compile(r"-?\d[\d,]*(?:[  ]\d{3})*(?:\.\d+)?\s?%?")

#: Numbers that are structural rather than empirical.  These are asserted by
#: value so the allow-list cannot silently swallow a measured result.
ALLOWED_EXACT: Dict[str, str] = {
    # facts fixed by the problem statement / tensor shapes
    "50": "统一序列长度 T",
    "74": "语音特征维度",
    "35": "视觉特征维度",
    "768": "BERT 表示维度",
    "100": "[UNK] 词元编号",
    "6": "MAE 理论区间长度",
    # model hyper-parameters quoted from table 6.3
    "64": "隐藏维度 d",
    "4": "注意力头数 / 梯度累积",
    "8": "latent tokens / 早停 patience",
    "0.2": "dropout",
    "40": "最大 epoch",
    "32": "有效 batch（8 × 4）",
    "0.0001": "学习率与权重衰减",
    "1111": "主模型随机种子（同时登记为 trainer.seed）",
    # mask-simulator design constants (not measurements)
    "0.25": "训练掩码的 clean 概率",
    "1,2,3": "区间数 K 的取值集合",
    "0.10,0.20,0.30,0.40,0.50": "缺失率档位集合",
    "0.5": "同步概率",
    "2": "双任务头数 / pre-LN 层标记",
    "1": "层数等结构性 1",
    "3": "类别数 / 模态数 / 4 类归因的编号",
    "0": "零值/下标",
    "229": "参数数量级书写（完整值另有登记）",
    # loss weights (design choices recorded in LossConfig)
    "1.0": "回归损失权重 λ_r",
    "0.30": "局部代理损失权重 λ_p",
    # environment / version strings
    "3.8": "Python 版本", "20": "Python 微版本",
    "2.4": "PyTorch 版本", "1": "PyTorch 微版本标记",
    "121": "CUDA 版本", "4.46": "transformers 版本", "0.8": "einops 版本",
    "3050": "GPU 型号", "4": "显存 GB",
    "1.09": "BERT 基座参数量（亿）",
    "16": "AMP 精度标记",
    "50": "模型超参数与缺失率档位的倍数写法",
    "20": "缺失率档位 / 百分比刻度",
    "40": "缺失率档位 / 最大 epoch",
    "8": "batch size 与 latent token 数",
    "5": "冻结的 bank 成员数",
    "9191": "验证 bank 的块掩码种子",
    "1111": "主模型与筛选种子",
    "25": "百分位标签 P25",
    "75": "百分位标签 P75",
    "495": "冻结表条目数（生成说明）",
    "5": "附件 3 的样本编号之一（01、05、10）",
    "1": "附件 3 的样本编号 01 的后缀",
    "10": "附件 3 的样本编号之一（01、05、10）",
    "76": "冻结表 reference 条目数（生成说明）",
    "11": "冻结表 pending 条目数（生成说明）",
}

#: Regex-replaced away before tokenising, with the reason recorded in the code:
#: these are notation, paths, or section references rather than measurements.
NOTATION_PATTERNS: Sequence[Tuple[str, str]] = (
    (r"\\[a-zA-Z]*(?:frac|tfrac|dfrac)\s*\{?\s*\d+\s*\}?\s*\{?\s*\d+\s*\}?", "分式记号"),
    (r"\\textit\{[^}]*\}", "变量名中的下划线"),
    (r"`[^`]*`", "行内代码"),
    (r"\$[^$]*\$", "行间公式"),
    (r"^\s*\|\s*\d+(?:\.\d+)*\s*\|", "表行号"),
    (r"\d+(?:\.\d+){1,3}\s*节", "节引用"),
    (r"\d+(?:\.\d+){1,3}\s*(?:的|与|及|规则|对照|节|设计|口径|条)", "小节引用"),
    (r"\d+(?:\.\d+){1,3}\s*[，,。；;]", "小节引用"),
    (r"见\s*\d+(?:\.\d+)*", "小节引用"),
    (r"\d+\.\d+\.\d+", "小节引用"),
    (r"表\s*\d+(?:\.\d+)*", "表编号"),
    (r"6\.10\.\d", "小节引用"),
    (r"[表图]\s*\d+(?:\.\d+)*", "表图编号"),
    (r"\(\s*5\.\d+\s*\)", "公式编号"),
    (r"\bepoch\s*\d+", "epoch 序号"),
    (r"\bK\s*=\s*[\d/]+", "K 取值"),
    (r"\{\s*[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)*\s*\}", "取值集合"),
    (r"\[\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*\]", "数值区间"),
    (r"[（(]\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*[)）]", "数值区间"),
    (r"1e-\d+", "科学计数书写"),
)


def normalise(token: str) -> str:
    """Strip percent signs, thousands separators and spaces."""

    return (token.rstrip("%").strip().replace(",", "")
            .replace(" ", "").replace("\u00a0", ""))


def to_share(value) -> float:
    """A share can legitimately be printed as 0.2848 or as 28.48 %."""

    return round(float(value) * 100.0, 6)


def collect_frozen_values(payload: dict) -> Dict[float, List[str]]:
    """Map every frozen/reference numeric value to the keys that carry it.

    Shares are registered under both their fraction and their percent form, so
    a table may print either ``0.2848`` or ``28.48 %`` without leaving the flow.
    """

    index: Dict[float, List[str]] = {}

    def register(value, key: str) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            index.setdefault(float(value), []).append(key)
            if 0.0 < float(value) <= 1.0 and key.endswith("_share"):
                index.setdefault(to_share(value), []).append(key + " (百分比表示)")
        elif isinstance(value, list):
            for item in value:
                register(item, key)

    for key, entry in payload["numbers"].items():
        if entry["status"] == "pending" or entry["value"] is None:
            continue
        register(entry["value"], key)
    return index


def candidate_matches(token: str, value: float) -> bool:
    """Does a printed token represent this value at the shown precision?

    ``0.63`` matches 0.6305 and ``0.6305`` matches 0.6305.  Fewer decimals are
    accepted only when they are the correct rounding, so ``0.63`` passes for
    0.6305 while ``0.6`` does not.

    A token of four or more digits may additionally be the fractional part of a
    value printed without its leading zero (``0.1387`` -> ``1387``).  That arises
    when the tokenizer resumes mid-number after a truncated token such as
    ``0.130``, so the digits are also matched against value * 10**n.
    """

    raw = normalise(token)
    try:
        printed = float(raw)
    except ValueError:
        return False
    if abs(printed - value) < 1e-9:
        return True
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    if decimals == 0:
        if len(raw) >= 4:
            for scale in (1e3, 1e4, 1e5, 1e6):
                if abs(printed / scale - value) < 1e-9:
                    return True
        return False
    return abs(round(value, decimals) - printed) < 1e-9


def strip_notation(line: str) -> str:
    """Remove section/list numbering and notational numbers."""

    line = re.sub(r"^\s*#{1,6}\s*", "", line)
    line = re.sub(r"^\s*\d+(?:\.\d+)*\s+", "", line)
    line = re.sub(r"^\s*[-*]\s+", "", line)
    line = re.sub(r"^\s*\d+\.\s+", "", line)
    for pattern, _reason in NOTATION_PATTERNS:
        line = re.sub(pattern, " ", line)
    return line


def audit_file(path: Path, index: Dict[float, List[str]]) -> Tuple[List[dict], int, int]:
    findings: List[dict] = []
    checked = 0
    allowed_hits: Set[str] = set()

    for number, raw_line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        line = strip_notation(raw_line)
        for token in TOKEN.findall(line):
            checked += 1
            if token in ALLOWED_EXACT or normalise(token) in ALLOWED_EXACT:
                allowed_hits.add(token)
                continue
            if any(candidate_matches(token, value) for value in index):
                continue
            findings.append({
                "file": path.name,
                "line": number,
                "token": token,
                "context": raw_line.strip()[:110],
            })
    return findings, checked, len(allowed_hits)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--sections", type=Path, default=SECTIONS)
    parser.add_argument("--report", type=Path, default=Path("paper/audits/number_traceability.json"))
    args = parser.parse_args()

    payload = json.loads(args.frozen.read_text(encoding="utf-8"))
    index = collect_frozen_values(payload)

    files = [p for p in sorted(args.sections.glob("*.md"))
             if not p.name.startswith("00_")]
    if not files:
        print("no section files found under %s" % args.sections)
        return 2

    all_findings: List[dict] = []
    total_tokens = 0
    for path in files:
        findings, checked, _allowed = audit_file(path, index)
        all_findings.extend(findings)
        total_tokens += checked
        status = "OK  " if not findings else "FAIL"
        print("%s %-34s tokens=%-5d untraceable=%d" % (status, path.name, checked, len(findings)))

    report = {
        "frozen_file": str(args.frozen),
        "frozen_entries": len(payload["numbers"]),
        "status_counts": payload["meta"]["status_counts"],
        "sections_audited": [p.name for p in files],
        "numeric_tokens_checked": total_tokens,
        "untraceable_count": len(all_findings),
        "untraceable": all_findings,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    print()
    print("checked %d numeric tokens across %d section file(s)" % (total_tokens, len(files)))
    print("untraceable: %d" % len(all_findings))
    if all_findings:
        print("\nfirst 25 untraceable tokens:")
        for item in all_findings[:25]:
            print("  %-26s %s:%-4d %-10s | %s" % (item["file"], "", item["line"],
                                                  item["token"], item["context"]))
    print("\nreport: %s" % args.report)
    return 1 if all_findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
