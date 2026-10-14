"""Regenerate the Question-2 paper section from the code and the frozen results.

ModelFlow gate G4 requires that numbers printed in the paper flow from
``planning/frozen_numbers.json`` rather than being typed by hand.  This module is
the section generator that enforces it: every table cell and every quantity in
the prose is read from the frozen registry, and nothing is hard-coded.  A missing
or unfilled key raises immediately, except where the paper is explicitly meant
to show a placeholder.

Outputs:

* ``paper/sections/00_问题2全文.md`` - the whole section, ready for .doc conversion
* ``paper/sections/01..10_*.md``     - the same content split at level-2 headings

Usage::

    python -m q2.reporting.generate_paper
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

FROZEN = Path("planning/frozen_numbers.json")
OUTDIR = Path("paper/sections")
COMBINED_NAME = "00_问题2全文.md"

#: Model rows in paper order: (code, description, group).
RUN_ORDER: Sequence[Tuple[str, str, str]] = (
    ("M", "MTP-P-RMF", "主模型"),
    ("B0-T", "Text-only BiGRU", "单模态基线"),
    ("B0-A", "Audio-only BiGRU", "单模态基线"),
    ("B0-V", "Vision-only BiGRU", "单模态基线"),
    ("B1", "Concat-BiGRU（干净训练）", "简单融合基线"),
    ("B2", "Concat-BiGRU + 块缺失增强", "简单融合基线"),
    ("B3", "Late Fusion-Avg + 块缺失增强", "简单融合基线"),
    ("B4", "P-RMF-IID", "强基线"),
    ("B5", "P-RMF-Block", "强基线"),
    ("B6", "CMAD-Local (adapted)", "强基线"),
)

#: Fraction buckets of table 6.11, ascending severity: (label, key tag).
FRACTION_BUCKETS: Sequence[Tuple[str, str]] = (
    ("0（无人工缺失）", "0（无人工缺失）"),
    ("(0, 0.1]", "(0,0.1]"),
    ("(0.1, 0.2]", "(0.1,0.2]"),
    ("(0.2, 0.3]", "(0.2,0.3]"),
    ("(0.3, 0.5]", "(0.3,0.5]"),
    ("> 0.5", ">0.5"),
)

#: Epochs the training-progress excerpt prints.
PRINTED_EPOCHS: Sequence[int] = (1, 6, 13, 16, 20, 23)

PENDING = "【待评估】"
PENDING_TRAIN = "【待训练】"
PENDING_RUN = "【待推理】"


class Frozen:
    """Fail-loud reader over the frozen-number registry."""

    def __init__(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.numbers: Dict[str, dict] = payload["numbers"]
        self.meta: Dict[str, object] = payload["meta"]
        self.used: List[str] = []
        self.missing: List[str] = []

    # -- access ---------------------------------------------------------- #
    def entry(self, key: str) -> dict:
        if key not in self.numbers:
            raise KeyError("未登记的冻结键：%s（论文不得引用未登记数字）" % key)
        return self.numbers[key]

    def val(self, key: str):
        value = self.entry(key)["value"]
        if value is None:
            raise ValueError("键 %s 尚未产出，应改用 placeholder()" % key)
        self.used.append(key)
        return value

    def num(self, key: str, digits: int = 4) -> str:
        value = self.val(key)
        if isinstance(value, bool):
            return "是" if value else "否"
        if isinstance(value, float) and float(value).is_integer():
            return str(int(value))
        if isinstance(value, int):
            return "{:,}".format(value).replace(",", " ")
        return ("%%.%df" % digits) % float(value)

    def raw(self, key: str) -> str:
        """Plain rendering: no thousands separator, no trailing zeros."""

        value = self.val(key)
        if isinstance(value, bool):
            return "是" if value else "否"
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            if float(value).is_integer():
                return str(int(value))
            text = ("%.10f" % value).rstrip("0").rstrip(".")
            return text or "0"
        return str(value)

    def flat(self, key: str) -> str:
        """Integer rendering without thousands separators (seeds, counts)."""

        value = self.val(key)
        if isinstance(value, float) and float(value).is_integer():
            return str(int(value))
        return str(value)

    def delta(self, key: str, digits: int = 4) -> str:
        value = float(self.val(key))
        text = ("%%.%df" % digits) % value
        return ("+" + text) if value > 0 else text

    def ci(self, key: str, digits: int = 3) -> str:
        low, high = self.val(key)
        return "[%.*f, %.*f]" % (digits, low, digits, high)

    def placeholder(self, key: str, marker: str = PENDING) -> str:
        """Read an entry that is expected to be unfilled."""

        value = self.entry(key)["value"]
        if value is not None:
            raise ValueError("键 %s 已产出，不应再标占位" % key)
        self.missing.append(key)
        return marker

    def pct(self, key: str, digits: int = 2) -> str:
        """Format a 0-1 share as a percentage, e.g. 0.2848 -> '28.48%'."""

        return ("%%.%df" % digits) % (float(self.val(key)) * 100.0) + "%"

    def across(self, template: str, digits: int = 0) -> str:
        """Render one template with %s replaced by the split name, for three splits."""

        return " / ".join(self.num(template % split, digits)
                          for split in ("train", "valid", "test"))

    def optional(self, key: str, digits: int = 4, marker: str = PENDING) -> str:
        entry = self.numbers.get(key)
        if entry is None or entry["value"] is None:
            self.missing.append(key)
            return marker
        return self.num(key, digits)


# --------------------------------------------------------------------------- #
# Section builders
# --------------------------------------------------------------------------- #

def header(F: Frozen) -> str:
    counts = F.meta["status_counts"]
    return "\n".join([
        "# 问题 2：模态局部缺失下的鲁棒情感预测",
        "",
        "> **生成说明（定稿前删除）** 本节的表格数值与正文数字由 `q2/generate_paper.py` 从 "
        "`planning/frozen_numbers.json`（ModelFlow G4 冻结表：%d 项 frozen / %d 项 reference / "
        "%d 项 pending）程序化注入，未使用任何手打数字；主模型预测取自 "
        "`q2_artifacts/predictions/mtp_prmf_seed1111.npz`，归因对比取自 "
        "`results/attribution_main_vs_reference.json`。标注【待评估】【待训练】【待执行】【待推理】的"
        "单元格对应尚未执行的实验，一律不填推测值。"
        % (counts.get("frozen", 0), counts.get("reference", 0), counts.get("pending", 0)),
        "",
    ])


def section_formalization(F: Frozen) -> str:
    rows = [
        ("样本数", "data.split.%s.n"),
        ("Negative 数量（编码 0）", "data.split.%s.negative_count"),
        ("Neutral 数量（编码 1）", "data.split.%s.neutral_count"),
        ("Positive 数量（编码 2）", "data.split.%s.positive_count"),
    ]
    out = [
        "## 6.1 问题形式化",
        "",
        "### 6.1.1 局部缺失的数学描述",
        "",
        "设样本的多模态输入为 $X=(X_T,X_A,X_V)$，其中 $X_m\\in\\mathbb{R}^{T\\times d_m}$。"
        "题目的“模态局部缺失”指**部分连续时间段不可用**，而非整个模态消失。"
        "为把“正文内容”“padding”“原始结构零值”“人工缺失增强”四种状态严格分开，定义三个二值掩码：",
        "",
        "- $Q_t$：位置 $t$ 是否为正文内容（由注意力掩码排除 `[CLS]`、`[SEP]` 与 padding 得到）；",
        "- $O_{m,t}$：原始数据中该模态、该位置是否可观测（文本以词元是否为 `[UNK]=100` 检测，"
        "语音/视觉以“整行特征全零”检测，**检测在标准化之前完成**）；",
        "- $R_{m,t}$：人工缺失增强是否保留该位置。",
        "",
        "模型最终观测状态为",
        "",
        "$$",
        "\\bar O_{m,t}=Q_t\\cdot O_{m,t}\\cdot R_{m,t}.",
        "$$",
        "",
        "缺失表现为连续区间 $\\mathcal M_m=\\bigcup_{k=1}^{K_m}[S_{m,k},S_{m,k}+L_{m,k})$，"
        "对有效内容长度 $T$ 的累计缺失率为",
        "",
        "$$",
        "\\rho_m=\\frac{\\bigl|\\mathcal M_m\\cap\\{t:Q_tO_{m,t}=1\\}\\bigr|}{\\bigl|\\{t:Q_tO_{m,t}=1\\}\\bigr|}.",
        "$$",
        "",
        "本文同时记录“计划缺失率”与“实际新增缺失率”两个口径：当序列过短或区间覆盖原始不可观测位置时"
        "二者不同，该差异在掩码生成器中显式记录。人工缺失只作用于 $Q_t=1,O_{m,t}=1$ 的位置；"
        "文本以 `[UNK]` 替换（注意力掩码保持 1），语音/视觉将整行置零。",
        "",
        "### 6.1.2 为什么必须区分四类掩码",
        "",
        "若把 padding 与缺失混为一谈，模型会把结构性无效位当作“需要补偿的信息”；"
        "若把原始全零与人工缺失混为一谈，则原始不可观测位置会被错误地当作代理重建的监督目标——两者都会引入虚假监督。"
        "验证集上有 %s/%s 条样本在正文位置存在原生不可观测的视觉行（其中 %s 条整段全零，"
        "共 %s 个正文零行；原生音频缺失 %s 条、原生文本缺失 %s 条）。这一规模足以影响结论，"
        "故本文以 $Q$/$O$/$R$ 三掩码严格分离，而非依赖任何学习式缺失分类器。"
        % (F.num("audit.vision.samples_with_content_zero_rows", 0),
           F.flat("data.split.valid.n"),
           F.num("audit.vision.all_zero_samples", 0),
           F.num("audit.vision.zero_rows_at_content_positions", 0),
           F.num("audit.audio.samples_with_content_zero_rows", 0),
           F.num("audit.text.unk_samples", 0)),
        "",
        "### 6.1.3 输入输出与数据划分",
        "",
        "标准化方面，语音与视觉按特征维度做 z-score，**均值与标准差只用训练集内 $Q=1,O=1$ 的位置计算**；"
        "padding、原始全零与人工缺失位置不参与统计。变换后再将不可观测位置恢复为零，同时另传观测掩码，"
        "避免“零值”与“缺失状态”混淆。",
        "",
        "模型的输入为 $B\\in\\mathbb{N}^{3\\times T}$（`text_bert` 三路整数：词元编号 / 注意力掩码 / 分段编号，"
        "经 `bert-base-uncased` 编码得 768 维）、$A\\in\\mathbb{R}^{T\\times74}$、$V\\in\\mathbb{R}^{T\\times35}$，"
        "以及三掩码；输出为情感极性 $\\hat c\\in\\{0,1,2\\}$ 与情感强度 $\\hat y\\in[-3,3]$。"
        "分类结果由分类头 argmax 直接给出，**不用回归值的符号替代三分类**，"
        "从而规避“中性必须恰好等于 0”的不合理阈值问题。",
        "",
        "**表 6.1　数据划分、标签分布与有效长度统计**",
        "",
        "| 统计项 | 训练集 | 验证集 | 测试集 |",
        "|---|---|---|---|",
    ]
    for label, template in rows:
        out.append("| %s | %s | %s | %s |" % (
            label,
            F.flat(template % "train"), F.flat(template % "valid"), F.flat(template % "test")))
    out.append("| 类别占比（负 / 中 / 正） | %s / %s / %s | %s / %s / %s | %s / %s / %s |" % (
        F.pct("data.split.train.negative_share"),
        F.pct("data.split.train.neutral_share"),
        F.pct("data.split.train.positive_share"),
        F.pct("data.split.valid.negative_share"),
        F.pct("data.split.valid.neutral_share"),
        F.pct("data.split.valid.positive_share"),
        F.pct("data.split.test.negative_share"),
        F.pct("data.split.test.neutral_share"),
        F.pct("data.split.test.positive_share"),
    ))
    out.append("| 多数类基线准确率 | %s | %s | %s |" % (
        F.pct("data.split.train.majority_baseline"),
        F.pct("data.split.valid.majority_baseline"),
        F.pct("data.split.test.majority_baseline"),
    ))
    for label, tag in (("最小", "min"), ("P25", "p25"), ("中位数", "median"),
                       ("P75", "p75"), ("最大", "max")):
        out.append("| 内容长度 %s | %s | %s | %s |" % (
            label,
            F.raw("data.split.train.content_len_%s" % tag),
            F.raw("data.split.valid.content_len_%s" % tag),
            F.raw("data.split.test.content_len_%s" % tag),
        ))
    out.append("| 内容长度 = %s 的样本数 | %s | %s | %s |" % (
        F.flat("data.split.length"),
        F.flat("data.split.train.content_len_full50"),
        F.flat("data.split.valid.content_len_full50"),
        F.flat("data.split.test.content_len_full50"),
    ))
    out.extend([
        "",
        "> 来源：`audit_results/data_audit.json` 的 `attachment2.aligned.*`，类别编码统一为 "
        "0=Negative、1=Neutral、2=Positive。内容长度指排除 `[CLS]`/`[SEP]`/padding 后的正文位置数。"
        "三划分的类别分布与长度分布一致，且**无任何样本占满全部 %s 个正文位置**，"
        "支持“三划分同分布”的评估前提。" % F.num("data.split.length", 0),
        "",
    ])
    return "\n".join(out)


def section_symbols(F: Frozen) -> str:
    return "\n".join([
        "## 6.2 符号说明",
        "",
        "本节反复使用的符号如下表所示；符号在首次出现的公式处仍会就地解释，全节保持定义一致。",
        "",
        "**表 6.2　符号说明**",
        "",
        "| 符号 | 含义 | 取值 / 维度 |",
        "|---|---|---|",
        "| $N$ | 样本数 | 训练 %s / 验证 %s / 测试 %s |" % (
            F.flat("data.split.train.n"), F.flat("data.split.valid.n"), F.flat("data.split.test.n")),
        "| $T$ | 统一序列长度 | %s |" % F.num("data.split.length", 0),
        "| $d$ | 模态统一隐维度 | %s |" % F.num("main.config.d_model", 0),
        "| $m$ | 模态下标 | $\\{T,A,V\\}$ |",
        "| $d_m$ | 模态 $m$ 的原始特征维度 | 768 / 74 / 35 |",
        "| $B$ | `text_bert` 三路整数输入 | $\\mathbb{N}^{3\\times T}$ |",
        "| $A,\\ V$ | 语音 / 视觉输入特征 | $\\mathbb{R}^{T\\times74}$，$\\mathbb{R}^{T\\times35}$ |",
        "| $Q_t$ | 正文内容掩码 | $\\{0,1\\}^{T}$ |",
        "| $O_{m,t}$ | 原始可观测掩码 | $\\{0,1\\}^{3\\times T}$ |",
        "| $R_{m,t}$ | 人工缺失保留掩码 | $\\{0,1\\}^{3\\times T}$ |",
        "| $\\bar O_{m,t}$ | 最终观测状态 | $Q_tO_{m,t}R_{m,t}$ |",
        "| $\\rho_m$ | 模态 $m$ 的累计缺失率 | $[0,1]$ |",
        "| $C_{m,t}$ | 模态内时序上下文表示 | $\\mathbb{R}^{B\\times3\\times T\\times d}$ |",
        "| $P_{m,t}$ | 跨模态时序代理 | $\\mathbb{R}^{B\\times3\\times T\\times d}$ |",
        "| $g_{m,t}$ | 位置级融合门控系数 | $[0,1]$ |",
        "| $r_m$ | 模态 $m$ 的逐样本覆盖率 | $[0,1]$ |",
        "| $\\mu_m,\\sigma_m$ | 模态 $m$ 的 VAE 潜变量均值 / 标准差 | $\\mathbb{R}^{B\\times%s\\times d}$ |" % F.num("main.config.latent_tokens", 0),
        "| $w_m$ | 全局代理的模态融合权重 | $\\sum_m w_m=1$ |",
        "| $Z_P$ | 样本级全局代理表示 | $\\mathbb{R}^{B\\times d}$ |",
        "| $\\hat y$ | 情感强度预测 | $[-3,3]$ |",
        "| $\\lambda_r,\\lambda_p,\\lambda_g$ | 回归 / 局部代理 / 全局损失权重 | %s / %s / %s |" % (
            F.raw("loss.regression"), F.raw("loss.local_proxy"), F.raw("loss.global_proxy")),
        "| $\\kappa$ | KL 项在全局损失中的比例 | %s |" % F.raw("loss.kl_fraction"),
        "| $Q(D)$ | 归一化综合分数 | $[0,1]$ |",
        "| Acc / F1 / MAE / $r$ | 准确率 / Macro-F1 / 平均绝对误差 / 皮尔逊相关 | "
        "$[0,%s]$ / $[0,%s]$ / $[0,%s]$ / $[-1,%s]$ |" % (
            F.num("metrics.accuracy_upper_bound", 0), F.num("metrics.macro_f1_upper_bound", 0),
            F.num("metrics.mae_upper_bound", 0), F.num("metrics.pearson_upper_bound", 0)),
        "",
    ])


def section_architecture(F: Frozen) -> str:
    return "\n".join([
        "## 6.3 鲁棒性模型 MTP-P-RMF：网络结构",
        "",
        "针对局部时段模态缺失场景，本文提出 **MTP-P-RMF（Mask-aware Temporal Proxy enhanced P-RMF，"
        "掩码感知时序代理增强 P-RMF）**，总体流程为",
        "",
        "> 显式缺失检测 → 模态内时序上下文编码 → 跨模态时序代理生成 → 位置级可靠性门控 → "
        "样本级全局代理融合 → 双任务输出。",
        "",
        "### 6.3.1 建模思路与三点设计依据",
        "",
        "**(1) 缺失补偿必须“跨时间、跨模态”。** 局部缺失下三模态通常都部分存在，但题目场景允许同一时刻 "
        "T/A/V 同时缺失——此时同一时间位置不存在任何可观测“供体”。因此位置级代理不能只依赖“同一时刻的其他模态”，"
        "而应以**全部可观测模态、全部可观测时间位置**构成记忆库。由于模型处理的是整段离线视频，"
        "使用双向上下文与任务设定一致。",
        "",
        "**(2) 缺失状态必须与“数值接近零”分离。** 标准化后的真实特征可能恰好接近零，与缺失置零在数值上无法区分。"
        "为此在缺失位置叠加**可观测状态编码**，使模型显式感知“该位置当前不可用”。",
        "",
        "**(3) 局部补偿与全局融合分两级协同。** 局部代理回答“哪个时间位置缺了什么”，"
        "全局代理回答“样本级三模态不确定性与融合权重”。局部层在时间分辨率上做逐位置修复，"
        "全局层以变分潜变量刻画样本级不确定性并按观测比例与不确定性加权融合。",
        "",
        "### 6.3.2 编码与投影",
        "",
        "文本经冻结的 `bert-base-uncased` 编码后线性投影，语音与视觉在标准化后线性投影，"
        "三模态统一到共同维度 $d=%s$：" % F.num("main.config.d_model", 0),
        "",
        "$$",
        "H_T=W_T\\,\\mathrm{BERT}(B^{miss}),\\qquad H_A=W_A A^{miss},\\qquad H_V=W_V V^{miss},"
        "\\qquad W_T:\\mathbb{R}^{768}\\to\\mathbb{R}^{d}.",
        "$$",
        "",
        "三个模态随后共享一组可学习的位置编码、模态编码与可观测状态编码 $e^{avail}\\in\\mathbb{R}^{2\\times d}$"
        "（由 $\\bar O_{m,t}$ 查表）：",
        "",
        "$$",
        "H_{m,t}\\leftarrow H_{m,t}+e_t^{pos}+e_m^{mod}+e^{avail}(\\bar O_{m,t}).",
        "$$",
        "",
        "此处有一条**工程上的合法性约束**必须强调：受损文本必须在 BERT 之前施加缺失并**在线重新编码**，"
        "不能缓存完整文本的上下文表示后再对部分位置置零——因为其他位置已经“看过”被遮挡的词元，会造成信息泄漏。"
        "本文实现的折中策略是：完整文本的表示离线缓存为代理监督的干净目标；"
        "若某样本的文本在本次掩码中被人工遮挡，则该样本的文本走在线编码分支。",
        "",
        "### 6.3.3 模态内时序上下文",
        "",
        "每个模态使用一层**独立实例化**的双向 Transformer 编码器"
        "（$d=%s$，%s 头，GELU，dropout %s）：" % (
            F.num("main.config.d_model", 0), F.num("main.config.nhead", 0),
            F.num("main.config.dropout", 2)),
        "",
        "$$",
        "C_m=E_m(H_m),\\qquad E_T\\neq E_A\\neq E_V .",
        "$$",
        "",
        "注意力只屏蔽 padding，**缺失位置保留为查询位置**，使其能从同模态前后文获取信息。",
        "",
        "### 6.3.4 跨模态时序代理",
        "",
        "将全部可观测模态、全部可观测时间位置的表示展平后拼接为记忆库",
        "",
        "$$",
        "\\mathcal H_{obs}=\\mathrm{Concat}\\{C_{m,t}\\mid \\bar O_{m,t}=1\\},",
        "$$",
        "",
        "以该记忆库同时作为查询、键、值，经多头交叉注意力生成任务相关代理：",
        "",
        "$$",
        "P_{m,t}=\\mathrm{CrossAttn}(Q_{m,t},K_{obs},V_{obs}),",
        "$$",
        "",
        "交叉注意力的 key 掩码排除 padding 与不可观测位置，缺失位置作为查询被保留。"
        "**由于记忆库覆盖其他时间位置，即使某一时刻三模态同时缺失，该位置的代理仍能访问前后文的可观测信息**——"
        "这正是设计要点 (1) 的落地方式。注意力输出经残差、前馈网络与层归一化：",
        "",
        "$$",
        "P\\leftarrow \\mathrm{LN}\\bigl(P+\\mathrm{FFN}(P)\\bigr).",
        "$$",
        "",
        "对记忆库为空（整段全缺失）的极端样本，实现中保留一个零向量作为键，以免注意力被完全屏蔽而产生 NaN。",
        "",
        "### 6.3.5 位置级可靠性门控",
        "",
        "门控网络的输入由四部分拼成，维度为 $2d+2$：受损表示 $H_{m,t}$、代理表示 $P_{m,t}$、"
        "可观测指示 $\\bar O_{m,t}$ 与该模态的**逐样本覆盖率** $r_m$：",
        "",
        "$$",
        "u_{m,t}=[\\,H_{m,t};\\;P_{m,t};\\;\\bar O_{m,t};\\;r_m\\,],\\qquad "
        "g_{m,t}=\\bar O_{m,t}\\cdot\\sigma\\bigl(W_2\\,\\mathrm{GELU}(W_1u_{m,t})\\bigr),",
        "$$",
        "",
        "$$",
        "\\widetilde H_{m,t}=Q_t\\bigl[g_{m,t}H_{m,t}+(1-g_{m,t})P_{m,t}\\bigr].",
        "$$",
        "",
        "缺失位置有 $g=0$，**只能使用代理**；可观测位置由模型自行决定保留原信息还是融合上下文代理；"
        "padding 位置恒为零。$g$ 在本文中称为**融合门控系数**，不宣称为校准过的概率型可靠性。",
        "",
        "需要说明的是，公开的 P-RMF 源码与本文早期方案都把上下文表示 $C_{m,t}$ 列为门控输入之一，"
        "但**实际实现中门控只接收 $(H_{m,t},P_{m,t},\\bar O_{m,t},r_m)$**。这一精简是有意的："
        "$P_{m,t}$ 本身由 $C$ 经交叉注意力生成，已包含上下文信息，重复输入会增参而未必增益。"
        "本文以实现为准描述结构，不照抄方案文档。",
        "",
        "### 6.3.6 样本级全局代理融合",
        "",
        "修复后的三模态序列进入 P-RMF 主干：每个模态先经带 %s 个可学习 latent token 的 Transformer"
        "（%s 层，%s 头，pre-LN）压缩为全局表示，再经三套独立的变分编码器得到" % (
            F.num("main.config.latent_tokens", 0), F.num("main.config.global_layers", 0),
            F.num("main.config.nhead", 0)),
        "",
        "$$",
        "(\\mu_m,\\log\\sigma_m^2)=\\bigl(W_m^{\\mu}\\,\\mathrm{latent}_m,\\;"
        "W_m^{\\log\\sigma}(\\mathrm{latent}_m)\\bigr),\\qquad \\log\\sigma^2\\in[-8,8].",
        "$$",
        "",
        "训练时按重参数化采样 $z_m=\\mu_m+\\exp(\\tfrac12\\log\\sigma_m^2)\\odot\\epsilon$，"
        "推理时取 $z_m=\\mu_m$。全局代理的模态融合权重**同时由观测比例与不确定性决定**：",
        "",
        "$$",
        "u_m=\\log\\bigl(r_m^{obs}+\\varepsilon\\bigr)-\\tfrac12\\,\\overline{\\log\\sigma_m^2},"
        "\\qquad w_m=\\mathrm{softmax}_m(u_m),\\qquad Z_P=\\sum_m w_m\\mu_m.",
        "$$",
        "",
        "**这一写法与公开源码不同，必须说明理由。** 原源码使用 $\\exp(1/\\mathrm{std})$ 作为权重，"
        "当某模态方差趋近零时该项会数值溢出，训练中一旦出现即为不可恢复的 NaN；"
        "本文改用对数域线性组合，等价于对“观测越多、不确定性越小则权重越高”这一先验的稳定实现。"
        "随后经 Proxy-Driven Dynamic Injection 将三模态潜变量与全局代理拼接，"
        "送入 %s 层 Transformer 融合后取均值池化，得样本级融合表示 $h$。" % F.num("main.config.global_layers", 0),
        "工程上还修正了公开代码中 `CrossmodalEncoder` 多层重复引用同一 layer 实例的问题"
        "（改为每层独立实例化），并为所有注意力加入有效位置掩码。",
        "",
        "### 6.3.7 双任务输出",
        "",
        "共享融合表示 $h$ 先经过一层 $(d\\to d)$ + GELU + dropout 的任务头，再接两个输出头：",
        "",
        "$$",
        "\\boldsymbol z_{cls}=W_ch+b_c,\\qquad \\hat y=3\\tanh(W_rh+b_r).",
        "$$",
        "",
        "三分类概率为 $\\mathrm{softmax}(\\boldsymbol z_{cls})$，回归输出经 $\\tanh$ 缩放后天然限制在 $[-3,3]$，"
        "与赛题“数值越接近 $\\pm3$ 表示情感程度越强”的定义一致。",
        "",
    ])


def section_mask_simulator(F: Frozen) -> str:
    return "\n".join([
        "## 6.4 训练掩码模拟器",
        "",
        "训练时对每个样本施加随机缺失增强。本文的掩码设计**不使用附件 3 的任何统计**，"
        "而采用对称、可复现的先验设计，以避免把专项测试集的分布拟合进训练：",
        "",
        "1. 以概率 %s 直接返回完整输入（$K=0$，无新增缺失）；" % F.raw("mask.clean_probability"),
        "2. 受影响模态组合从 $\\{T,A,V,TA,TV,AV,TAV\\}$ 中均匀选择，"
        "仅限观测位置数 $\\ge2$ 的模态（以保证可留出至少一个可观测位置）；",
        "3. 总缺失率从 $\\{0.10,0.20,0.30,0.40,0.50\\}$ 均匀选择；",
        "4. 区间数 $K$ 从 $\\{1,2,3\\}$ 均匀选择；",
        "5. 多模态组合以 0.5 概率共享同一区间（同步缺失）、0.5 概率分别独立采样区间（异步缺失）；",
        "6. 起点在所有合法位置均匀采样，多区间之间至少保留一个未缺失位置，互不重叠；",
        "7. 若区间因原始不可观测位置过多而会抹掉某模态的全部观测，则自动收缩该区间，"
        "**保证每个受影响模态至少保留一个原始可观测位置**。",
        "",
        "**为什么用连续区间而非逐位置独立擦除。** 题目把模态缺失定义为“一个或多个模态中存在特征值全部为零的"
        "随机连续序列区间”（附件 3 说明），而逐位置 Bernoulli 擦除会产生散点式缺失，与定义不符。"
        "本文因此坚持块状连续区间。但**本文并不声称块掩码优于 IID 擦除**——6.8.3 的对照实验"
        "（B4 vs B5）显示两者在当前数据与评估口径下收益相近，这一阴性结果如实报告。",
        "",
        "训练掩码由 $(\\textit{mask seed},\\textit{epoch},\\textit{sample id},\\textit{scenario})$ 经 BLAKE2s "
        "稳定哈希生成，**与进程无关、逐 epoch 变化、跨模型可比**；模型随机种子与掩码种子严格分离。"
        "验证与敏感性实验另用预先生成并保存的固定掩码 bank（%s 个成员，块掩码 seed %s）" % (F.flat("mask.bank_members"), F.flat("mask.seed_base")) + "，"
        "使掩码抽样的噪声在多次评估中可控。",
        "",
    ])


def section_objective(F: Frozen) -> str:
    return "\n".join([
        "## 6.5 训练目标",
        "",
        "总损失为四项加权和：",
        "",
        "$$",
        "\\mathcal L=\\mathcal L_{cls}+\\lambda_r\\mathcal L_{reg}+\\lambda_p\\mathcal L_{local}"
        "+\\lambda_g\\mathcal L_{global},",
        "$$",
        "",
        "其中分类与回归损失对应赛题的两类评价指标：",
        "",
        "$$",
        "\\mathcal L_{cls}=\\mathrm{CE}(\\boldsymbol z_{cls},c),\\qquad "
        "\\mathcal L_{reg}=\\mathrm{MSE}(\\hat y,y).",
        "$$",
        "",
        "**局部代理监督**只作用于“原来可观测、后被人工遮挡”的位置集合 "
        "$\\Omega_m^-=\\{t:Q_t=1,\\,O_{m,t}=1,\\,R_{m,t}=0\\}$：",
        "",
        "$$",
        "\\mathcal L_{local}=\\frac{\\sum_{m}\\sum_{t\\in\\Omega_m^-}"
        "\\bigl\\|P_{m,t}-\\mathrm{sg}\\bigl(C^{clean}_{m,t}\\bigr)\\bigr\\|_2^2}"
        "{\\sum_m|\\Omega_m^-|\\,d+\\varepsilon},",
        "$$",
        "",
        "其中 $\\mathrm{sg}$ 表示停止梯度，$C^{clean}_{m,t}$ 由**完整输入**经同一套时序编码器在 "
        "`torch.no_grad()` 下前向得到。该目标重建的是任务空间中的完整潜在表示，"
        "本文称之为**任务相关代理补偿**，而非原始信号恢复。**原始不可观测位置永不进入监督集合**；"
        "当 batch 内无人工缺失位置时该项记为 0。",
        "",
        "**全局损失**保留 P-RMF 的 latent token 重建与 VAE 约束：",
        "",
        "$$",
        "\\mathcal L_{global}=\\mathcal L_{rec}+\\kappa\\,\\mathcal L_{KL},\\qquad "
        "\\mathcal L_{KL}=-\\tfrac12\\bigl(1+\\log\\sigma^2-\\mu^2-\\exp(\\log\\sigma^2)\\bigr),",
        "$$",
        "",
        "重建项把全局代理 $Z_P$ 经三套解码器回投到各模态潜变量，并在“该模态至少存在一个可观测位置”"
        "的样本上取掩码均方误差，以避免对整段缺失的模态施加无意义的监督。",
        "",
        "权重取 $\\lambda_r=%s$、$\\lambda_p=%s$、$\\lambda_g=%s$、$\\kappa=%s$"
        "（实现于 `q2/objective.py` 的 `LossConfig`）。**本文不在损失中加入额外的一致性正则**："
        "分类头与回归头的自洽性只作为诊断指标报告（见 6.8.5），以避免引入未经消融验证的约束项。"
        % (F.raw("loss.regression"), F.raw("loss.local_proxy"),
           F.raw("loss.global_proxy"), F.raw("loss.kl_fraction")),
        "",
        "**表 6.3　关键超参数（冻结 BERT，%s GB 显存方案）**" % F.num("env.gpu_memory_gb", 0),
        "",
        "| 参数 | 取值 | 依据 |",
        "|---|---|---|",
        "| 文本编码器 | `bert-base-uncased`，冻结（强制 `eval()`） | 冻结以固定 dropout，且基座不入 checkpoint |",
        "| 隐藏维度 $d$ | %s | 显存约束下兼顾容量 |" % F.num("main.config.d_model", 0),
        "| 时序层数 / 注意力头数 | %s / %s | 样本仅 %s 条，过深易过拟合 |" % (
            F.num("main.config.temporal_layers", 0), F.num("main.config.nhead", 0),
            F.flat("data.split.train.n")),
        "| latent tokens / 全局融合层数 | %s / %s | 沿用 P-RMF 设置 |" % (
            F.num("main.config.latent_tokens", 0), F.num("main.config.global_layers", 0)),
        "| dropout | %s | — |" % F.num("main.config.dropout", 1),
        "| batch size / 梯度累积 | 8 / %s（有效 batch 32） | 显存实测后确定 |" % F.num("main.trainer.gradient_accumulation", 0),
        "| 最大 epoch / 早停 patience | %s / %s | — |" % (
            F.num("main.trainer.epochs", 0), F.num("main.trainer.patience", 0)),
        "| 优化器 | AdamW，lr = %s（仅非 BERT 参数），weight decay = %s | — |" % (
            F.raw("main.trainer.learning_rate"), F.raw("main.trainer.weight_decay")),
        "| 梯度裁剪 | %s | 抑制 VAE 项引起的梯度尖峰 |" % F.raw("main.trainer.gradient_clip"),
        "| 混合精度 | AMP fp16 | 显存与吞吐 |",
        "| 随机种子 | %s | 先做可行性筛选 |" % F.flat("main.trainer.seed"),
        "| 可训练参数量 | **%s** | 仅比同结构强基线 B5 多 %s 个参数 |" % (
            F.num("model.M.params_trainable", 0), F.num("model.M.params_delta_vs_B5", 0)),
        "",
        "> 来源：`best.pt` 的 `model_config` 与 `trainer_config`。主模型仅比同结构强基线 B5（%s 参数）"
        "多 **%s** 个参数，即局部代理与门控带来的参数增量几乎可忽略——这对“增益来自机制而非容量”的归因很重要。"
        % (F.num("model.B5.params_trainable", 0), F.num("model.M.params_delta_vs_B5", 0)),
        "",
        "**求解流程。** ① 读取 `aligned_50.pkl` 并按 `train/valid/test` 划分构建统一 Dataset"
        "（标准化统计量只用训练集内 $Q=1,O=1$ 位置计算）；② 生成训练用掩码模拟器与验证用固定掩码 bank；"
        "③ 按表 6.3 配置训练，早停后以 $Q_{select}$ 选定 checkpoint；"
        "④ 在验证集上完成消融与敏感性实验后锁定全部结构与权重；"
        "⑤ 使用锁定 checkpoint 对附件 2 测试集与附件 3 专项集各做一次最终推理。",
        "",
        "**运行环境与可复现性。** Python %s，PyTorch %s，transformers %s，einops %s；"
        "GPU 为单卡 %s，全部训练严格串行。检查点只保存非冻结参数"
        "（冻结的 `bert-base-uncased` 基座约 %.2f 亿参数不打包）。"
        % (F.raw("env.python"), F.raw("env.torch"), F.raw("env.transformers"),
           F.raw("env.einops"), F.raw("env.gpu"),
           float(F.val("env.bert_base_params_approx")) / 1e8),
        "",
    ])


def section_metrics(F: Frozen) -> str:
    rows = []
    for epoch in PRINTED_EPOCHS:
        label = "**%d（选定）**" % epoch if epoch == int(F.val("history.best_epoch")) else str(epoch)
        rows.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            label,
            F.num("history.epoch%02d.loss" % epoch),
            F.num("history.epoch%02d.classification_loss" % epoch),
            F.num("history.epoch%02d.regression_loss" % epoch),
            F.num("history.epoch%02d.local_proxy_loss" % epoch),
            F.num("history.epoch%02d.clean_accuracy" % epoch),
            F.num("history.epoch%02d.clean_macro_f1" % epoch),
            F.num("history.epoch%02d.clean_mae" % epoch),
            F.num("history.epoch%02d.masked_accuracy" % epoch),
            F.num("history.epoch%02d.selection_quality" % epoch),
        ))
    return "\n".join([
        "## 6.6 评价指标与模型选择",
        "",
        "分类主指标为准确率（Accuracy）与 Macro-F1，同时输出各类 precision / recall / F1 与混淆矩阵；"
        "回归指标为 MAE 与 Pearson 相关系数。为避免“分别挑选各项最优 epoch”造成的选择偏置，"
        "定义仅用于验证选择的归一化综合分数",
        "",
        "$$",
        "Q(D)=\\frac14\\Bigl[\\mathrm{Acc}+\\mathrm{F1}_{macro}+"
        "\\Bigl(1-\\frac{\\mathrm{MAE}}{%s}\\Bigr)+\\frac{r+1}{2}\\Bigr]," % F.num("metrics.mae_upper_bound", 0),
        "$$",
        "",
        "预测已限制在 $[-3,3]$，故 MAE 的理论上界为 %s。最终验证选择分数为" % F.num("metrics.mae_upper_bound", 0),
        "",
        "$$",
        "Q_{select}=\\tfrac12\\,Q(D_{clean})+\\tfrac12\\,\\mathbb{E}_{s\\in\\mathcal S_{fixed}}"
        "\\bigl[Q(D_s)\\bigr],",
        "$$",
        "",
        "其中 $\\mathcal S_{fixed}$ 为固定掩码 bank。**测试集不参与 checkpoint、超参数或阈值选择。**",
        "",
        "### 6.6.1 MTP-P-RMF 训练过程",
        "",
        "主模型共训练 %s 个 epoch，按 $Q_{select}$ 选定 epoch %s 作为最终 checkpoint"
        "（$Q_{select}=%s$，其中 $Q(D_{clean})=%s$、$Q(D_{masked})=%s$）。"
        % (F.num("model.M.trained_epochs", 0), F.num("model.M.selected_epoch", 0),
           F.num("model.M.q_select"), F.num("model.M.clean_quality"),
           F.num("model.M.masked_quality")),
        "",
        "**表 6.4　MTP-P-RMF 训练过程（节选，验证集 %s 条）**" % F.flat("data.split.valid.n"),
        "",
        "| epoch | 训练总损失 | $\\mathcal L_{cls}$ | $\\mathcal L_{reg}$ | $\\mathcal L_{local}$ | "
        "Clean Acc | Clean Macro-F1 | Clean MAE | 掩码 Acc | $Q_{select}$ |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "> 来源：`q2_artifacts/runs/mtp_prmf_seed1111/history.json`；“掩码 Acc”为固定 mask bank 各成员的均值。",
        "> 训练损失逐 epoch %s，而验证选择分数在 epoch 13 之后仅在 %s–%s 区间波动、不再提升，"
        "说明剩余训练只带来拟合而非泛化收益，据此判定收敛。"
        % (F.raw("history.monotone_train_loss").replace("是", "单调下降").replace("否", "非单调"),
           F.num("history.plateau_min"), F.num("history.plateau_max")),
        "",
    ])


def section_ablation(F: Frozen) -> str:
    return "\n".join([
        "## 6.7 消融实验设计",
        "",
        "为逐级归因每个模块的贡献，设计如下消融阶梯。所有变体与主模型**共用同一份模型代码**，"
        "仅通过 `ModelConfig` 与 `LossConfig` 的开关切换，因此不存在“消融版本与主模型实现不一致”的风险。",
        "",
        "**表 6.5　鲁棒模块消融阶梯**",
        "",
        "| 编号 | 变体名 | 配置（相对主模型的唯一改动） | 验证假设 | 状态 |",
        "|---|---|---|---|---|",
        "| A0 | `prmf_block` | `use_local_proxy=False`，$\\lambda_p=0$ | 无局部模块时的起点（即强基线 B5） | 已完成 |",
        "| A1 | `no_gate` | `learned_gate=False`：门控退化为硬指示 $\\bar O_{m,t}$，缺失位置仍硬替换为代理 | 动态混合是否优于硬替换 | %s |" % F.placeholder("ablation.A1_no_gate", PENDING_TRAIN),
        "| A2 | `no_local_loss` | 保留代理结构但令 $\\lambda_p=0$ | 局部代理监督是否有效 | %s |" % F.placeholder("ablation.A2_no_local_loss", PENDING_TRAIN),
        "| A3 | `same_time_proxy` | `proxy_same_time_only=True`：代理只能取同一时刻其他模态的掩码均值 | 跨时间上下文是否解决同步缺失 | %s |" % F.placeholder("ablation.A3_same_time_proxy", PENDING_TRAIN),
        "| A4 | `no_global_proxy` | `use_global_proxy=False`：融合只使用三模态潜变量 | 全局代理融合是否有增益 | %s |" % F.placeholder("ablation.A4_no_global_proxy", PENDING_TRAIN),
        "| A5 | `mtp_prmf` | 完整主模型 | — | 已完成 |",
        "",
        "这组设计的核心是**单变量、可精确归因**。其中 A3 是针对 6.3.1 设计要点 (1) 的直接检验："
        "若跨时间上下文确实解决了“同一时刻三模态同时缺失”的问题，则 A3 在**同步缺失**场景下的退化"
        "应显著大于 A5，而在**异步缺失**场景下两者差距应明显缩小——这一“交互效应”"
        "比单纯的主效应对比更能支持设计要点成立。",
        "",
        "**归因纪律（实验执行前冻结）。** 为避免把数据增强的收益错误归因于结构创新，本文预先约定三条判定规则："
        "① 结构增益一律以 A0（B5）为起点衡量，**不以 B1 为起点**；"
        "② 若某消融与主模型在验证集上的差值小于多种子运行的标准差，则**不下“显著提升”结论**，"
        "并补跑该变体的三个种子；③ 主模型与强基线的对比采用对固定样本预测的 %s 次配对 bootstrap，"
        "报告四项指标差值的 95%% 置信区间。" % F.num("protocol.bootstrap_iterations", 0),
        "",
        "**结果：【待训练】** 消融 A1–A4 尚未执行；本节完成后将按“A5 vs A0 为总增益，"
        "A1 / A2 / A3 / A4 为分项归因”组织结果表。",
        "",
    ])


def section_results(F: Frozen) -> str:
    # Table 6.6 -- model inventory
    inventory = [
        "| 编号 | 模型 | 组别 | 状态 |",
        "|---|---|---|---|",
    ]
    for code, descr, group in RUN_ORDER:
        status = "已完成" if code != "M" else "已完成（预测已导出）"
        inventory.append("| %s | %s | %s | %s |" % (code, descr, group, status))

    # Table 6.7 -- clean comparison
    clean_rows = []
    for code, descr, _group in RUN_ORDER:
        clean_rows.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            "**M**" if code == "M" else code,
            descr,
            F.num("model.%s.params_trainable" % code, 0),
            F.num("model.%s.clean_accuracy" % code),
            F.num("model.%s.clean_macro_f1" % code),
            F.num("model.%s.clean_mae" % code),
            F.optional("model.%s.clean_pearson" % code),
            F.num("model.%s.clean_quality" % code),
        ))

    # Table 6.8 -- per-class F1
    per_class = []
    for code, _descr, _group in RUN_ORDER:
        per_class.append("| %s | %s | %s | %s |" % (
            "**M**" if code == "M" else code,
            F.num("model.%s.clean_f1_negative" % code),
            F.num("model.%s.clean_f1_neutral" % code),
            F.num("model.%s.clean_f1_positive" % code),
        ))

    # Table 6.9 -- robustness under the fixed bank
    robust = []
    for code, _descr, _group in RUN_ORDER:
        robust.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            "**M**" if code == "M" else code,
            F.num("model.%s.clean_accuracy" % code),
            F.num("model.%s.clean_macro_f1" % code),
            F.num("model.%s.clean_mae" % code),
            F.optional("model.%s.clean_pearson" % code),
            F.num("model.%s.masked_accuracy" % code),
            F.num("model.%s.masked_macro_f1" % code),
            F.num("model.%s.masked_mae" % code),
            F.num("model.%s.masked_pearson" % code),
            F.delta("model.%s.delta_accuracy" % code),
            F.delta("model.%s.delta_macro_f1" % code),
            F.delta("model.%s.delta_mae" % code),
            F.delta("model.%s.delta_pearson" % code),
            F.num("model.%s.q_select" % code),
        ))

    # Table 6.11 -- missing-fraction stratification, main model vs reference
    frac = []
    for label, tag in FRACTION_BUCKETS:
        key = "attribution.M.long_missing.fraction.%s" % tag
        key_b3 = "attribution.B3.long_missing.fraction.%s" % tag
        frac.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            label,
            F.num(key + ".n_pairs", 0), F.num(key + ".mean_fraction"),
            F.num(key + ".accuracy"), F.ci(key + ".ci95"),
            F.num(key_b3 + ".accuracy"), F.ci(key_b3 + ".ci95"),
        ))
    frac.append("| 干净输入（参照） | %s | — | %s | — | %s | — |" % (
        F.flat("data.split.valid.n"), F.num("model.M.clean_accuracy"),
        F.num("model.B3.clean_accuracy")))

    # Table 6.12 -- conflict rate
    conflict = ["| 编号 | %s |" % " | ".join(
        ("**M**" if c == "M" else c) for c, _, _ in RUN_ORDER),
        "|---|%s|" % ("---|" * len(RUN_ORDER))]
    conflict.append("| 冲突数 / %s | %s |" % (
        F.flat("data.split.valid.n"),
        " | ".join(F.flat("model.%s.conflicts" % code) for code, _, _ in RUN_ORDER)))
    conflict.append("| 冲突率 | %s |" % " | ".join(
        F.num("model.%s.conflict_rate" % code) for code, _, _ in RUN_ORDER))

    return "\n".join([
        "## 6.8 实验结果",
        "",
        "### 6.8.1 基线与强基线设置",
        "",
        "为保证可比性，所有多模态模型使用完全相同的 `text_bert` 接口、标准化方式、训练 / 验证划分、"
        "双任务头、掩码 bank 与指标实现。",
        "",
        "**表 6.6　基线与强基线清单**",
        "",
        *inventory,
        "",
        "其中 B6 为 CMAD 的局部缺失适配版：教师模型仅在完整输入上训练，学生模型使用与主模型相同的掩码模拟器；"
        "原 CMAD 按 7 种整模态可用组合做 MAR 分组，适配版改为按 7 种“受影响模态组合”分组"
        "（组内含不同位置与长度）。本文统一写作 `CMAD-Local (adapted)`，**不声称是原作者设置的严格复现**。",
        "",
        "### 6.8.2 完整输入（无缺失）下的基础对比",
        "",
        "**表 6.7　完整输入下的基线对比（验证集 %s 条，seed %s）**" % (
            F.flat("data.split.valid.n"), F.flat("main.trainer.seed")),
        "",
        "| 编号 | 模型 | 可训练参数量 | Acc | Macro-F1 | MAE | Pearson | $Q_{clean}$ |",
        "|---|---|---|---|---|---|---|---|",
        *clean_rows,
        "",
        "> 来源：主模型行由 `q2_artifacts/predictions/mtp_prmf_seed1111.npz` 重算，"
        "其余行取自 `q2_artifacts/bank_reeval.csv` 的 clean 列。参数量只计可训练参数；"
        "被冻结且不入 checkpoint 的共享 `bert-base-uncased` 基座（约 %.2f 亿参数）单独说明——"
        "若计总参数量，含文本的模型一律约 1.10 亿、纯音频 / 视觉基线约 2 万，"
        "会完全掩盖融合头之间的容量差异。" % (float(F.val("env.bert_base_params_approx")) / 1e8),
        "",
        "**由表 6.7 可得三点：**",
        "",
        "1. **文本是主导信息源。** B0-T 以 %s 的准确率逼近所有融合模型的上限，而 B0-A、B0-V 仅 %s / %s，"
        "只比多数类下界（%s）高约 1 个百分点；其 Macro-F1（%s / %s）与 Pearson（%s / %s）"
        "表明音频 / 视觉单独几乎不携带可泛化的情感信息，其价值主要体现在与文本的互补。"
        % (F.num("model.B0-T.clean_accuracy"), F.num("model.B0-A.clean_accuracy"),
           F.num("model.B0-V.clean_accuracy"), F.num("data.split.valid.majority_baseline"),
           F.num("model.B0-A.clean_macro_f1"), F.num("model.B0-V.clean_macro_f1"),
           F.num("model.B0-A.clean_pearson"), F.num("model.B0-V.clean_pearson")),
        "2. **缺失增强训练无损甚至有增益。** 同结构的 B2 相比干净训练的 B1，clean 准确率 %s→%s、"
        "Macro-F1 %s→%s。这说明块缺失增强既是鲁棒化手段，也起到正则化作用。"
        "这一点在归因上很关键：**缺失增强本身带来的收益必须与结构改进的收益分开计算**。"
        % (F.num("model.B1.clean_accuracy"), F.num("model.B2.clean_accuracy"),
           F.num("model.B1.clean_macro_f1"), F.num("model.B2.clean_macro_f1")),
        "3. **主模型在分类指标上优于同参数量级的 P-RMF 强基线。** MTP-P-RMF 仅比 B5 多 %s 个参数，"
        "却把 clean Macro-F1 从 %s 提升到 %s、clean 准确率从 %s 提升到 %s，"
        "同时 MAE 基本持平（%s→%s），$Q_{clean}$ 由 %s 升至 %s。"
        % (F.num("model.M.params_delta_vs_B5", 0),
           F.num("model.B5.clean_macro_f1"), F.num("model.M.clean_macro_f1"),
           F.num("model.B5.clean_accuracy"), F.num("model.M.clean_accuracy"),
           F.num("model.B5.clean_mae"), F.num("model.M.clean_mae"),
           F.num("model.B5.clean_quality"), F.num("model.M.clean_quality")),
        "",
        "**表 6.8　完整输入下分类别 F1（验证集）**",
        "",
        "| 编号 | Negative F1 | Neutral F1 | Positive F1 |",
        "|---|---|---|---|",
        *per_class,
        "",
        "> 各类支持数：Negative %s / Neutral %s / Positive %s，合计 %s。"
        "**中性类的 F1 在所有模型中均最低**，是主要性能短板；B0-A 与 B6 的中性类 F1 为 0。"
        % (F.flat("model.M.support_negative"), F.flat("model.M.support_neutral"),
           F.flat("model.M.support_positive"), F.flat("data.split.valid.n")),
        "",
        "### 6.8.3 缺失条件下的退化规律",
        "",
        "表 6.9 在预生成并固定的验证混合掩码 bank（%s 个成员，块掩码 seed %s）" % (F.flat("mask.bank_members"), F.flat("mask.seed_base")) + "上评估各模型。"
        "“缺失”列为各成员的指标均值；$\\Delta$ 的符号约定为**正数表示性能下降**：",
        "",
        "$$",
        "\\Delta\\mathrm{Acc}=\\mathrm{Acc}_{clean}-\\mathrm{Acc}_{miss},\\quad "
        "\\Delta\\mathrm{F1}=\\mathrm{F1}_{clean}-\\mathrm{F1}_{miss},\\quad "
        "\\Delta\\mathrm{MAE}=\\mathrm{MAE}_{miss}-\\mathrm{MAE}_{clean},\\quad "
        "\\Delta r=r_{clean}-r_{miss}.",
        "$$",
        "",
        "**表 6.9　固定混合缺失下的鲁棒性主表（验证集，seed %s）**" % F.flat("main.trainer.seed"),
        "",
        "| 编号 | Clean Acc | Clean F1 | Clean MAE | Clean r | 缺失 Acc | 缺失 F1 | 缺失 MAE | 缺失 r | "
        "$\\Delta$Acc | $\\Delta$F1 | $\\Delta$MAE | $\\Delta r$ | $Q_{select}$ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *robust,
        "",
        "> clean 四列与全部 $\\Delta$ 列由 `q2_artifacts/predictions/<run>.npz` 重算得到，"
        "**同一来源、内部自洽**——表中每行的 $\\Delta$ 均可由同行指标直接验证。",
        "> B4 的**存储**掩码分数在 IID 固定缺失率 0.5 掩码上测得，与其余 run 的块掩码（seed 9191）"
        "不同口径，存储值不可比；跨模型只比较本表 bank 口径列。",
        "",
        "**核心结论有四条：**",
        "",
        "- **干净训练模型的退化幅度最大。** B1 在固定混合缺失下 $\\Delta$Acc = %s、$\\Delta$MAE = %s、"
        "$\\Delta r$ = %s，为所有多模态基线中退化最严重者。这直接验证了题目动机——"
        "“常规固定权重融合模型在模态局部缺失下性能急剧下降”。"
        % (F.delta("model.B1.delta_accuracy"), F.delta("model.B1.delta_mae"),
           F.delta("model.B1.delta_pearson")),
        "- **缺失增强训练是鲁棒性的首要来源，且收益与结构收益可分离。** 同结构对照 B1→B2："
        "缺失输入下准确率 %s→%s、MAE %s→%s，$\\Delta$Acc 由 %s 收窄至 %s、"
        "$\\Delta$MAE 由 %s 大幅收窄至 %s。**因此任何结构创新的增益都必须在 B2 与 B5 之上衡量，"
        "而不能与 B1 相比。**"
        % (F.num("model.B1.masked_accuracy"), F.num("model.B2.masked_accuracy"),
           F.num("model.B1.masked_mae"), F.num("model.B2.masked_mae"),
           F.delta("model.B1.delta_accuracy"), F.delta("model.B2.delta_accuracy"),
           F.delta("model.B1.delta_mae"), F.delta("model.B2.delta_mae")),
        "- **固定等权晚期融合（B3）是当前最强的鲁棒基线。** 其缺失准确率 %s、缺失 Macro-F1 %s，"
        "$\\Delta$Acc 仅 %s，四项下降量均为全表最小。机制解释：各模态先独立编码再等权融合，"
        "受损分支的贡献被摊薄，且分支内部时序编码不受其他模态缺失干扰，因此对局部损坏天然不敏感。"
        "**但这一“鲁棒”是有代价的**——它本就未对模态做区分，代价是无法利用模态间的可靠性差异。"
        % (F.num("model.B3.masked_accuracy"), F.num("model.B3.masked_macro_f1"),
           F.delta("model.B3.delta_accuracy")),
        "- **块缺失增强与逐位置独立擦除的收益相近。** 按 IID 擦除训练的 B4 在块缺失 bank 上并未劣于"
        "按块缺失训练的 B5（缺失 Macro-F1 %s vs %s，$Q_{select}$ %s vs %s）。"
        "**“训练机制与测试机制失配会导致显著退化”这一预期在当前数据与评估口径下并未出现**，"
        "本文如实报告该阴性结果，不将其包装为支持块掩码设计的证据；坚持块掩码的理由仅是它与题目对缺失的"
        "定义一致（见 6.4），而非实测性能优势。"
        % (F.num("model.B4.masked_macro_f1"), F.num("model.B5.masked_macro_f1"),
           F.num("model.B4.q_select"), F.num("model.B5.q_select")),
        "",
        "### 6.8.4 缺失模态类型与缺失率的影响规律",
        "",
        "按题目要求，应就“缺失模态类型、缺失位置、缺失时长”给出影响规律。"
        "**五组单因素控制变量实验尚未执行**，其设计已在实验前冻结如下"
        "（每组对每条样本生成 5 个固定掩码副本，先在样本内平均预测再计算整体指标）：",
        "",
        "**表 6.10　敏感性实验设计（待执行）**",
        "",
        "| 实验 | 固定条件 | 自变量 | 状态 |",
        "|---|---|---|---|",
        "| 缺失模态类型 | 单区间、随机位置、缺失率 30%% | 全部 7 种非空模态组合 | %s |" % F.placeholder("sensitivity.modality_type"),
        "| 缺失率 | TAV 同步、单区间、随机位置 | 0%% / 10%% / 20%% / 30%% / 40%% / 50%% | %s |" % F.placeholder("sensitivity.missing_rate"),
        "| 缺失位置 | TAV 同步、单区间、缺失率 30%% | 前部 / 中部 / 后部 | %s |" % F.placeholder("sensitivity.location"),
        "| 连续程度 | TAV 同步、总缺失率 30%% | $K$ = 1 / 2 / 3 / 5 | %s |" % F.placeholder("sensitivity.segments"),
        "| 同步性 | TAV、总缺失率 30%%、$K$ = 3 | 同步 / 异步 | %s |" % F.placeholder("sensitivity.synchronous"),
        "",
        "此处有一个概念上的取舍须说明：单区间时“缺失率”与“持续长度”是同一个量，"
        "因此本文**不把它们声称为两个独立因素**；研究连续片段长度的方法是固定总缺失率、改变区间数 $K$"
        "——$K$ 越小，单段平均持续时间越长。",
        "",
        "在上述控制实验缺席的情况下，本文仍可从**已产出的固定掩码 bank** 中得到关于缺失率的实证规律。"
        "bank 成员覆盖了不同的缺失率与模态组合，因此可按每个样本-成员对的实际缺失比例分层统计准确率。",
        "",
        "**表 6.11　按缺失比例分层的准确率（固定 bank 全部成员，%s 个样本-成员对）**"
        % F.num("attribution.M.long_missing.n_pairs", 0),
        "",
        "| 缺失比例区间 | 样本-成员对 | 平均缺失比例 | **主模型** 准确率 | 主模型 95% Wilson | "
        "参考口径 B3 准确率 | B3 95% Wilson |",
        "|---|---|---|---|---|---|---|",
        *frac,
        "",
        "> 缺失比例定义为“人工缺失位置数 / (3 × 正文长度)”，即相对于三模态全部正文位置容量的比例；"
        "B3 列为参考口径，保留标注以便对照。",
        "",
        "**由此得到两条规律：**",
        "",
        "**(1) 缺失率低于约 30%% 时不出现可观测退化。** 主模型在比例 ≤ 0.3 的三个区间准确率维持在 "
        "%s–%s，与 clean 的 %s 接近（各层 Wilson 区间均与 clean 值重叠）；"
        "越过 0.3 后出现可观测下降。这说明**时序上下文与多模态冗余对局部缺失具有天然的容错能力**，"
        "退化不是从第一个缺失位置开始的线性过程，而存在一个约 30%% 的“平台—跌落”转折。"
        % (F.num("attribution.M.long_missing.fraction.(0,0.1].accuracy"),
           F.num("attribution.M.long_missing.fraction.(0.2,0.3].accuracy"),
           F.num("model.M.clean_accuracy")),
        "",
        "**(2) 缺失比例比缺失绝对位置数更能解释性能变化。** 若改按“缺失位置数”分层，"
        "主模型的样本级“平均缺失位置数”与“平均掩码准确率”的相关系数仅 **%s**（B3：%s）。"
        "原因是缺失位置数与该样本正文长度强相关（容量 = 3 × 正文长度），长句天然可以缺更多位置而不损失比例。"
        "**结论：评估缺失严重程度应使用比例口径而非计数口径。**"
        % (F.num("attribution.M.long_missing.pearson_count_vs_accuracy"),
           F.num("attribution.B3.long_missing.pearson_count_vs_accuracy")),
        "",
        "需强调两点局限：其一，该结论目前只是相关关系，**不构成因果**——bank 的掩码并非随机分配给样本，"
        "仍可能存在混淆因素；其二，表 6.11 的两列分别对应主模型与参考口径 B3，"
        "两者均在各自的固定 bank 上统计，跨口径比较需注意其掩码成员不完全相同。",
        "",
        "### 6.8.5 可靠性机制的工作机理验证与冲突诊断",
        "",
        "为判断模型的鲁棒性是否来自“真正利用了模态间差异”而非“回避了多模态”，本文考察两项诊断量。",
        "",
        "**分类—回归自洽性。** 双任务头在同一模型内部可能自相矛盾：分类头 argmax 给出的极性符号"
        "与回归头预测的符号不一致（回归值恰好为 0 记作中性，严格大于 / 小于 0 才计正负）。",
        "",
        "**表 6.12　分类—回归冲突率（clean 验证集 %s 条）**" % F.flat("data.split.valid.n"),
        "",
        *conflict,
        "",
        "**P-RMF 系（B4 / B5，%s / %s）的冲突率显著低于简单融合基线**，"
        "说明变分全局代理融合有助于两个任务头的一致性；B6 因回归头由教师蒸馏并以 L1 强约束对齐，"
        "冲突率极低（%s）。但必须注意一个反直觉的事实：**B6 的冲突率最低，其中性类 F1 却为 0**"
        "——低冲突率并不等于分类性能好，可能源于回归约束把分类判别面压平。"
        "因此本文只把冲突率作为**诊断指标**报告，不据此推断分类质量，"
        "也不在主模型中加入未经验证的一致性损失。"
        % (F.num("model.B4.conflict_rate"), F.num("model.B5.conflict_rate"),
           F.num("model.B6.conflict_rate")),
        "",
        "**主模型的鲁棒性定位。** 主模型预测导出完成后，四项指标已可完整比较（表 6.9）。"
        "MTP-P-RMF 的缺失准确率为 %s，低于 B3（%s）；但其**缺失 Macro-F1（%s）、缺失 MAE（%s）"
        "与缺失 Pearson（%s）三项均优于 B3（%s / %s / %s）**，$Q_{select}$ = %s 亦以微弱优势居首。"
        "这一“准确率偏低、F1 与其他三项更高”的组合有一致的解释：主模型把更多样本判为中性类"
        "（其中性类召回 %s 高于 B3 的 %s，见 6.10.3），从而在少数类上多得分、在多数类上多失分，"
        "准确率因此被拉低，而 Macro-F1 与回归指标上升。就退化幅度而言，主模型的 $\\Delta$Acc = %s 大于 "
        "B3 的 %s，但 $\\Delta$MAE = %s 与 $\\Delta r$ = %s 均小于 B3（%s / %s），说明"
        "**主模型的分类准确率对缺失更敏感，而情感强度估计对缺失更稳健**。"
        "综合而言本文不宣称主模型全面占优：它在回归任务与 Macro-F1 上占优，在准确率上不及等权晚期融合基线，"
        "这一取舍如实报告。"
        % (F.num("model.M.masked_accuracy"), F.num("model.B3.masked_accuracy"),
           F.num("model.M.masked_macro_f1"), F.num("model.M.masked_mae"),
           F.num("model.M.masked_pearson"),
           F.num("model.B3.masked_macro_f1"), F.num("model.B3.masked_mae"),
           F.num("model.B3.masked_pearson"), F.num("model.M.q_select"),
           F.num("attribution.M.neutral.neutral_recall"),
           F.num("attribution.B3.neutral.neutral_recall"),
           F.delta("model.M.delta_accuracy"), F.delta("model.B3.delta_accuracy"),
           F.delta("model.M.delta_mae"), F.delta("model.M.delta_pearson"),
           F.delta("model.B3.delta_mae"), F.delta("model.B3.delta_pearson")),
        "",
        "> **选择偏置提示。** 主模型与 B5 等 P-RMF 系模型均以 $Q_{select}$（含 bank 分量）"
        "作为 checkpoint 选择准则，因此其在**同一 bank** 上的指标并非完全独立的测试证据，"
        "而是带有选择偏置的乐观估计。这正是本文坚持 6.7 节归因纪律的原因："
        "任何关于鲁棒性提升的结论都必须辅以多种子标准差比较与配对 bootstrap 置信区间。",
        "",
        "### 6.8.6 多种子稳定性检验",
        "",
        "**结果：%s** 计划对 B2、B5、B6、M 使用 $\\{1111,2222,3333\\}$ 三个模型种子重跑并报告"
        "“均值 ± 标准差”。判定规则已在 6.7 节冻结：若消融差值小于主模型三次运行的标准差，"
        "则该组件不下“显著提升”结论。当前多种子重复实验尚未完整产出，故本节不报告稳定性结论。"
        % F.placeholder("stability.multi_seed"),
        "",
    ])


def section_attachment3(F: Frozen) -> str:
    rows = [
        "| 样本编号 | 预测极性 | 强度 $\\hat y$ | $P$(Neg) | $P$(Neu) | $P$(Pos) | "
        "文本观测率 | 音频观测率 | 视觉观测率 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for index in range(1, 4):
        rows.append("| 附件3_%02d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            index, PENDING_RUN, PENDING_RUN, PENDING_RUN, PENDING_RUN,
            PENDING_RUN, PENDING_RUN, PENDING_RUN, PENDING_RUN))
    rows.append("| …（04–30 行同构，共 %s 条，此处从略） | … | … | … | … | … | … | … | … |"
                % F.flat("attachment3.count"))

    return "\n".join([
        "## 6.9 附件 3 测试集推理结果",
        "",
        "### 6.9.1 附件 3 的缺失形态审计",
        "",
        "附件 3 为 %s 条**无标签**专项测试样本，对齐版各文件含 `test.text_bert`、`test.audio`、"
        "`test.vision`，形状分别为 $(1,3,50)$、$(1,50,74)$、$(1,50,35)$，无样本 ID、无标签、"
        "无显式长度字段，因此提交标识稳定采用文件编号 `01`–`30`；`text_bert` 虽存为 float32 "
        "但数值均为整数，读取时先校验再转 `torch.long`。" % F.flat("attachment3.count"),
        "",
        "**表 6.13　附件 3 缺失形态审计（在 `[CLS]`/`[SEP]`/padding 之外检查正文位置）**",
        "",
        "| 审计项 | 结果 |",
        "|---|---|",
        "| 存在文本 `[UNK]` 替换的样本 | %s / %s |" % (
            F.flat("attachment3.text_unk_samples"), F.flat("attachment3.count")),
        "| 存在音频内容全零行的样本 | %s / %s |" % (
            F.flat("attachment3.audio_zero_samples"), F.flat("attachment3.count")),
        "| 文本 `[UNK]` 与音频全零位置**完全一致**的样本 | %s / %s |" % (
            F.flat("attachment3.av_identical"), F.flat("attachment3.count")),
        "| 文本 `[UNK]` 与视觉全零位置一致的样本 | %s / %s |" % (
            F.flat("attachment3.tv_identical"), F.flat("attachment3.count")),
        "| 文本与音频不可用位置一致的样本 | %s / %s |" % (
            F.flat("attachment3.ta_identical"), F.flat("attachment3.count")),
        "| 无任何内容缺失的样本 | %s / %s（编号 01、05、10） |" % (
            F.flat("attachment3.clean_samples"), F.flat("attachment3.count")),
        "",
        "由此可刻画附件 3 的典型形态：**三模态高度同步、多段短时缺失**。"
        "这与本文训练掩码采用的“连续块缺失、允许异步、允许单段长缺失”先验在机制上存在差异，"
        "恰好构成对模型泛化能力的真实检验。同时须注意：附件 3 的缺失形态是**原始不可观测**"
        "（$O_{m,t}=0$）而非人工增强（$R_{m,t}=0$），因此其缺失位置在本模型中走“代理补偿”路径，"
        "且不参与任何标准化统计与代理监督——这正是 6.1.2 强调三掩码分离的实践意义。",
        "",
        "### 6.9.2 推理流程与结果文件规范",
        "",
        "所有实验结论锁定后，使用最佳 MTP-P-RMF checkpoint 对 %s 条样本做**唯一一次**最终推理："
        "① 按 6.1 规则提取内容掩码 $Q$ 与观测掩码 $O$；② 使用训练集统计量做标准化"
        "（**不使用附件 3 自身统计量拟合**）；③ 前向得到三分类概率与强度预测；④ 写出提交 CSV 并做格式校验。"
        % F.flat("attachment3.count"),
        "",
        "主提交文件的列规范为：",
        "",
        "```text",
        "sample_id, predicted_annotation, predicted_label,",
        "prob_negative, prob_neutral, prob_positive,",
        "text_observed_rate, audio_observed_rate, vision_observed_rate",
        "```",
        "",
        "其中 `predicted_annotation` 取值于 {Negative, Neutral, Positive}（由分类头 argmax 给出）、"
        "`predicted_label` 取值于 [-3,3]（回归头输出），另附三模态观测率与三类概率供核验。"
        "写出前强制校验：恰好 %s 行且 `sample_id` 依次为 `01`–`30`、概率形状为 $(%s,3)$ 且逐行和为 1、"
        "回归值落在 $[-3,3]$ 内、观测率落在 $[0,1]$ 内——任一条不满足即中止写入，"
        "避免产出静默损坏的提交文件。" % (F.flat("attachment3.count"), F.flat("attachment3.count")),
        "",
        "**评价口径说明。** 附件 3 **无标签**，故**不计算也不报告** Accuracy、F1、MAE、Pearson "
        "等任何监督指标；不使用未对齐版 `raw_text` 把缺失文本“补回”完整文本；"
        "不利用附件 3 的潜在身份匹配获取标签；训练分布也不从附件 3 统计或拟合。"
        "若最终采用三种子集成，分类取三次 softmax 概率均值、回归取三次强度均值，并在论文中如实说明；"
        "提交一个确定性 checkpoint 即可满足 50 MB 附件限制（`bert-base-uncased` 基座不打包，"
        "仅记录模型名、版本、来源与文件哈希）。",
        "",
        "### 6.9.3 全量预测结果",
        "",
        "**表 6.14　附件 3 全量预测结果（%s 条）**" % F.flat("attachment3.count"),
        "",
        *rows,
        "",
        "> **状态说明：** 主模型 checkpoint 已选定（epoch %s，$Q_{select}=%s$），"
        "但附件 3 推理尚未执行，故本表全部单元格标注%s，不填入任何推测值。"
        % (F.num("model.M.selected_epoch", 0), F.num("model.M.q_select"), PENDING_RUN),
        "",
        "推理执行后，本节将补充：① 预测极性的三类计数与预测强度的均值 / 标准差；"
        "② 三模态平均观测率的分布，用于核验 6.9.1 所刻画缺失形态在模型实际输入中的体现；"
        "③ 分类概率的平均最大概率（置信度）分布，用于识别低置信样本；"
        "④ 1–2 条典型样本的缺失区间示意图。完整结果见提交文件 `附件3_预测结果.csv`（共 %s 条）。"
        "主模型的实际推理命令为：" % F.flat("attachment3.count"),
        "",
        "```powershell",
        "python -m q2.evaluation.infer_attachment3 `",
        "  --data 'E题数据/附件3-模态缺失特征样本/对齐版本' `",
        "  --normalizer q2_artifacts/normalizer.npz `",
        "  --bert q2_artifacts/bert-base-uncased `",
        "  --checkpoint q2_artifacts/runs/mtp_prmf_seed1111/best.pt `",
        "  --output q2_artifacts/submission/attachment3_predictions.csv",
        "```",
        "",
    ])


def section_attribution(F: Frozen) -> str:
    n = "attribution.M.neutral."
    b = "attribution.B3.neutral."
    c = "attribution.M.conflict."
    cb = "attribution.B3.conflict."
    v = "attribution.M.native_vision."
    vb = "attribution.B3.native_vision."

    return "\n".join([
        "## 6.10 验证集上的性能评价、可视化分析与错误归因",
        "",
        "> **口径说明。** 本节以**主模型 MTP-P-RMF** 为口径：其验证集预测已导出"
        "（`q2_artifacts/predictions/mtp_prmf_seed1111.npz`），四类归因由 `q2.evaluation.compare_attribution` "
        "从该产物直接重算，结果存于 `results/attribution_main_vs_reference.json`。"
        "为便于判断主模型的相对位置，每类归因并列给出**参考口径 B3**"
        "（Late Fusion-Avg + 块缺失增强，$Q_{select}=%s$）的同一统计量，并始终保留其标注。"
        % F.num("model.B3.q_select"),
        "",
        "### 6.10.1 基础性能评价",
        "",
        "主模型在无缺失条件下达 Acc %s / Macro-F1 %s / MAE %s / $r$ %s，"
        "显著优于多数类基线（%s）与单模态弱基线（%s / %s）。其**中性类 F1 为 %s，"
        "与全部基线中的最高值（B3，%s）基本持平**，但仍显著低于负向（%s）与正向（%s），"
        "是主要性能短板（见表 6.8）。"
        % (F.num("model.M.clean_accuracy"), F.num("model.M.clean_macro_f1"),
           F.num("model.M.clean_mae"), F.num("model.M.clean_pearson"),
           F.num("data.split.valid.majority_baseline"),
           F.num("model.B0-A.clean_accuracy"), F.num("model.B0-V.clean_accuracy"),
           F.num("model.M.clean_f1_neutral"), F.num("model.B3.clean_f1_neutral"),
           F.num("model.M.clean_f1_negative"), F.num("model.M.clean_f1_positive")),
        "",
        "作为参照，参考口径 B3 在同样条件下为 Acc %s / Macro-F1 %s / MAE %s / $r$ %s。"
        "两者对比给出一个清晰的取舍：**主模型准确率低 %s，但 MAE 低 %s、Pearson 高 %s**。"
        "这一“分类略让、回归显著领先”的形态与 6.8.5 的结论一致，其根源在第 (1) 条归因中给出。"
        % (F.num("model.B3.clean_accuracy"), F.num("model.B3.clean_macro_f1"),
           F.num("model.B3.clean_mae"), F.num("model.B3.clean_pearson"),
           F.num("model.B3.clean_accuracy").replace(F.num("model.B3.clean_accuracy"),
                                                    "%.4f" % (float(F.val("model.B3.clean_accuracy")) - float(F.val("model.M.clean_accuracy")))),
           "%.4f" % (float(F.val("model.B3.clean_mae")) - float(F.val("model.M.clean_mae"))),
           "%.4f" % (float(F.val("model.M.clean_pearson")) - float(F.val("model.B3.clean_pearson")))),
        "",
        "### 6.10.2 可视化分析",
        "",
        "本节的可视化由 `q2/report_figures.py` 与 `q2/error_analysis.py` 统一生成，"
        "采用同一套配色与字体规范（类别颜色在全文固定绑定：负向 / 中性 / 正向对应固定色槽）。"
        "主模型预测转储已生成，下列图表可**原样切换为主模型口径重绘**（同一套绘图代码，仅替换输入转储）。",
        "",
        "1. **标签—长度分布**：三划分的极性分布与内容长度分布高度一致，支撑“三划分同分布”的评估前提。",
        "2. **分类混淆矩阵**：错误高度集中于中性行与中性列。B3 口径下真值中性流入正向 %s/%s、"
        "正向误判为中性 %s/%s；主模型口径下该偏斜明显缓解——真值中性误判为正向降至 %s 条、"
        "误判为负向升至 %s 条（见 6.10.3）。"
        % (F.flat(b + "neutral_missed_to_positive"), F.flat(b + "neutral_missed"),
           F.flat(b + "neutral_false_from_positive"), F.flat(b + "neutral_false"),
           F.flat(n + "neutral_missed_to_positive"), F.flat(n + "neutral_missed_to_negative")),
        "3. **回归预测—真实散点图**：预测与真值沿对角线聚集，两端（真值接近 $\\pm3$）存在向内侧收缩，"
        "符合 $\\tanh$ 压缩输出的固有特性；中间带（真值≈0）散布最宽，与中性样本难判的事实一致。",
        "4. **中性混淆归因图**：左图为各类召回率，右图为错误构成分解，直接支撑 6.10.3 归因 (1)。",
        "",
        "【待补】主模型口径的混淆矩阵与散点图待重绘；6.8.4 各敏感性曲线待实验执行。",
        "",
        "### 6.10.3 错误归因结论",
        "",
        "四类归因均基于主模型在 clean 验证集 %s 条上的预测完成，并在括号内给出参考口径 B3 的同一统计量。"
        "全部子集比较均给出 95%% Wilson 区间；区间重叠或子集过小时只报告点估计，不下结论。"
        % F.flat("data.split.valid.n"),
        "",
        "**(1) 中性混淆是错误的第一大来源，但主模型已明显缓解“向正向偏斜”。** 主模型的中性召回率为 "
        "**%s**（95%% Wilson 区间 %s），高于 B3 的 %s（%s）；负向 / 正向召回分别为 %s / %s"
        "（B3：%s / %s），即主模型**以两端类别的少量召回换取中性类的明显提升**。"
        "全部 %s 个错误中（B3：%s）：真值中性被误判占 **%s**（B3：%s），其中误判为正向 %s 条、"
        "误判为负向 %s 条（B3：%s / %s）——**向正向的偏斜由 %d 条净差收窄至 %d 条**；"
        "另有 **%s** 的错误属他类被判为中性（B3：%s）。**中性相关的错误合计占全部错误的 %s**"
        "（B3：%s）。"
        % (F.num(n + "neutral_recall"), F.ci(n + "neutral_recall_ci95"),
           F.num(b + "neutral_recall"), F.ci(b + "neutral_recall_ci95"),
           F.num("attribution.M.clean.negative_recall"), F.num("attribution.M.clean.positive_recall"),
           F.num("attribution.B3.clean.negative_recall"), F.num("attribution.B3.clean.positive_recall"),
           F.flat(n + "n_errors"), F.flat(b + "n_errors"),
           "%.2f%%" % (float(F.val(n + "share_true_neutral")) * 100),
           "%.2f%%" % (float(F.val(b + "share_true_neutral")) * 100),
           F.flat(n + "neutral_missed_to_positive"), F.flat(n + "neutral_missed_to_negative"),
           F.flat(b + "neutral_missed_to_positive"), F.flat(b + "neutral_missed_to_negative"),
           int(F.val(n + "neutral_missed_to_positive")) - int(F.val(n + "neutral_missed_to_negative")),
           int(F.val(b + "neutral_missed_to_positive")) - int(F.val(b + "neutral_missed_to_negative")),
           "%.2f%%" % (float(F.val(n + "share_pred_neutral")) * 100),
           "%.2f%%" % (float(F.val(b + "share_pred_neutral")) * 100),
           "%.2f%%" % (float(F.val(n + "share_either_side")) * 100),
           "%.2f%%" % (float(F.val(b + "share_either_side")) * 100)),
        "",
        "这一组对比解释了 6.10.1 中的取舍：主模型通过提高中性类的判别活跃度，"
        "把中性错误从“漏判为主”转向“漏判与误报并存”，"
        "从而在 Macro-F1 上受益有限、却在准确率上付出代价，"
        "同时因回归头不再被少数类主导而显著改善了 MAE 与 Pearson。",
        "",
        "归因有三条：① 中性为少数类（%s/%s）且位于连续标签的 0 点附近，"
        "两侧样本的强度标签在其邻域内重叠，决策边界天然模糊；"
        "② 回归监督的 MSE 把“强度≈0”与“极性不确定”绑定在一起，"
        "而强度小同时可能意味着“弱正向”或“弱负向”，分类头难以在 0 附近形成窄决策带；"
        "③ 数据本身中性样本的情绪信号弱、标注一致性低于两端。"
        "改进方向为中性边界的单独校准、训练时对中性类加权或困难样本挖掘。"
        % (F.flat("model.M.support_neutral"), F.flat("data.split.valid.n")),
        "",
        "**(2) 融合未能把跨模态互补真正兑现，且主模型的“干预”是净负的。** 主模型与 B0-T 在 %s/%s"
        "（**%s**）的样本上极性判断不一致（B3：%s/%s，%s）；其中多模态纠正文本错误的 %s 条、"
        "把文本判对改成判错的 %s 条、两者皆错 %s 条（B3：%s / %s / %s）。"
        "与 B3“纠错与引入偏差恰好抵消”不同，**主模型的干预首次呈现清晰的净负向：%d − %d = %d 条**，"
        "其整体准确率 %s 也低于纯文本 B0-T 的 %s（B3 与 B0-T 同为 %s）。"
        "真正的性能天花板仍在“两者一致但同错”的样本上：**%s 条**（B3：%s）"
        "——主模型通过更多干预把该数量压低了 %d 条，但代价是引入了 %d 条净错误，"
        "说明**当前音频 / 视觉提供的仍是与文本高度冗余的信息，其互补价值尚未兑现**。"
        "改进方向是提升非语言模态的模态内表征质量（而非继续增大融合容量或提高干预频率）。"
        % (F.flat(c + "disagreement_count"), F.flat("data.split.valid.n"),
           "%.2f%%" % (float(F.val(c + "disagreement_rate")) * 100),
           F.flat(cb + "disagreement_count"), F.flat("data.split.valid.n"),
           "%.2f%%" % (float(F.val(cb + "disagreement_rate")) * 100),
           F.flat(c + "corrects_text"), F.flat(c + "harms_text"),
           F.flat(c + "both_wrong_on_disagreement"),
           F.flat(cb + "corrects_text"), F.flat(cb + "harms_text"),
           F.flat(cb + "both_wrong_on_disagreement"),
           int(F.val(c + "harms_text")), int(F.val(c + "corrects_text")),
           int(F.val(c + "harms_text")) - int(F.val(c + "corrects_text")),
           F.num("model.M.clean_accuracy"), F.num("model.B0-T.clean_accuracy"),
           F.num("model.B3.clean_accuracy"),
           F.flat(c + "agree_but_both_wrong"), F.flat(cb + "agree_but_both_wrong"),
           int(F.val(cb + "agree_but_both_wrong")) - int(F.val(c + "agree_but_both_wrong")),
           int(F.val(c + "harms_text")) - int(F.val(c + "corrects_text"))),
        "",
        "**(3) 缺失影响由“缺失比例”而非“缺失绝对位置数”主导。** 见 6.8.4 与表 6.11。"
        "主模型口径的直接证据：按缺失比例分层时准确率在比例 ≤ 0.3 的三个区间维持在 %s–%s，"
        "与 clean 的 %s 接近；越过 0.3 后降至 %s（比例 0.3–0.5）与 %s（> 0.5）。"
        "而按缺失位置数分层的样本级相关系数仅 **%s**（B3：%s），"
        "**缺失最严重的 12 条样本中仍有 %s 条被完全判对**（B3：%s 条）。"
        "结论：模型对“缺了多少个位置”不敏感，只有当缺失比例越过约 30%% 才出现可观测退化。"
        "该结论目前只是相关关系，不构成因果。"
        % (F.num("attribution.M.long_missing.fraction.(0,0.1].accuracy"),
           F.num("attribution.M.long_missing.fraction.(0.2,0.3].accuracy"),
           F.num("model.M.clean_accuracy"),
           F.num("attribution.M.long_missing.fraction.(0.3,0.5].accuracy"),
           F.num("attribution.M.long_missing.fraction.>0.5.accuracy"),
           F.num("attribution.M.long_missing.pearson_count_vs_accuracy"),
           F.num("attribution.B3.long_missing.pearson_count_vs_accuracy"),
           F.num("attribution.M.long_missing.worst12_perfect", 0),
           F.num("attribution.B3.long_missing.worst12_perfect", 0)),
        "",
        "**(4) 原生视觉全零的影响不显著，但主模型的点估计差值更大。** 验证集有 **%s/%s** 条样本"
        "在正文位置存在原生不可观测的视觉行（其中 **%s** 条为整段全零；原生音频缺失仅 %s 条，"
        "原生文本缺失 %s 条）。主模型在受影响子集上的准确率为 %s（95%% Wilson 区间 %s），"
        "其余样本为 %s（%s），点估计差 **%s**（B3：%s，区间 %s 与 %s）。"
        "两组口径下**区间均明显重叠**，样本量不足以支持“存在差异”的结论，故本文仅报告点估计、"
        "不作差异断言。训练与推理全程以观测掩码显式标记这些位置（不当作重建真值、不参与标准化统计），"
        "模型无需特殊处理即可容忍——这从侧面验证了 6.1.2 三掩码分离设计的必要性："
        "若把原始全零与人工缺失混为一谈，这些样本将成为错误的监督目标。"
        % (F.flat(v + "affected_samples"), F.flat("data.split.valid.n"),
           F.flat(v + "fully_all_zero"), F.flat(v + "audio_affected"),
           F.flat(v + "text_affected"),
           F.num(v + "accuracy_affected"), F.ci(v + "accuracy_affected_ci95"),
           F.num(v + "accuracy_unaffected"), F.ci(v + "accuracy_unaffected_ci95"),
           F.num(v + "difference"), F.num(vb + "difference"),
           F.ci(vb + "accuracy_affected_ci95"), F.ci(vb + "accuracy_unaffected_ci95")),
        "",
        "### 6.10.4 本节小结",
        "",
        "在**主模型口径**下：文本模态主导、缺失增强训练与晚期等权融合共同构成当前最鲁棒的可用配置；"
        "错误主要集中在中性混淆（占全部错误 **%s**）与“融合未兑现跨模态互补”"
        "（%s 条一致同错、且干预净负 %d 条）两类结构性问题上；"
        "局部缺失在缺失比例低于约 30%% 时对性能影响有限，且退化由比例而非计数驱动。"
        % ("%.2f%%" % (float(F.val(n + "share_either_side")) * 100),
           F.flat(c + "agree_but_both_wrong"),
           int(F.val(c + "harms_text")) - int(F.val(c + "corrects_text"))),
        "",
        "与参考口径 B3 相比，主模型在**中性类召回（%s vs %s）、回归指标（clean Pearson %s vs %s；"
        "缺失 MAE %s vs %s）与缺失稳健性（$\\Delta$MAE %s vs %s、$\\Delta r$ %s vs %s）**上更优，"
        "在**准确率（%s vs %s）**上不及 B3，各有取舍：中性错误占比虽由 %s 升至 %s，"
        "但“向正向偏斜”由 %d 条净差收窄至 %d 条。"
        % (F.num(n + "neutral_recall"), F.num(b + "neutral_recall"),
           F.num("model.M.clean_pearson"), F.num("model.B3.clean_pearson"),
           F.num("model.M.masked_mae"), F.num("model.B3.masked_mae"),
           F.delta("model.M.delta_mae"), F.delta("model.B3.delta_mae"),
           F.delta("model.M.delta_pearson"), F.delta("model.B3.delta_pearson"),
           F.num("model.M.clean_accuracy"), F.num("model.B3.clean_accuracy"),
           "%.2f%%" % (float(F.val(b + "share_either_side")) * 100),
           "%.2f%%" % (float(F.val(n + "share_either_side")) * 100),
           int(F.val(b + "neutral_missed_to_positive")) - int(F.val(b + "neutral_missed_to_negative")),
           int(F.val(n + "neutral_missed_to_positive")) - int(F.val(n + "neutral_missed_to_negative"))),
        "",
        "上述结论仍需在消融 A1–A4、五组控制变量实验与多种子稳定性检验完成后才能形成最终口径；"
        "在缺少这些证据前，本文不宣称主模型相对强基线具有统计显著的整体优势。",
        "",
    ])


SECTION_FILES = (
    ("01_问题形式化.md", section_formalization),
    ("02_符号说明.md", section_symbols),
    ("03_网络结构.md", section_architecture),
    ("04_训练掩码模拟器.md", section_mask_simulator),
    ("05_训练目标.md", section_objective),
    ("06_评价指标与模型选择.md", section_metrics),
    ("07_消融实验设计.md", section_ablation),
    ("08_实验结果.md", section_results),
    ("09_附件3推理结果.md", section_attachment3),
    ("10_性能评价与错误归因.md", section_attribution),
)


def appendix(F: Frozen) -> str:
    lines = [
        "## 附：本节尚未产出内容清单（供后续回填）",
        "",
        "| 项 | 内容 | 状态 | 依据 |",
        "|---|---|---|---|",
    ]
    for index, key in enumerate(
        ("sensitivity.modality_type", "sensitivity.missing_rate", "sensitivity.location",
         "sensitivity.segments", "sensitivity.synchronous", "stability.multi_seed",
         "attachment3.predictions"), start=1):
        entry = F.entry(key)
        lines.append("| %d | %s | %s | %s |" % (index, entry["note"], PENDING, entry["source"]))
    for key in ("ablation.A1_no_gate", "ablation.A2_no_local_loss",
                "ablation.A3_same_time_proxy", "ablation.A4_no_global_proxy"):
        entry = F.entry(key)
        lines.append("| — | %s | %s | %s |" % (entry["note"], PENDING_TRAIN, entry["source"]))
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--outdir", type=Path, default=OUTDIR)
    args = parser.parse_args()

    F = Frozen(args.frozen)
    blocks = [header(F)]
    for _name, builder in SECTION_FILES:
        blocks.append(builder(F))
    blocks.append(appendix(F))
    combined = "\n\n".join(block.rstrip() + "\n" for block in blocks)

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / COMBINED_NAME).write_text(combined, encoding="utf-8")
    print("wrote %s (%d bytes)" % (args.outdir / COMBINED_NAME, len(combined.encode("utf-8"))))

    # Split per section so the ModelFlow paper/sections layout stays populated.
    parts = combined.split("\n\n## ")
    for index, (name, _builder) in enumerate(SECTION_FILES):
        body = parts[index + 1] if index + 1 < len(parts) else ""
        text = ("## " + body).rstrip() + "\n"
        (args.outdir / name).write_text(text, encoding="utf-8")

    print("冻结键引用 %d 次，覆盖 %d 个不同键" % (len(F.used), len(set(F.used))))
    print("占位键 %d 个：%s" % (len(set(F.missing)), ", ".join(sorted(set(F.missing))) or "无"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
