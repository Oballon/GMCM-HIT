#!/usr/bin/env python3
"""把窗口长度扫描的结果整理成论文表 8.3 所需的各项统计（问题三 §8.3）。

输入是 :mod:`window_length_sensitivity` 写出的 ``sliding_window_v31_L*.csv``
（即它的 ``--output-dir``），以及冻结的基准预测表与整模态遮蔽响应表
（``attachment4_baseline_<tag>.csv`` / ``attachment4_modality_masking_scores_<tag>.csv``，
由 ``step2_v31_predictions_explanations_masking_sliding.py`` 产出）。本脚本**不重算
任何模型输出**，因此各窗口长度下的 ``delta_l1`` 与论文表格同源。

逐个窗口长度 $L$ 报告：

* 有效窗口数与各模态平均 $\\Delta L_1$，以及文本占比；
* 各模态的极性翻转数；
* 逐样本集中度 ``C = max_j s_j / delta_l1(text, 整模态)``；
* 覆盖率 ``cov``：累计到该样本窗口重要度总和 50% 所需的窗口比例；
* 各模态在内容位置三分段上的分布。

"文本主导"这一结论在不同 $L$ 之间的显著性，用**共有的** (样本, 内容起点) 窗口对
做配对检验——这样消除各 $L$ 窗口数不同带来的偏差（直接比均值会被窗口数混淆）。

用法::

    python methods/Q3/code/analyse_window_sweep.py \\
        --sweep-dir q3_work/window_sweep \\
        --frozen-dir q3_work/step2 \\
        --out q3_work/window_sweep/window_length_sensitivity.md

``--frozen-dir`` 与 ``--tag`` 的配合方式与 ``window_length_sensitivity.py`` 一致。
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MODALITIES = ("text", "audio", "vision")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-dir", type=Path, required=True,
                        help="window_length_sensitivity.py 的 --output-dir，"
                             "内含 sliding_window_v31_L*.csv")
    parser.add_argument("--frozen-dir", type=Path, required=True,
                        help="step2 的输出目录，内含 attachment4_baseline_<tag>.csv "
                             "与 attachment4_modality_masking_scores_<tag>.csv")
    parser.add_argument("--tag", default="v31",
                        help="冻结结果文件名里的标签（默认 v31）")
    parser.add_argument("--out", type=Path, default=None,
                        help="把 markdown 报告写到这里（默认只打印到标准输出）")
    return parser.parse_args(argv)


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def load_sweep(sweep_dir: Path):
    """Return {window_length: [row, ...]} with numeric fields coerced."""
    out = {}
    for path in sorted(sweep_dir.glob("sliding_window_v31_L*.csv")):
        length = int(path.stem.rsplit("L", 1)[1])
        rows = []
        for row in read_csv(path):
            for field in ("window_id", "content_start", "content_end",
                          "position_start", "position_end", "window_len",
                          "polarity_flip"):
                row[field] = int(row[field])
            for field in ("delta_l1", "delta_prob_pred", "delta_intensity"):
                row[field] = float(row[field])
            rows.append(row)
        out[length] = rows
    return out


def by_modality(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["modality"]].append(row)
    return grouped


def concentration(rows, whole):
    """Per-sample C = max_j s_j / whole-modality delta_l1."""
    per_sample = defaultdict(list)
    for row in rows:
        if row["modality"] == "text":
            per_sample[row["sample_id"]].append(row["delta_l1"])
    return {sid: (max(vals) / whole[sid] if whole.get(sid) else float("nan"))
            for sid, vals in per_sample.items() if vals}


def coverage(rows):
    """Per-sample share of text windows needed to accumulate 50% of total s_j."""
    per_sample = defaultdict(list)
    for row in rows:
        if row["modality"] == "text":
            per_sample[row["sample_id"]].append(row["delta_l1"])
    out = {}
    for sid, vals in per_sample.items():
        vals = sorted(vals, reverse=True)
        total = sum(vals)
        if total <= 0:
            out[sid] = float("nan")
            continue
        cum = 0.0
        for k, v in enumerate(vals, 1):
            cum += v
            if cum >= 0.5 * total:
                out[sid] = k / len(vals)
                break
    return out


def thirds(rows, content_len):
    """Mean delta_l1 per content third, per modality."""
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        length = content_len.get(row["sample_id"])
        if not length:
            continue
        centre = (row["content_start"] + row["content_end"]) / 2.0
        rel = centre / max(length - 1, 1)
        which = 0 if rel < 1 / 3 else (1 if rel < 2 / 3 else 2)
        buckets[row["modality"]][which].append(row["delta_l1"])
    return {m: [float(np.mean(v[k])) if v.get(k) else float("nan") for k in range(3)]
            for m, v in buckets.items()}


def paired_share_test(sweep):
    """Paired text-vs-audio share comparison on the common window set.

    For each window length and each shared (sample, content_start) pair, compute the
    text share of (text + audio) delta_l1. A one-sample Wilcoxon test on those shares
    against 0.5 asks whether text dominates beyond chance, without letting the
    differing window counts bias the comparison.
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return {}
    results = {}
    for length, rows in sorted(sweep.items()):
        keyed = {}
        for row in rows:
            if row["modality"] in ("text", "audio"):
                keyed[(row["sample_id"], row["content_start"], row["modality"])] = row["delta_l1"]
        starts = {(s, c) for (s, c, _m) in keyed}
        shares = []
        for sid, start in sorted(starts):
            t = keyed.get((sid, start, "text"))
            a = keyed.get((sid, start, "audio"))
            if t is None or a is None or (t + a) <= 0:
                continue
            shares.append(t / (t + a))
        if len(shares) < 10:
            continue
        shares = np.asarray(shares)
        stat, pvalue = wilcoxon(shares - 0.5)
        results[length] = dict(n=len(shares), median=float(np.median(shares)),
                               mean=float(shares.mean()), pvalue=float(pvalue),
                               min_share=float(shares.min()), max_share=float(shares.max()))
    return results


def build_report(sweep, mask_rows, baseline_rows, sweep_dir):
    content_len = {r["sample_id"]: int(r["content_len"]) for r in baseline_rows}
    whole = {r["sample_id"]: float(r["delta_l1"]) for r in mask_rows
             if r["modality"] == "text"}
    lengths = sorted(sweep)
    lines = []
    add = lines.append

    add("# 窗口长度敏感性分析（问题三 解释层）")
    add("")
    add("> 数据：`%s` 下的 `sliding_window_v31_L*.csv`；" % sweep_dir.as_posix())
    add("> 由 `methods/Q3/code/window_length_sensitivity.py` 生成。")
    add("> 基准预测与整模态遮蔽响应取自冻结的 v31 交付文件，未重算，因此各 $L$ 下的 "
        "`delta_l1` 与已发表表格同源。")
    add("")

    # ---- 1. modality ordering ----
    add("## 1 三模态排序是否随窗口长度改变")
    add("")
    add("| 窗口长度 $L$ | 有效窗口数 | 文本 $\\overline{\\Delta L_1}$ | 音频 | 视觉 | 文本占比 | 文本翻转数 | 文本翻转率 |")
    add("|---|---|---|---|---|---|---|---|")
    summary = {}
    for length in lengths:
        grouped = by_modality(sweep[length])
        means = {m: float(np.mean([r["delta_l1"] for r in grouped[m]])) for m in MODALITIES
                 if grouped[m]}
        share = 100.0 * means["text"] / sum(means.values())
        flips = sum(r["polarity_flip"] for r in grouped["text"])
        summary[length] = dict(n=len(sweep[length]), means=means, share=share,
                               flips=flips, flip_rate=100.0 * flips / len(grouped["text"]))
        add("| %d | %d | %.4f | %.4f | %.4f | **%.1f%%** | %d | %.2f%% |" % (
            length, len(sweep[length]), means["text"], means["audio"], means["vision"],
            share, flips, 100.0 * flips / len(grouped["text"])))
    ranks = [sorted(s["means"], key=lambda m: -s["means"][m])[0] for s in summary.values()]
    add("")
    add("**排序结论**：各 $L$ 下的首要模态均为 **%s**（%s）。" % (
        ranks[0], "排序完全一致" if len(set(ranks)) == 1 else "排序发生变化：%s" % ranks))
    add("")

    # ---- 2. per-sample concentration ----
    add("## 2 集中度 $C$ 是否随窗口长度移动")
    add("")
    add("| 样本 | " + " | ".join("$L$=%d" % L for L in lengths) + " |")
    add("|---" * (len(lengths) + 1) + "|")
    conc = {L: concentration(sweep[L], whole) for L in lengths}
    ids = sorted(conc[lengths[0]])
    for sid in ids:
        add("| %s | %s |" % (sid, " | ".join(
            ("%.3f" % conc[L][sid]) if sid in conc[L] and not np.isnan(conc[L][sid]) else "—"
            for L in lengths)))
    add("")
    add("| 统计量 | " + " | ".join("$L$=%d" % L for L in lengths) + " |")
    add("|---" * (len(lengths) + 1) + "|")
    for name, fn in (("$C$ 最小值", np.nanmin), ("$C$ 最大值", np.nanmax),
                     ("$C$ 中位数", np.nanmedian)):
        add("| %s | %s |" % (name, " | ".join("%.3f" % fn(list(conc[L].values())) for L in lengths)))
    add("| $C\\ge 1$ 的样本数 | %s |" % " | ".join(
        str(int(np.nansum(np.asarray(list(conc[L].values())) >= 1.0))) for L in lengths))
    add("")
    mono = all(np.nanmedian(list(conc[lengths[i]].values()))
               <= np.nanmedian(list(conc[lengths[i + 1]].values()))
               for i in range(len(lengths) - 1))
    add("**集中度结论**：$C$ 的中位数随 $L$ %s。" % ("单调上升" if mono else "非单调变化"))
    add("")

    # ---- 3. coverage ----
    add("## 3 覆盖率 cov 是否随窗口长度移动")
    add("")
    add("| 样本 | " + " | ".join("$L$=%d" % L for L in lengths) + " |")
    add("|---" * (len(lengths) + 1) + "|")
    cov = {L: coverage(sweep[L]) for L in lengths}
    for sid in sorted(cov[lengths[0]]):
        add("| %s | %s |" % (sid, " | ".join(
            ("%.0f%%" % (100 * cov[L][sid])) if sid in cov[L] and not np.isnan(cov[L][sid])
            else "—" for L in lengths)))
    add("")
    add("| 中位 cov | %s |" % " | ".join(
        "%.0f%%" % (100 * np.nanmedian(list(cov[L].values()))) for L in lengths))
    add("")

    # ---- 4. longitudinal thirds ----
    add("## 4 纵向分布（内容位置三分段）是否稳定")
    add("")
    add("| 模态 | 窗口长度 | 前段 | 中段 | 后段 | 峰值位置 |")
    add("|---|---|---|---|---|---|")
    for modality in MODALITIES:
        for L in lengths:
            tri = thirds(sweep[L], content_len).get(modality)
            if tri is None or any(np.isnan(tri)):
                continue
            peak = ("前", "中", "后")[int(np.argmax(tri))]
            add("| %s | %d | %.4f | %.4f | %.4f | %s |" % (modality, L, tri[0], tri[1], tri[2], peak))
    add("")

    # ---- 5. paired dominance test ----
    tests = paired_share_test(sweep)
    if tests:
        add("## 5 文本主导性的配对检验")
        add("")
        add("对每个 $L$，取文本与音频**共有的** (样本, 内容起点) 窗口对，计算文本在 "
            "两者 $\\Delta L_1$ 之和中的占比，再用单样本 Wilcoxon 符号秩检验其相对 0.5 的偏移。"
            "配对口径消除了各 $L$ 窗口数不同带来的偏差。")
        add("")
        add("| 窗口长度 | 配对数 | 文本占比中位 | 均值 | 最小值 | 最大值 | Wilcoxon $p$ |")
        add("|---|---|---|---|---|---|---|")
        for L in sorted(tests):
            t = tests[L]
            add("| %d | %d | %.3f | %.3f | %.3f | %.3f | %.2e |" % (
                L, t["n"], t["median"], t["mean"], t["min_share"], t["max_share"], t["pvalue"]))
        add("")
    return "\n".join(lines) + "\n", summary, conc, cov, tests


def main() -> int:
    args = parse_args()
    frozen = args.frozen_dir
    baseline_path = frozen / ("attachment4_baseline_%s.csv" % args.tag)
    mask_path = frozen / ("attachment4_modality_masking_scores_%s.csv" % args.tag)

    sweep = load_sweep(args.sweep_dir)
    if not sweep:
        print("no sweep files in %s - run window_length_sensitivity.py first" % args.sweep_dir)
        return 1
    for path in (baseline_path, mask_path):
        if not path.is_file():
            print("missing %s - run step2_v31_predictions_explanations_masking_sliding.py first"
                  % path)
            return 1

    print("loaded window lengths: %s" % sorted(sweep))
    mask_rows = read_csv(mask_path)
    baseline_rows = read_csv(baseline_path)
    report, summary, conc, cov, tests = build_report(
        sweep, mask_rows, baseline_rows, args.sweep_dir)
    sys.stdout.write(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        io.open(args.out, "w", encoding="utf-8").write(report)
        print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
