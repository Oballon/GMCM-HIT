#!/usr/bin/env python3
"""问题三 步骤 2：V3.1 单检查点推理 —— 基准预测 + 门控解释 + 整模态遮蔽 + 滑窗遮蔽。

问题三复用的是问题二的**同一个** V3.1 最终模型（`mtp_prmf_v31_seed1111`，seed 1111，
best epoch 16，$Q_{select}$ 0.7434）——本目录**不重复模型代码**，直接 import 随包的
``methods/Q2/code/q2/``。全部操作都**不重新训练、不调参、不选阈值**：每次只改一个模态的
一个窗口（滑窗）或一个模态的全部（整模态），其余输入与无遮蔽基准完全一致。

遮蔽口径（step3、window_length_sensitivity 与之一致）
    文本      正文词元替换为 BERT ``[UNK]`` = 100，``attention_mask`` 不变
    音频/视觉 归一化后的正文行置零，并在 ``observed_mask`` 上置为不可观测

用法::

    python step2_v31_predictions_explanations_masking_sliding.py \
        --raw <...>/attachment4_raw.npz \
        --normalizer ../Q2/assets/normalizer.npz \
        --checkpoint ../Q2/assets/v31_best_seed1111_epoch16.pt \
        --bert <bert-base-uncased 目录> \
        --output-dir <输出目录>

输出（``--tag`` 默认 ``v31``，文件名后缀随之变化）

    attachment4_baseline_<tag>.csv                  基准（含内容长度）
    attachment4_predictions_<tag>.csv               20 条预测
    attachment4_explanations_<tag>.csv              主要参考模态 + 模态门控权重
    attachment4_modality_masking_scores_<tag>.csv   整模态遮蔽（60 行 = 20 样本 × 3 模态）
    attachment4_sliding_window_<tag>.csv            滑窗遮蔽（有效窗口）
    attachment4_<tag>_metadata.json                 模型标识、遮蔽规则与字段语义
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

# Q3 复用 Q2 的模型与核心代码，不复制一份。包内布局固定为
# <包根>/methods/Q2/code 与 <包根>/methods/Q3/code。
sys.path.insert(0, str(HERE.parents[1] / "q2" / "q2"))

from q2.core.checkpoint import load_compact_model_state  # noqa: E402
from q2.core.data import FeatureNormalizer  # noqa: E402
from q2.models.registry import build_model_from_checkpoint  # noqa: E402


CLASS_NAMES = ("Negative", "Neutral", "Positive")
WINDOW = 5


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V3.1 附件4 基准/解释/整模态遮蔽/滑窗遮蔽",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--raw", type=Path, required=True,
                        help="step1 产出的 attachment4_raw.npz")
    parser.add_argument("--normalizer", type=Path, required=True,
                        help="标准化参数（随包 assets/normalizer.npz）")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="V3.1 主模型 checkpoint")
    parser.add_argument("--bert", required=True,
                        help="bert-base-uncased 本地目录（见 Q2/prepare_bert.py）")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run", default="mtp_prmf_v31_seed1111",
                        help="写进 metadata 的 run 名（仅用于标识）")
    parser.add_argument("--tag", default="v31", help="输出文件名后缀")
    parser.add_argument("--window", type=int, default=WINDOW, help="滑窗长度")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    tag = args.tag
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = np.load(args.raw, allow_pickle=True)
    ids = [str(x) for x in raw["ids"]]
    tb = raw["text_bert"]
    au = raw["audio"].astype(np.float32)
    vi = raw["vision"].astype(np.float32)
    n = len(ids)
    normalizer = FeatureNormalizer.load(args.normalizer)

    input_ids = tb[:, 0].astype(np.int64)
    attn = tb[:, 1].astype(np.int64)
    token_types = tb[:, 2].astype(np.int64)
    content = (attn == 1) & (input_ids != 101) & (input_ids != 102)
    audio_observed = content & (np.abs(au).sum(-1) > 0)
    vision_observed = content & (np.abs(vi).sum(-1) > 0)
    text_observed = content & (input_ids != 100)
    observed = np.stack([text_observed, audio_observed, vision_observed], 1).astype(bool)
    audio = normalizer.transform(au, "audio", audio_observed)
    vision = normalizer.transform(vi, "vision", vision_observed)
    content_pos = [np.where(content[i])[0] for i in range(n)]

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(checkpoint, args.bert)
    load_compact_model_state(model, checkpoint)
    model = model.to(device).eval()

    def run_batch(ids_, obs, aud, vis):
        batch = {
            "input_ids": torch.from_numpy(ids_).to(device),
            "attention_mask": torch.from_numpy(attn).to(device),
            "token_type_ids": torch.from_numpy(token_types).to(device),
            "audio": torch.from_numpy(aud).to(device),
            "vision": torch.from_numpy(vis).to(device),
            "content_mask": torch.from_numpy(content).to(device),
            "observed_mask": torch.from_numpy(obs).to(device),
        }
        with torch.no_grad():
            out = model(batch, compute_clean_targets=False)
        return (torch.softmax(out["classification_logits"], -1).cpu().numpy(),
                out["regression_prediction"].cpu().numpy(),
                out["modality_weights"].cpu().numpy())

    # ---------------------------------------------------------- 1. 基准 + 解释
    p_full, y_full, w_full = run_batch(input_ids.copy(), observed.copy(),
                                       audio.copy(), vision.copy())
    polarity = p_full.argmax(1)
    with (args.output_dir / ("attachment4_baseline_%s.csv" % tag)).open(
            "w", newline="", encoding="utf-8-sig") as stream:
        stream.write("sample_id,content_len,predicted_annotation,predicted_label,"
                     "prob_negative,prob_neutral,prob_positive\n")
        for i in range(n):
            stream.write("%s,%d,%s,%.6f,%.6f,%.6f,%.6f\n" % (
                ids[i], len(content_pos[i]), CLASS_NAMES[int(polarity[i])],
                float(y_full[i]), *p_full[i]))
    with (args.output_dir / ("attachment4_predictions_%s.csv" % tag)).open(
            "w", newline="", encoding="utf-8-sig") as stream:
        stream.write("sample_id,predicted_annotation,predicted_label,"
                     "prob_negative,prob_neutral,prob_positive\n")
        for i in range(n):
            stream.write("%s,%s,%.6f,%.6f,%.6f,%.6f\n" % (
                ids[i], CLASS_NAMES[int(polarity[i])], float(y_full[i]), *p_full[i]))
    with (args.output_dir / ("attachment4_explanations_%s.csv" % tag)).open(
            "w", newline="", encoding="utf-8-sig") as stream:
        stream.write("sample_id,predicted_annotation,main_modality,modality_weight_text,"
                     "modality_weight_audio,modality_weight_vision,"
                     "text_observed_rate,audio_observed_rate,vision_observed_rate\n")
        for i in range(n):
            observed_rate = observed[i].sum(1) / max(len(content_pos[i]), 1)
            stream.write("%s,%s,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n" % (
                ids[i], CLASS_NAMES[int(polarity[i])],
                ["Text", "Audio", "Vision"][int(w_full[i].argmax())],
                *w_full[i], *observed_rate))
    np.savez(args.output_dir / ("attachment4_full_arrays_%s.npz" % tag),
             ids=np.asarray(ids), probabilities=p_full, polarity=polarity,
             intensity=y_full, modality_weight=w_full,
             content_mask=content, observed_mask=observed)
    print("1. baseline/predictions/explanations written")

    # ---------------------------------------------------------- 2. 整模态遮蔽
    rows = []
    for modality, name in ((0, "text"), (1, "audio"), (2, "vision")):
        ids_m = input_ids.copy()
        obs_m = observed.copy()
        aud_m = audio.copy()
        vis_m = vision.copy()
        if modality == 0:
            ids_m[content] = 100
            obs_m[:, 0, :] &= ~content
        elif modality == 1:
            aud_m[content] = 0.0
            obs_m[:, 1, :] &= ~content
        else:
            vis_m[content] = 0.0
            obs_m[:, 2, :] &= ~content
        p_m, y_m, _ = run_batch(ids_m, obs_m, aud_m, vis_m)
        for i in range(n):
            rows.append({
                "sample_id": ids[i], "modality": name,
                "delta_l1": float(0.5 * np.abs(p_full[i] - p_m[i]).sum()),
                "delta_prob_pred": float(p_full[i, polarity[i]] - p_m[i, polarity[i]]),
                "delta_intensity": float(abs(y_full[i] - y_m[i])),
                "polarity_flip": int(p_m[i].argmax() != polarity[i]),
            })
    with (args.output_dir / ("attachment4_modality_masking_scores_%s.csv" % tag)).open(
            "w", newline="", encoding="utf-8-sig") as stream:
        stream.write("sample_id,modality,delta_l1,delta_prob_pred,"
                     "delta_intensity,polarity_flip\n")
        for row in rows:
            stream.write("%s,%s,%.6f,%.6f,%.6f,%d\n" % (
                row["sample_id"], row["modality"], row["delta_l1"],
                row["delta_prob_pred"], row["delta_intensity"], row["polarity_flip"]))
    print("2. masking scores written (%d rows)" % len(rows))

    # ---------------------------------------------------------- 3. 滑窗遮蔽
    # 有效窗口 = 5 个位置全部落在内容区，且在被遮模态上原本可观测
    max_start = max(len(p) for p in content_pos) - args.window + 1
    window_rows = []
    for modality, name in ((0, "text"), (1, "audio"), (2, "vision")):
        for start in range(max_start):
            ids_m = input_ids.copy()
            obs_m = observed.copy()
            aud_m = audio.copy()
            vis_m = vision.copy()
            window_mask = np.zeros_like(content, dtype=bool)
            for i in range(n):
                pos = content_pos[i]
                if start + args.window <= len(pos):
                    window_mask[i, pos[start:start + args.window]] = True
            if modality == 0:
                ids_m[window_mask] = 100
                obs_m[:, 0, :] &= ~window_mask
            elif modality == 1:
                aud_m[window_mask] = 0.0
                obs_m[:, 1, :] &= ~window_mask
            else:
                vis_m[window_mask] = 0.0
                obs_m[:, 2, :] &= ~window_mask
            p_w, y_w, _ = run_batch(ids_m, obs_m, aud_m, vis_m)
            for i in range(n):
                pos = content_pos[i]
                if start + args.window <= len(pos) and observed[
                        i, modality, pos[start:start + args.window]].all():
                    window_rows.append({
                        "sample_id": ids[i], "modality": name,
                        "content_start": int(start),
                        "content_end": int(start + args.window - 1),
                        "position_start": int(pos[start]),
                        "position_end": int(pos[start + args.window - 1]),
                        "window_len": args.window,
                        "delta_l1": float(0.5 * np.abs(p_full[i] - p_w[i]).sum()),
                        "delta_prob_pred": float(p_full[i, polarity[i]] - p_w[i, polarity[i]]),
                        "delta_intensity": float(abs(y_full[i] - y_w[i])),
                        "polarity_flip": int(p_w[i].argmax() != polarity[i]),
                    })
    counters = defaultdict(int)
    for row in window_rows:
        counters[(row["sample_id"], row["modality"])] += 1
        row["window_id"] = counters[(row["sample_id"], row["modality"])]
    with (args.output_dir / ("attachment4_sliding_window_%s.csv" % tag)).open(
            "w", newline="", encoding="utf-8-sig") as stream:
        stream.write("sample_id,modality,window_id,content_start,content_end,"
                     "position_start,position_end,window_len,delta_l1,"
                     "delta_prob_pred,delta_intensity,polarity_flip\n")
        for row in window_rows:
            stream.write("%s,%s,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n" % (
                row["sample_id"], row["modality"], row["window_id"],
                row["content_start"], row["content_end"], row["position_start"],
                row["position_end"], row["window_len"], row["delta_l1"],
                row["delta_prob_pred"], row["delta_intensity"], row["polarity_flip"]))
    print("3. sliding window written (%d valid windows)" % len(window_rows))

    # ---------------------------------------------------------- 4. metadata
    (args.output_dir / ("attachment4_%s_metadata.json" % tag)).write_text(json.dumps({
        "model": args.run,
        "model_note": "V3.1 是全文最终主模型（V3 结构 + 类别加权 + 分类—回归一致性约束；"
                      "seed 1111，best epoch 16，Q_select=0.7434），问题二与问题三共用同一个检查点",
        "checkpoint": str(args.checkpoint),
        "seed": 1111,
        "best_epoch": 16,
        "sliding_window": {
            "length": args.window, "stride": 1,
            "valid": "窗口完全位于内容区且在被遮模态原本可观测",
            "text_masking": "[UNK] 替换", "av_masking": "整行置零 + observed False",
        },
        "modality_weights_source": "学习式模态门控 softmax(MLP(h_m))",
        "outputs": {
            "baseline": "attachment4_baseline_%s.csv" % tag,
            "predictions": "attachment4_predictions_%s.csv" % tag,
            "explanations": "attachment4_explanations_%s.csv" % tag,
            "masking_scores": "attachment4_modality_masking_scores_%s.csv" % tag,
            "sliding_window": "attachment4_sliding_window_%s.csv" % tag,
            "full_arrays": "attachment4_full_arrays_%s.npz" % tag,
        },
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("4. metadata written; done")


if __name__ == "__main__":
    main()
