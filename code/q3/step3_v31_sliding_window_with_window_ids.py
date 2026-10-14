#!/usr/bin/env python3
"""问题三 步骤 3：滑窗遮蔽 + 窗口编号（论文 §7 素材追溯表的底表）。

与 step2 的第 3 段同一套遮蔽口径，区别只有两点：

1. 使用 **V3.1**（``mtp_prmf_v31_seed1111``）——全文最终主模型，与论文 §7 一致；
2. 给每个 (样本, 模态) 的有效窗口按位置顺序编号 ``window_id``，供滑窗敏感性
   （``window_length_sensitivity.py``）与素材追溯图使用。

模型代码不复制：直接 import 随包的 ``methods/Q2/code/q2/``（与 step2 同一个检查点）。

用法::

    python step3_v31_sliding_window_with_window_ids.py \
        --raw <...>/attachment4_raw.npz \
        --normalizer ../Q2/assets/normalizer.npz \
        --checkpoint ../Q2/assets/v31_best_seed1111_epoch16.pt \
        --bert <bert-base-uncased 目录> \
        --output-dir <输出目录>

输出
    attachment4_baseline_v31.csv        无遮蔽基准（含内容长度）
    attachment4_sliding_window_v31.csv  有效窗口的 ΔL1 / Δ强度 / 极性翻转
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

# Q3 复用 Q2 的模型与核心代码，不复制一份。
sys.path.insert(0, str(HERE.parents[1] / "q2" / "q2"))

from q2.core.checkpoint import load_compact_model_state  # noqa: E402
from q2.core.data import FeatureNormalizer  # noqa: E402
from q2.models.registry import build_model_from_checkpoint  # noqa: E402


CLASS_NAMES = ("Negative", "Neutral", "Positive")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="V3.1 附件4 滑窗遮蔽（带 window_id）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--raw", type=Path, required=True,
                        help="step1 产出的 attachment4_raw.npz")
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="V3.1 主模型 checkpoint")
    parser.add_argument("--bert", required=True,
                        help="bert-base-uncased 本地目录（见 Q2/prepare_bert.py）")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tag", default="v31", help="输出文件名后缀")
    parser.add_argument("--window", type=int, default=5, help="滑窗长度")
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
    tt = tb[:, 2].astype(np.int64)
    content = (attn == 1) & (input_ids != 101) & (input_ids != 102)
    ao = content & (np.abs(au).sum(-1) > 0)
    vo = content & (np.abs(vi).sum(-1) > 0)
    to_ = content & (input_ids != 100)
    observed = np.stack([to_, ao, vo], 1).astype(bool)
    audio = normalizer.transform(au, "audio", ao)
    vision = normalizer.transform(vi, "vision", vo)
    content_pos = [np.where(content[i])[0] for i in range(n)]

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(checkpoint, args.bert)
    load_compact_model_state(model, checkpoint)
    model = model.to(device).eval()

    def run_batch(ids_, obs, aud, vis):
        batch = {
            "input_ids": torch.from_numpy(ids_).to(device),
            "attention_mask": torch.from_numpy(attn).to(device),
            "token_type_ids": torch.from_numpy(tt).to(device),
            "audio": torch.from_numpy(aud).to(device),
            "vision": torch.from_numpy(vis).to(device),
            "content_mask": torch.from_numpy(content).to(device),
            "observed_mask": torch.from_numpy(obs).to(device),
        }
        with torch.no_grad():
            out = model(batch, compute_clean_targets=False)
        return (torch.softmax(out["classification_logits"], -1).cpu().numpy(),
                out["regression_prediction"].cpu().numpy())

    # ------------------------------------------------ 基准（无遮蔽）
    p_full, y_full = run_batch(input_ids.copy(), observed.copy(),
                               audio.copy(), vision.copy())
    pol = p_full.argmax(1)
    with (args.output_dir / ("attachment4_baseline_%s.csv" % tag)).open(
            "w", newline="", encoding="utf-8-sig") as f:
        f.write("sample_id,content_len,predicted_annotation,predicted_label,"
                "prob_negative,prob_neutral,prob_positive\n")
        for i in range(n):
            f.write("%s,%d,%s,%.6f,%.6f,%.6f,%.6f\n" % (
                ids[i], len(content_pos[i]), CLASS_NAMES[int(pol[i])],
                float(y_full[i]), *p_full[i]))

    # ------------------------------------------------ 滑窗遮蔽
    max_s = max(len(p) for p in content_pos) - args.window + 1
    rows = []
    for m, name in ((0, "text"), (1, "audio"), (2, "vision")):
        for s in range(max_s):
            ids_m = input_ids.copy()
            obs_m = observed.copy()
            aud_m = audio.copy()
            vis_m = vision.copy()
            wmask = np.zeros_like(content, dtype=bool)
            for i in range(n):
                pos = content_pos[i]
                if s + args.window <= len(pos):
                    wmask[i, pos[s:s + args.window]] = True
            if m == 0:
                ids_m[wmask] = 100
                obs_m[:, 0, :] &= ~wmask
            elif m == 1:
                aud_m[wmask] = 0.0
                obs_m[:, 1, :] &= ~wmask
            else:
                vis_m[wmask] = 0.0
                obs_m[:, 2, :] &= ~wmask
            p_w, y_w = run_batch(ids_m, obs_m, aud_m, vis_m)
            for i in range(n):
                pos = content_pos[i]
                if s + args.window <= len(pos) and observed[
                        i, m, pos[s:s + args.window]].all():
                    rows.append({
                        "sample_id": ids[i], "modality": name,
                        "content_start": int(s),
                        "content_end": int(s + args.window - 1),
                        "position_start": int(pos[s]),
                        "position_end": int(pos[s + args.window - 1]),
                        "window_len": args.window,
                        "delta_l1": float(0.5 * np.abs(p_full[i] - p_w[i]).sum()),
                        "delta_prob_pred": float(p_full[i, pol[i]] - p_w[i, pol[i]]),
                        "delta_intensity": float(abs(y_full[i] - y_w[i])),
                        "polarity_flip": int(p_w[i].argmax() != pol[i]),
                    })

    # 每个 (样本, 模态) 内按位置顺序编号
    counters = defaultdict(int)
    for r in rows:
        counters[(r["sample_id"], r["modality"])] += 1
        r["window_id"] = counters[(r["sample_id"], r["modality"])]

    with (args.output_dir / ("attachment4_sliding_window_%s.csv" % tag)).open(
            "w", newline="", encoding="utf-8-sig") as f:
        f.write("sample_id,modality,window_id,content_start,content_end,"
                "position_start,position_end,window_len,delta_l1,"
                "delta_prob_pred,delta_intensity,polarity_flip\n")
        for r in rows:
            f.write("%s,%s,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n" % (
                r["sample_id"], r["modality"], r["window_id"], r["content_start"],
                r["content_end"], r["position_start"], r["position_end"],
                r["window_len"], r["delta_l1"], r["delta_prob_pred"],
                r["delta_intensity"], r["polarity_flip"]))

    print("total valid windows:", len(rows))
    print("by modality:", {m: sum(1 for r in rows if r["modality"] == m)
                           for m in ("text", "audio", "vision")})


if __name__ == "__main__":
    main()
