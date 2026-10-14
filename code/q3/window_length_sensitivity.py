# -*- coding: utf-8 -*-
"""Window-length sensitivity sweep for the Q3 sliding-window occlusion evidence.

Rationale
---------
Every Q3 interpretability conclusion depends on ``WINDOW = 5`` (the length of the
sliding occlusion window): the concentration ratio ``C``, the coverage ``cov``, the
key feature sequences that get located, and the longitudinal distribution in 5.2.
That parameter had never been perturbed.

This script re-runs the *same* occlusion protocol for several window lengths so the
paper can report whether the conclusions survive the choice.

Design notes
------------
* The unmasked baseline predictions are read from the frozen
  ``attachment4_predictions_v31.csv`` instead of being recomputed, so every
  ``delta_l1`` is defined against the exact same reference as the published table
  and the ``L=5`` sweep reproduces the frozen numbers bit-for-bit.
* Only the masking operator changes between window lengths; the model, the
  normalizer, the observed/content masks and the validity rule are untouched.
* Results land in the ``--output-dir`` you pass (随包不含该目录) and never
  overwrite the frozen v31 deliverables.

Usage
-----
    python window_length_sensitivity.py --lengths 3 5 7 9 \
        --raw <...>/attachment4_raw.npz \
        --normalizer ../Q2/assets/normalizer.npz \
        --checkpoint ../Q2/assets/v31_best_seed1111_epoch16.pt \
        --bert <bert-base-uncased 目录> \
        --frozen-dir <step2 的输出目录> \
        --output-dir <输出目录>

    # 只校验 L=5 能否逐位复现已冻结的 v31 滑窗表（step2/step3 的产物）
    python window_length_sensitivity.py --lengths 5 --verify-only ...

遮蔽算子、模型、normalizer、内容/观测掩码与有效窗口判据都与 step2/step3 完全一致；
被扰动的只有**窗口长度**这一个超参数。

模型代码不复制：直接 import 随包的 ``methods/Q2/code/q2/``（同一个 V3.1 检查点）。
"""

from __future__ import annotations

import argparse
import csv
import json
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

#: 以下路径由 main() 从命令行参数填入（模块级函数直接引用）。
RAW_PATH = NORMALIZER_PATH = CHECKPOINT = None
FROZEN_PREDICTIONS = FROZEN_SLIDING = MASK_SCORES = None
OUT_DIR = None


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="窗口长度敏感性扫描",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lengths", type=int, nargs="+", default=[3, 5, 7],
                        help="窗口长度集合（论文表 8.3 用的是 3 5 7）")
    parser.add_argument("--raw", type=Path, required=True,
                        help="step1 产出的 attachment4_raw.npz")
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="V3.1 主模型 checkpoint")
    parser.add_argument("--frozen-dir", type=Path, required=True,
                        help="step2/step3 的输出目录（读取冻结基准，并在 L=5 时逐位校验）")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run", default="mtp_prmf_v31_seed1111",
                        help="写进 summary 的 run 名（仅用于标识）")
    parser.add_argument("--tag", default="v31", help="冻结文件名后缀")
    parser.add_argument("--bert", required=True,
                        help="bert-base-uncased 本地目录（见 Q2/prepare_bert.py）")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force", action="store_true", help="recompute existing outputs")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="only check that --lengths reproduces the frozen v31 numbers, write nothing",
    )
    return parser.parse_args(argv)


def load_inputs():
    """Rebuild the exact masks / normalised features the frozen v31 run used."""
    raw = np.load(RAW_PATH, allow_pickle=True)
    ids = [str(x) for x in raw["ids"]]
    tb = raw["text_bert"]
    au = raw["audio"].astype(np.float32)
    vi = raw["vision"].astype(np.float32)
    norm = FeatureNormalizer.load(str(NORMALIZER_PATH))

    input_ids = tb[:, 0].astype(np.int64)
    attn = tb[:, 1].astype(np.int64)
    token_types = tb[:, 2].astype(np.int64)
    content = (attn == 1) & (input_ids != 101) & (input_ids != 102)
    audio_observed = content & (np.abs(au).sum(-1) > 0)
    vision_observed = content & (np.abs(vi).sum(-1) > 0)
    text_observed = content & (input_ids != 100)
    observed = np.stack([text_observed, audio_observed, vision_observed], 1).astype(bool)
    audio = norm.transform(au, "audio", audio_observed)
    vision = norm.transform(vi, "vision", vision_observed)
    content_pos = [np.where(content[i])[0] for i in range(len(ids))]
    return dict(ids=ids, input_ids=input_ids, attn=attn, token_types=token_types,
                content=content, observed=observed, audio=audio, vision=vision,
                content_pos=content_pos)


def load_frozen_baseline():
    """Read the frozen unmasked reference so deltas share one reference point."""
    probs, intensity, polarity = {}, {}, {}
    with FROZEN_PREDICTIONS.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            sid = row["sample_id"]
            probs[sid] = np.array([float(row["prob_negative"]), float(row["prob_neutral"]),
                                   float(row["prob_positive"])], dtype=np.float64)
            intensity[sid] = float(row["predicted_label"])
            polarity[sid] = CLASS_NAMES.index(row["predicted_annotation"])
    return probs, intensity, polarity


def load_model(bert: str, device: torch.device):
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = build_model_from_checkpoint(ckpt, bert)
    load_compact_model_state(model, ckpt)
    return model.to(device).eval()


def make_runner(model, data, device):
    attn = torch.from_numpy(data["attn"]).to(device)
    token_types = torch.from_numpy(data["token_types"]).to(device)
    content = torch.from_numpy(data["content"]).to(device)

    def run(input_ids, observed, audio, vision):
        batch = {
            "input_ids": torch.from_numpy(input_ids).to(device),
            "attention_mask": attn,
            "token_type_ids": token_types,
            "audio": torch.from_numpy(audio).to(device),
            "vision": torch.from_numpy(vision).to(device),
            "content_mask": content,
            "observed_mask": torch.from_numpy(observed).to(device),
        }
        with torch.no_grad():
            out = model(batch, compute_clean_targets=False)
        return (torch.softmax(out["classification_logits"], -1).cpu().numpy(),
                out["regression_prediction"].cpu().numpy())

    return run


def sweep_length(window, run_batch, data, baseline):
    """One full sliding-window pass for a given window length."""
    probs_full, intensity_full, polarity = baseline
    ids = data["ids"]
    input_ids, observed = data["input_ids"], data["observed"]
    audio, vision = data["audio"], data["vision"]
    content, content_pos = data["content"], data["content_pos"]
    n = len(ids)
    max_start = max(len(p) for p in content_pos) - window + 1

    rows = []
    for modality, name in ((0, "text"), (1, "audio"), (2, "vision")):
        for start in range(max_start):
            ids_masked = input_ids.copy()
            observed_masked = observed.copy()
            audio_masked = audio.copy()
            vision_masked = vision.copy()
            window_mask = np.zeros_like(content, dtype=bool)
            for i in range(n):
                pos = content_pos[i]
                if start + window <= len(pos):
                    window_mask[i, pos[start:start + window]] = True
            if modality == 0:
                ids_masked[window_mask] = 100
                observed_masked[:, 0, :] &= ~window_mask
            elif modality == 1:
                audio_masked[window_mask] = 0.0
                observed_masked[:, 1, :] &= ~window_mask
            else:
                vision_masked[window_mask] = 0.0
                observed_masked[:, 2, :] &= ~window_mask

            p_masked, y_masked = run_batch(ids_masked, observed_masked, audio_masked, vision_masked)

            for i in range(n):
                pos = content_pos[i]
                if start + window > len(pos):
                    continue
                # validity rule: whole window inside the content region AND
                # originally observed in the masked modality
                if not observed[i, modality, pos[start:start + window]].all():
                    continue
                sid = ids[i]
                ref_p, ref_y = probs_full[sid], intensity_full[sid]
                rows.append({
                    "sample_id": sid, "modality": name, "window_len": window,
                    "content_start": int(start), "content_end": int(start + window - 1),
                    "position_start": int(pos[start]),
                    "position_end": int(pos[start + window - 1]),
                    "delta_l1": float(0.5 * np.abs(ref_p - p_masked[i]).sum()),
                    "delta_prob_pred": float(ref_p[polarity[sid]] - p_masked[i, polarity[sid]]),
                    "delta_intensity": float(abs(ref_y - float(y_masked[i]))),
                    "polarity_flip": int(int(p_masked[i].argmax()) != polarity[sid]),
                })

    counters = defaultdict(int)
    for row in rows:
        counters[(row["sample_id"], row["modality"])] += 1
        row["window_id"] = counters[(row["sample_id"], row["modality"])]
    return rows


COLUMNS = ("sample_id", "modality", "window_id", "content_start", "content_end",
           "position_start", "position_end", "window_len", "delta_l1",
           "delta_prob_pred", "delta_intensity", "polarity_flip")


def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        fh.write(",".join(COLUMNS) + "\n")
        for row in rows:
            fh.write("%s,%s,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d\n" % (
                row["sample_id"], row["modality"], row["window_id"], row["content_start"],
                row["content_end"], row["position_start"], row["position_end"],
                row["window_len"], row["delta_l1"], row["delta_prob_pred"],
                row["delta_intensity"], row["polarity_flip"]))


def verify_against_frozen(rows) -> bool:
    """L=5 must reproduce the frozen v31 sliding-window table exactly."""
    if not FROZEN_SLIDING.exists():
        print("  [verify] frozen sliding window table not found, skipping")
        return True
    frozen = {}
    with FROZEN_SLIDING.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            frozen[(row["sample_id"], row["modality"], int(row["window_id"]))] = row
    mine = {(r["sample_id"], r["modality"], r["window_id"]): r for r in rows}
    if set(frozen) != set(mine):
        print("  [verify] FAIL key mismatch: frozen=%d mine=%d, |sym diff|=%d"
              % (len(frozen), len(mine), len(set(frozen) ^ set(mine))))
        return False
    worst, worst_key = 0.0, None
    for key, ref in frozen.items():
        got = mine[key]
        for field in ("content_start", "content_end", "position_start", "position_end",
                      "polarity_flip"):
            if int(ref[field]) != int(got[field]):
                print("  [verify] FAIL %s field=%s frozen=%s mine=%s"
                      % (key, field, ref[field], got[field]))
                return False
        diff = abs(float(ref["delta_l1"]) - float(got["delta_l1"]))
        if diff > worst:
            worst, worst_key = diff, key
    tol = 1e-5  # CSV is stored at 6 decimals
    ok = worst <= tol
    print("  [verify] %s  %d windows, max |delta_l1 diff| = %.2e (tol %.0e)%s"
          % ("PASS" if ok else "FAIL", len(frozen), worst, tol,
             "" if worst_key is None else " at %s" % (worst_key,)))
    return ok


def summarise(all_rows):
    """Print the quantities the paper needs, per window length."""
    print()
    print("=" * 104)
    print("窗口长度敏感性汇总")
    print("=" * 104)
    header = "%-6s %-8s %-10s %-10s %-10s %-9s %-9s %-9s" % (
        "L", "窗口数", "T 均值", "A 均值", "V 均值", "T占比", "T翻转数", "T翻转率")
    print(header)
    print("-" * 104)
    summary = {}
    for window in sorted(all_rows):
        rows = all_rows[window]
        by_mod = defaultdict(list)
        for row in rows:
            by_mod[row["modality"]].append(row)
        means = {m: float(np.mean([float(r["delta_l1"]) for r in by_mod[m]]))
                 for m in ("text", "audio", "vision") if by_mod[m]}
        total = sum(means.values())
        text_rows = by_mod["text"]
        flips = sum(int(r["polarity_flip"]) for r in text_rows)
        print("%-6d %-8d %-10.4f %-10.4f %-10.4f %-9.1f%% %-9d %-9.2f%%" % (
            window, len(rows), means["text"], means["audio"], means["vision"],
            100.0 * means["text"] / total, flips, 100.0 * flips / len(text_rows)))
        summary[window] = dict(
            n_windows=len(rows),
            mean_by_modality=means,
            text_share=100.0 * means["text"] / total,
            text_flips=flips,
            text_flip_rate=100.0 * flips / len(text_rows),
            audio_flips=sum(int(r["polarity_flip"]) for r in by_mod["audio"]),
            vision_flips=sum(int(r["polarity_flip"]) for r in by_mod["vision"]),
        )

    # per-sample concentration and coverage per window length
    print()
    print("每样本集中度 C = max_j s_j / Delta L1(text)  —— 用于看 C 是否随 L 移动")
    print("-" * 104)
    whole = {}
    if not MASK_SCORES.exists():
        print("  [集中度] 未找到 %s，跳过该段" % MASK_SCORES)
        return summary
    with MASK_SCORES.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["modality"] == "text":
                whole[row["sample_id"]] = float(row["delta_l1"])
    ids = sorted(whole)
    header = "%-6s %s" % ("样本", "  ".join("L=%-6d" % w for w in sorted(all_rows)))
    print(header)
    print("-" * 104)
    conc = {w: {} for w in sorted(all_rows)}
    for sid in ids:
        cells = []
        for window in sorted(all_rows):
            vals = [float(r["delta_l1"]) for r in all_rows[window]
                    if r["sample_id"] == sid and r["modality"] == "text"]
            c = max(vals) / whole[sid] if vals else float("nan")
            conc[window][sid] = c
            cells.append("%-8.3f" % c)
        print("%-6s %s" % (sid, "  ".join(cells)))

    print()
    print("C 的中位数、跨样本跨度（max/min）与形态分类阈值 1.0 上下样本数（论文表 8.3 末段）:")
    for window in sorted(all_rows):
        vals = [v for v in conc[window].values() if not np.isnan(v)]
        above = sum(1 for v in vals if v >= 1.0)
        print("  L=%-3d C 中位数 %.3f，范围 %.3f ~ %.3f（跨度 %dx），C>=1.0 的样本数 %d/%d" % (
            window, float(np.median(vals)), min(vals), max(vals),
            int(round(max(vals) / max(min(vals), 1e-6))), above, len(vals)))
        summary[window]["concentration_median"] = float(np.median(vals))
        summary[window]["concentration_above_1"] = above
    return summary


def main() -> int:
    global RAW_PATH, NORMALIZER_PATH, CHECKPOINT, OUT_DIR
    global FROZEN_PREDICTIONS, FROZEN_SLIDING, MASK_SCORES
    args = parse_args()
    lengths = sorted(set(args.lengths))
    device = torch.device(args.device)

    RAW_PATH = Path(args.raw)
    NORMALIZER_PATH = Path(args.normalizer)
    CHECKPOINT = Path(args.checkpoint)
    OUT_DIR = Path(args.output_dir)
    frozen = Path(args.frozen_dir)
    FROZEN_PREDICTIONS = frozen / ("attachment4_predictions_%s.csv" % args.tag)
    FROZEN_SLIDING = frozen / ("attachment4_sliding_window_%s.csv" % args.tag)
    MASK_SCORES = frozen / ("attachment4_modality_masking_scores_%s.csv" % args.tag)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("device=%s  run=%s  lengths=%s" % (device, args.run, lengths))

    data = load_inputs()
    baseline = load_frozen_baseline()
    print("loaded %d samples; baseline reference read from frozen v31 predictions"
          % len(data["ids"]))

    model = load_model(args.bert, device)
    run_batch = make_runner(model, data, device)

    all_rows = {}
    for window in lengths:
        out_path = OUT_DIR / ("sliding_window_v31_L%d.csv" % window)
        if args.verify_only and window != 5:
            continue
        if out_path.exists() and not args.force and not args.verify_only:
            print("[L=%d] reusing %s" % (window, out_path))
            with out_path.open(encoding="utf-8-sig") as fh:
                rows = []
                for row in csv.DictReader(fh):
                    row["window_id"] = int(row["window_id"])
                    row["window_len"] = int(row["window_len"])
                    for f in ("content_start", "content_end", "position_start",
                              "position_end", "polarity_flip"):
                        row[f] = int(row[f])
                    for f in ("delta_l1", "delta_prob_pred", "delta_intensity"):
                        row[f] = float(row[f])
                    rows.append(row)
            all_rows[window] = rows
            continue

        print("[L=%d] sweeping ..." % window)
        rows = sweep_length(window, run_batch, data, baseline)
        all_rows[window] = rows
        counts = defaultdict(int)
        for row in rows:
            counts[row["modality"]] += 1
        print("[L=%d] %d valid windows  %s" % (window, len(rows), dict(counts)))

        if window == 5:
            ok = verify_against_frozen(rows)
            if not ok:
                print("  refusing to trust the sweep: L=5 does not reproduce the frozen table")
                return 2
        if not args.verify_only:
            write_rows(out_path, rows)
            print("[L=%d] wrote %s" % (window, out_path))

    if args.verify_only:
        return 0

    summary = summarise(all_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": args.run,
        "lengths": lengths,
        "baseline_reference": str(FROZEN_PREDICTIONS),
        "protocol": {
            "mask_text": "content tokens -> [UNK]=100, attention unchanged",
            "mask_av": "normalised content rows zeroed + observed False",
            "validity": "whole window inside content AND originally observed",
        },
        "summary": {str(k): v for k, v in summary.items()},
    }
    with (OUT_DIR / "window_sweep_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print()
    print("wrote %s" % (OUT_DIR / "window_sweep_summary.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
