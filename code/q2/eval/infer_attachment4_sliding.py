"""Run V3 counterfactual sliding-window occlusion on aligned Attachment 4.

Exactly one modality and one fully observed content window are hidden per row.
Text tokens are replaced by [UNK]; audio/vision normalized feature rows are
zeroed.  Observation masks are updated in both cases, while every other input
value remains identical to the unmasked baseline.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from q2.core.checkpoint import load_compact_model_state
from q2.core.data import Attachment3AlignedDataset, FeatureNormalizer
from q2.core.metrics import CLASS_NAMES
from q2.core.prediction import predict_loader
from q2.models.registry import build_model_from_checkpoint


MODALITIES = ("text", "audio", "vision")
MODALITIES_ZH = {"text": "文本", "audio": "音频", "vision": "视觉"}


def arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--normalizer", type=Path, required=True)
    p.add_argument("--bert", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--window-length", type=int, default=5)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def clone_item(item: Mapping[str, object]) -> MutableMapping[str, object]:
    return {key: value.clone() if torch.is_tensor(value) else value for key, value in item.items()}


class SlidingWindowDataset(Dataset):
    def __init__(self, base: Dataset, window_length: int, stride: int) -> None:
        if window_length <= 0 or stride <= 0:
            raise ValueError("window_length and stride must be positive")
        self.base = base
        self.window_length = int(window_length)
        self.stride = int(stride)
        self.plans: List[Dict[str, object]] = []
        self.base_items = [base[index] for index in range(len(base))]
        for sample_index, item in enumerate(self.base_items):
            content_positions = torch.flatnonzero(item["content_mask"]).cpu().numpy()
            original = item["original_observed_mask"].cpu().numpy().astype(bool)
            for modality_index, modality in enumerate(MODALITIES):
                valid_ordinal = 0
                for content_start in range(0, len(content_positions) - self.window_length + 1, self.stride):
                    positions = content_positions[content_start: content_start + self.window_length]
                    # Do not attribute importance to padding or content that was
                    # already absent before the counterfactual intervention.
                    if not original[modality_index, positions].all():
                        continue
                    valid_ordinal += 1
                    self.plans.append({
                        "sample_index": sample_index,
                        "sample_id": str(item["sample_id"]),
                        "modality_index": modality_index,
                        "modality": modality,
                        "valid_window_index": valid_ordinal,
                        "candidate_start_index": content_start + 1,
                        "content_start_1based": content_start + 1,
                        "content_end_1based": content_start + self.window_length,
                        "aligned_start_0based": int(positions[0]),
                        "aligned_end_0based_exclusive": int(positions[-1]) + 1,
                        "aligned_start_1based": int(positions[0]) + 1,
                        "aligned_end_1based_inclusive": int(positions[-1]) + 1,
                        "positions": positions.astype(np.int64),
                        "content_length": int(len(content_positions)),
                    })

    def __len__(self) -> int:
        return len(self.plans)

    def __getitem__(self, index: int) -> MutableMapping[str, object]:
        plan = self.plans[index]
        item = clone_item(self.base_items[int(plan["sample_index"])])
        modality = int(plan["modality_index"])
        positions = torch.as_tensor(plan["positions"], dtype=torch.long)
        before_observed = item["observed_mask"].clone()
        before_ids = item["input_ids"].clone()
        before_audio = item["audio"].clone()
        before_vision = item["vision"].clone()

        if modality == 0:
            item["input_ids"][positions] = 100  # BERT [UNK]
        elif modality == 1:
            item["audio"][positions] = 0.0
        else:
            item["vision"][positions] = 0.0
        item["observed_mask"][modality, positions] = False
        item["augmentation_keep_mask"][modality, positions] = False
        item["artificial_missing_mask"][modality, positions] = True
        item["mask_scenario"] = "attachment4_sliding_" + str(plan["modality"])

        # Contract: only the selected modality/window may change.
        changed_observed = before_observed ^ item["observed_mask"]
        expected = torch.zeros_like(changed_observed)
        expected[modality, positions] = True
        if not torch.equal(changed_observed, expected):
            raise AssertionError("observation mask changed outside the selected window")
        if modality != 0 and not torch.equal(before_ids, item["input_ids"]):
            raise AssertionError("text changed during non-text masking")
        if modality != 1 and not torch.equal(before_audio, item["audio"]):
            raise AssertionError("audio changed during another modality mask")
        if modality != 2 and not torch.equal(before_vision, item["vision"]):
            raise AssertionError("vision changed during another modality mask")
        return item


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    args = arguments()
    device = torch.device(args.device)
    base = Attachment3AlignedDataset(args.data, FeatureNormalizer.load(args.normalizer))
    if len(base) != 20:
        raise ValueError("Attachment 4 aligned set must contain 20 samples")
    windows = SlidingWindowDataset(base, args.window_length, args.stride)
    loader_options = dict(batch_size=args.batch_size, shuffle=False, num_workers=0)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model_from_checkpoint(checkpoint, args.bert)
    load_compact_model_state(model, checkpoint)
    model.to(device)
    baseline = predict_loader(model, DataLoader(base, **loader_options), device)
    occluded = predict_loader(model, DataLoader(windows, **loader_options), device)

    base_index = {sample_id: i for i, sample_id in enumerate(baseline["sample_id"])}
    base_prob = np.asarray(baseline["probabilities"])
    base_reg = np.asarray(baseline["regression_prediction"])
    masked_prob = np.asarray(occluded["probabilities"])
    masked_reg = np.asarray(occluded["regression_prediction"])

    baseline_rows = []
    for i, sample_id in enumerate(baseline["sample_id"]):
        predicted = int(base_prob[i].argmax())
        item = base[i]
        baseline_rows.append({
            "样本编号": sample_id,
            "基准极性": CLASS_NAMES[predicted],
            "基准情感强度": float(base_reg[i]),
            "基准负向概率": float(base_prob[i, 0]),
            "基准中性概率": float(base_prob[i, 1]),
            "基准正向概率": float(base_prob[i, 2]),
            "有效内容长度": int(item["content_mask"].sum()),
            "文本原始可观测数": int(item["original_observed_mask"][0].sum()),
            "音频原始可观测数": int(item["original_observed_mask"][1].sum()),
            "视觉原始可观测数": int(item["original_observed_mask"][2].sum()),
        })

    rows = []
    counts = Counter()
    per_sample_counts: Dict[str, Counter] = defaultdict(Counter)
    for row_index, plan in enumerate(windows.plans):
        sample_id = str(plan["sample_id"])
        b = base_index[sample_id]
        baseline_class = int(base_prob[b].argmax())
        masked_class = int(masked_prob[row_index].argmax())
        probability_change = masked_prob[row_index] - base_prob[b]
        counts[str(plan["modality"])] += 1
        per_sample_counts[sample_id][str(plan["modality"])] += 1
        rows.append({
            "样本编号": sample_id,
            "模态": MODALITIES_ZH[str(plan["modality"])],
            "模态英文": plan["modality"],
            "有效窗口位置编号": int(plan["valid_window_index"]),
            "候选窗口起点编号": int(plan["candidate_start_index"]),
            "内容起始位置_从1计数": int(plan["content_start_1based"]),
            "内容结束位置_从1计数_含末端": int(plan["content_end_1based"]),
            "对齐时间步起点_从0计数": int(plan["aligned_start_0based"]),
            "对齐时间步终点_从0计数_不含末端": int(plan["aligned_end_0based_exclusive"]),
            "对齐时间步起点_从1计数": int(plan["aligned_start_1based"]),
            "对齐时间步终点_从1计数_含末端": int(plan["aligned_end_1based_inclusive"]),
            "窗口长度": args.window_length,
            "有效内容长度": int(plan["content_length"]),
            "基准极性": CLASS_NAMES[baseline_class],
            "遮蔽后极性": CLASS_NAMES[masked_class],
            "极性是否翻转": int(masked_class != baseline_class),
            "基准情感强度": float(base_reg[b]),
            "遮蔽后情感强度": float(masked_reg[row_index]),
            "情感强度变化_遮蔽后减基准": float(masked_reg[row_index] - base_reg[b]),
            "情感强度绝对变化": float(abs(masked_reg[row_index] - base_reg[b])),
            "基准负向概率": float(base_prob[b, 0]),
            "基准中性概率": float(base_prob[b, 1]),
            "基准正向概率": float(base_prob[b, 2]),
            "遮蔽后负向概率": float(masked_prob[row_index, 0]),
            "遮蔽后中性概率": float(masked_prob[row_index, 1]),
            "遮蔽后正向概率": float(masked_prob[row_index, 2]),
            "负向概率变化_遮蔽后减基准": float(probability_change[0]),
            "中性概率变化_遮蔽后减基准": float(probability_change[1]),
            "正向概率变化_遮蔽后减基准": float(probability_change[2]),
            "概率分布L1变化的一半": float(0.5 * np.abs(probability_change).sum()),
            "基准预测类别置信度下降": float(base_prob[b, baseline_class] - masked_prob[row_index, baseline_class]),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = args.output_dir / "附件4_V3基准预测.csv"
    windows_path = args.output_dir / "附件4_V3逐模态滑动窗口遮蔽全部结果.csv"
    arrays_path = args.output_dir / "附件4_V3逐窗口推理数组.npz"
    metadata_path = args.output_dir / "附件4_V3滑动窗口推理说明.json"
    write_csv(baseline_path, baseline_rows)
    write_csv(windows_path, rows)
    np.savez_compressed(
        arrays_path,
        sample_id=np.asarray([str(p["sample_id"]) for p in windows.plans]),
        modality=np.asarray([str(p["modality"]) for p in windows.plans]),
        valid_window_index=np.asarray([int(p["valid_window_index"]) for p in windows.plans]),
        aligned_start_0based=np.asarray([int(p["aligned_start_0based"]) for p in windows.plans]),
        aligned_end_0based_exclusive=np.asarray([int(p["aligned_end_0based_exclusive"]) for p in windows.plans]),
        baseline_probabilities=np.asarray([base_prob[base_index[str(p["sample_id"])]] for p in windows.plans], dtype=np.float32),
        masked_probabilities=masked_prob.astype(np.float32),
        baseline_intensity=np.asarray([base_reg[base_index[str(p["sample_id"])]] for p in windows.plans], dtype=np.float32),
        masked_intensity=masked_reg.astype(np.float32),
    )
    metadata = {
        "model": "MTP-PRMF V3",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "window_length": args.window_length,
        "stride": args.stride,
        "window_position_numbering": "有效窗口位置编号在每个样本、每个模态内从1递增",
        "valid_window": "5个位置全部属于content_mask且在该模态中原本全部可观测",
        "text_masking": "input_ids替换为BERT [UNK]=100；attention_mask保持不变；observed_mask置False",
        "audio_vision_masking": "归一化后的对应特征行置0；observed_mask置False",
        "other_inputs": "除所选模态的所选窗口外全部保持基准输入不变",
        "samples": len(base),
        "total_windows": len(windows),
        "windows_by_modality": dict(counts),
        "windows_by_sample_and_modality": {key: dict(value) for key, value in per_sample_counts.items()},
        "outputs": [str(baseline_path), str(windows_path), str(arrays_path)],
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
