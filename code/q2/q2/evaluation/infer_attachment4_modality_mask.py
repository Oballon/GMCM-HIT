"""Run V3.1 counterfactual whole-modality occlusion on aligned Attachment 4.

Exactly one whole modality is hidden per pass; every other input value
remains identical to the unmasked baseline.  Text tokens are replaced by
[UNK]; audio/vision normalized feature rows are zeroed; observation masks
are updated in both cases.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Sequence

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
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def clone_item(item: Mapping[str, object]) -> MutableMapping[str, object]:
    return {key: value.clone() if torch.is_tensor(value) else value for key, value in item.items()}


class WholeModalityMaskDataset(Dataset):
    """One masked copy of every sample for every modality, plus the baseline."""

    def __init__(self, base: Dataset) -> None:
        self.base_items = [base[index] for index in range(len(base))]
        self.plans: List[Dict[str, object]] = []
        for sample_index in range(len(self.base_items)):
            self.plans.append({"sample_index": sample_index, "modality_index": None, "modality": None})
            for modality_index, modality in enumerate(MODALITIES):
                self.plans.append({
                    "sample_index": sample_index,
                    "modality_index": modality_index,
                    "modality": modality,
                })

    def __len__(self) -> int:
        return len(self.plans)

    def __getitem__(self, index: int) -> MutableMapping[str, object]:
        plan = self.plans[index]
        item = clone_item(self.base_items[int(plan["sample_index"])])
        modality = plan["modality_index"]
        if modality is None:
            return item
        content = item["content_mask"]
        if modality == 0:
            item["input_ids"][content] = 100  # BERT [UNK]
        elif modality == 1:
            item["audio"][content] = 0.0
        else:
            item["vision"][content] = 0.0
        item["observed_mask"][modality, content] = False
        item["mask_scenario"] = "attachment4_mask_" + str(plan["modality"])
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
    dataset = WholeModalityMaskDataset(base)
    loader_options = dict(batch_size=args.batch_size, shuffle=False, num_workers=0)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model_from_checkpoint(checkpoint, args.bert)
    load_compact_model_state(model, checkpoint)
    model.to(device)
    predictions = predict_loader(model, DataLoader(dataset, **loader_options), device)

    sample_ids = [str(x) for x in predictions["sample_id"]]
    base_mask = np.asarray([i for i, p in enumerate(dataset.plans) if p["modality_index"] is None])
    probs = np.asarray(predictions["probabilities"])
    reg = np.asarray(predictions["regression_prediction"])
    base_prob = probs[base_mask]
    base_reg = reg[base_mask]
    base_index = {sid: i for i, sid in enumerate(sample_ids)}

    rows = []
    for row_index, plan in enumerate(dataset.plans):
        modality_index = plan["modality_index"]
        if modality_index is None:
            continue
        sample_id = str(plan["sample_id"])
        b = base_index[sample_id]
        baseline_class = int(base_prob[b].argmax())
        masked_class = int(probs[row_index].argmax())
        probability_change = probs[row_index] - base_prob[b]
        rows.append({
            "样本编号": sample_id,
            "模态": MODALITIES_ZH[str(plan["modality"])],
            "模态英文": plan["modality"],
            "基准极性": CLASS_NAMES[baseline_class],
            "遮蔽后极性": CLASS_NAMES[masked_class],
            "极性是否翻转": int(masked_class != baseline_class),
            "基准情感强度": float(base_reg[b]),
            "遮蔽后情感强度": float(reg[row_index]),
            "情感强度变化_遮蔽后减基准": float(reg[row_index] - base_reg[b]),
            "情感强度绝对变化": float(abs(reg[row_index] - base_reg[b])),
            "基准负向概率": float(base_prob[b, 0]),
            "基准中性概率": float(base_prob[b, 1]),
            "基准正向概率": float(base_prob[b, 2]),
            "遮蔽后负向概率": float(probs[row_index, 0]),
            "遮蔽后中性概率": float(probs[row_index, 1]),
            "遮蔽后正向概率": float(probs[row_index, 2]),
            "负向概率变化_遮蔽后减基准": float(probability_change[0]),
            "中性概率变化_遮蔽后减基准": float(probability_change[1]),
            "正向概率变化_遮蔽后减基准": float(probability_change[2]),
            "概率分布L1变化的一半": float(0.5 * np.abs(probability_change).sum()),
            "基准预测类别置信度下降": float(base_prob[b, baseline_class] - probs[row_index, baseline_class]),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.output_dir / "附件4_V3.1整模态遮蔽结果.csv"
    arrays_path = args.output_dir / "附件4_V3.1整模态遮蔽推理数组.npz"
    metadata_path = args.output_dir / "附件4_V3.1整模态遮蔽说明.json"
    write_csv(rows_path, rows)
    np.savez_compressed(
        arrays_path,
        sample_id=np.asarray([str(p["sample_id"]) for p in dataset.plans]),
        modality=np.asarray([str(p["modality"]) if p["modality"] is not None else "baseline" for p in dataset.plans]),
        probabilities=probs.astype(np.float32),
        intensity=reg.astype(np.float32),
    )
    metadata = {
        "model": "MTP-PRMF V3.1",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "plans": "baseline + mask_text + mask_audio + mask_vision，每条样本 4 行",
        "text_masking": "正文词元替换为 BERT [UNK]=100，attention_mask 不变，observed_mask 置 False",
        "audio_vision_masking": "归一化后的正文特征行置 0，observed_mask 置 False",
        "other_inputs": "其余输入与基准完全一致",
        "samples": len(base),
        "total_rows": len(rows),
        "outputs": [str(rows_path), str(arrays_path)],
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
