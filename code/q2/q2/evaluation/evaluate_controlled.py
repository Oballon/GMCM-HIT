"""Evaluate a locked checkpoint on controlled missing mechanisms."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from q2.core.data import (
    AlignedDataBundle,
    AlignedMultimodalDataset,
    FeatureNormalizer,
    load_text_feature_cache,
)
from q2.core.checkpoint import load_compact_model_state
from q2.core.masking import BlockMaskConfig, BlockMaskSampler, controlled_scenarios
from q2.core.metrics import task_metrics
from q2.models.registry import build_model_from_checkpoint
from q2.core.prediction import average_repeats, predict_loader


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--bert", required=True)
    parser.add_argument("--bert-cache", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model_from_checkpoint(checkpoint, args.bert)
    load_compact_model_state(model, checkpoint)
    device = torch.device(args.device)
    model.to(device)
    bundle = AlignedDataBundle.from_pickle(args.data)
    normalizer = FeatureNormalizer.load(args.normalizer)
    cache = load_text_feature_cache(args.bert_cache, bundle) if args.bert_cache else {}
    # Frozen-BERT caches predate LoRA and would bypass its learned adapters.
    # Preserve the fast path for legacy models, but encode text online for V3.
    lora_active = int((checkpoint.get("model_config") or {}).get("lora_rank", 0)) > 0
    split_text_features = None if lora_active else cache.get(args.split)
    sampler = BlockMaskSampler(BlockMaskConfig(base_seed=7171, clean_probability=0.0))
    rows = []
    for scenario in controlled_scenarios():
        repeated = []
        for repeat in range(args.repeats):
            dataset = AlignedMultimodalDataset(
                bundle[args.split], normalizer, sampler=sampler, scenario=scenario, repeat=repeat,
                clean_text_features=split_text_features,
            )
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
            repeated.append(predict_loader(model, loader, device))
        prediction = average_repeats(repeated)
        metrics = task_metrics(
            np.log(np.clip(prediction["probabilities"], 1e-8, 1.0)),
            prediction["regression_prediction"],
            prediction["classification_label"],
            prediction["regression_label"],
        )
        observed = np.asarray(prediction["observed_rate"]).mean(axis=0)
        rows.append(
            {
                "scenario": scenario.name,
                **metrics,
                "text_observed_rate": float(observed[0]),
                "audio_observed_rate": float(observed[1]),
                "vision_observed_rate": float(observed[2]),
            }
        )
        print(rows[-1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
