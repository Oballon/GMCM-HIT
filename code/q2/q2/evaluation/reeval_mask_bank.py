"""Re-score trained checkpoints against the fixed validation mask bank.

Nothing is retrained.  For every ``best.pt`` under ``--runs`` this reports three
selection numbers side by side so the effect of replacing the single in-memory
validation mask with the saved bank is visible:

* ``Q_select_legacy`` - the criterion the run was actually trained under
  (``0.5*Q_clean + 0.5*Q_single`` where ``Q_single`` reuses the recorded
  validation sampler, seed 9191).  This must reproduce the stored
  ``selection_quality`` of runs trained with ``selection_mode='joint'``; a
  mismatch means the harness is not faithful and the comparison is void.
* ``Q_select_bank``   - the plan section 9 criterion, averaged over the bank.
* ``bank_q_std``      - spread of Q across bank members, i.e. how much of the
  masked number is mask-draw noise rather than model quality.

Usage::

    python -m q2.evaluation.reeval_mask_bank --data ... --bert ... --bank ... \\
        --normalizer q2_artifacts/normalizer.npz --output q2_artifacts/bank_reeval.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from q2.core.checkpoint import load_compact_model_state
from q2.core.data import (
    AlignedDataBundle,
    AlignedMultimodalDataset,
    FeatureNormalizer,
    load_text_feature_cache,
)
from q2.core.mask_bank import load_mask_bank
from q2.core.masking import BlockMaskConfig, BlockMaskSampler
from q2.core.metrics import bank_selection_quality, normalized_quality, selection_quality, task_metrics
from q2.models.registry import build_model_from_checkpoint
from q2.core.prediction import predict_loader

#: The validation sampler every already-trained run used.  Reproduced here so
#: the legacy column can be checked against the recorded history.
LEGACY_VALIDATION_SEED = 9191


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bert", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--bert-cache", type=Path, default=None)
    parser.add_argument("--runs", type=Path, default=Path("q2_artifacts/runs"))
    parser.add_argument("--output", type=Path, default=Path("q2_artifacts/bank_reeval.csv"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def metrics_from(model, loader, device) -> dict:
    prediction = predict_loader(model, loader, device)
    return task_metrics(
        np.log(np.clip(prediction["probabilities"], 1e-8, 1.0)),
        prediction["regression_prediction"],
        prediction["classification_label"],
        prediction["regression_label"],
    )


def main() -> None:
    args = arguments()
    device = torch.device(args.device)
    bundle = AlignedDataBundle.from_pickle(args.data)
    normalizer = FeatureNormalizer.load(args.normalizer)
    bank = load_mask_bank(args.bank)
    cache = load_text_feature_cache(args.bert_cache, bundle) if args.bert_cache else {}

    loader_options = dict(batch_size=args.batch_size, shuffle=False, num_workers=0)

    def valid_dataset(**kwargs) -> AlignedMultimodalDataset:
        return AlignedMultimodalDataset(bundle["valid"], normalizer, **kwargs)

    clean_loader = DataLoader(valid_dataset(clean_text_features=cache.get("valid")), **loader_options)

    # Cache-free loaders for LoRA checkpoints: the cached features were produced
    # by the frozen BERT and would bypass the trained adapters, so any model
    # whose config carries ``lora_rank > 0`` must encode text online.
    clean_loader_nocache = DataLoader(valid_dataset(), **loader_options)

    legacy_sampler = BlockMaskSampler(
        BlockMaskConfig(base_seed=LEGACY_VALIDATION_SEED, clean_probability=0.0)
    )
    legacy_loader = DataLoader(
        valid_dataset(
            sampler=legacy_sampler,
            dynamic_training=True,
            clean_text_features=cache.get("valid"),
        ),
        **loader_options,
    )
    legacy_loader_nocache = DataLoader(
        valid_dataset(sampler=legacy_sampler, dynamic_training=True),
        **loader_options,
    )

    bank_loaders = [
        DataLoader(
            valid_dataset(keep_bank=bank.keep, bank_index=member, clean_text_features=cache.get("valid")),
            **loader_options,
        )
        for member in range(bank.repeats)
    ]
    bank_loaders_nocache = [
        DataLoader(
            valid_dataset(keep_bank=bank.keep, bank_index=member),
            **loader_options,
        )
        for member in range(bank.repeats)
    ]

    rows = []
    for checkpoint_path in sorted(Path(args.runs).glob("*/best.pt")):
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = build_model_from_checkpoint(checkpoint, args.bert)
            load_compact_model_state(model, checkpoint)
        except Exception as error:  # noqa: BLE001 - report and continue to the next run
            print("SKIP %s: %s: %s" % (checkpoint_path, type(error).__name__, error))
            rows.append(
                {
                    "run": checkpoint_path.parent.name,
                    "status": "skipped",
                    "note": "%s: %s" % (type(error).__name__, error),
                }
            )
            continue

        model.to(device)
        lora_active = int((checkpoint.get("model_config") or {}).get("lora_rank", 0)) > 0
        clean = metrics_from(model, clean_loader_nocache if lora_active else clean_loader, device)
        legacy_masked = metrics_from(
            model, legacy_loader_nocache if lora_active else legacy_loader, device
        )
        bank_masked = [
            metrics_from(model, loader, device)
            for loader in (bank_loaders_nocache if lora_active else bank_loaders)
        ]

        clean_q = normalized_quality(clean)
        legacy_q = normalized_quality(legacy_masked)
        bank_qs = [normalized_quality(metrics) for metrics in bank_masked]
        trainer_config = checkpoint.get("trainer_config") or {}
        row = {
            "run": checkpoint_path.parent.name,
            "status": "ok",
            "model_type": str(checkpoint.get("model_type", "prmf")),
            "selected_epoch": int(checkpoint.get("epoch", -1)),
            "train_selection_mode": str(trainer_config.get("selection_mode", "joint")),
            "stored_selection_quality": float(checkpoint.get("selection_quality", float("nan"))),
            "Q_clean": clean_q,
            "Q_masked_legacy": legacy_q,
            "Q_select_legacy": selection_quality(clean, legacy_masked),
            "Q_masked_bank_mean": float(np.mean(bank_qs)),
            "bank_q_std": float(np.std(bank_qs)),
            "bank_q_min": float(np.min(bank_qs)),
            "bank_q_max": float(np.max(bank_qs)),
            "Q_select_bank": bank_selection_quality(clean, bank_masked),
            "clean_accuracy": clean["accuracy"],
            "clean_macro_f1": clean["macro_f1"],
            "clean_mae": clean["mae"],
            "clean_pearson": clean["pearson"],
        }
        rows.append(row)
        print(
            "%-46s cleanQ=%.4f legacy=%.4f(%.4f) bank=%.4f+-%.4f (select %.4f)"
            % (
                row["run"],
                clean_q,
                legacy_q,
                row["stored_selection_quality"],
                row["Q_masked_bank_mean"],
                row["bank_q_std"],
                row["Q_select_bank"],
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run",
        "status",
        "model_type",
        "selected_epoch",
        "train_selection_mode",
        "stored_selection_quality",
        "Q_clean",
        "Q_masked_legacy",
        "Q_select_legacy",
        "Q_masked_bank_mean",
        "bank_q_std",
        "bank_q_min",
        "bank_q_max",
        "Q_select_bank",
        "clean_accuracy",
        "clean_macro_f1",
        "clean_mae",
        "clean_pearson",
    ]
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    print("wrote", args.output, "runs", len(rows))


if __name__ == "__main__":
    main()
