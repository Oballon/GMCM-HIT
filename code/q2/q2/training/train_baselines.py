"""Train the simple baselines (B0/B1/B2/B3) with the same procedure as B5.

Mirrors ``train_core.main`` exactly: same data loading, normalizer reuse,
dual validation (clean + fixed masked) and run-directory naming. Baselines
emit no proxy reconstruction keys, so the JointObjective proxy terms are
structurally zero; ``local_proxy`` is pinned to 0.0 to make that explicit.

This command deliberately has no test-set evaluation, matching train_core.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from q2.models.baselines import BaselineConfig, build_baseline_model
from q2.core.data import (
    AlignedDataBundle,
    AlignedMultimodalDataset,
    FeatureNormalizer,
    load_text_feature_cache,
)
from q2.core.masking import BlockMaskConfig, BlockMaskSampler
from q2.models.mtp_prmf import BertTextEncoder
from q2.core.objective import JointObjective, LossConfig
from q2.training.trainer import Trainer, TrainerConfig, seed_everything


MODEL_KINDS = {
    "b0_text": "text",
    "b0_audio": "audio",
    "b0_vision": "vision",
    "b1_concat": "concat",
    "b2_concat_mask": "concat",
    "b3_late_fusion": "late_fusion",
}

TEXT_KINDS = frozenset(("text", "concat", "late_fusion"))
MASKED_TRAINING_MODELS = frozenset(("b2_concat_mask", "b3_late_fusion"))


def baseline_config(kind: str) -> BaselineConfig:
    return BaselineConfig(kind=kind, d_model=64, dropout=0.2, freeze_bert=True, text_width=768)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bert", required=True, help="Local BERT model directory")
    parser.add_argument("--bert-cache", type=Path)
    parser.add_argument("--model", choices=sorted(MODEL_KINDS), required=True)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Use 128/64 samples and two epochs")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    seed_everything(args.seed)
    bundle = AlignedDataBundle.from_pickle(args.data)
    cache = load_text_feature_cache(args.bert_cache, bundle) if args.bert_cache else {}
    normalizer_path = args.output.parent / "normalizer.npz"
    if normalizer_path.exists():
        normalizer = FeatureNormalizer.load(normalizer_path)
    else:
        normalizer = FeatureNormalizer.fit(bundle["train"])
        normalizer_path.parent.mkdir(parents=True, exist_ok=True)
        normalizer.save(normalizer_path)

    config = baseline_config(MODEL_KINDS[args.model])
    if config.kind in TEXT_KINDS:
        model = build_baseline_model(config, text_encoder=BertTextEncoder(args.bert, freeze=True))
    else:
        model = build_baseline_model(config)

    if args.model in MASKED_TRAINING_MODELS:
        training_sampler = BlockMaskSampler(BlockMaskConfig(base_seed=args.seed, clean_probability=0.25))
    else:
        training_sampler = None
    validation_sampler = BlockMaskSampler(BlockMaskConfig(base_seed=9191, clean_probability=0.0))
    train_dataset = AlignedMultimodalDataset(
        bundle["train"], normalizer, training_sampler, dynamic_training=True,
        clean_text_features=cache.get("train"),
    )
    clean_valid = AlignedMultimodalDataset(
        bundle["valid"], normalizer, clean_text_features=cache.get("valid")
    )
    fixed_masked_valid = AlignedMultimodalDataset(
        bundle["valid"], normalizer, validation_sampler, dynamic_training=True,
        clean_text_features=cache.get("valid"),
    )
    if args.smoke:
        train_dataset = torch.utils.data.Subset(train_dataset, range(128))
        clean_valid = torch.utils.data.Subset(clean_valid, range(64))
        fixed_masked_valid = torch.utils.data.Subset(fixed_masked_valid, range(64))

    loader_options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    clean_loader = DataLoader(clean_valid, shuffle=False, **loader_options)
    masked_loader = DataLoader(fixed_masked_valid, shuffle=False, **loader_options)

    loss_config = LossConfig(local_proxy=0.0)
    objective = JointObjective(loss_config)
    trainer_config = TrainerConfig(seed=args.seed, epochs=2 if args.smoke else args.epochs)
    run_dir = args.output / (args.model + "_seed%d" % args.seed)
    trainer = Trainer(model, objective, torch.device(args.device), trainer_config)
    trainer.fit(
        train_loader,
        clean_loader,
        masked_loader,
        run_dir / "best.pt",
        run_dir / "history.json",
    )


if __name__ == "__main__":
    main()
