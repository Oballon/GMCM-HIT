"""Train CmadTeacher on CLEAN inputs only.

Mirrors q2/train_core.main exactly:
- argparse with same flags
- AlignedDataBundle.from_pickle, normalizer reuse
- CLEAN train dataset (no sampler)
- Dual validation: clean valid + fixed masked valid (BlockMaskSampler seed 9191, clean_probability=0.0, dynamic_training=True)
- TeacherWrapper exposing classification_logits/regression_prediction via JointObjective-compatible forward
- q2.training.trainer.Trainer + JointObjective(LossConfig(local_proxy=0.0)) + TrainerConfig
- run_dir = args.output / "cmad_teacher_seed{seed}"
- Save best.pt + history.json via trainer.fit
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from q2.core.data import (
    AlignedDataBundle,
    AlignedMultimodalDataset,
    FeatureNormalizer,
    load_text_feature_cache,
)
from q2.core.masking import BlockMaskConfig, BlockMaskSampler
from q2.models.cmad_local.config import CmadConfig
from q2.models.cmad_local.teacher_model import CmadTeacher
from q2.core.objective import JointObjective, LossConfig
from q2.training.trainer import Trainer, TrainerConfig, seed_everything


class TeacherWrapper(nn.Module):
    """Thin wrapper mapping batch dict -> CmadTeacher explicit args.

    CmadTeacher.forward takes: input_ids, attention_mask, token_type_ids, audio, vision
    This wrapper exposes .config, .model_type="cmad_teacher" and a forward(batch) that
    returns the keys JointObjective and trainer.evaluate expect.
    """

    def __init__(self, teacher: CmadTeacher):
        super().__init__()
        self.teacher = teacher
        self.config = teacher.config
        self.model_type = "cmad_teacher"
        # CmadTeacher registers BERT twice (bert_wrapper.bert and _inner_bert);
        # exclude both so the teacher checkpoint stays compact.
        self.frozen_state_prefixes = ("teacher.bert_wrapper.bert.", "teacher._inner_bert.")

    def forward(self, batch: dict, compute_clean_targets: bool = None) -> dict:
        text_features = batch.get("clean_text_features")
        artificial_missing = batch.get("artificial_missing_mask")
        # Cached features represent the intact text.  They are valid for
        # teacher training and clean validation, but using them when text is
        # deliberately masked would make masked validation silently clean.
        if (
            text_features is not None
            and artificial_missing is not None
            and artificial_missing[:, 0].any()
        ):
            text_features = None
        out = self.teacher(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
            audio=batch["audio"],
            vision=batch["vision"],
            text_features=text_features,
        )
        # JointObjective and trainer.evaluate only need these two keys
        return {
            "classification_logits": out["classification_logits"],
            "regression_prediction": out["regression_prediction"],
        }


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bert", required=True, help="Local BERT model directory")
    parser.add_argument("--bert-cache", type=Path)
    parser.add_argument("--output", type=Path, default=Path("q2_artifacts/runs"))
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

    # CLEAN train dataset (no sampler)
    train_dataset = AlignedMultimodalDataset(
        bundle["train"], normalizer, clean_text_features=cache.get("train")
    )

    # Clean validation
    clean_valid = AlignedMultimodalDataset(
        bundle["valid"], normalizer, clean_text_features=cache.get("valid")
    )

    # Fixed masked validation (same as B5: seed 9191, clean_probability=0.0, dynamic_training=True)
    validation_sampler = BlockMaskSampler(BlockMaskConfig(base_seed=9191, clean_probability=0.0))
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

    # Build teacher
    config = CmadConfig()
    teacher = CmadTeacher.from_pretrained(args.bert, config)
    model = TeacherWrapper(teacher)

    # JointObjective with local_proxy=0.0 (teacher has no proxy heads)
    loss_config = LossConfig(local_proxy=0.0)
    objective = JointObjective(loss_config)

    # The distillation teacher is queried only with intact inputs, so select it
    # on clean validation.  Masked validation is still recorded for diagnosis.
    trainer_config = TrainerConfig(
        seed=args.seed,
        epochs=2 if args.smoke else args.epochs,
        selection_mode="clean",
    )
    run_dir = args.output / ("cmad_teacher_seed%d" % args.seed)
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
