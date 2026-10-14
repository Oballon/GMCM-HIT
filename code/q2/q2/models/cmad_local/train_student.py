"""Train CmadStudent with block-mask training + distillation from frozen teacher.

Custom training loop (JointObjective does NOT apply — distillation needs teacher outputs):
- Load frozen teacher from --teacher checkpoint path
- Training dataset: block-mask training (BlockMaskSampler clean_probability=0.25, dynamic_training=True)
- Validation: clean + fixed masked (seed 9191, clean_probability=0.0)
- Loss per batch via cmad_local.train_utils.student_loss
- Training loop discipline: seed_everything, AdamW lr 1e-4 wd 1e-4, grad accum 4, grad clip 1.0, AMP
- Early stop patience 8 on selection_quality evaluated each epoch with two valid loaders
- Save best.pt (compact_model_state + model_config + model_type="cmad_local" + trainer_config + valid metrics)
- Save history.json (same record structure as q2.training.trainer.fit)
- run_dir = args.output / "cmad_student_seed{seed}"
- --smoke: 128/64 samples, 2 epochs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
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
from q2.models.cmad_local.student_model import CmadStudent
from q2.models.cmad_local.wrapper import CmadLocalStudent
from q2.models.cmad_local.train_utils import student_loss
from q2.training.trainer import TrainerConfig, seed_everything, move_batch, evaluate
from q2.core.mask_bank import load_mask_bank
from q2.core.metrics import bank_selection_quality, selection_quality
from q2.core.checkpoint import compact_model_state
from q2.models.cmad_local.loss import combination_importance, CANONICAL_COMBINATIONS


class TeacherWrapper(nn.Module):
    """Wrapper for frozen teacher that maps batch dict -> teacher forward args."""

    def __init__(self, teacher: CmadTeacher):
        super().__init__()
        self.teacher = teacher
        self.config = teacher.config
        self.model_type = "cmad_teacher"

    def forward(self, batch: dict) -> dict:
        # The teacher represents the complete pre-corruption sample. CMAD's
        # student receives the damaged view while distillation targets come
        # from this clean view.
        out = self.teacher(
            input_ids=batch["clean_input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
            audio=batch["clean_audio"],
            vision=batch["clean_vision"],
            text_features=batch.get("clean_text_features"),
        )
        return {
            "classification_logits": out["classification_logits"],
            "regression_prediction": out["regression_prediction"],
            "fusion": out["fusion"],
        }


def check_bank_matches_valid(bank, arrays) -> None:
    """Fail before training if the bank was generated for a different split.

    A silent mismatch would score every checkpoint against the wrong samples,
    which is exactly the failure the bank re-evaluation was introduced to stop.
    """

    valid_ids = tuple(str(sample_id) for sample_id in arrays.ids)
    if valid_ids != tuple(bank.sample_ids):
        raise ValueError("mask bank sample ids do not match the validation split")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bert", required=True, help="Local BERT model directory")
    parser.add_argument("--bert-cache", type=Path)
    parser.add_argument(
        "--mask-bank",
        type=Path,
        default=Path("q2_artifacts/valid_mask_bank.npz"),
        help="Pre-generated validation mask bank used for checkpoint selection",
    )
    parser.add_argument("--teacher", type=Path, required=True, help="Path to trained teacher checkpoint (best.pt)")
    parser.add_argument("--output", type=Path, default=Path("q2_artifacts/runs"))
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true", help="Use 128/64 samples and two epochs")
    return parser.parse_args()


def load_teacher(checkpoint_path: Path, bert_path: str, device: torch.device) -> TeacherWrapper:
    """Load frozen teacher from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = CmadConfig.from_dict(checkpoint["model_config"])
    teacher = CmadTeacher.from_pretrained(bert_path, config)
    # The teacher checkpoint was saved through TeacherWrapper, so every state key
    # carries the "teacher." prefix. Strip it before loading into the bare teacher.
    state = {key[len("teacher."):]: value for key, value in checkpoint["model_state"].items()}
    prefixes = tuple(key[len("teacher."):] for key in checkpoint.get("excluded_state_prefixes", ()))
    missing, unexpected = teacher.load_state_dict(state, strict=False)
    invalid_missing = [name for name in missing if not any(name.startswith(p) for p in prefixes)]
    if invalid_missing or unexpected:
        raise RuntimeError(
            "teacher checkpoint mismatch: invalid missing=%r unexpected=%r"
            % (invalid_missing[:10], unexpected[:10])
        )
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    return TeacherWrapper(teacher)


def main() -> None:
    args = arguments()
    seed_everything(args.seed)

    device = torch.device(args.device)
    bundle = AlignedDataBundle.from_pickle(args.data)
    cache = load_text_feature_cache(args.bert_cache, bundle) if args.bert_cache else {}

    normalizer_path = args.output.parent / "normalizer.npz"
    if normalizer_path.exists():
        normalizer = FeatureNormalizer.load(normalizer_path)
    else:
        normalizer = FeatureNormalizer.fit(bundle["train"])
        normalizer_path.parent.mkdir(parents=True, exist_ok=True)
        normalizer.save(normalizer_path)

    # Load frozen teacher
    teacher = load_teacher(args.teacher, args.bert, device)

    # Training dataset: block-mask training
    training_sampler = BlockMaskSampler(BlockMaskConfig(base_seed=args.seed, clean_probability=0.25))
    train_dataset = AlignedMultimodalDataset(
        bundle["train"], normalizer, training_sampler, dynamic_training=True,
        clean_text_features=cache.get("train"),
    )

    # Clean validation
    clean_valid = AlignedMultimodalDataset(
        bundle["valid"], normalizer, clean_text_features=cache.get("valid")
    )

    # Legacy single-draw masked validation (seed 9191).  Plan sections 6 and 9
    # move checkpoint selection onto the saved mask bank; this view is kept so
    # every epoch still records the number the earlier runs were selected on.
    validation_sampler = BlockMaskSampler(BlockMaskConfig(base_seed=9191, clean_probability=0.0))
    fixed_masked_valid = AlignedMultimodalDataset(
        bundle["valid"], normalizer, validation_sampler, dynamic_training=True,
        clean_text_features=cache.get("valid"),
    )

    # The plan's selection criterion: the same pre-generated bank every other
    # reported model is judged on, which is what makes B6 comparable to B5 and
    # to the main model.
    bank = load_mask_bank(args.mask_bank)
    check_bank_matches_valid(bank, bundle["valid"])
    bank_valid = [
        AlignedMultimodalDataset(
            bundle["valid"], normalizer, clean_text_features=cache.get("valid"),
            keep_bank=bank.keep, bank_index=member,
        )
        for member in range(bank.repeats)
    ]

    if args.smoke:
        train_dataset = torch.utils.data.Subset(train_dataset, range(128))
        clean_valid = torch.utils.data.Subset(clean_valid, range(64))
        fixed_masked_valid = torch.utils.data.Subset(fixed_masked_valid, range(64))
        bank_valid = [torch.utils.data.Subset(dataset, range(64)) for dataset in bank_valid]

    loader_options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    clean_loader = DataLoader(clean_valid, shuffle=False, **loader_options)
    masked_loader = DataLoader(fixed_masked_valid, shuffle=False, **loader_options)
    bank_loaders = [DataLoader(dataset, shuffle=False, **loader_options) for dataset in bank_valid]

    # Build student
    config = CmadConfig()
    student = CmadLocalStudent(config, args.bert)
    student.to(device)

    # Optimizer (only trainable params)
    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=1e-4,
    )

    # AMP
    amp_enabled = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    # Training config
    trainer_config = TrainerConfig(
        seed=args.seed,
        epochs=2 if args.smoke else args.epochs,
        patience=8,
        learning_rate=1e-4,
        weight_decay=1e-4,
        gradient_clip=1.0,
        gradient_accumulation=4,
        use_amp=True,
    )

    run_dir = args.output / ("cmad_student_seed%d" % args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best.pt"
    history_path = run_dir / "history.json"

    history = []
    best_quality = -float("inf")
    stale_epochs = 0
    mar_weights = torch.ones(7, device=device)
    mar_begin_epoch = 20

    for epoch in range(trainer_config.epochs):
        # Train epoch
        student.train()
        optimizer.zero_grad(set_to_none=True)

        # Preserve dynamic masks when a smoke run wraps the dataset in Subset
        dataset = getattr(train_loader, "dataset", None)
        while hasattr(dataset, "dataset") and not hasattr(dataset, "set_epoch"):
            dataset = dataset.dataset
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)

        totals = {}
        epoch_student_distance = []
        epoch_teacher_distance = []
        epoch_ps = []
        steps = len(train_loader)
        for step, raw_batch in enumerate(train_loader):
            batch = move_batch(raw_batch, device)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                # Student forward
                student_out = student(batch)
                # Teacher forward (no grad)
                with torch.no_grad():
                    teacher_out = teacher(batch)

                # Compute loss
                losses = student_loss(
                    student_out=student_out,
                    teacher_out=teacher_out,
                    batch=batch,
                    mar_weights=mar_weights,
                    current_epoch=epoch,
                    begin_epoch=mar_begin_epoch,
                    dataset="mosei",
                )
                scaled_loss = losses["loss"] / trainer_config.gradient_accumulation

            scaler.scale(scaled_loss).backward()

            update = (step + 1) % trainer_config.gradient_accumulation == 0 or step + 1 == steps
            if update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), trainer_config.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                student_distance = F.cross_entropy(
                    student_out["classification_logits"], batch["classification_label"], reduction="none"
                ) + F.mse_loss(
                    student_out["regression_prediction"], batch["regression_label"], reduction="none"
                )
                teacher_distance = F.cross_entropy(
                    teacher_out["classification_logits"], batch["classification_label"], reduction="none"
                ) + F.mse_loss(
                    teacher_out["regression_prediction"], batch["regression_label"], reduction="none"
                )
                epoch_student_distance.append(student_distance.detach())
                epoch_teacher_distance.append(teacher_distance.detach())
                epoch_ps.append(student_out["ps"].detach())

            for name, value in losses.items():
                if isinstance(value, torch.Tensor) and value.ndim == 0:
                    totals[name] = totals.get(name, 0.0) + float(value.detach())
                elif not isinstance(value, torch.Tensor):
                    totals[name] = totals.get(name, 0.0) + float(value)

        train_losses = {name: value / max(steps, 1) for name, value in totals.items()}
        train_losses["mar_weights"] = mar_weights.detach().cpu().tolist()

        # Compute seven group weights from the entire epoch for the following
        # epoch. Balanced block sampling makes every group well represented.
        if epoch + 1 >= mar_begin_epoch:
            args_for_mar = type("Args", (), {"dataset": "mosei"})()
            mar_weights = combination_importance(
                torch.cat(epoch_student_distance),
                torch.cat(epoch_teacher_distance),
                torch.cat(epoch_ps),
                CANONICAL_COMBINATIONS.to(device),
                args_for_mar,
            )

        # Evaluate on clean and masked validation
        clean = evaluate(student, clean_loader, device)
        masked = evaluate(student, masked_loader, device)
        bank_masked = [evaluate(student, loader, device) for loader in bank_loaders]
        # Plan section 9: select on the bank-averaged Q_select.  ``masked`` is
        # still recorded, but only as the legacy single-draw diagnostic.
        quality = bank_selection_quality(clean, bank_masked)

        record = {
            "epoch": epoch + 1,
            "train": train_losses,
            "valid_clean": clean,
            "valid_masked": masked,
            "bank_masked": bank_masked,
            "selection_mode": "bank",
            "selection_quality": quality,
        }
        history.append(record)
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(record, ensure_ascii=False))

        if quality > best_quality:
            best_quality = quality
            stale_epochs = 0
            model_state, excluded_prefixes = compact_model_state(student)
            torch.save(
                {
                    "epoch": epoch + 1,
                    "selection_quality": quality,
                    "model_state": model_state,
                    "excluded_state_prefixes": excluded_prefixes,
                    "trainer_config": {
                        "seed": trainer_config.seed,
                        "epochs": trainer_config.epochs,
                        "patience": trainer_config.patience,
                        "learning_rate": trainer_config.learning_rate,
                        "weight_decay": trainer_config.weight_decay,
                        "gradient_clip": trainer_config.gradient_clip,
                        "gradient_accumulation": trainer_config.gradient_accumulation,
                        "use_amp": trainer_config.use_amp,
                        "selection_mode": "bank",
                    },
                    "cmad_training": {
                        "mar_begin_epoch": mar_begin_epoch,
                        "task_regression": "mse",
                        "classification_kd": "dkd",
                        "regression_kd": "temperature_scaled_mse",
                        "cafd_weight": 0.1,
                    },
                    "model_type": "cmad_local",
                    "model_config": config.to_dict(),
                    "valid_clean": clean,
                    "valid_masked": masked,
                },
                checkpoint_path,
            )
        else:
            # MAR starts at epoch index 20 using the statistics collected in
            # epochs 0..19.  Counting patience earlier could stop training
            # before this CMAD component is ever applied.
            if epoch >= mar_begin_epoch:
                stale_epochs += 1
            if epoch >= mar_begin_epoch and stale_epochs >= trainer_config.patience:
                break


if __name__ == "__main__":
    main()
