"""Leakage-free trainer with one checkpoint for both Q2 tasks."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from q2.core.metrics import bank_selection_quality, normalized_quality, selection_quality, task_metrics
from q2.core.checkpoint import compact_model_state


@dataclass(frozen=True)
class TrainerConfig:
    seed: int = 1111
    epochs: int = 40
    patience: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    gradient_accumulation: int = 4
    use_amp: bool = True
    selection_mode: str = "joint"

    def __post_init__(self) -> None:
        if self.selection_mode not in {"joint", "clean", "bank"}:
            raise ValueError("selection_mode must be 'joint', 'clean' or 'bank'")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def move_batch(batch: Mapping[str, object], device: torch.device) -> Dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: Iterable[Mapping[str, object]], device: torch.device) -> Dict[str, float]:
    model.eval()
    logits: List[np.ndarray] = []
    regression: List[np.ndarray] = []
    classes: List[np.ndarray] = []
    intensities: List[np.ndarray] = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        output = model(batch, compute_clean_targets=False)
        logits.append(output["classification_logits"].detach().cpu().numpy())
        regression.append(output["regression_prediction"].detach().cpu().numpy())
        classes.append(batch["classification_label"].detach().cpu().numpy())
        intensities.append(batch["regression_label"].detach().cpu().numpy())
    return task_metrics(
        np.concatenate(logits),
        np.concatenate(regression),
        np.concatenate(classes),
        np.concatenate(intensities),
    )


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        objective: nn.Module,
        device: torch.device,
        config: TrainerConfig = TrainerConfig(),
    ) -> None:
        self.model = model.to(device)
        self.objective = objective.to(device)
        self.device = device
        self.config = config
        self.optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        amp_enabled = config.use_amp and device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        self.amp_enabled = amp_enabled

    def train_epoch(self, loader: Iterable[Mapping[str, object]], epoch: int) -> Dict[str, float]:
        dataset = getattr(loader, "dataset", None)
        # Preserve dynamic masks when a smoke run wraps the dataset in Subset.
        while hasattr(dataset, "dataset") and not hasattr(dataset, "set_epoch"):
            dataset = dataset.dataset
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        totals: Dict[str, float] = {}
        steps = len(loader)  # DataLoader is required for accumulation bookkeeping.
        for step, raw_batch in enumerate(loader):
            batch = move_batch(raw_batch, self.device)
            with torch.cuda.amp.autocast(enabled=self.amp_enabled):
                output = self.model(batch, compute_clean_targets=True)
                losses = self.objective(output, batch)
                scaled_loss = losses["loss"] / self.config.gradient_accumulation
            self.scaler.scale(scaled_loss).backward()
            update = (step + 1) % self.config.gradient_accumulation == 0 or step + 1 == steps
            if update:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach())
        return {name: value / max(steps, 1) for name, value in totals.items()}

    def fit(
        self,
        train_loader: Iterable[Mapping[str, object]],
        clean_valid_loader: Iterable[Mapping[str, object]],
        masked_valid_loader: Iterable[Mapping[str, object]],
        checkpoint_path: Path,
        history_path: Optional[Path] = None,
        bank_valid_loaders: Optional[Sequence[Iterable[Mapping[str, object]]]] = None,
    ) -> List[Dict[str, object]]:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if history_path is None:
            history_path = checkpoint_path.with_suffix(".history.json")
        history_path = Path(history_path)
        bank_loaders: List[Iterable[Mapping[str, object]]] = []
        if self.config.selection_mode == "bank":
            if not bank_valid_loaders:
                raise ValueError(
                    "selection_mode='bank' requires bank_valid_loaders; build the fixed bank with "
                    "`python -m q2.evaluation.build_valid_mask_bank` first"
                )
            bank_loaders = list(bank_valid_loaders)
        history: List[Dict[str, object]] = []
        best_quality = -float("inf")
        stale_epochs = 0

        for epoch in range(self.config.epochs):
            train_losses = self.train_epoch(train_loader, epoch)
            clean = evaluate(self.model, clean_valid_loader, self.device)
            masked = evaluate(self.model, masked_valid_loader, self.device)
            clean_quality = normalized_quality(clean)
            masked_quality = normalized_quality(masked)
            joint_quality = selection_quality(clean, masked)
            bank_masked: Optional[List[Dict[str, float]]] = None
            if bank_loaders:
                bank_masked = [evaluate(self.model, loader, self.device) for loader in bank_loaders]
                quality = bank_selection_quality(clean, bank_masked)
            elif self.config.selection_mode == "clean":
                quality = clean_quality
            else:
                quality = joint_quality
            record: Dict[str, object] = {
                "epoch": epoch + 1,
                "train": train_losses,
                "valid_clean": clean,
                "valid_masked": masked,
                "selection_quality": quality,
                "selection_mode": self.config.selection_mode,
                "clean_quality": clean_quality,
                "masked_quality": masked_quality,
                "joint_quality": joint_quality,
            }
            if bank_masked is not None:
                record["bank_masked"] = bank_masked
                record["bank_quality"] = float(
                    np.mean([normalized_quality(metrics) for metrics in bank_masked])
                )
            history.append(record)
            history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(record, ensure_ascii=False))

            if quality > best_quality:
                best_quality = quality
                stale_epochs = 0
                model_state, excluded_prefixes = compact_model_state(self.model)
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "selection_quality": quality,
                        "model_state": model_state,
                        "excluded_state_prefixes": excluded_prefixes,
                        "trainer_config": asdict(self.config),
                        "model_type": getattr(self.model, "model_type", "prmf"),
                        "model_config": asdict(self.model.config) if hasattr(self.model, "config") else None,
                        "valid_clean": clean,
                        "valid_masked": masked,
                    },
                    checkpoint_path,
                )
            else:
                stale_epochs += 1
                if stale_epochs >= self.config.patience:
                    break
        return history
