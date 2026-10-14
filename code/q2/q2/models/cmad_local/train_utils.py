"""Train utilities for CMAD-Local student distillation.

Contains the student_loss function that assembles the total loss from:
- Task classification loss (CE)
- Task regression loss (MSE)
- Classification distillation loss (DKD)
- KD regression loss (temperature-scaled MSE)
- CAFD feature/correlation loss (weighted MSE)
- MAR per-affected-combo weighting (after begin_epoch)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Any

from .loss import (
    compute_weighted_mse_loss,
    regression_loss,
    dkd_loss,
)


def student_loss(
    student_out: dict,
    teacher_out: dict,
    batch: dict,
    mar_weights: Optional[torch.Tensor] = None,
    delta: float = 0.1,
    gamma: float = 1.0,
    classification_kd_weight: float = 1.0,
    temperature: float = 2.0,
    tau: float = 0.2,
    begin_epoch: int = 20,
    current_epoch: int = 0,
    dataset: str = "mosei",
) -> dict:
    """Compute the CMAD-Local student distillation loss.

    Args:
        student_out: Dict from CmadStudent.forward with keys:
            - classification_logits: (B, 3)
            - regression_prediction: (B,)
            - fusion: (B, d_l)
            - ps: (B, 8) one-hot over 7 combos + clean
            - affected_mask: (B,) bool
        teacher_out: Dict from CmadTeacher.forward with keys:
            - classification_logits: (B, 3)
            - regression_prediction: (B,)
            - fusion: (B, d_l)
        batch: Original batch dict with classification_label, regression_label
        mar_weights: Optional precomputed MAR weights (7,) for the 7 affected combos.
                     If None and current_epoch >= begin_epoch, computed on the fly.
        delta: Weight for CAFD loss (default 0.1)
        gamma: Weight for KD regression loss (default 1.0)
        temperature: Temperature for regression KD (default 2.0)
        tau: Temperature for CAFD loss (default 0.2)
        begin_epoch: Epoch from which to apply MAR weighting (default 20)
        current_epoch: Current epoch (0-indexed)
        dataset: Dataset name for combination_importance ("mosei" or "iemocap")

    Returns:
        Dict with keys:
            - loss: scalar total loss
            - task_cls: scalar classification CE loss
            - task_reg: scalar regression MSE loss
            - kd_cls: scalar classification distillation loss
            - kd_reg: scalar KD regression loss
            - cafd: scalar CAFD loss
            - mar_weights: (7,) tensor (ones if not applied)
    """
    # Task losses use the same CE + MSE definition as the other Q2 models.
    task_cls = F.cross_entropy(student_out["classification_logits"], batch["classification_label"])
    task_reg_per_sample = F.mse_loss(
        student_out["regression_prediction"], batch["regression_label"], reduction="none"
    )
    task_reg = task_reg_per_sample.mean()

    kd_cls_per_sample = dkd_loss(
        student_out["classification_logits"],
        teacher_out["classification_logits"],
        batch["classification_label"],
        alpha=1.0,
        beta=1.0,
        temperature=temperature,
    )
    kd_cls = kd_cls_per_sample.mean()

    # KD regression loss (per-sample, then mean)
    kd_reg_per_sample = regression_loss(
        student_out["regression_prediction"],
        teacher_out["regression_prediction"],
        temp=temperature,
    )
    kd_reg = kd_reg_per_sample.mean()

    # CAFD loss (feature/correlation distillation)
    # compute_weighted_mse_loss expects (B, T, D) but we have (B, D) fusion vectors
    # Reshape to (B, 1, D) for compatibility
    stu_fusion = student_out["fusion"].unsqueeze(1)  # (B, 1, d_l)
    tea_fusion = teacher_out["fusion"].unsqueeze(1)  # (B, 1, d_l)
    cafd_loss, _, _ = compute_weighted_mse_loss(stu_fusion, tea_fusion, tau=tau)

    # MAR weights are computed once from the preceding full epoch in the train
    # loop. Computing them from a batch makes most of the seven groups absent.
    if mar_weights is not None and current_epoch >= begin_epoch:
        # mar_weights is (7,) for the 7 affected combos
        # ps is (B, 8) with indices 0-6 for affected combos, 7 for clean
        ps_affected = student_out["ps"][:, :7]  # (B, 7)
        # Per-sample weight: sum over combos of ps[b, c] * mar_weights[c]
        # Clean samples (ps[:, 7] == 1) get weight 1.0
        per_sample_weights = (ps_affected * mar_weights.unsqueeze(0)).sum(dim=1) + student_out["ps"][:, 7]  # (B,)
        # Normalize to mean 1.0 for stability
        if per_sample_weights.mean() <= 1e-8:
            per_sample_weights = torch.ones_like(per_sample_weights)
        else:
            per_sample_weights = per_sample_weights / per_sample_weights.mean()

        # Apply to per-sample losses
        task_cls = (F.cross_entropy(
            student_out["classification_logits"], batch["classification_label"], reduction="none"
        ) * per_sample_weights).mean()
        task_reg = (task_reg_per_sample * per_sample_weights).mean()
        kd_cls = (kd_cls_per_sample * per_sample_weights).mean()
        kd_reg = (kd_reg_per_sample * per_sample_weights).mean()
        # CAFD is a batch-level loss, not per-sample; keep as is

    total = (
        delta * cafd_loss
        + task_cls
        + task_reg
        + classification_kd_weight * kd_cls
        + gamma * kd_reg
    )

    return {
        "loss": total,
        "task_cls": task_cls,
        "task_reg": task_reg,
        "kd_cls": kd_cls,
        "kd_reg": kd_reg,
        "cafd": cafd_loss,
        "mar_weights": mar_weights if mar_weights is not None else torch.ones(7, device=student_out["fusion"].device),
    }
