"""Distillation losses — adapted from CMAD-main loss.py for CMAD-Local.

All functions are standalone torch ops, importable without model dependencies.
combination_importance adapted to affected-modality ps (B, 8) with 7 combos + clean.
Clean category weight = 1.0 constant.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Any


def bi_kl_divergence(p: torch.Tensor, q: torch.Tensor, reduction: str = "none") -> torch.Tensor:
    """Bidirectional KL divergence between two distributions.

    Args:
        p: (..., C) logits or probs
        q: (..., C) logits or probs
        reduction: 'none' | 'mean' | 'sum'

    Returns:
        If reduction='none': (...,) per-sample bidirectional KL
        Else: scalar
    """
    kl_pq = F.kl_div(F.log_softmax(p, dim=-1), F.softmax(q, dim=-1), reduction="none").sum(dim=-1)
    kl_qp = F.kl_div(F.log_softmax(q, dim=-1), F.softmax(p, dim=-1), reduction="none").sum(dim=-1)
    bidirectional_kl = (kl_pq + kl_qp) / 2

    if reduction == "mean":
        return bidirectional_kl.mean()
    elif reduction == "sum":
        return bidirectional_kl.sum()
    return bidirectional_kl


def compute_similarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cosine similarity matrix between two sets of vectors.

    Args:
        x: (N, D)
        y: (M, D)

    Returns:
        sim: (N, M) cosine similarities
    """
    x_norm = F.normalize(x, p=2, dim=-1)
    y_norm = F.normalize(y, p=2, dim=-1)
    similarity = torch.matmul(x_norm, y_norm.transpose(0, 1))
    return similarity


def compute_weighted_mse_loss(
    stu_repres: torch.Tensor,
    tea_repres: torch.Tensor,
    tau: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weighted MSE loss with similarity-based weighting (from CMAD loss.py).

    Args:
        stu_repres: (B, T, D) student representations
        tea_repres: (B, T, D) teacher representations
        tau: temperature for KL divergence

    Returns:
        loss_all: scalar total loss
        bi_kl_part: scalar bi_kl_loss.mean() + loss_total
        mse_part: scalar mse_loss.mean()
    """
    # 1. MSE loss per sample (mean over T, D)
    mse_loss = F.mse_loss(stu_repres, tea_repres, reduction="none").mean(dim=(1, 2))  # (B,)

    # 2. Similarity matrices
    # Flatten to (B, D) by averaging over T for similarity computation
    stu_flat = stu_repres.mean(dim=1)  # (B, D)
    tea_flat = tea_repres.mean(dim=1)  # (B, D)

    sim_stu_tea = compute_similarity(stu_flat, tea_flat)  # (B, B)
    sim_tea_tea = compute_similarity(tea_flat, tea_flat)  # (B, B)

    # 3. Distance between similarity matrices
    sim_diff = torch.abs(sim_tea_tea - sim_stu_tea)  # (B, B)
    diagonal_sum = torch.diagonal(sim_diff).sum()
    total_sum = sim_diff.sum()
    loss_total = diagonal_sum / (total_sum + 1e-8)

    # 4. Bi-KL divergence on similarity matrices
    bi_kl_loss = bi_kl_divergence(sim_stu_tea / tau, sim_tea_tea / tau, reduction="none")  # (B,)

    # 5. Combine: (bi_kl * mse).mean() + loss_total
    loss_alls = (bi_kl_loss * mse_loss).mean() + loss_total

    return loss_alls, bi_kl_loss.mean() + loss_total, mse_loss.mean()


def compute_correlation_loss(
    stu_repres: torch.Tensor,
    tea_repres: torch.Tensor,
    tau: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Correlation-based distillation loss (from CMAD loss.py).

    Args:
        stu_repres: (B, T, D)
        tea_repres: (B, T, D)
        tau: temperature

    Returns:
        loss_all: scalar
        bi_kl_part: scalar
        mse_part: scalar
    """
    mse_loss = F.mse_loss(stu_repres, tea_repres, reduction="none").mean(dim=(1, 2))  # (B,)

    stu_flat = stu_repres.mean(dim=1)  # (B, D)
    tea_flat = tea_repres.mean(dim=1)  # (B, D)

    sim_stu_stu = compute_similarity(stu_flat, stu_flat)  # (B, B)
    sim_tea_tea = compute_similarity(tea_flat, tea_flat)  # (B, B)

    bi_kl_loss = bi_kl_divergence(sim_stu_stu / tau, sim_tea_tea / tau, reduction="none")  # (B,)

    loss_alls = bi_kl_loss.mean()

    return loss_alls, bi_kl_loss.mean(), mse_loss.mean()


def regression_loss(
    logits_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    temp: float = 2.0,
) -> torch.Tensor:
    """Regression distillation loss (MSE on temperature-scaled logits).

    Args:
        logits_student: (B,) or (B, 1) student regression predictions
        logits_teacher: (B,) or (B, 1) teacher regression predictions
        temp: temperature

    Returns:
        per-sample loss: (B,)
    """
    # Ensure 1D
    pred_student = logits_student.view(-1) / temp
    pred_teacher = logits_teacher.view(-1) / temp

    # MSE loss per sample * temp^2 (standard distillation scaling)
    distill_loss = F.mse_loss(pred_student, pred_teacher, reduction="none") * (temp ** 2)
    return distill_loss


def combination_importance(
    stu_gt_dis: torch.Tensor,
    tea_gt_dis: torch.Tensor,
    ps: torch.Tensor,
    combinations: torch.Tensor,
    args: Any,
) -> torch.Tensor:
    """Compute importance weights for each of the 7 affected-modality combinations.

    Adapted from CMAD loss.py for CMAD-Local's affected-modality ps (B, 8).

    Args:
        stu_gt_dis: (B,) student-to-ground-truth distance per sample
        tea_gt_dis: (B,) teacher-to-ground-truth distance per sample
        ps: (B, 8) one-hot — indices 0-6 = 7 affected combos, index 7 = clean
        combinations: (7, 3) canonical combo tensor (bool or float)
        args: object with `dataset` attribute (e.g., 'mosei' or 'iemocap')

    Returns:
        weights: (7,) float — importance weight per affected combo (clean excluded, weight=1.0 constant)
    """
    with torch.no_grad():
        # Distance: how much worse student is than teacher (ReLU so negative=student better -> 0)
        distance_tensor = torch.relu(stu_gt_dis - tea_gt_dis)  # (B,)

        # ps for affected combos only: (B, 7)
        ps_affected = ps[:, :7]  # (B, 7)

        # Create mask: (B, 7) where ps_affected[b, c] == 1
        mask = ps_affected.float()  # (B, 7)

        # Handle iemocap repeat_interleave if needed
        if getattr(args, "dataset", "mosei") == "iemocap":
            mask = mask.repeat_interleave(4, dim=0)
            distance_tensor = distance_tensor.repeat_interleave(4, dim=0)

        # loss_sum per combo: (7,)
        loss_sum = torch.einsum("b,bc->c", distance_tensor, mask)  # (7,)
        count = mask.sum(dim=0)  # (7,)

        # Average loss per combo
        avg_loss = torch.where(count > 0, loss_sum / count, torch.zeros_like(loss_sum))  # (7,)

        # Normalize by max
        max_val = avg_loss.max()
        if max_val > 0:
            norm_avg = avg_loss / max_val
        else:
            norm_avg = torch.zeros_like(avg_loss)

        # Importance scores = squared normalized average
        importance_scores = norm_avg ** 2  # (7,)

    return importance_scores


def combination_importance_wt(
    stu_gt_dis: torch.Tensor,
    tea_gt_dis: torch.Tensor,
    ps: torch.Tensor,
    combinations: torch.Tensor,
    args: Any,
) -> torch.Tensor:
    """Alternative weighting using student distance directly (from CMAD loss.py).

    Args:
        stu_gt_dis: (B,) student-to-ground-truth distance
        tea_gt_dis: (B,) teacher-to-ground-truth distance (unused in this variant)
        ps: (B, 8) one-hot
        combinations: (7, 3) canonical combos
        args: object with `dataset` attribute

    Returns:
        weights: (7,) float
    """
    with torch.no_grad():
        distance_tensor = stu_gt_dis  # (B,)
        ps_affected = ps[:, :7]  # (B, 7)
        mask = ps_affected.float()  # (B, 7)

        if getattr(args, "dataset", "mosei") == "iemocap":
            mask = mask.repeat_interleave(4, dim=0)
            distance_tensor = distance_tensor.repeat_interleave(4, dim=0)

        loss_sum = torch.einsum("b,bc->c", distance_tensor, mask)  # (7,)
        count = mask.sum(dim=0)  # (7,)

        avg_loss = torch.where(count > 0, loss_sum / count, torch.zeros_like(loss_sum))  # (7,)

        max_val = avg_loss.max()
        if max_val > 0:
            norm_avg = avg_loss / max_val
        else:
            norm_avg = torch.zeros_like(avg_loss)

        importance_scores = norm_avg ** 2  # (7,)

    return importance_scores


def cross_correlation_distillation(
    stu_repres: torch.Tensor,
    tea_repres: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Cross-correlation distillation (from CMAD loss.py).

    Note: Original had a bug with undefined `batchsize`. Fixed here.
    """
    mse_loss = F.mse_loss(stu_repres, tea_repres)

    batchsize = stu_repres.shape[0]
    similarity_matrix = F.cosine_similarity(
        stu_repres.unsqueeze(1), tea_repres.unsqueeze(0), dim=2
    )  # (B, B)

    diagonal_similarities = similarity_matrix.diag()
    off_diagonal_similarities = similarity_matrix - torch.eye(batchsize, device=stu_repres.device)

    diagonal_exp_similarities = torch.exp(diagonal_similarities / temperature)
    off_diagonal_exp_similarities = torch.exp(off_diagonal_similarities / temperature)

    diagonal_loss = -torch.log(
        diagonal_exp_similarities / (diagonal_exp_similarities + off_diagonal_exp_similarities.sum(dim=1))
    )
    contrastive_loss = diagonal_loss.mean()

    total_loss = mse_loss + contrastive_loss
    return total_loss


def dkd_loss(
    logits_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    beta: float,
    temperature: float,
) -> torch.Tensor:
    """Decoupled Knowledge Distillation (DKD) loss for classification.

    Args:
        logits_student: (B, C)
        logits_teacher: (B, C)
        target: (B,) class indices
        alpha: weight for target-class KD
        beta: weight for non-target-class KD
        temperature: softmax temperature

    Returns:
        per-sample loss: (B,)
    """
    gt_mask = _get_gt_mask(logits_student, target)
    other_mask = _get_other_mask(logits_student, target)

    pred_student = F.softmax(logits_student / temperature, dim=1)
    pred_teacher = F.softmax(logits_teacher / temperature, dim=1)

    pred_student = cat_mask(pred_student, gt_mask, other_mask)
    pred_teacher = cat_mask(pred_teacher, gt_mask, other_mask)

    log_pred_student = torch.log(pred_student + 1e-8)

    tckd_loss = F.kl_div(log_pred_student, pred_teacher, reduction="none") * (temperature ** 2)
    tckd_loss = tckd_loss.sum(dim=1)

    pred_teacher_part2 = F.softmax(logits_teacher / temperature - 1000.0 * gt_mask.float(), dim=1)
    log_pred_student_part2 = F.log_softmax(logits_student / temperature - 1000.0 * gt_mask.float(), dim=1)

    nckd_loss = F.kl_div(log_pred_student_part2, pred_teacher_part2, reduction="none") * (temperature ** 2)
    nckd_loss = nckd_loss.sum(dim=1)

    per_sample_loss = alpha * tckd_loss + beta * nckd_loss
    return per_sample_loss


def _get_gt_mask(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.reshape(-1)
    mask = torch.zeros_like(logits).scatter_(1, target.unsqueeze(1), 1).bool()
    return mask


def _get_other_mask(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.reshape(-1)
    mask = torch.ones_like(logits).scatter_(1, target.unsqueeze(1), 0).bool()
    return mask


def cat_mask(t: torch.Tensor, mask1: torch.Tensor, mask2: torch.Tensor) -> torch.Tensor:
    t1 = (t * mask1).sum(dim=1, keepdim=True)
    t2 = (t * mask2).sum(dim=1, keepdim=True)
    return torch.cat([t1, t2], dim=1)


# Canonical 7 affected-modality combinations for external use
CANONICAL_COMBINATIONS = torch.tensor([
    [1, 0, 0],  # text only
    [0, 1, 0],  # audio only
    [0, 0, 1],  # vision only
    [1, 1, 0],  # text + audio
    [1, 0, 1],  # text + vision
    [0, 1, 1],  # audio + vision
    [1, 1, 1],  # all three
], dtype=torch.float32)