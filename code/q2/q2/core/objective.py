"""Joint objective used by every Question 2 model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LossConfig:
    classification: float = 1.0
    regression: float = 1.0
    local_proxy: float = 0.30
    global_proxy: float = 0.10
    kl_fraction: float = 0.10

    # V3.1: mild class re-weighting (sqrt inverse frequency, mean-normalised)
    # and a classification-regression consistency term. Defaults reproduce the
    # previous objective exactly, so every earlier run and checkpoint is
    # unaffected.
    class_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    consistency: float = 0.0
    consistency_temperature: float = 0.10


def regression_soft_classes(
    regression_prediction: Tensor,
    temperature: float = 0.10,
) -> Tensor:
    """Soft three-class distribution derived from the regression prediction.

    Boundaries are the midpoints of adjacent training-label centres: the
    training set satisfies Negative max = -1/3, Neutral = 0, Positive min = 1/6,
    so b1 = -1/6 and b2 = 1/12.  ``q`` sums to one without forcing the
    regression value onto an exact class centre.
    """

    lower = -1.0 / 6.0
    upper = 1.0 / 12.0

    g1 = torch.sigmoid((regression_prediction - lower) / temperature)
    g2 = torch.sigmoid((regression_prediction - upper) / temperature)

    q_negative = 1.0 - g1
    q_neutral = g1 - g2
    q_positive = g2

    q = torch.stack([q_negative, q_neutral, q_positive], dim=-1)
    q = q.clamp_min(1e-6)
    return q / q.sum(dim=-1, keepdim=True)


class JointObjective(nn.Module):
    def __init__(self, config: LossConfig = LossConfig()) -> None:
        super().__init__()
        self.config = config
        self.register_buffer(
            "class_weights",
            torch.tensor(config.class_weights, dtype=torch.float32),
        )

    @staticmethod
    def _masked_feature_mse(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
        squared = (prediction - target).square().mean(dim=-1)
        weights = mask.to(squared.dtype)
        return (squared * weights).sum() / weights.sum().clamp_min(1.0)

    def forward(self, output: Dict[str, Tensor], batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        logits = output["classification_logits"]
        classification = F.cross_entropy(
            logits,
            batch["classification_label"],
            weight=self.class_weights.to(logits.dtype),
        )
        regression = F.mse_loss(output["regression_prediction"], batch["regression_label"])
        zero = classification.new_zeros(())

        consistency = zero
        if self.config.consistency > 0.0:
            # The regression head acts as a stopped-gradient soft teacher for
            # the classification head; the classification head must not pull
            # the (already strong) regression branch around.
            soft_target = regression_soft_classes(
                output["regression_prediction"],
                temperature=self.config.consistency_temperature,
            ).detach()
            consistency = F.kl_div(
                F.log_softmax(logits, dim=-1),
                soft_target,
                reduction="batchmean",
            )

        local = zero
        if "clean_temporal_target" in output:
            local = self._masked_feature_mse(
                output["local_proxy"],
                output["clean_temporal_target"],
                batch["artificial_missing_mask"],
            )

        reconstruction = zero
        if "clean_global_target" in output:
            available_modality = batch["original_observed_mask"].any(dim=-1)
            reconstruction = self._masked_feature_mse(
                output["global_reconstruction"],
                output["clean_global_target"],
                available_modality.unsqueeze(-1).expand_as(output["clean_global_target"][..., 0]),
            )
        kl = output.get("global_kl", zero)
        global_proxy = reconstruction + self.config.kl_fraction * kl
        total = (
            self.config.classification * classification
            + self.config.regression * regression
            + self.config.consistency * consistency
            + self.config.local_proxy * local
            + self.config.global_proxy * global_proxy
        )
        return {
            "loss": total,
            "classification_loss": classification,
            "regression_loss": regression,
            "consistency_loss": consistency,
            "local_proxy_loss": local,
            "global_reconstruction_loss": reconstruction,
            "global_kl_loss": kl,
        }
