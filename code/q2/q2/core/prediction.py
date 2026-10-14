"""Prediction aggregation shared by controlled evaluation and Attachment 3."""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping

import numpy as np
import torch
from torch import Tensor, nn

from q2.training.trainer import move_batch


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: Iterable[Mapping[str, object]],
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    sample_ids: List[str] = []
    probabilities: List[np.ndarray] = []
    regression: List[np.ndarray] = []
    classification_labels: List[np.ndarray] = []
    regression_labels: List[np.ndarray] = []
    observed_rates: List[np.ndarray] = []
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        output = model(batch, compute_clean_targets=False)
        sample_ids.extend(map(str, batch["sample_id"]))
        probabilities.append(torch.softmax(output["classification_logits"], dim=-1).cpu().numpy())
        regression.append(output["regression_prediction"].cpu().numpy())
        content_count = batch["content_mask"].sum(dim=-1, keepdim=True).clamp_min(1)
        observed = batch["observed_mask"].sum(dim=-1) / content_count
        observed_rates.append(observed.cpu().numpy())
        if "classification_label" in batch:
            classification_labels.append(batch["classification_label"].cpu().numpy())
            regression_labels.append(batch["regression_label"].cpu().numpy())
    result: Dict[str, object] = {
        "sample_id": sample_ids,
        "probabilities": np.concatenate(probabilities),
        "regression_prediction": np.concatenate(regression),
        "observed_rate": np.concatenate(observed_rates),
    }
    if classification_labels:
        result["classification_label"] = np.concatenate(classification_labels)
        result["regression_label"] = np.concatenate(regression_labels)
    return result


def average_repeats(predictions: List[Dict[str, object]]) -> Dict[str, object]:
    if not predictions:
        raise ValueError("predictions cannot be empty")
    ids = predictions[0]["sample_id"]
    if any(item["sample_id"] != ids for item in predictions[1:]):
        raise ValueError("sample order changed between repeat masks")
    output = dict(predictions[0])
    output["probabilities"] = np.mean([item["probabilities"] for item in predictions], axis=0)
    output["regression_prediction"] = np.mean(
        [item["regression_prediction"] for item in predictions], axis=0
    )
    output["observed_rate"] = np.mean([item["observed_rate"] for item in predictions], axis=0)
    return output
