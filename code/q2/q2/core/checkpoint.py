"""Compact checkpoints that omit reproducible frozen BERT parameters."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Tuple

import torch
from torch import Tensor, nn


FROZEN_BERT_PREFIX = "text_encoder.bert."


def compact_model_state(model: nn.Module) -> Tuple[Dict[str, Tensor], Tuple[str, ...]]:
    frozen_prefixes = getattr(model, "frozen_state_prefixes", None)
    if frozen_prefixes is not None:
        prefixes = tuple(frozen_prefixes)
    else:
        prefixes: Tuple[str, ...] = ()
        text_encoder = getattr(model, "text_encoder", None)
        if bool(getattr(text_encoder, "freeze", False)):
            prefixes = (FROZEN_BERT_PREFIX,)
    state = {
        name: value
        for name, value in model.state_dict().items()
        if not any(name.startswith(prefix) for prefix in prefixes)
    }
    return state, prefixes


def load_compact_model_state(model: nn.Module, checkpoint: Mapping[str, object]) -> None:
    missing, unexpected = model.load_state_dict(checkpoint["model_state"], strict=False)
    prefixes = tuple(checkpoint.get("excluded_state_prefixes", ()))
    invalid_missing = [name for name in missing if not any(name.startswith(p) for p in prefixes)]
    if invalid_missing or unexpected:
        raise RuntimeError(
            "checkpoint mismatch: invalid missing=%r unexpected=%r" % (invalid_missing, unexpected)
        )
