"""Central registry that reconstructs a model from a serialized checkpoint.

Checkpoints carry a ``model_type`` key so evaluation and inference scripts do
not hardcode ``ModelConfig``/``build_model``.  Checkpoints saved before the key
existed (the trained B5 prmf checkpoint) default to ``"prmf"``, preserving
backward compatibility.
"""

from __future__ import annotations

from typing import Mapping

from torch import nn


def build_model_from_checkpoint(checkpoint: Mapping[str, object], bert_path: str) -> nn.Module:
    model_type = checkpoint.get("model_type", "prmf")
    if model_type == "prmf":
        from q2.models.mtp_prmf import ModelConfig, build_model

        return build_model(bert_path, ModelConfig(**checkpoint["model_config"]))
    if model_type == "baseline":
        # Lazy import: q2.models.baselines is registered by a sibling task.  If it is
        # not present yet, this raises only when a baseline checkpoint is
        # actually built (not at import time of this module).
        from q2.models.baselines import BaselineConfig, build_baseline_model
        from q2.models.mtp_prmf import BertTextEncoder

        cfg_dict = dict(checkpoint["model_config"])
        cfg_dict.pop("model_type", None)
        cfg = BaselineConfig(**cfg_dict)
        encoder = BertTextEncoder(bert_path, freeze=cfg.freeze_bert)
        return build_baseline_model(cfg, text_encoder=encoder)
    if model_type == "cmad_local":
        from q2.cmad_local.wrapper import CmadLocalStudent
        from q2.cmad_local.config import CmadConfig

        cfg = CmadConfig.from_dict(checkpoint["model_config"])
        model = CmadLocalStudent(cfg, bert_path)
        # Load compact state (excludes frozen BERT params)
        # 本包是 V3.1 精简快照，不含 q2.cmad_local 子包；此处指向 q2.core.checkpoint
        # 使该分支在源码层面自洽。V3.1 的 model_type == "prmf"，不会进入本分支。
        from q2.core.checkpoint import load_compact_model_state
        load_compact_model_state(model, checkpoint)
        return model
    raise ValueError("unknown model_type %r in checkpoint" % (model_type,))


def model_type_of(model: nn.Module) -> str:
    return getattr(model, "model_type", "prmf")
