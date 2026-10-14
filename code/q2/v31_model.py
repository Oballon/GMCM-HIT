"""MTP-P-RMF V3.1 — condensed core (single file).

A self-contained distillation of the V3.1 model.  Only the modules that
V3.1's forward path actually uses are kept:

    text (frozen BERT + LoRA)      \
    audio                           }  independent temporal encoders (3x)
    vision                         /
        -> content-masked time pooling
        -> learned per-sample modality gate  (softmax(MLP(h_m)))
        -> shared head -> classification head (3 classes) + regression head (3·tanh)

The position-level cross-modal proxy, the reliability gate, and the global
proxy/uncertainty fusion exist in the full P-RMF family but are switched OFF
in V3.1 (`use_local_proxy=False`, `use_global_fusion=False`).  The full
checkpoint still stores their random-initialised weights, so
:func:`load_v31_weights` drops those three prefixes on load.  Everything else
reproduces the V3.1 forward exactly.

Authoritative V3.1 configuration (see README section 2):

    d_model=64  nhead=4  temporal_layers=1  dropout=0.20
    freeze_bert=True  lora_rank=8  lora_alpha=16.0
    class_weights=(1.03790848, 1.17229711, 0.78979442)   # sqrt inverse frequency
    consistency=0.15 (KL, regression as stopped-gradient soft teacher)
    consistency_temperature=0.10

Usage::

    model = build_v31(bert_path)                     # fresh / train
    build_v31_from_checkpoint(bert_path, ckpt_path)  # load trained weights
    loss = V31Objective()(model(batch), batch)       # V3.1 objective
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V31Config:
    """The seven fields that govern the V3.1 network.  All other switches of
    the full family (position-level proxy/gate, global fusion, uncertainty)
    are structurally absent here because V3.1 disables them."""

    d_model: int = 64
    nhead: int = 4
    temporal_layers: int = 1
    dropout: float = 0.20
    freeze_bert: bool = True
    lora_rank: int = 8
    lora_alpha: float = 16.0

    @classmethod
    def from_checkpoint(cls, model_config: Dict) -> "V31Config":
        """Extract the V3.1 fields from a full checkpoint's ``model_config``,
        ignoring the 12 fields that describe disabled modules."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: model_config[k] for k in names if k in model_config})


#: Objective hyper-parameters, kept as module constants so a diff of this file
#: shows any drift from the reported V3.1 setting.
V31_CLASS_WEIGHTS = (1.03790848, 1.17229711, 0.78979442)
V31_CONSISTENCY = 0.15
V31_CONSISTENCY_TEMPERATURE = 0.10

#: State-dict prefixes of modules the full checkpoint stores but V3.1 never
#: runs.  Dropped by :func:`load_v31_weights`.
DEAD_PREFIXES = ("gate.", "global_fusion.", "local_proxy.")

#: Prefix of the frozen BERT base, which compact checkpoints deliberately omit
#: (it is reproduced from the pretrained directory instead).  Missing keys are
#: tolerated only under this prefix.
FROZEN_BERT_PREFIX = "text_encoder.bert."


# ---------------------------------------------------------------------------
# Text encoder (frozen BERT + LoRA)
# ---------------------------------------------------------------------------

class BertTextEncoder(nn.Module):
    """Frozen BERT with low-rank adapters on every attention query/value.

    The adapters live on this wrapper (``lora_A`` / ``lora_B``) rather than
    inside ``bert``, so compact checkpointing excludes only the frozen
    ``text_encoder.bert.*`` base while keeping the trainable adapters.
    """

    def __init__(self, model_name_or_path: str, freeze: bool = True, lora_rank: int = 0, lora_alpha: float = 16.0) -> None:
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError("transformers is required to construct BertTextEncoder") from exc
        self.bert = AutoModel.from_pretrained(model_name_or_path)
        self.output_dim = int(self.bert.config.hidden_size)
        self.freeze = bool(freeze)
        self.lora_rank = int(lora_rank)
        if self.freeze:
            for parameter in self.bert.parameters():
                parameter.requires_grad_(False)
            self.bert.eval()
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        if self.freeze and self.lora_rank > 0:
            scale = float(lora_alpha) / float(self.lora_rank)
            for layer in self.bert.encoder.layer:
                for name in ("query", "value"):
                    linear = getattr(layer.attention.self, name)
                    A = nn.Parameter(torch.randn(self.lora_rank, linear.in_features) * 0.02)
                    B = nn.Parameter(torch.zeros(linear.out_features, self.lora_rank))
                    self.lora_A.append(A)
                    self.lora_B.append(B)
                    linear.register_forward_hook(self._lora_hook(A, B, scale))

    @staticmethod
    def _lora_hook(A: nn.Parameter, B: nn.Parameter, scale: float):
        def hook(module, inputs, output):
            x = inputs[0]
            delta = torch.matmul(torch.matmul(x, A.t()), B.t()) * scale
            return output + delta.to(output.dtype)

        return hook

    def train(self, mode: bool = True) -> "BertTextEncoder":
        super().train(mode)
        if self.freeze:
            self.bert.eval()
        return self

    def forward(self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor) -> Tensor:
        context = torch.no_grad() if (self.freeze and len(self.lora_A) == 0) else torch.enable_grad()
        with context:
            output = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_dict=True,
            ).last_hidden_state
        return output


# ---------------------------------------------------------------------------
# Encoder components
# ---------------------------------------------------------------------------

class IndependentTemporalEncoders(nn.Module):
    """One temporal Transformer per modality, preserving modal identity."""

    def __init__(self, config: V31Config) -> None:
        super().__init__()
        self.encoders = nn.ModuleList()
        for _ in range(3):
            layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.nhead,
                dim_feedforward=4 * config.d_model,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoders.append(nn.TransformerEncoder(layer, num_layers=config.temporal_layers))

    def forward(self, features: Tensor, content_mask: Tensor) -> Tensor:
        outputs = []
        padding = ~content_mask.bool()
        for modality, encoder in enumerate(self.encoders):
            outputs.append(encoder(features[:, modality], src_key_padding_mask=padding))
        return torch.stack(outputs, dim=1)


class ModalityGateFusion(nn.Module):
    """Learned per-sample modality gate over the pooled modality summaries.

    ``fused = sum_m softmax(MLP(h_m)) * h_m``.  The softmax weights are exposed
    as ``modality_weights`` for Q3's explanation interface.
    """

    def __init__(self, config: V31Config) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, 1),
        )

    def forward(self, pooled: Tensor) -> tuple:
        logits = self.network(pooled).squeeze(-1)
        weights = torch.softmax(logits, dim=1)
        fused = (weights.unsqueeze(-1) * pooled).sum(dim=1)
        return fused, weights


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class MTPPRMF(nn.Module):
    """MTP-P-RMF V3.1."""

    def __init__(self, text_encoder: nn.Module, text_width: int, config: Optional[V31Config] = None) -> None:
        super().__init__()
        self.config = config or V31Config()
        self.text_encoder = text_encoder
        d_model = self.config.d_model
        self.projections = nn.ModuleList(
            [nn.Linear(text_width, d_model), nn.Linear(74, d_model), nn.Linear(35, d_model)]
        )
        self.position = nn.Parameter(torch.randn(1, 1, 50, d_model) * 0.02)
        self.modality = nn.Parameter(torch.randn(1, 3, 1, d_model) * 0.02)
        self.availability = nn.Embedding(2, d_model)
        self.temporal = IndependentTemporalEncoders(self.config)
        self.modality_gate = ModalityGateFusion(self.config)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(self.config.dropout))
        self.classification_head = nn.Linear(d_model, 3)
        self.regression_head = nn.Linear(d_model, 1)

    def _raw_features(self, batch: Dict[str, Tensor]) -> Tensor:
        input_ids = batch["input_ids"]
        cached_text = batch.get("clean_text_features")
        if cached_text is None:
            text = self.text_encoder(input_ids, batch["attention_mask"], batch["token_type_ids"])
        else:
            # ``clean_text_features`` holds precomputed unmasked BERT features;
            # only artificially-masked samples need re-encoding.
            affected = batch["artificial_missing_mask"][:, 0].any(dim=-1)
            if affected.any():
                encoded = self.text_encoder(
                    input_ids[affected],
                    batch["attention_mask"][affected],
                    batch["token_type_ids"][affected],
                )
                text = cached_text.to(encoded.dtype).clone()
                text[affected] = encoded
            else:
                text = cached_text
        text = text.to(self.projections[0].weight.dtype)
        return torch.stack(
            (
                self.projections[0](text),
                self.projections[1](batch["audio"]),
                self.projections[2](batch["vision"]),
            ),
            dim=1,
        )

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        features = self._raw_features(batch)
        features = features + self.position + self.modality + self.availability(batch["observed_mask"].long())
        encoded = self.temporal(features, batch["content_mask"])
        content = batch["content_mask"][:, None, :, None].to(encoded.dtype)
        encoded = encoded * content
        # Masked mean over valid time steps, then per-sample modality gate.
        pooled = (encoded * content).sum(dim=2) / content.sum(dim=2).clamp_min(1.0)
        fused, weights = self.modality_gate(pooled)
        hidden = self.head(fused)
        return {
            "classification_logits": self.classification_head(hidden),
            "regression_prediction": 3.0 * torch.tanh(self.regression_head(hidden).squeeze(-1)),
            "modality_weights": weights,
            "fused": fused,
        }


# ---------------------------------------------------------------------------
# Construction and checkpoint loading
# ---------------------------------------------------------------------------

def build_v31(model_name_or_path: str, text_encoder: Optional[nn.Module] = None) -> MTPPRMF:
    """Build V3.1 (optionally with a supplied, e.g. dummy, text encoder)."""
    config = V31Config()
    if text_encoder is None:
        text_encoder = BertTextEncoder(
            model_name_or_path,
            freeze=config.freeze_bert,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
        )
    width = int(getattr(text_encoder, "output_dim"))
    return MTPPRMF(text_encoder, width, config)


def load_v31_weights(model: nn.Module, checkpoint_path, device: str = "cpu") -> Dict:
    """Load a full V3.1 checkpoint into the condensed model.

    Two adjustments are needed because the full and condensed models differ:

    * the checkpoint stores weights for the position-level proxy, reliability
      gate and global fusion that the condensed forward never runs -> dropped
      (:data:`DEAD_PREFIXES`);
    * the checkpoint omits the frozen BERT base by design -> the remaining
      missing keys must all fall under :data:`FROZEN_BERT_PREFIX`.

    Any deviation from those two rules raises.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state = {
        name: value
        for name, value in checkpoint["model_state"].items()
        if not any(name.startswith(prefix) for prefix in DEAD_PREFIXES)
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    invalid_missing = [n for n in missing if not n.startswith(FROZEN_BERT_PREFIX)]
    if invalid_missing or unexpected:
        raise RuntimeError(
            "checkpoint mismatch: invalid missing=%r unexpected=%r" % (invalid_missing, unexpected)
        )
    return checkpoint


def build_v31_from_checkpoint(bert_path: str, checkpoint_path: Path, device: str = "cpu") -> MTPPRMF:
    """Build V3.1 and load the trained weights from a checkpoint path."""
    model = build_v31(bert_path)
    load_v31_weights(model, checkpoint_path, device)
    return model.eval()


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def regression_soft_classes(regression_prediction: Tensor, temperature: float = V31_CONSISTENCY_TEMPERATURE) -> Tensor:
    """Soft three-class distribution derived from the regression prediction.

    Boundaries are the midpoints of adjacent training-label centres: Negative
    max = -1/3, Neutral = 0, Positive min = 1/6, so b1 = -1/6 and b2 = 1/12.
    """
    lower, upper = -1.0 / 6.0, 1.0 / 12.0
    g1 = torch.sigmoid((regression_prediction - lower) / temperature)
    g2 = torch.sigmoid((regression_prediction - upper) / temperature)
    q = torch.stack([1.0 - g1, g1 - g2, g2], dim=-1).clamp_min(1e-6)
    return q / q.sum(dim=-1, keepdim=True)


class V31Objective(nn.Module):
    """V3.1 objective: class-weighted CE + MSE + consistency KL."""

    def __init__(
        self,
        class_weights=V31_CLASS_WEIGHTS,
        consistency: float = V31_CONSISTENCY,
        temperature: float = V31_CONSISTENCY_TEMPERATURE,
    ) -> None:
        super().__init__()
        self.consistency = float(consistency)
        self.temperature = float(temperature)
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, output: Dict[str, Tensor], batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        logits = output["classification_logits"]
        classification = F.cross_entropy(
            logits, batch["classification_label"], weight=self.class_weights.to(logits.dtype)
        )
        regression = F.mse_loss(output["regression_prediction"], batch["regression_label"])

        if self.consistency > 0.0:
            # The regression head acts as a stopped-gradient soft teacher for
            # the classification head; it must not pull the regression branch around.
            soft_target = regression_soft_classes(
                output["regression_prediction"], self.temperature
            ).detach()
            consistency = F.kl_div(
                F.log_softmax(logits, dim=-1), soft_target, reduction="batchmean"
            )
        else:
            consistency = classification.new_zeros(())

        return {
            "loss": classification + regression + self.consistency * consistency,
            "classification_loss": classification,
            "regression_loss": regression,
            "consistency_loss": consistency,
        }
