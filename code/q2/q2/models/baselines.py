"""Baseline models B0/B1/B2/B3 for Question 2.

Implements:
- BaselineConfig: frozen dataclass for configuration
- MaskedMeanPooler: masked mean pooling over time dimension
- SingleModalityBiGRU: single modality BiGRU encoder (text/audio/vision)
- ConcatBiGRU: concatenated three-modality BiGRU encoder
- LateFusionAvg: late fusion averaging three single-modality encoders
- build_baseline_model: factory function
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration for baseline models.

    Attributes:
        kind: Model variant in {"text", "audio", "vision", "concat", "late_fusion"}
        d_model: Hidden dimension for projections and BiGRU
        dropout: Dropout probability
        freeze_bert: Whether to freeze BERT (passed to text encoder externally)
        text_width: Input dimension of text encoder output (e.g., 768 for BERT)
    """
    kind: str
    d_model: int = 64
    dropout: float = 0.2
    freeze_bert: bool = True
    text_width: int = 768


class MaskedMeanPooler(nn.Module):
    """Masked mean pooling over the time dimension.

    Computes weighted mean where weights come from a boolean mask.
    All-masked positions yield zeros (guarded against division by zero).
    """

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """
        Args:
            x: Input tensor of shape (B, T, D)
            mask: Boolean mask of shape (B, T), True = valid position

        Returns:
            Pooled tensor of shape (B, D)
        """
        weights = mask.to(x.dtype)  # (B, T)
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)  # (B, 1)
        out = (x * weights.unsqueeze(-1)).sum(dim=1) / denom  # (B, D)
        return out


class TextFeatureEncoder(nn.Module):
    """Wraps an injected text encoder with standardized signature.

    The wrapped encoder must have signature:
        encoder(input_ids, attention_mask, token_type_ids) -> (B, 50, H)
    """

    def __init__(self, text_encoder: nn.Module) -> None:
        super().__init__()
        self.text_encoder = text_encoder

    def forward(self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor) -> Tensor:
        return self.text_encoder(input_ids, attention_mask, token_type_ids)


class SingleModalityBiGRU(nn.Module):
    """Single-modality BiGRU baseline.

    Processes one modality (text, audio, or vision) through:
    1. Linear projection to d_model
    2. Bidirectional GRU
    3. Masked mean pooling
    4. Classification and regression heads
    """

    def __init__(self, config: BaselineConfig, kind: str, text_encoder: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.config = config
        self.model_type = "baseline"
        self.kind = kind

        if kind == "text":
            if text_encoder is None:
                raise ValueError("text_encoder is required for kind='text'")
            self.text_encoder = TextFeatureEncoder(text_encoder)
            # Infer text width from encoder's output_dim attribute, fallback to config
            in_dim = getattr(text_encoder, "output_dim", config.text_width)
            if bool(getattr(text_encoder, "freeze", config.freeze_bert)):
                # Frozen BERT params live at text_encoder.text_encoder.bert.* and are
                # excluded from compact checkpoints by q2.core.checkpoint.
                self.frozen_state_prefixes = ("text_encoder.text_encoder.bert.",)
        elif kind == "audio":
            in_dim = 74
        elif kind == "vision":
            in_dim = 35
        else:
            raise ValueError(f"Invalid kind for SingleModalityBiGRU: {kind}")

        self.projection = nn.Linear(in_dim, config.d_model)
        self.gru = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pooler = MaskedMeanPooler()
        self.classification_head = nn.Linear(config.d_model, 3)
        self.regression_head = nn.Linear(config.d_model, 1)

    def forward(self, batch: Dict[str, Tensor], compute_clean_targets: Optional[bool] = None) -> Dict[str, Tensor]:
        # compute_clean_targets is accepted and ignored (baselines don't do proxy reconstruction)
        _ = compute_clean_targets

        if self.kind == "text":
            x = self.text_encoder(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"])  # (B, 50, H)
            mask = batch["content_mask"] & batch["observed_mask"][:, 0]  # (B, 50)
        elif self.kind == "audio":
            x = batch["audio"]  # (B, 50, 74)
            mask = batch["observed_mask"][:, 1]  # (B, 50)
        else:  # vision
            x = batch["vision"]  # (B, 50, 35)
            mask = batch["observed_mask"][:, 2]  # (B, 50)

        x = self.projection(x)  # (B, 50, d_model)
        x, _ = self.gru(x)  # (B, 50, d_model)
        pooled = self.pooler(x, mask)  # (B, d_model)

        classification_logits = self.classification_head(pooled)  # (B, 3)
        regression_prediction = 3.0 * torch.tanh(self.regression_head(pooled).squeeze(-1))  # (B,)

        return {
            "classification_logits": classification_logits,
            "regression_prediction": regression_prediction,
        }


class ConcatBiGRU(nn.Module):
    """Concatenated three-modality BiGRU baseline.

    Projects text, audio, vision to d_model, concatenates along time dimension (150 steps),
    processes with BiGRU, masked mean pooling, and dual heads.
    """

    def __init__(self, config: BaselineConfig, text_encoder: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.config = config
        self.model_type = "baseline"

        if text_encoder is None:
            raise ValueError("text_encoder is required for ConcatBiGRU")
        self.text_encoder = TextFeatureEncoder(text_encoder)
        if bool(getattr(text_encoder, "freeze", config.freeze_bert)):
            self.frozen_state_prefixes = ("text_encoder.text_encoder.bert.",)

        # Infer text width from encoder's output_dim attribute, fallback to config
        text_width = getattr(text_encoder, "output_dim", config.text_width)
        self.text_proj = nn.Linear(text_width, config.d_model)
        self.audio_proj = nn.Linear(74, config.d_model)
        self.vision_proj = nn.Linear(35, config.d_model)

        self.gru = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pooler = MaskedMeanPooler()
        self.classification_head = nn.Linear(config.d_model, 3)
        self.regression_head = nn.Linear(config.d_model, 1)

    def forward(self, batch: Dict[str, Tensor], compute_clean_targets: Optional[bool] = None) -> Dict[str, Tensor]:
        # compute_clean_targets is accepted and ignored
        # clean_text_features in batch is intentionally ignored (would leak missing info)
        _ = compute_clean_targets

        # Encode DAMAGED input_ids online via text_encoder (never use clean_text_features)
        text_feat = self.text_encoder(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"])  # (B, 50, text_width)
        text_proj = self.text_proj(text_feat)  # (B, 50, d_model)
        audio_proj = self.audio_proj(batch["audio"])  # (B, 50, d_model)
        vision_proj = self.vision_proj(batch["vision"])  # (B, 50, d_model)

        # Concatenate along time dimension: (B, 150, d_model)
        x = torch.cat([text_proj, audio_proj, vision_proj], dim=1)

        # Concatenate masks: (B, 150)
        text_mask = batch["content_mask"] & batch["observed_mask"][:, 0]
        audio_mask = batch["observed_mask"][:, 1]
        vision_mask = batch["observed_mask"][:, 2]
        mask = torch.cat([text_mask, audio_mask, vision_mask], dim=1)

        x, _ = self.gru(x)  # (B, 150, d_model)
        pooled = self.pooler(x, mask)  # (B, d_model)

        classification_logits = self.classification_head(pooled)  # (B, 3)
        regression_prediction = 3.0 * torch.tanh(self.regression_head(pooled).squeeze(-1))  # (B,)

        return {
            "classification_logits": classification_logits,
            "regression_prediction": regression_prediction,
        }


class LateFusionAvg(nn.Module):
    """Late fusion averaging three single-modality encoders.

    Each modality has its own SingleModalityBiGRU. Final predictions are
    arithmetic means of the three encoders' raw logits and regression values.
    """

    def __init__(self, config: BaselineConfig, text_encoder: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.config = config
        self.model_type = "baseline"

        if text_encoder is None:
            raise ValueError("text_encoder is required for LateFusionAvg")

        # Create three independent single-modality encoders
        self.text_enc = SingleModalityBiGRU(config, kind="text", text_encoder=text_encoder)
        self.audio_enc = SingleModalityBiGRU(config, kind="audio", text_encoder=None)
        self.vision_enc = SingleModalityBiGRU(config, kind="vision", text_encoder=None)
        if bool(getattr(text_encoder, "freeze", config.freeze_bert)):
            self.frozen_state_prefixes = ("text_enc.text_encoder.text_encoder.bert.",)

    def forward(self, batch: Dict[str, Tensor], compute_clean_targets: Optional[bool] = None) -> Dict[str, Tensor]:
        # compute_clean_targets is accepted and ignored
        _ = compute_clean_targets

        text_out = self.text_enc(batch)
        audio_out = self.audio_enc(batch)
        vision_out = self.vision_enc(batch)

        # Arithmetic mean of raw logits (standard late fusion)
        classification_logits = (text_out["classification_logits"] + audio_out["classification_logits"] + vision_out["classification_logits"]) / 3.0
        regression_prediction = (text_out["regression_prediction"] + audio_out["regression_prediction"] + vision_out["regression_prediction"]) / 3.0

        return {
            "classification_logits": classification_logits,
            "regression_prediction": regression_prediction,
        }


def build_baseline_model(config: BaselineConfig, text_encoder: Optional[nn.Module] = None) -> nn.Module:
    """Factory function to build baseline model from config.

    Args:
        config: BaselineConfig specifying model kind and hyperparameters
        text_encoder: Text encoder module (required for text-consuming kinds)

    Returns:
        Baseline model instance with config and model_type attributes

    Raises:
        ValueError: If config.kind is unknown or text_encoder is missing when required
    """
    kind = config.kind

    if kind == "text":
        return SingleModalityBiGRU(config, kind="text", text_encoder=text_encoder)
    elif kind == "audio":
        return SingleModalityBiGRU(config, kind="audio", text_encoder=None)
    elif kind == "vision":
        return SingleModalityBiGRU(config, kind="vision", text_encoder=None)
    elif kind == "concat":
        return ConcatBiGRU(config, text_encoder=text_encoder)
    elif kind == "late_fusion":
        return LateFusionAvg(config, text_encoder=text_encoder)
    else:
        raise ValueError(f"Unknown baseline kind: {kind}. Expected one of: text, audio, vision, concat, late_fusion")