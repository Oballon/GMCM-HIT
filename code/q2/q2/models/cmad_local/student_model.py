"""CmadStudent — student model adapted from CMAD-main StudentModel.

Key differences from original:
- Same encoder architecture as teacher (dual heads)
- NO modality_drop and NO internal missing sampling
- Takes batch dict with q2 keys (input_ids, attention_mask, token_type_ids, audio, vision,
  observed_mask, artificial_missing_mask)
- Computes affected-modality combo from artificial_missing_mask
- Returns ps (one-hot over 8 categories: 7 affected combos + clean) and affected_mask
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, Optional, Any

from .config import CmadConfig
from .modules import Perceiver


class _BertWrapper(nn.Module):
    """Internal wrapper that mimics the original BERT_TM behavior (same as teacher)."""

    def __init__(self, bert: nn.Module, text_dim: int, d_l: int):
        super().__init__()
        self.bert = bert
        self.proj_l = nn.Conv1d(text_dim, d_l, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            **kwargs,
        )
        if isinstance(outputs, tuple):
            last_hidden = outputs[0]
        elif hasattr(outputs, "last_hidden_state"):
            last_hidden = outputs.last_hidden_state  # (B, seq_len, hidden)
        else:
            # Assume plain tensor (B, seq_len, hidden) from stub
            last_hidden = outputs

        return self.project_hidden(last_hidden)

    def project_hidden(self, last_hidden: torch.Tensor) -> torch.Tensor:
        """Project a cached or freshly encoded BERT sequence."""

        x = last_hidden.transpose(1, 2)  # (B, hidden, seq_len)
        x = self.proj_l(x)  # (B, d_l, seq_len)
        return x


# Canonical 7 affected-modality combinations (1=affected, 0=clean)
# Order: text-only, audio-only, vision-only, text+audio, text+vision, audio+vision, all-three
CANONICAL_COMBOS = torch.tensor([
    [1, 0, 0],  # 0: text only
    [0, 1, 0],  # 1: audio only
    [0, 0, 1],  # 2: vision only
    [1, 1, 0],  # 3: text + audio
    [1, 0, 1],  # 4: text + vision
    [0, 1, 1],  # 5: audio + vision
    [1, 1, 1],  # 6: all three
], dtype=torch.bool)


class CmadStudent(nn.Module):
    """CMAD-Local Student model with dual heads and missing-modality awareness.

    Args:
        config: CmadConfig with all hyperparameters
        bert: Pre-initialized BertModel (for testing/stubbing). If None, must use from_pretrained.
    """

    def __init__(self, config: CmadConfig, bert: Optional[nn.Module] = None):
        super().__init__()
        self.config = config
        self.freeze = config.freeze_bert

        if bert is None:
            raise ValueError("bert must be provided; use CmadStudent.from_pretrained() for production loading")

        # Owned BERT wrapper (projects TEXT_DIM -> d_l)
        self.bert_wrapper = _BertWrapper(bert, config.TEXT_DIM, config.d_l)

        # Acoustic/Visual projections
        self.proj_a = nn.Conv1d(config.ACOUSTIC_DIM, config.d_l, kernel_size=1, padding=0, bias=False)
        self.proj_v = nn.Conv1d(config.VISUAL_DIM, config.d_l, kernel_size=1, padding=0, bias=False)

        self.activation = nn.ReLU()
        self.dropout = config.dropout_prob

        # Three Perceivers (one per modality)
        self.perceiver_l = Perceiver(
            num_latents=config.num_latents,
            latent_dim=config.latent_dim,
            input_dim=config.d_l,
            depth=config.depth,
            heads=config.num_heads,
            dim_head=config.num_heads,
            latent_heads=config.num_heads,
            latent_dim_head=config.num_heads,
            attn_dropout=config.p_attn_dropout,
            ff_dropout=config.p_ff_dropout,
        )
        self.perceiver_a = Perceiver(
            num_latents=config.num_latents,
            latent_dim=config.latent_dim,
            input_dim=config.d_l,
            depth=config.depth,
            heads=config.num_heads,
            dim_head=config.num_heads,
            latent_heads=config.num_heads,
            latent_dim_head=config.num_heads,
            attn_dropout=config.p_attn_dropout,
            ff_dropout=config.p_ff_dropout,
        )
        self.perceiver_v = Perceiver(
            num_latents=config.num_latents,
            latent_dim=config.latent_dim,
            input_dim=config.d_l,
            depth=config.depth,
            heads=config.num_heads,
            dim_head=config.num_heads,
            latent_heads=config.num_heads,
            latent_dim_head=config.num_heads,
            attn_dropout=config.p_attn_dropout,
            ff_dropout=config.p_ff_dropout,
        )

        # TransformerEncoder stack for cross-modal fusion
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_l,
            nhead=config.num_heads,
            dim_feedforward=config.d_l * 4,
            dropout=config.dropout_prob,
            activation="relu",
            batch_first=False,
        )
        self.transformer_encoder_all = nn.TransformerEncoder(encoder_layer, num_layers=config.te_layers)

        # Fusion layer
        self.fusion_all = nn.Sequential(
            nn.Linear(config.d_l * 3, config.d_l),
            nn.Dropout(config.dropout_prob),
            self.activation,
        )

        # Dual heads
        self.classification_head = nn.Linear(config.d_l, 3)
        self.regression_head = nn.Linear(config.d_l, 1)

        # Register canonical combos as buffer (device-aware)
        self.register_buffer("_canonical_combos", CANONICAL_COMBOS)

        self._init_weights()

    def _init_weights(self):
        # Preserve all pretrained BERT parameters; initialize only CMAD layers.
        bert_modules = {id(module) for module in self.bert_wrapper.bert.modules()}
        for m in self.modules():
            if id(m) in bert_modules:
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)

    @classmethod
    def from_pretrained(cls, bert_path: str, config: CmadConfig) -> "CmadStudent":
        """Load student with pretrained BERT."""
        try:
            from transformers import BertModel
        except ImportError as e:
            raise ImportError("transformers required for from_pretrained; install with `pip install transformers`") from e

        bert = BertModel.from_pretrained(bert_path)
        if config.freeze_bert:
            for param in bert.parameters():
                param.requires_grad = False
            bert.eval()

        return cls(config, bert=bert)

    def train(self, mode: bool = True) -> "CmadStudent":
        super().train(mode)
        if self.freeze:
            self.bert_wrapper.bert.eval()
        return self

    def _compute_ps(self, artificial_missing_mask: torch.Tensor) -> torch.Tensor:
        """Compute one-hot ps (B, 8) from artificial_missing_mask (B, 3, 50).

        Args:
            artificial_missing_mask: (B, 3, 50) bool — True where modality is artificially missing

        Returns:
            ps: (B, 8) float — one-hot over 7 affected combos + clean (index 7)
        """
        B = artificial_missing_mask.shape[0]
        device = artificial_missing_mask.device

        # affected per modality: any position missing -> (B, 3) bool
        affected = artificial_missing_mask.any(dim=-1)  # (B, 3)

        # Compare each sample to canonical 7 combos
        # affected: (B, 3) -> (B, 1, 3) vs combos: (7, 3) -> (1, 7, 3)
        # Result: (B, 7) bool
        matches = (affected.unsqueeze(1) == self._canonical_combos.unsqueeze(0)).all(dim=-1)  # (B, 7)

        # ps: (B, 8) — first 7 for affected combos, last (index 7) for clean
        ps = torch.zeros(B, 8, device=device, dtype=torch.float32)

        # For samples matching a combo, set that index
        # Find which combo matches (at most one per sample)
        combo_idx = matches.long().argmax(dim=1)  # (B,) — returns 0 if no match (all False)
        has_match = matches.any(dim=1)  # (B,) bool

        # Set one-hot for matched combos
        ps[has_match, combo_idx[has_match]] = 1.0

        # Clean samples (no affected modalities) -> index 7
        clean = (~affected.any(dim=1))  # (B,) bool
        ps[clean, 7] = 1.0

        return ps

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Forward pass from q2 batch dict.

        Args:
            batch: dict with keys:
                - input_ids: (B, 50) long
                - attention_mask: (B, 50) long
                - token_type_ids: (B, 50) long
                - audio: (B, 50, 74) float
                - vision: (B, 50, 35) float
                - observed_mask: (B, 3, 50) bool (not used in forward, for info)
                - artificial_missing_mask: (B, 3, 50) bool
                - classification_label: optional (B,) long
                - regression_label: optional (B,) float

        Returns:
            dict with keys:
                - classification_logits: (B, 3)
                - regression_prediction: (B,)
                - fusion: (B, d_l)
                - ps: (B, 8) float one-hot
                - affected_mask: (B,) bool (True if any modality affected)
        """
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        token_type_ids = batch["token_type_ids"]
        audio = batch["audio"]
        vision = batch["vision"]
        artificial_missing_mask = batch["artificial_missing_mask"]

        B = input_ids.shape[0]

        # Compute ps and affected_mask from artificial_missing_mask
        ps = self._compute_ps(artificial_missing_mask)  # (B, 8)
        affected_mask = artificial_missing_mask.any(dim=(1, 2))  # (B,) bool — any modality affected

        # Reuse clean frozen-BERT features except for samples whose text was
        # artificially corrupted. This preserves text_bert semantics while
        # avoiding redundant BERT passes.
        cached_text = batch.get("clean_text_features")
        if cached_text is None:
            x_l = self.bert_wrapper(input_ids, attention_mask, token_type_ids)
        else:
            text_affected = artificial_missing_mask[:, 0].any(dim=-1)
            text_hidden = cached_text.to(self.bert_wrapper.proj_l.weight.dtype)
            if text_affected.any():
                outputs = self.bert_wrapper.bert(
                    input_ids=input_ids[text_affected],
                    attention_mask=attention_mask[text_affected],
                    token_type_ids=token_type_ids[text_affected],
                )
                if isinstance(outputs, tuple):
                    damaged_hidden = outputs[0]
                elif hasattr(outputs, "last_hidden_state"):
                    damaged_hidden = outputs.last_hidden_state
                else:
                    damaged_hidden = outputs
                text_hidden = text_hidden.to(damaged_hidden.dtype).clone()
                text_hidden[text_affected] = damaged_hidden
            x_l = self.bert_wrapper.project_hidden(
                text_hidden.to(self.bert_wrapper.proj_l.weight.dtype)
            )
        coarse_l = x_l.permute(0, 2, 1)  # (B, seq_len, d_l)

        # Audio path
        x_a = audio.transpose(1, 2)  # (B, ACOUSTIC_DIM, seq_len)
        proj_x_a = self.proj_a(x_a)  # (B, d_l, seq_len)
        coarse_a = proj_x_a.permute(0, 2, 1)  # (B, seq_len, d_l)

        # Vision path
        x_v = vision.transpose(1, 2)  # (B, VISUAL_DIM, seq_len)
        proj_x_v = self.proj_v(x_v)  # (B, d_l, seq_len)
        coarse_v = proj_x_v.permute(0, 2, 1)  # (B, seq_len, d_l)

        # Perceiver latent summaries
        fine_l = self.perceiver_l(coarse_l)  # (B, d_l)
        fine_a = self.perceiver_a(coarse_a)  # (B, d_l)
        fine_v = self.perceiver_v(coarse_v)  # (B, d_l)

        # Stack for TransformerEncoder
        hidden = torch.stack((fine_l, fine_a, fine_v), dim=0)  # (3, B, d_l)
        hidden = self.transformer_encoder_all(hidden)  # (3, B, d_l)

        # Concatenate
        hidden = torch.cat((hidden[0], hidden[1], hidden[2]), dim=1)  # (B, 3 * d_l)

        # Fusion
        fusion = self.fusion_all(hidden)  # (B, d_l)

        # Dual heads
        classification_logits = self.classification_head(fusion)  # (B, 3)
        regression_raw = self.regression_head(fusion).squeeze(-1)  # (B,)
        regression_prediction = 3.0 * torch.tanh(regression_raw)  # bounded [-3, 3]

        return {
            "classification_logits": classification_logits,
            "regression_prediction": regression_prediction,
            "fusion": fusion,
            "ps": ps,
            "affected_mask": affected_mask,
        }
