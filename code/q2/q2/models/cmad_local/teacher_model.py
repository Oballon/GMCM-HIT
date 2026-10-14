"""CmadTeacher — dual-head teacher model adapted from CMAD-main TeacherModel.

Architecture faithful to original:
- Text via owned BertModel (injected or from_pretrained)
- Acoustic/Visual via Conv1d projections to d_l
- Three Perceivers producing latent summaries
- TransformerEncoder stack for cross-modal fusion
- Dual heads: classification (3) + regression (1, tanh*3)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Dict, Any

from .config import CmadConfig
from .modules import Perceiver


class _BertWrapper(nn.Module):
    """Internal wrapper that mimics the original BERT_TM behavior:
    - Takes BertModel
    - Projects TEXT_DIM -> d_l via Conv1d(kernel=3, padding=1)
    - Returns (B, d_l, seq_len) -> permuted to (B, seq_len, d_l) by caller
    """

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
        # bert returns (B, seq_len, hidden) or tuple; we take last_hidden_state
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            **kwargs,
        )
        # Handle tuple, ModelOutput, or plain tensor (stub)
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

        # Project: (B, seq_len, hidden) -> (B, hidden, seq_len) -> Conv1d -> (B, d_l, seq_len)
        x = last_hidden.transpose(1, 2)  # (B, hidden, seq_len)
        x = self.proj_l(x)  # (B, d_l, seq_len)
        return x  # caller will permute to (B, seq_len, d_l)


class CmadTeacher(nn.Module):
    """CMAD-Local Teacher model with dual classification/regression heads.

    Args:
        config: CmadConfig with all hyperparameters
        bert: Pre-initialized BertModel (for testing/stubbing). If None, must use from_pretrained.
    """

    def __init__(self, config: CmadConfig, bert: Optional[nn.Module] = None):
        super().__init__()
        self.config = config
        self.freeze = config.freeze_bert

        if bert is None:
            raise ValueError("bert must be provided; use CmadTeacher.from_pretrained() for production loading")

        # Owned BERT wrapper (projects TEXT_DIM -> d_l)
        self.bert_wrapper = _BertWrapper(bert, config.TEXT_DIM, config.d_l)

        # Acoustic/Visual projections (Conv1d kernel=1, no padding)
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
            batch_first=False,  # expects (seq_len, batch, d_model)
        )
        self.transformer_encoder_all = nn.TransformerEncoder(encoder_layer, num_layers=config.te_layers)

        # Fusion layer: concat 3 * d_l -> d_l
        self.fusion_all = nn.Sequential(
            nn.Linear(config.d_l * 3, config.d_l),
            nn.Dropout(config.dropout_prob),
            self.activation,
        )

        # Dual heads
        self.classification_head = nn.Linear(config.d_l, 3)  # 3 classes
        self.regression_head = nn.Linear(config.d_l, 1)      # 1 value -> tanh * 3

        # Expose inner bert for inspection (test expects teacher.bert to be the injected bert)
        self._inner_bert = bert

        # Initialize weights
        self._init_weights()

    @property
    def bert(self) -> nn.Module:
        """Return the inner BertModel (not the wrapper)."""
        return self._inner_bert

    def _init_weights(self):
        # BERT is already pretrained. Initializing every Linear recursively here
        # would silently destroy those weights before freezing them.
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
    def from_pretrained(cls, bert_path: str, config: CmadConfig) -> "CmadTeacher":
        """Load teacher with pretrained BERT.

        Args:
            bert_path: Path to HF BERT model (local or hub identifier)
            config: CmadConfig instance

        Returns:
            CmadTeacher with loaded and optionally frozen BERT
        """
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

    def train(self, mode: bool = True) -> "CmadTeacher":
        super().train(mode)
        if self.freeze:
            self.bert_wrapper.bert.eval()
        return self

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        audio: torch.Tensor,
        vision: torch.Tensor,
        text_features: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            input_ids: (B, 50) long
            attention_mask: (B, 50) long
            token_type_ids: (B, 50) long
            audio: (B, 50, 74) float
            vision: (B, 50, 35) float

        Returns:
            dict with keys:
                - classification_logits: (B, 3)
                - regression_prediction: (B,)
                - fusion: (B, d_l)
        """
        # Text path: BERT -> proj -> (B, d_l, seq_len) -> permute -> (B, seq_len, d_l)
        if text_features is None:
            x_l = self.bert_wrapper(input_ids, attention_mask, token_type_ids)
        else:
            x_l = self.bert_wrapper.project_hidden(
                text_features.to(self.bert_wrapper.proj_l.weight.dtype)
            )
        coarse_l = x_l.permute(0, 2, 1)  # (B, seq_len, d_l)

        # Audio path: (B, seq_len, ACOUSTIC_DIM) -> transpose -> (B, ACOUSTIC_DIM, seq_len) -> proj -> permute
        x_a = audio.transpose(1, 2)  # (B, ACOUSTIC_DIM, seq_len)
        proj_x_a = self.proj_a(x_a)  # (B, d_l, seq_len)
        coarse_a = proj_x_a.permute(0, 2, 1)  # (B, seq_len, d_l)

        # Vision path
        x_v = vision.transpose(1, 2)  # (B, VISUAL_DIM, seq_len)
        proj_x_v = self.proj_v(x_v)  # (B, d_l, seq_len)
        coarse_v = proj_x_v.permute(0, 2, 1)  # (B, seq_len, d_l)

        # Perceiver latent summaries: (B, seq_len, d_l) -> (B, d_l)
        fine_l = self.perceiver_l(coarse_l)  # (B, d_l)
        fine_a = self.perceiver_a(coarse_a)  # (B, d_l)
        fine_v = self.perceiver_v(coarse_v)  # (B, d_l)

        # Stack for TransformerEncoder: (3, B, d_l) -> expects (seq_len, batch, d_model)
        hidden = torch.stack((fine_l, fine_a, fine_v), dim=0)  # (3, B, d_l)
        hidden = self.transformer_encoder_all(hidden)  # (3, B, d_l)

        # Concatenate: (B, 3 * d_l)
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
        }
