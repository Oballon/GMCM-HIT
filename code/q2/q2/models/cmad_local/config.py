"""CmadConfig — frozen dataclass for CMAD-Local configuration (Python 3.8 compatible)."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict


@dataclass(frozen=True)
class CmadConfig:
    """Configuration for CMAD-Local teacher/student models.

    All fields are frozen (immutable) and asdict-serializable.
    Defaults match CMAD-main MOSEI settings.
    """

    # Core dimensions
    d_l: int = 96
    num_heads: int = 16
    te_layers: int = 2
    depth: int = 2
    num_latents: int = 5
    latent_dim: int = 96
    dropout_prob: float = 0.3

    # Modality input dimensions (MOSEI)
    TEXT_DIM: int = 768
    ACOUSTIC_DIM: int = 74
    VISUAL_DIM: int = 35

    # Sequence length
    max_seq_length: int = 50

    # BERT settings
    freeze_bert: bool = True

    # Additional Perceiver/Transformer params (from original args)
    relu_dropout: float = 0.3
    res_dropout: float = 0.3
    embed_dropout: float = 0.2
    attn_dropout: float = 0.5
    p_attn_dropout: float = 0.0
    p_ff_dropout: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Return config as a plain dict (asdict-compatible)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CmadConfig":
        """Create config from a dict."""
        return cls(**d)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CmadConfig):
            return NotImplemented
        return self.to_dict() == other.to_dict()