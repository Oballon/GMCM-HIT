"""q2.models.cmad_local — CMAD-Local teacher/student models + distillation losses for local missing modality.

This package is a self-contained adaptation of CMAD-main for the q2 project.
It provides:
- CmadConfig: frozen dataclass configuration
- CmadTeacher: dual-head teacher model (classification + regression)
- CmadStudent: dual-head student model with missing-modality awareness (ps, affected_mask)
- CmadLocalStudent: wrapper adapting CmadStudent to q2 trainer interface
- Loss functions: bi_kl_divergence, compute_weighted_mse_loss, regression_loss,
  combination_importance, and others for distillation
- Training utilities: student_loss

No modality_drop, no BertPreTrainedModel subclassing — plain nn.Module with owned BertModel.
"""

from .config import CmadConfig
from .teacher_model import CmadTeacher
from .student_model import CmadStudent
from .wrapper import CmadLocalStudent
from .loss import (
    bi_kl_divergence,
    compute_similarity,
    compute_weighted_mse_loss,
    compute_correlation_loss,
    regression_loss,
    combination_importance,
    combination_importance_wt,
    cross_correlation_distillation,
    dkd_loss,
    CANONICAL_COMBINATIONS,
)
from .train_utils import student_loss

__all__ = [
    "CmadConfig",
    "CmadTeacher",
    "CmadStudent",
    "CmadLocalStudent",
    "bi_kl_divergence",
    "compute_similarity",
    "compute_weighted_mse_loss",
    "compute_correlation_loss",
    "regression_loss",
    "combination_importance",
    "combination_importance_wt",
    "cross_correlation_distillation",
    "dkd_loss",
    "CANONICAL_COMBINATIONS",
    "student_loss",
]

__version__ = "0.1.0"