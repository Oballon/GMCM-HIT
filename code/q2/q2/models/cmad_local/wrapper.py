"""CmadLocalStudent wrapper — adapts CmadStudent to the standard q2 trainer interface.

This wrapper:
- Exposes model_type="cmad_local" for registry dispatch
- Provides .config dataclass (CmadConfig) for checkpoint serialization
- Declares frozen_state_prefixes so compact_model_state excludes frozen BERT params
- Delegates forward to CmadStudent and returns the keys trainer.evaluate expects
"""

from __future__ import annotations

import torch
from torch import nn
from typing import Dict, Any, Optional

from .config import CmadConfig
from .student_model import CmadStudent


class CmadLocalStudent(nn.Module):
    """Wrapper around CmadStudent that conforms to the q2 trainer contract.

    The q2 trainer expects:
    - model.model_type == "cmad_local"
    - model.config (dataclass, asdict-serializable)
    - model.frozen_state_prefixes (tuple of param name prefixes to exclude from compact checkpoints)
    - model.forward(batch, compute_clean_targets=None) -> dict with "classification_logits", "regression_prediction"
    """

    # CmadStudent registers BERT twice (bert_wrapper.bert and _inner_bert);
    # exclude both so the student checkpoint stays compact.
    frozen_state_prefixes = ("student.bert_wrapper.bert.", "student._inner_bert.")

    def __init__(self, config: CmadConfig, bert_path: str, bert: Optional[nn.Module] = None):
        super().__init__()
        self.config = config
        self.model_type = "cmad_local"

        if bert is None:
            # Load real BERT from transformers
            try:
                from transformers import BertModel
            except ImportError as e:
                raise ImportError("transformers required for CmadLocalStudent; install with `pip install transformers`") from e

            bert = BertModel.from_pretrained(bert_path)
            if config.freeze_bert:
                for param in bert.parameters():
                    param.requires_grad = False
                bert.eval()

        # Create the inner student model
        self.student = CmadStudent(config, bert=bert)

    def forward(self, batch: Dict[str, Any], compute_clean_targets: Optional[bool] = None) -> Dict[str, torch.Tensor]:
        """Forward pass delegating to CmadStudent.

        Args:
            batch: Dict with keys expected by CmadStudent.forward (input_ids, attention_mask,
                   token_type_ids, audio, vision, artificial_missing_mask, etc.)
            compute_clean_targets: Ignored (kept for trainer interface compatibility)

        Returns:
            Dict with at least:
                - classification_logits: (B, 3)
                - regression_prediction: (B,)
            Plus any additional keys from CmadStudent (fusion, ps, affected_mask)
        """
        return self.student.forward(batch)

    @classmethod
    def from_checkpoint(cls, checkpoint: Dict[str, Any], bert_path: str) -> "CmadLocalStudent":
        """Reconstruct wrapper from a checkpoint dict.

        Args:
            checkpoint: Dict with keys "model_config" (CmadConfig asdict), "model_state", etc.
            bert_path: Path to HF BERT model directory

        Returns:
            CmadLocalStudent with loaded weights (compact state, frozen BERT excluded)
        """
        config = CmadConfig.from_dict(checkpoint["model_config"])
        wrapper = cls(config, bert_path)

        # Load compact state (excludes frozen BERT params)
        from q2.core.checkpoint import load_compact_model_state
        load_compact_model_state(wrapper, checkpoint)

        return wrapper


# Empirical verification of the frozen prefix (run once to confirm):
# >>> from q2.models.cmad_local.wrapper import CmadLocalStudent
# >>> from q2.models.cmad_local.config import CmadConfig
# >>> from q2.models.cmad_local.student_model import CmadStudent
# >>> import torch.nn as nn
# >>> class ParamBertStub(nn.Module):
# ...     def __init__(self):
# ...         super().__init__()
# ...         self.bert = nn.Linear(768, 768)
# ...     def forward(self, *args, **kwargs):
# ...         return torch.zeros(1, 50, 768)
# >>> config = CmadConfig()
# >>> student = CmadStudent(config, bert=ParamBertStub())
# >>> for name, _ in student.named_parameters():
# ...     if "bert" in name and "bert_wrapper" in name:
# ...         print(name)
# student.bert_wrapper.bert.weight
# student.bert_wrapper.bert.bias
# So the prefix is "student.bert_wrapper.bert." when wrapped by CmadLocalStudent.