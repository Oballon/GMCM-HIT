"""Glue tests for CMAD-Local training pipeline.

These tests verify:
1. student_loss() returns finite scalar with all components finite on fake_batch with stub teacher outputs
2. CmadLocalStudent wrapper: forward(fake_batch) returns classification_logits (B,3) + regression_prediction (B,);
   model_type attr == "cmad_local"; frozen_state_prefixes correctly excludes BERT param names
3. Registry dispatch for model_type "cmad_local" (monkeypatch CmadLocalStudent to a dummy class
   and assert it's called with the right config)

Written FIRST (red phase) before implementation exists.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest
from unittest.mock import patch, MagicMock

from q2.smoke_model import fake_batch
from q2.cmad_local.config import CmadConfig


# =========================================================================
# Stub BERT — returns zeros (B, 50, 768) for any forward call
# =========================================================================
class StubBert(nn.Module):
    """Minimal BERT stub that returns zeros of shape (B, 50, 768)."""

    def __init__(self, hidden_size: int = 768, seq_len: int = 50):
        super().__init__()
        self.hidden_size = hidden_size
        self.seq_len = seq_len
        # Add a dummy parameter so .parameters() is non-empty
        self._dummy = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        *args,
        **kwargs,
    ):
        if input_ids is not None:
            batch_size = input_ids.shape[0]
        elif attention_mask is not None:
            batch_size = attention_mask.shape[0]
        else:
            batch_size = 1
        return torch.zeros(batch_size, self.seq_len, self.hidden_size)

    def parameters(self):
        return [self._dummy]


# =========================================================================
# Test: student_loss() returns finite scalar with all components finite
# =========================================================================
def test_student_loss_returns_finite_scalar():
    """student_loss should return a dict with finite scalar loss and all components finite."""
    from q2.cmad_local.train_utils import student_loss

    B = 3
    batch = fake_batch(batch_size=B)

    # Build student output (mimicking CmadStudent.forward output)
    student_out = {
        "classification_logits": torch.randn(B, 3),
        "regression_prediction": torch.randn(B),
        "fusion": torch.randn(B, 96),
        "ps": torch.zeros(B, 8),
        "affected_mask": torch.zeros(B, dtype=torch.bool),
    }
    # Make ps valid one-hot (all clean for simplicity)
    student_out["ps"][:, 7] = 1.0

    # Build teacher output (mimicking CmadTeacher.forward output)
    teacher_out = {
        "classification_logits": torch.randn(B, 3),
        "regression_prediction": torch.randn(B),
        "fusion": torch.randn(B, 96),
    }

    losses = student_loss(
        student_out=student_out,
        teacher_out=teacher_out,
        batch=batch,
        current_epoch=0,  # Before begin_epoch, no MAR weighting
        dataset="mosei",
    )

    # Check all expected keys present
    assert "loss" in losses
    assert "task_cls" in losses
    assert "task_reg" in losses
    assert "kd_cls" in losses
    assert "kd_reg" in losses
    assert "cafd" in losses
    assert "mar_weights" in losses

    # Check all values are finite scalars (or finite tensor for mar_weights)
    assert torch.isfinite(losses["loss"])
    assert losses["loss"].ndim == 0  # scalar
    assert torch.isfinite(losses["task_cls"])
    assert torch.isfinite(losses["task_reg"])
    assert torch.isfinite(losses["kd_cls"])
    assert torch.isfinite(losses["kd_reg"])
    assert torch.isfinite(losses["cafd"])
    assert torch.isfinite(losses["mar_weights"]).all()
    assert losses["mar_weights"].shape == (7,)


def test_trainer_selection_mode_contract():
    from q2.trainer import TrainerConfig

    assert TrainerConfig().selection_mode == "joint"
    assert TrainerConfig(selection_mode="clean").selection_mode == "clean"
    with pytest.raises(ValueError, match="selection_mode"):
        TrainerConfig(selection_mode="unsupported")


def test_student_loss_with_mar_weighting():
    """student_loss should apply MAR weighting when current_epoch >= begin_epoch."""
    from q2.cmad_local.train_utils import student_loss

    B = 3
    batch = fake_batch(batch_size=B)

    student_out = {
        "classification_logits": torch.randn(B, 3),
        "regression_prediction": torch.randn(B),
        "fusion": torch.randn(B, 96),
        "ps": torch.zeros(B, 8),
        "affected_mask": torch.zeros(B, dtype=torch.bool),
    }
    # Mix of affected and clean samples
    student_out["ps"][0, 0] = 1.0  # text-only affected
    student_out["ps"][1, 7] = 1.0  # clean
    student_out["ps"][2, 3] = 1.0  # text+audio affected
    student_out["affected_mask"] = torch.tensor([True, False, True])

    teacher_out = {
        "classification_logits": torch.randn(B, 3),
        "regression_prediction": torch.randn(B),
        "fusion": torch.randn(B, 96),
    }

    # With MAR weighting (epoch >= begin_epoch=20)
    losses = student_loss(
        student_out=student_out,
        teacher_out=teacher_out,
        batch=batch,
        mar_weights=torch.tensor([0.2, 0.4, 0.6, 1.0, 0.8, 0.3, 0.5]),
        current_epoch=20,
        dataset="mosei",
    )

    assert torch.isfinite(losses["loss"])
    assert losses["mar_weights"].shape == (7,)
    # Epoch-level MAR weights are supplied by the train loop.
    assert not torch.allclose(losses["mar_weights"], torch.ones(7))


# =========================================================================
# Test: CmadLocalStudent wrapper contract
# =========================================================================
class ParamBertStub(nn.Module):
    """Stand-in for BertModel with real parameters to verify frozen prefix exclusion."""

    def __init__(self):
        super().__init__()
        self.bert = nn.Linear(768, 768)  # Real parameters

    def forward(self, input_ids, attention_mask, token_type_ids, **kwargs):
        batch, steps = input_ids.shape
        return torch.zeros(batch, steps, 768)


def test_cmad_local_student_wrapper_forward():
    """CmadLocalStudent.forward(fake_batch) returns classification_logits (B,3) + regression_prediction (B,)."""
    from q2.cmad_local.wrapper import CmadLocalStudent

    config = CmadConfig()
    # Use ParamBertStub to have real parameters for prefix verification
    bert = ParamBertStub()
    wrapper = CmadLocalStudent(config, bert_path="dummy", bert=bert)

    batch = fake_batch(batch_size=3)
    out = wrapper(batch)

    assert "classification_logits" in out
    assert "regression_prediction" in out
    assert out["classification_logits"].shape == (3, 3)
    assert out["regression_prediction"].shape == (3,)
    assert torch.isfinite(out["classification_logits"]).all()
    assert torch.isfinite(out["regression_prediction"]).all()


def test_cmad_local_student_model_type():
    """CmadLocalStudent.model_type == 'cmad_local'."""
    from q2.cmad_local.wrapper import CmadLocalStudent

    config = CmadConfig()
    bert = ParamBertStub()
    wrapper = CmadLocalStudent(config, bert_path="dummy", bert=bert)

    assert wrapper.model_type == "cmad_local"


def test_cmad_local_student_config():
    """CmadLocalStudent.config is the CmadConfig dataclass."""
    from q2.cmad_local.wrapper import CmadLocalStudent
    from q2.cmad_local.config import CmadConfig

    config = CmadConfig(d_l=64, num_heads=8)
    bert = ParamBertStub()
    wrapper = CmadLocalStudent(config, bert_path="dummy", bert=bert)

    assert wrapper.config is config
    assert isinstance(wrapper.config, CmadConfig)
    assert wrapper.config.d_l == 64
    assert wrapper.config.num_heads == 8


def test_cmad_local_student_frozen_state_prefixes():
    """CmadLocalStudent.frozen_state_prefixes correctly excludes BERT param names."""
    from q2.cmad_local.wrapper import CmadLocalStudent
    from q2.checkpoint import compact_model_state

    config = CmadConfig()
    bert = ParamBertStub()
    wrapper = CmadLocalStudent(config, bert_path="dummy", bert=bert)

    # Check the declared prefixes (both BERT registrations are excluded)
    assert hasattr(wrapper, "frozen_state_prefixes")
    assert set(wrapper.frozen_state_prefixes) == {"student.bert_wrapper.bert.", "student._inner_bert."}

    # Verify compact_model_state actually excludes those params
    state, prefixes = compact_model_state(wrapper)
    assert set(prefixes) == {"student.bert_wrapper.bert.", "student._inner_bert."}
    # No param in state should start with a frozen prefix
    for name in state:
        for prefix in prefixes:
            assert not name.startswith(prefix), f"Frozen param leaked: {name}"
    # But non-frozen params should be present
    assert any(name.startswith("student.") for name in state)


def test_cmad_local_student_from_checkpoint():
    """CmadLocalStudent.from_checkpoint reconstructs model and loads compact state."""
    from q2.cmad_local.wrapper import CmadLocalStudent
    from q2.cmad_local.config import CmadConfig

    config = CmadConfig()
    bert = ParamBertStub()

    # Create a wrapper and get its state
    wrapper = CmadLocalStudent(config, bert_path="dummy", bert=bert)

    from q2.checkpoint import compact_model_state
    model_state, excluded_prefixes = compact_model_state(wrapper)

    checkpoint = {
        "model_config": config.to_dict(),
        "model_state": model_state,
        "excluded_state_prefixes": excluded_prefixes,
        "model_type": "cmad_local",
    }

    # Reconstruct from checkpoint (will fail on bert_path but we can monkeypatch)
    with patch("transformers.BertModel.from_pretrained", return_value=bert):
        restored = CmadLocalStudent.from_checkpoint(checkpoint, bert_path="dummy")

    assert restored.config == config
    assert restored.model_type == "cmad_local"
    # Check that non-frozen params match
    for name, param in wrapper.named_parameters():
        if not any(name.startswith(p) for p in excluded_prefixes):
            restored_param = dict(restored.named_parameters())[name]
            assert torch.allclose(param, restored_param), f"Param mismatch: {name}"


# =========================================================================
# Test: Registry dispatch for model_type "cmad_local"
# =========================================================================
def test_registry_dispatch_cmad_local(monkeypatch):
    """build_model_from_checkpoint should dispatch to CmadLocalStudent for model_type='cmad_local'."""
    from q2.model_registry import build_model_from_checkpoint
    from q2.cmad_local.config import CmadConfig

    config = CmadConfig()
    checkpoint = {
        "model_type": "cmad_local",
        "model_config": config.to_dict(),
        "model_state": {},
        "excluded_state_prefixes": (),
    }

    # Monkeypatch CmadLocalStudent to a dummy that records calls
    # It's imported inside build_model_from_checkpoint from q2.cmad_local.wrapper
    calls = {}

    class DummyWrapper(nn.Module):
        def __init__(self, cfg, bert_path):
            super().__init__()
            calls["config"] = cfg
            calls["bert_path"] = bert_path
            self.config = cfg
            self.model_type = "cmad_local"

        def forward(self, batch):
            return {"classification_logits": torch.zeros(1, 3), "regression_prediction": torch.zeros(1)}

    monkeypatch.setattr("q2.cmad_local.wrapper.CmadLocalStudent", DummyWrapper)
    # Also need to monkeypatch load_compact_model_state to no-op (imported from q2.checkpoint)
    monkeypatch.setattr("q2.checkpoint.load_compact_model_state", lambda model, ckpt: None)

    model = build_model_from_checkpoint(checkpoint, bert_path="/fake/bert/path")

    assert calls["config"] == config
    assert calls["bert_path"] == "/fake/bert/path"
    assert model.model_type == "cmad_local"


def test_registry_dispatch_cmad_local_invalid_bert_path():
    """build_model_from_checkpoint for cmad_local raises clean error when bert_path invalid."""
    from q2.model_registry import build_model_from_checkpoint
    from q2.cmad_local.config import CmadConfig

    config = CmadConfig()
    checkpoint = {
        "model_type": "cmad_local",
        "model_config": config.to_dict(),
        "model_state": {},
        "excluded_state_prefixes": (),
    }

    # Should raise an error from transformers when trying to load from nonexistent path
    with pytest.raises((OSError, ValueError, FileNotFoundError, ImportError)):
        build_model_from_checkpoint(checkpoint, bert_path="/nonexistent/path")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
