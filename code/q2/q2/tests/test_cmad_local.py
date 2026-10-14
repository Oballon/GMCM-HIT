"""Tests for q2.cmad_local package — CMAD-Local teacher/student models + distillation losses.

These tests are written FIRST (red phase) before implementation exists.
They use CPU-only stubs — no real BERT weights loaded.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest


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
        # Accept both positional and keyword args; ignore content
        if input_ids is not None:
            batch_size = input_ids.shape[0]
        elif attention_mask is not None:
            batch_size = attention_mask.shape[0]
        else:
            batch_size = 1
        return torch.zeros(batch_size, self.seq_len, self.hidden_size)

    def parameters(self):
        return [self._dummy]


class LinearBertStub(nn.Module):
    """BERT-like module whose weights must survive CMAD construction."""

    def __init__(self, hidden_size: int = 16):
        super().__init__()
        self.projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **kwargs):
        batch, steps = input_ids.shape
        base = torch.zeros(batch, steps, self.projection.in_features)
        return self.projection(base)


def test_cmad_construction_preserves_pretrained_bert_weights():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.teacher_model import CmadTeacher
    from q2.cmad_local.student_model import CmadStudent

    config = CmadConfig(
        d_l=16, num_heads=4, te_layers=1, depth=1, num_latents=2,
        latent_dim=16, TEXT_DIM=16,
    )
    for model_class in (CmadTeacher, CmadStudent):
        bert = LinearBertStub(16)
        before = {name: value.detach().clone() for name, value in bert.state_dict().items()}
        model_class(config, bert=bert)
        after = bert.state_dict()
        assert all(torch.equal(before[name], after[name]) for name in before)


def test_frozen_bert_stays_in_eval_mode_during_cmad_training():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.teacher_model import CmadTeacher
    from q2.cmad_local.student_model import CmadStudent

    config = CmadConfig(
        d_l=16, num_heads=4, te_layers=1, depth=1, num_latents=2,
        latent_dim=16, TEXT_DIM=16, freeze_bert=True,
    )
    for model_class in (CmadTeacher, CmadStudent):
        bert = LinearBertStub(16)
        model = model_class(config, bert=bert)
        model.train()
        assert model.training
        assert not bert.training


# =========================================================================
# Test: CmadConfig asdict roundtrip
# =========================================================================
def test_cmad_config_asdict_roundtrip():
    from q2.cmad_local.config import CmadConfig
    from dataclasses import asdict

    cfg = CmadConfig()
    d = asdict(cfg)
    cfg2 = CmadConfig(**d)
    assert cfg == cfg2
    # Check key defaults
    assert cfg.d_l == 96
    assert cfg.num_heads == 16
    assert cfg.te_layers == 2
    assert cfg.depth == 2
    assert cfg.num_latents == 5
    assert cfg.latent_dim == 96
    assert cfg.dropout_prob == 0.3
    assert cfg.TEXT_DIM == 768
    assert cfg.ACOUSTIC_DIM == 74
    assert cfg.VISUAL_DIM == 35
    assert cfg.max_seq_length == 50
    assert cfg.freeze_bert is True


# =========================================================================
# Test: CmadTeacher forward with stub BERT
# =========================================================================
def test_cmad_teacher_forward_shapes():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.teacher_model import CmadTeacher

    config = CmadConfig()
    bert = StubBert()
    teacher = CmadTeacher(config, bert=bert)

    B = 3
    input_ids = torch.randint(0, 1000, (B, 50), dtype=torch.long)
    attention_mask = torch.ones(B, 50, dtype=torch.long)
    token_type_ids = torch.zeros(B, 50, dtype=torch.long)
    audio = torch.randn(B, 50, 74)
    vision = torch.randn(B, 50, 35)

    out = teacher(input_ids, attention_mask, token_type_ids, audio, vision)

    # Check keys
    assert "classification_logits" in out
    assert "regression_prediction" in out
    assert "fusion" in out

    # Check shapes
    assert out["classification_logits"].shape == (B, 3)
    assert out["regression_prediction"].shape == (B,)
    assert out["fusion"].shape == (B, 96)

    # Check regression bounded by tanh * 3
    reg = out["regression_prediction"]
    assert reg.min() >= -3.0 - 1e-6
    assert reg.max() <= 3.0 + 1e-6

    # All finite
    assert torch.isfinite(out["classification_logits"]).all()
    assert torch.isfinite(out["regression_prediction"]).all()
    assert torch.isfinite(out["fusion"]).all()

    # Teacher exposes bert and freeze
    assert teacher.bert is bert
    assert teacher.freeze == config.freeze_bert


def test_cmad_teacher_from_pretrained_requires_bert_path():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.teacher_model import CmadTeacher

    config = CmadConfig()
    # Should raise if bert_path doesn't exist (we don't test actual loading)
    with pytest.raises((OSError, ValueError, FileNotFoundError)):
        CmadTeacher.from_pretrained("/nonexistent/path", config)


def test_cmad_teacher_requires_bert():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.teacher_model import CmadTeacher

    config = CmadConfig()
    with pytest.raises(ValueError):
        CmadTeacher(config, bert=None)


# =========================================================================
# Test: CmadStudent forward with stub BERT + ps correctness
# =========================================================================
def test_cmad_student_forward_shapes_and_ps():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.student_model import CmadStudent

    config = CmadConfig()
    bert = StubBert()
    student = CmadStudent(config, bert=bert)

    B = 3
    # Build batch with artificial_missing_mask to test ps computation
    # Sample 0: text-only affected (1,0,0) -> index 0
    # Sample 1: clean (0,0,0) -> index 7 (clean category)
    # Sample 2: text+audio affected (1,1,0) -> index 3
    artificial_missing_mask = torch.zeros(B, 3, 50, dtype=torch.bool)
    artificial_missing_mask[0, 0, :] = True   # text affected
    artificial_missing_mask[2, 0, :] = True   # text affected
    artificial_missing_mask[2, 1, :] = True   # audio affected
    # Sample 1 stays all False (clean)

    batch = {
        "input_ids": torch.randint(0, 1000, (B, 50), dtype=torch.long),
        "attention_mask": torch.ones(B, 50, dtype=torch.long),
        "token_type_ids": torch.zeros(B, 50, dtype=torch.long),
        "audio": torch.randn(B, 50, 74),
        "vision": torch.randn(B, 50, 35),
        "observed_mask": torch.ones(B, 3, 50, dtype=torch.bool),
        "artificial_missing_mask": artificial_missing_mask,
        # Labels optional for inference
    }

    out = student(batch)

    # Check keys
    assert "classification_logits" in out
    assert "regression_prediction" in out
    assert "fusion" in out
    assert "ps" in out
    assert "affected_mask" in out

    # Check shapes
    assert out["classification_logits"].shape == (B, 3)
    assert out["regression_prediction"].shape == (B,)
    assert out["fusion"].shape == (B, 96)
    assert out["ps"].shape == (B, 8)
    assert out["affected_mask"].shape == (B,)

    # Check ps one-hot correctness
    ps = out["ps"]
    assert torch.allclose(ps.sum(dim=1), torch.ones(B))
    assert (ps >= 0).all() and (ps <= 1).all()

    # Sample 0: text-only affected -> combo (1,0,0) -> index 0
    assert ps[0, 0] == 1.0
    # Sample 1: clean -> index 7
    assert ps[1, 7] == 1.0
    # Sample 2: text+audio affected -> combo (1,1,0) -> index 3
    assert ps[2, 3] == 1.0

    # affected_mask: False for clean (sample 1), True for others
    assert out["affected_mask"][0] == True
    assert out["affected_mask"][1] == False
    assert out["affected_mask"][2] == True

    # All finite
    assert torch.isfinite(out["classification_logits"]).all()
    assert torch.isfinite(out["regression_prediction"]).all()
    assert torch.isfinite(out["fusion"]).all()
    assert torch.isfinite(out["ps"]).all()


def test_cmad_student_works_without_labels():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.student_model import CmadStudent

    config = CmadConfig()
    bert = StubBert()
    student = CmadStudent(config, bert=bert)

    B = 2
    batch = {
        "input_ids": torch.randint(0, 1000, (B, 50), dtype=torch.long),
        "attention_mask": torch.ones(B, 50, dtype=torch.long),
        "token_type_ids": torch.zeros(B, 50, dtype=torch.long),
        "audio": torch.randn(B, 50, 74),
        "vision": torch.randn(B, 50, 35),
        "observed_mask": torch.ones(B, 3, 50, dtype=torch.bool),
        "artificial_missing_mask": torch.zeros(B, 3, 50, dtype=torch.bool),
        # No labels
    }

    out = student(batch)
    assert out["classification_logits"].shape == (B, 3)
    assert out["regression_prediction"].shape == (B,)


# =========================================================================
# Test: Loss functions
# =========================================================================
def test_compute_weighted_mse_loss():
    from q2.cmad_local.loss import compute_weighted_mse_loss

    B, T, D = 4, 5, 96
    stu = torch.randn(B, T, D)
    tea = torch.randn(B, T, D)

    loss_all, bi_kl_part, mse_part = compute_weighted_mse_loss(stu, tea, tau=0.1)

    assert loss_all.ndim == 0  # scalar
    assert torch.isfinite(loss_all)
    assert torch.isfinite(bi_kl_part)
    assert torch.isfinite(mse_part)


def test_regression_loss():
    from q2.cmad_local.loss import regression_loss

    B = 4
    logits_student = torch.randn(B, 1)
    logits_teacher = torch.randn(B, 1)

    loss = regression_loss(logits_student, logits_teacher, temp=2.0)

    assert loss.shape == (B,)
    assert torch.isfinite(loss).all()


def test_combination_importance_shape():
    from q2.cmad_local.loss import combination_importance

    B = 10
    # Synthetic distances
    stu_gt_dis = torch.rand(B)
    tea_gt_dis = torch.rand(B)
    # ps: one-hot over 8 categories (7 combos + clean)
    ps = torch.zeros(B, 8)
    # Assign some samples to each combo
    combos = [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1),
        (0, 0, 0),  # clean
    ]
    for i in range(B):
        ps[i, i % 8] = 1.0

    # combinations tensor matching the 7 canonical combos (no clean)
    combinations = torch.tensor([
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=torch.float32)

    # Mock args object with dataset attribute
    class Args:
        dataset = "mosei"

    args = Args()

    weights = combination_importance(stu_gt_dis, tea_gt_dis, ps, combinations, args)

    # Should return weights for 7 combinations
    assert weights.shape == (7,)
    assert torch.isfinite(weights).all()
    # Clean category weight should be 1.0 constant (not in returned weights)
    # The function returns 7 weights for the 7 affected combos


def test_bi_kl_divergence():
    from q2.cmad_local.loss import bi_kl_divergence

    p = torch.randn(4, 5)
    q = torch.randn(4, 5)

    kl = bi_kl_divergence(p, q, reduction="none")
    assert kl.shape == (4,)
    assert torch.isfinite(kl).all()

    kl_mean = bi_kl_divergence(p, q, reduction="mean")
    assert kl_mean.ndim == 0
    assert torch.isfinite(kl_mean)


def test_compute_similarity():
    from q2.cmad_local.loss import compute_similarity

    x = torch.randn(4, 96)
    y = torch.randn(4, 96)

    sim = compute_similarity(x, y)
    assert sim.shape == (4, 4)
    assert torch.isfinite(sim).all()
    # Diagonal should be 1 when comparing a tensor with itself
    sim_self = compute_similarity(x, x)
    assert torch.allclose(sim_self.diag(), torch.ones(4), atol=1e-6)


# =========================================================================
# Test: Integration with q2.smoke_model.fake_batch
# =========================================================================
def test_cmad_student_with_fake_batch():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.student_model import CmadStudent
    from q2.smoke_model import fake_batch

    config = CmadConfig()
    bert = StubBert()
    student = CmadStudent(config, bert=bert)

    batch = fake_batch(batch_size=3)
    # fake_batch already has artificial_missing_mask

    out = student(batch)

    assert out["classification_logits"].shape == (3, 3)
    assert out["regression_prediction"].shape == (3,)
    assert out["fusion"].shape == (3, 96)
    assert out["ps"].shape == (3, 8)
    assert out["affected_mask"].shape == (3,)
    assert torch.isfinite(out["classification_logits"]).all()
    assert torch.isfinite(out["regression_prediction"]).all()


# =========================================================================
# Test: Teacher + Student together (distillation setup)
# =========================================================================
def test_teacher_student_distillation_forward():
    from q2.cmad_local.config import CmadConfig
    from q2.cmad_local.teacher_model import CmadTeacher
    from q2.cmad_local.student_model import CmadStudent
    from q2.smoke_model import fake_batch

    config = CmadConfig()
    bert = StubBert()
    teacher = CmadTeacher(config, bert=bert)
    student = CmadStudent(config, bert=bert)

    batch = fake_batch(batch_size=2)

    # Teacher forward
    t_out = teacher(
        batch["input_ids"],
        batch["attention_mask"],
        batch["token_type_ids"],
        batch["audio"],
        batch["vision"],
    )

    # Student forward
    s_out = student(batch)

    # Both produce same keys (student has extra ps/affected_mask)
    assert t_out["classification_logits"].shape == s_out["classification_logits"].shape == (2, 3)
    assert t_out["regression_prediction"].shape == s_out["regression_prediction"].shape == (2,)
    assert t_out["fusion"].shape == s_out["fusion"].shape == (2, 96)

    # All finite
    for key in ["classification_logits", "regression_prediction", "fusion"]:
        assert torch.isfinite(t_out[key]).all()
        assert torch.isfinite(s_out[key]).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
