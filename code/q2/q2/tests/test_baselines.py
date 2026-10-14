"""Tests for baseline models (B0/B1/B2/B3)."""

from __future__ import annotations

import torch
from torch import Tensor

from q2.model import DummyTextEncoder
from q2.objective import JointObjective
from q2.smoke_model import fake_batch


def test_masked_mean_pooler():
    """Test MaskedMeanPooler with various mask patterns."""
    from q2.baselines import MaskedMeanPooler

    pooler = MaskedMeanPooler()
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])  # (2, 2, 2)
    mask = torch.tensor([[True, False], [False, False]])  # (2, 2)
    out = pooler(x, mask)
    expected = torch.tensor([[1.0, 2.0], [0.0, 0.0]])
    assert torch.allclose(out, expected), f"Expected {expected}, got {out}"


def test_baseline_config():
    """Test BaselineConfig dataclass."""
    from q2.baselines import BaselineConfig

    config = BaselineConfig(kind="text", d_model=64, dropout=0.2, freeze_bert=True, text_width=768)
    assert config.kind == "text"
    assert config.d_model == 64
    assert config.dropout == 0.2
    assert config.freeze_bert is True
    assert config.text_width == 768

    # Test asdict serialization
    from dataclasses import asdict
    d = asdict(config)
    assert d["kind"] == "text"
    assert d["d_model"] == 64


def test_build_baseline_model_requires_text_encoder():
    """Test that build_baseline_model raises ValueError when text_encoder is needed but not provided."""
    from q2.baselines import BaselineConfig, build_baseline_model

    config = BaselineConfig(kind="text")
    try:
        build_baseline_model(config, text_encoder=None)
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "text_encoder" in str(e).lower()

    config = BaselineConfig(kind="concat")
    try:
        build_baseline_model(config, text_encoder=None)
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "text_encoder" in str(e).lower()

    config = BaselineConfig(kind="late_fusion")
    try:
        build_baseline_model(config, text_encoder=None)
        assert False, "Expected ValueError"
    except ValueError as e:
        assert "text_encoder" in str(e).lower()

    # audio and vision should not require text_encoder
    config = BaselineConfig(kind="audio")
    model = build_baseline_model(config, text_encoder=None)
    assert model is not None

    config = BaselineConfig(kind="vision")
    model = build_baseline_model(config, text_encoder=None)
    assert model is not None


def _run_model_check(kind: str, text_encoder=None):
    """Helper to run forward/backward check for a given kind."""
    from q2.baselines import BaselineConfig, build_baseline_model

    config = BaselineConfig(kind=kind, d_model=32, dropout=0.0)
    model = build_baseline_model(config, text_encoder=text_encoder)
    assert hasattr(model, "config")
    assert hasattr(model, "model_type")
    assert model.model_type == "baseline"

    batch = fake_batch()
    output = model(batch)
    assert output["classification_logits"].shape == (3, 3)
    assert output["regression_prediction"].shape == (3,)
    assert torch.isfinite(output["regression_prediction"]).all()
    assert (output["regression_prediction"] >= -3.0).all()
    assert (output["regression_prediction"] <= 3.0).all()

    losses = JointObjective()(output, batch)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    return model, output, batch


def test_single_modality_text():
    """Test SingleModalityBiGRU with kind=text."""
    encoder = DummyTextEncoder(width=24)
    model, output, _ = _run_model_check("text", text_encoder=encoder)
    from q2.baselines import SingleModalityBiGRU
    assert isinstance(model, SingleModalityBiGRU)


def test_single_modality_audio():
    """Test SingleModalityBiGRU with kind=audio."""
    model, output, _ = _run_model_check("audio", text_encoder=None)
    from q2.baselines import SingleModalityBiGRU
    assert isinstance(model, SingleModalityBiGRU)


def test_single_modality_vision():
    """Test SingleModalityBiGRU with kind=vision."""
    model, output, _ = _run_model_check("vision", text_encoder=None)
    from q2.baselines import SingleModalityBiGRU
    assert isinstance(model, SingleModalityBiGRU)


def test_concat_bigru():
    """Test ConcatBiGRU."""
    encoder = DummyTextEncoder(width=24)
    model, output, _ = _run_model_check("concat", text_encoder=encoder)
    from q2.baselines import ConcatBiGRU
    assert isinstance(model, ConcatBiGRU)

    # Also test with clean_text_features present (should be ignored)
    batch = fake_batch()
    batch["clean_text_features"] = torch.randn(3, 50, 24)
    output2 = model(batch)
    assert output2["classification_logits"].shape == (3, 3)
    assert output2["regression_prediction"].shape == (3,)


def test_late_fusion_avg():
    """Test LateFusionAvg."""
    encoder = DummyTextEncoder(width=24)
    model, output, batch = _run_model_check("late_fusion", text_encoder=encoder)
    from q2.baselines import LateFusionAvg
    assert isinstance(model, LateFusionAvg)

    # Verify late fusion arithmetic mean of logits and regression
    text_logits = model.text_enc(batch)["classification_logits"]
    audio_logits = model.audio_enc(batch)["classification_logits"]
    vision_logits = model.vision_enc(batch)["classification_logits"]
    expected_logits = (text_logits + audio_logits + vision_logits) / 3.0
    assert torch.allclose(output["classification_logits"], expected_logits, atol=1e-5)

    text_reg = model.text_enc(batch)["regression_prediction"]
    audio_reg = model.audio_enc(batch)["regression_prediction"]
    vision_reg = model.vision_enc(batch)["regression_prediction"]
    expected_reg = (text_reg + audio_reg + vision_reg) / 3.0
    assert torch.allclose(output["regression_prediction"], expected_reg, atol=1e-5)


def test_all_kinds_forward_backward():
    """Comprehensive test for all baseline kinds."""
    encoder = DummyTextEncoder(width=24)
    for kind in ["text", "audio", "vision", "concat", "late_fusion"]:
        _run_model_check(kind, text_encoder=encoder if kind in ("text", "concat", "late_fusion") else None)


if __name__ == "__main__":
    # Run tests manually for quick verification
    test_masked_mean_pooler()
    print("test_masked_mean_pooler passed")
    test_baseline_config()
    print("test_baseline_config passed")
    test_build_baseline_model_requires_text_encoder()
    print("test_build_baseline_model_requires_text_encoder passed")
    test_single_modality_text()
    print("test_single_modality_text passed")
    test_single_modality_audio()
    print("test_single_modality_audio passed")
    test_single_modality_vision()
    print("test_single_modality_vision passed")
    test_concat_bigru()
    print("test_concat_bigru passed")
    test_late_fusion_avg()
    print("test_late_fusion_avg passed")
    test_all_kinds_forward_backward()
    print("test_all_kinds_forward_backward passed")
    print("All tests passed!")