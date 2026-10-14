"""Tests for IIDMaskConfig and IIDMaskSampler.

IID masking follows the P-RMF convention: each of the three modalities draws
its own missing rate, then each content position within that modality is
erased independently. This differs from BlockMaskSampler, which selects a
shared modality subset and contiguous blocks.
"""

from __future__ import annotations

import numpy as np
import pytest

from q2.masking import BlockMaskSampler, IIDMaskConfig, IIDMaskSampler, MaskScenario
from q2.train_core import build_mask_samplers


def make_sample(steps: int = 50):
    """Build a realistic (content_mask, original_observed) pair.

    ``original_observed`` is always a subset of ``content_mask``, mirroring
    ``data.original_observed_mask`` (text/audio/vision observability is masked
    by content, excluding CLS/SEP/pad and native-absent frames).
    """
    content_mask = np.ones(steps, dtype=bool)
    content_mask[:4] = False  # CLS / SEP / pad region
    original_observed = np.tile(content_mask, (3, 1)).copy()
    original_observed[1, 10:15] = False  # native-absent audio
    original_observed[2, 20:22] = False  # native-absent vision
    return content_mask, original_observed


def test_training_is_deterministic():
    content, observed = make_sample()
    sampler = IIDMaskSampler(IIDMaskConfig())
    keep1, meta1 = sampler.sample_training("s1", 0, content, observed)
    keep2, meta2 = sampler.sample_training("s1", 0, content, observed)
    assert np.array_equal(keep1, keep2)
    assert meta1 == meta2


def test_scenario_is_deterministic_per_repeat():
    content, observed = make_sample()
    sampler = IIDMaskSampler(IIDMaskConfig(fixed_rate=0.3))
    scenario = MaskScenario("sc", ("text", "audio", "vision"), 0.3)
    keep1, _ = sampler.sample_scenario("s2", content, observed, scenario, repeat=1)
    keep2, _ = sampler.sample_scenario("s2", content, observed, scenario, repeat=1)
    assert np.array_equal(keep1, keep2)


def test_keep_never_erases_absent_or_padding():
    content, observed = make_sample()
    sampler = IIDMaskSampler(IIDMaskConfig())
    keep, _ = sampler.sample_training("s3", 0, content, observed)
    # Native-absent positions (including padding) are never erased.
    assert keep[~observed].all()
    # Positions outside the content mask are always kept.
    assert keep[:, ~content].all()


def test_keep_shape_and_metadata():
    content, observed = make_sample(50)
    sampler = IIDMaskSampler(IIDMaskConfig())
    keep, meta = sampler.sample_training("s4", 0, content, observed)
    assert keep.shape == (3, 50)
    assert "realized_missing_rate" in meta
    assert len(meta["realized_missing_rate"]) == 3


def test_zero_probability_erases_nothing():
    content, observed = make_sample()
    sampler = IIDMaskSampler(IIDMaskConfig(zero_probability=1.0))
    keep, _ = sampler.sample_training("s5", 0, content, observed)
    assert keep.all()
    assert (observed & ~keep).sum() == 0


def test_fixed_rate_zero_erases_nothing():
    content, observed = make_sample()
    sampler = IIDMaskSampler(IIDMaskConfig(fixed_rate=0.0))
    scenario = MaskScenario("zero", ("text", "audio", "vision"), 0.0)
    keep, _ = sampler.sample_scenario("s6", content, observed, scenario)
    assert keep.all()


def test_fixed_rate_high_erases_most_candidates():
    content, observed = make_sample()
    sampler = IIDMaskSampler(IIDMaskConfig(fixed_rate=0.999))
    scenario = MaskScenario("high", ("text", "audio", "vision"), 0.999)
    keep, _ = sampler.sample_scenario("s7", content, observed, scenario)
    candidates = content & observed
    erased = candidates & ~keep
    assert erased.sum() / candidates.sum() > 0.9


def test_equal_rates_realize_about_thirty_percent():
    content, observed = make_sample(500)
    sampler = IIDMaskSampler(IIDMaskConfig(zero_probability=0.0, rate_low=0.3, rate_high=0.3))
    keep, meta = sampler.sample_training("s8", 0, content, observed)
    candidates = content & observed
    erased = candidates & ~keep
    rate = erased.sum() / candidates.sum()
    assert 0.2 <= rate <= 0.4
    assert abs(meta["requested_rate"] - 0.3) < 1e-9


def test_sample_scenario_requires_fixed_rate():
    content, observed = make_sample()
    sampler = IIDMaskSampler(IIDMaskConfig())
    scenario = MaskScenario("no_rate", ("text", "audio", "vision"), 0.3)
    with pytest.raises(ValueError):
        sampler.sample_scenario("s9", content, observed, scenario)


def test_config_validation():
    with pytest.raises(ValueError):
        IIDMaskConfig(zero_probability=1.5)
    with pytest.raises(ValueError):
        IIDMaskConfig(rate_low=0.9, rate_high=0.1)
    with pytest.raises(ValueError):
        IIDMaskConfig(fixed_rate=1.0)


def test_exports_from_package():
    import q2

    assert q2.IIDMaskConfig is IIDMaskConfig
    assert q2.IIDMaskSampler is IIDMaskSampler


def test_prmf_iid_trains_with_iid_but_uses_shared_block_validation():
    iid_train, iid_valid = build_mask_samplers("prmf_iid", seed=1111)
    _, block_valid = build_mask_samplers("prmf_block", seed=1111)

    assert isinstance(iid_train, IIDMaskSampler)
    assert isinstance(iid_valid, BlockMaskSampler)
    assert iid_valid.config == block_valid.config
    assert iid_valid.config.base_seed == 9191
    assert iid_valid.config.clean_probability == 0.0

    content, observed = make_sample()
    iid_keep, iid_meta = iid_valid.sample_training("same-sample", 0, content, observed)
    block_keep, block_meta = block_valid.sample_training("same-sample", 0, content, observed)
    assert np.array_equal(iid_keep, block_keep)
    assert iid_meta == block_meta
