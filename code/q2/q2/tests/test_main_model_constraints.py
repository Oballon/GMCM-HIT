"""Hard constraints specific to Question 2 local continuous missingness."""

from __future__ import annotations

import numpy as np
import torch

from q2.masking import BlockMaskConfig, BlockMaskSampler, MaskScenario
from q2.model import DummyTextEncoder, MTPPRMF, ModelConfig
from q2.smoke_model import fake_batch


def test_block_mask_retains_one_native_observation_per_affected_modality():
    content = np.zeros(50, dtype=bool)
    content[1:21] = True
    original = np.zeros((3, 50), dtype=bool)
    original[0, 1:21] = True
    original[1, [5, 6]] = True
    original[2, [10, 11, 12]] = True
    sampler = BlockMaskSampler(BlockMaskConfig(base_seed=17, clean_probability=0.0))
    scenario = MaskScenario(
        "strict_local",
        ("text", "audio", "vision"),
        rate=0.50,
        segments=1,
        synchronous=True,
    )

    for repeat in range(50):
        keep, _ = sampler.sample_scenario(
            "sparse-native", content, original, scenario, repeat=repeat
        )
        artificial = original & ~keep
        retained = original & keep
        for modality in range(3):
            if artificial[modality].any():
                assert retained[modality].any()


def test_balanced_nonclean_draw_masks_something_when_feasible():
    content = np.zeros(50, dtype=bool)
    content[1:21] = True
    original = np.zeros((3, 50), dtype=bool)
    original[0, 1:21] = True
    original[1, [5, 6]] = True
    original[2, [10, 11, 12]] = True
    sampler = BlockMaskSampler(BlockMaskConfig(base_seed=31, clean_probability=0.0))
    for epoch in range(50):
        keep, _ = sampler.sample_training("sparse-native", epoch, content, original)
        assert (original & ~keep).any()
        affected = (original & ~keep).any(axis=1)
        retained = (original & keep).any(axis=1)
        assert np.all(retained[affected])


def test_mtp_prmf_zeros_padding_in_proxy_gate_and_temporal_target():
    config = ModelConfig(
        d_model=16,
        nhead=4,
        temporal_layers=1,
        global_layers=1,
        latent_tokens=2,
        dropout=0.0,
    )
    encoder = DummyTextEncoder(width=12)
    model = MTPPRMF(encoder, encoder.output_dim, config).eval()
    batch = fake_batch()
    with torch.no_grad():
        output = model(batch, compute_clean_targets=True)

    padding = ~batch["content_mask"][:, None, :]
    assert torch.all(output["gate"][padding.expand_as(output["gate"])] == 0)
    proxy_padding = padding.unsqueeze(-1).expand_as(output["local_proxy"])
    target_padding = padding.unsqueeze(-1).expand_as(output["clean_temporal_target"])
    assert torch.all(output["local_proxy"][proxy_padding] == 0)
    assert torch.all(output["clean_temporal_target"][target_padding] == 0)
