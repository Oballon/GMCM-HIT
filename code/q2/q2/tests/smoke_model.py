"""CPU forward/backward smoke check for both strong baseline and main model."""

from __future__ import annotations

import torch

from q2.model import DummyTextEncoder, MTPPRMF, ModelConfig
from q2.objective import JointObjective


def fake_batch(batch_size: int = 3):
    steps = 50
    content = torch.zeros(batch_size, steps, dtype=torch.bool)
    content[:, 1:12] = True
    original = content[:, None, :].expand(-1, 3, -1).clone()
    keep = torch.ones_like(original)
    keep[:, :, 4:7] = False
    observed = original & keep
    missing = original & ~keep
    ids = torch.randint(104, 1000, (batch_size, steps))
    ids[:, 0] = 101
    ids[:, 12] = 102
    ids[:, 13:] = 0
    attention = torch.zeros(batch_size, steps, dtype=torch.long)
    attention[:, :13] = 1
    damaged_ids = ids.clone()
    damaged_ids[missing[:, 0]] = 100
    audio = torch.randn(batch_size, steps, 74)
    vision = torch.randn(batch_size, steps, 35)
    audio[~content] = 0
    vision[~content] = 0
    damaged_audio, damaged_vision = audio.clone(), vision.clone()
    damaged_audio[missing[:, 1]] = 0
    damaged_vision[missing[:, 2]] = 0
    return {
        "input_ids": damaged_ids,
        "clean_input_ids": ids,
        "attention_mask": attention,
        "token_type_ids": torch.zeros_like(ids),
        "audio": damaged_audio,
        "vision": damaged_vision,
        "clean_audio": audio,
        "clean_vision": vision,
        "content_mask": content,
        "original_observed_mask": original,
        "augmentation_keep_mask": keep,
        "observed_mask": observed,
        "artificial_missing_mask": missing,
        "classification_label": torch.tensor([0, 1, 2]),
        "regression_label": torch.tensor([-1.5, 0.0, 2.0]),
    }


def check(use_local_proxy: bool) -> None:
    torch.manual_seed(7)
    config = ModelConfig(
        d_model=32,
        nhead=4,
        temporal_layers=1,
        global_layers=1,
        latent_tokens=4,
        dropout=0.0,
        use_local_proxy=use_local_proxy,
    )
    encoder = DummyTextEncoder(width=24)
    model = MTPPRMF(encoder, encoder.output_dim, config)
    batch = fake_batch()
    output = model(batch)
    losses = JointObjective()(output, batch)
    losses["loss"].backward()
    assert output["classification_logits"].shape == (3, 3)
    assert output["regression_prediction"].shape == (3,)
    assert torch.isfinite(losses["loss"])
    assert -3.0 <= output["regression_prediction"].min() <= 3.0
    assert -3.0 <= output["regression_prediction"].max() <= 3.0
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    print("passed:", "MTP-P-RMF" if use_local_proxy else "P-RMF-Block", float(losses["loss"]))


if __name__ == "__main__":
    check(use_local_proxy=False)
    check(use_local_proxy=True)
