"""Contracts for the evidence-driven V2 missing-position gate."""

from dataclasses import replace

import torch

from q2.models.mtp_prmf import DummyTextEncoder, ModelConfig, build_model


def test_v2_gate_preserves_observed_and_mixes_missing_positions():
    config = replace(
        ModelConfig(d_model=16, nhead=4, latent_tokens=2, global_layers=1),
        gate_missing_only=True,
    )
    model = build_model("unused", config=config, text_encoder=DummyTextEncoder(width=8))
    model.eval()
    batch_size, steps = 2, 50
    content = torch.zeros(batch_size, steps, dtype=torch.bool)
    content[:, :8] = True
    observed = content[:, None, :].expand(-1, 3, -1).clone()
    observed[:, 1, 3:5] = False
    observed[:, 2, 5:7] = False
    input_ids = torch.randint(103, 200, (batch_size, steps))
    input_ids[:, 8:] = 0
    batch = {
        "input_ids": input_ids,
        "clean_input_ids": input_ids.clone(),
        "attention_mask": content.long(),
        "token_type_ids": torch.zeros_like(input_ids),
        "audio": torch.randn(batch_size, steps, 74),
        "vision": torch.randn(batch_size, steps, 35),
        "clean_audio": torch.randn(batch_size, steps, 74),
        "clean_vision": torch.randn(batch_size, steps, 35),
        "content_mask": content,
        "observed_mask": observed,
        "original_observed_mask": content[:, None, :].expand(-1, 3, -1).clone(),
        "artificial_missing_mask": content[:, None, :].expand(-1, 3, -1) & ~observed,
    }
    with torch.no_grad():
        output = model(batch, compute_clean_targets=False)
    gate = output["gate"]
    assert torch.equal(gate[observed], torch.ones_like(gate[observed]))
    missing = batch["artificial_missing_mask"]
    assert torch.all((gate[missing] > 0.0) & (gate[missing] < 1.0))
    padding = ~content[:, None, :].expand_as(gate)
    assert torch.equal(gate[padding], torch.zeros_like(gate[padding]))
