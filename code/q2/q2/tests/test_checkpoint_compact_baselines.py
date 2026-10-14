"""Checkpoint compactness tests: baseline models must exclude frozen BERT params.

The B1 smoke run produced a 438MB checkpoint because baseline models did not
declare their frozen BERT parameter prefixes. These tests pin the contract.
"""

from __future__ import annotations

import torch
from torch import nn

from q2.baselines import BaselineConfig, ConcatBiGRU, LateFusionAvg, SingleModalityBiGRU
from q2.checkpoint import compact_model_state


class ParamBertStub(nn.Module):
    """Stand-in for BertTextEncoder with real parameters and freeze flag."""

    output_dim = 24
    freeze = True

    def __init__(self) -> None:
        super().__init__()
        self.bert = nn.Sequential(nn.Linear(8, 24), nn.ReLU())

    def forward(self, input_ids, attention_mask, token_type_ids):
        batch, steps = input_ids.shape
        return torch.zeros(batch, steps, 24)


def test_single_modality_text_declares_frozen_prefix():
    model = SingleModalityBiGRU(BaselineConfig(kind="text", d_model=16), kind="text", text_encoder=ParamBertStub())
    state, prefixes = compact_model_state(model)
    assert prefixes == ("text_encoder.text_encoder.bert.",)
    assert not any(name.startswith("text_encoder.text_encoder.bert.") for name in state)
    assert any(name.startswith("gru.") for name in state)


def test_concat_bigru_excludes_frozen_bert_params():
    model = ConcatBiGRU(BaselineConfig(kind="concat", d_model=16), text_encoder=ParamBertStub())
    state, prefixes = compact_model_state(model)
    assert prefixes == ("text_encoder.text_encoder.bert.",)
    assert not any(name.startswith("text_encoder.text_encoder.bert.") for name in state)
    # non-BERT params still present
    assert any(name.startswith("audio_proj.") for name in state)
    assert any(name.startswith("gru.") for name in state)


def test_late_fusion_avg_excludes_frozen_bert_params():
    model = LateFusionAvg(BaselineConfig(kind="late_fusion", d_model=16), text_encoder=ParamBertStub())
    state, prefixes = compact_model_state(model)
    assert prefixes == ("text_enc.text_encoder.text_encoder.bert.",)
    assert not any(name.startswith("text_enc.text_encoder.text_encoder.bert.") for name in state)
    assert any(name.startswith("audio_enc.gru.") for name in state)


def test_audio_only_has_no_frozen_prefixes():
    model = SingleModalityBiGRU(BaselineConfig(kind="audio", d_model=16), kind="audio")
    state, prefixes = compact_model_state(model)
    assert prefixes == ()
    assert any(name.startswith("gru.") for name in state)
