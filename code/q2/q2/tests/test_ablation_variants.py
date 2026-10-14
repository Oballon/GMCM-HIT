"""Plan section 7 ablations must stay distinct and individually checkable.

Each test pins one knob so a later edit cannot quietly make two ablations
identical, which would turn the ablation table into a duplicate row.
"""

from __future__ import annotations

from dataclasses import replace

from q2.model import ModelConfig
from q2.objective import LossConfig
from q2.train_core import VARIANTS


def config_of(variant: str):
    entry = VARIANTS[variant]
    return replace(ModelConfig(), **entry["model"]), replace(LossConfig(), **entry["loss"])


def test_every_plan_ablation_has_a_variant():
    for variant in (
        "prmf_block",
        "no_gate",
        "no_local_loss",
        "same_time_proxy",
        "no_global_proxy",
        "mtp_prmf",
    ):
        assert variant in VARIANTS


def test_full_model_is_the_reference_configuration():
    model, loss = config_of("mtp_prmf")
    assert model.use_local_proxy is True
    assert model.learned_gate is True
    assert model.proxy_same_time_only is False
    assert model.use_global_proxy is True
    assert loss.local_proxy == 0.30
    assert loss.global_proxy == 0.10


def test_a1_drops_only_the_learned_gate():
    model, loss = config_of("no_gate")
    assert model.use_local_proxy is True
    assert model.learned_gate is False
    assert loss.local_proxy == 0.30


def test_a2_keeps_the_proxy_module_and_removes_only_its_loss():
    # The whole point of A2 is to separate the module from its supervision, so
    # ``use_local_proxy`` must stay on while the loss weight goes to zero.
    model, loss = config_of("no_local_loss")
    assert model.use_local_proxy is True
    assert model.learned_gate is True
    assert loss.local_proxy == 0.0
    assert loss.classification == 1.0
    assert loss.regression == 1.0


def test_a3_confines_the_proxy_to_the_same_instant():
    model, _ = config_of("same_time_proxy")
    assert model.proxy_same_time_only is True
    assert model.use_local_proxy is True
    assert model.learned_gate is True


def test_a4_drops_only_the_global_proxy():
    model, _ = config_of("no_global_proxy")
    assert model.use_global_proxy is False
    assert model.use_local_proxy is True


def test_a0_is_p_rmf_block_without_the_local_branch():
    model, loss = config_of("prmf_block")
    assert model.use_local_proxy is False
    assert loss.local_proxy == 0.0


def test_the_ablations_are_pairwise_distinct():
    seen = {}
    for variant in ("mtp_prmf", "no_gate", "no_local_loss", "same_time_proxy", "no_global_proxy"):
        model, loss = config_of(variant)
        settings = (
            model.use_local_proxy,
            model.learned_gate,
            model.proxy_same_time_only,
            model.use_global_proxy,
            loss.local_proxy,
        )
        assert settings not in seen, "%s duplicates %s" % (variant, seen.get(settings))
        seen[settings] = variant
