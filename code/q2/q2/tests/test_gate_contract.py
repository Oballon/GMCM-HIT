"""Reliability-gate and global-proxy contracts of ``q2.model``.

Three documents in this repository describe the gate differently, so these
tests pin what the code does *today*: they are the reference the documents get
checked against.  Every expectation below was derived by reading ``q2/model.py``
and then confirmed by running it; none of it comes from a plan, report or
slide.

Contract map (line numbers are ``q2/model.py``):

* ``ReliabilityGate.__init__``   -- first ``nn.Linear`` is ``2 * d_model + 2`` wide.
* ``ReliabilityGate.forward``    -- operand order (features, proxy, observed,
  coverage) and the coverage formula.
* ``ReliabilityGate.forward``    -- return value is ``observed_mask * sigmoid(...)``.
* ``MTPPRMF.forward``            -- padding is zeroed, and the blend happens in
  the temporal-encoded space.
* ``GlobalProxyFusion.forward``  -- modality weights are a softmax of
  ``log(coverage) - half_mean(logvar)``.

All configurations are tiny and CPU-only: these contracts must stay checkable
while the GPU queue is busy.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from q2.model import (
    DummyTextEncoder,
    GlobalProxyFusion,
    MTPPRMF,
    ModelConfig,
    ReliabilityGate,
)
from q2.objective import JointObjective
from q2.smoke_model import fake_batch
from q2.trainer import evaluate

MODALITIES = 3


def small_config(**overrides) -> ModelConfig:
    """A tiny dropout-free configuration so every assertion is exact."""
    values = dict(
        d_model=16,
        nhead=4,
        temporal_layers=1,
        global_layers=1,
        latent_tokens=2,
        dropout=0.0,
    )
    values.update(overrides)
    return ModelConfig(**values)


def build_model(config: ModelConfig) -> MTPPRMF:
    encoder = DummyTextEncoder(width=12)
    return MTPPRMF(encoder, encoder.output_dim, config).eval()


class _CapturedInput:
    """Records the tensor a module is called with (forward pre-hook)."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module
        self.value = None
        self.handle = None

    def __enter__(self) -> "_CapturedInput":
        self.handle = self.module.register_forward_pre_hook(self._record)
        return self

    def __exit__(self, *exception) -> bool:
        self.handle.remove()
        return False

    def _record(self, module, arguments) -> None:
        self.value = arguments[0].detach().clone()


class _CapturedOutput:
    """Records the tensor a module returns (forward hook)."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module
        self.value = None
        self.handle = None

    def __enter__(self) -> "_CapturedOutput":
        self.handle = self.module.register_forward_hook(self._record)
        return self

    def __exit__(self, *exception) -> bool:
        self.handle.remove()
        return False

    def _record(self, module, arguments, output) -> None:
        self.value = output.detach().clone()


def test_gate_first_linear_input_width_is_two_d_model_plus_two():
    """Contract 1: features + proxy + observed + coverage is ``2 * d_model + 2``."""
    for d_model in (16, 8):
        gate = ReliabilityGate(small_config(d_model=d_model))
        first = gate.network[0]
        assert first.in_features == 2 * d_model + 2, (
            "ReliabilityGate's first Linear must take 2 * d_model + 2 inputs"
            " (features, proxy, observed mask, coverage); got %d for d_model=%d"
            % (first.in_features, d_model)
        )
        assert tuple(first.weight.shape) == (d_model, 2 * d_model + 2)

    # Functional form of the same fact: the four operands at their declared
    # widths fit, one column short does not.
    config = small_config()
    gate = ReliabilityGate(config)
    steps, d_model = 4, config.d_model
    features = torch.randn(1, MODALITIES, steps, d_model)
    proxy = torch.randn(1, MODALITIES, steps, d_model)
    observed = torch.zeros(1, MODALITIES, steps, dtype=torch.bool)
    content = torch.ones(1, steps, dtype=torch.bool)
    assert gate(features, proxy, observed, content).shape == (1, MODALITIES, steps, 1)
    with pytest.raises(RuntimeError):
        gate(features[..., :-1], proxy, observed, content)


def test_gate_operands_are_features_proxy_observed_then_coverage():
    """Contract 2: the concatenation order, pinned by the values in each slot.

    Widths alone cannot pin this: the last two operands are both width 1, so a
    reordering *within* that pair is invisible to any shape check.  The values
    the first Linear actually receives are therefore compared slot by slot.
    """
    config = small_config()
    gate = ReliabilityGate(config)
    steps, d_model = 4, config.d_model
    torch.manual_seed(11)
    features = torch.randn(2, MODALITIES, steps, d_model)
    proxy = torch.randn(2, MODALITIES, steps, d_model)
    observed = torch.zeros(2, MODALITIES, steps, dtype=torch.bool)
    observed[:, 0, :2] = True  # 2 of 4 content positions
    observed[:, 1, :1] = True  # 1 of 4
    observed[:, 2, :4] = True  # 4 of 4
    content = torch.ones(2, steps, dtype=torch.bool)

    with _CapturedInput(gate.network[0]) as captured:
        returned = gate(features, proxy, observed, content)

    seen = captured.value
    assert seen.shape == (2, MODALITIES, steps, 2 * d_model + 2)
    assert torch.equal(seen[..., :d_model], features), "slot 0 must be the temporal features"
    assert torch.equal(
        seen[..., d_model : 2 * d_model], proxy
    ), "slot 1 must be the local proxy"
    assert torch.equal(
        seen[..., 2 * d_model : 2 * d_model + 1], observed.unsqueeze(-1).to(features.dtype)
    ), "slot 2 must be the observed mask itself, not the coverage"
    expected_coverage = torch.tensor([0.5, 0.25, 1.0]).view(1, MODALITIES, 1, 1).expand(
        2, MODALITIES, steps, 1
    )
    assert torch.allclose(
        seen[..., 2 * d_model + 1 :], expected_coverage
    ), "slot 3 must be the per-(batch, modality) observed fraction"
    # The last two slots really do carry different values here, so the slot
    # identity above would catch the two being swapped.
    assert not torch.equal(
        seen[..., 2 * d_model : 2 * d_model + 1], seen[..., 2 * d_model + 1 :]
    )
    assert returned.shape == (2, MODALITIES, steps, 1)


def test_gate_return_is_observed_mask_times_a_sigmoid():
    """Contract 3: ``observed * sigmoid(network(...))``, one scalar per level."""
    config = small_config()
    gate = ReliabilityGate(config)
    steps, d_model = 5, config.d_model
    torch.manual_seed(3)
    features = torch.randn(2, MODALITIES, steps, d_model)
    proxy = torch.randn(2, MODALITIES, steps, d_model)
    content = torch.ones(2, steps, dtype=torch.bool)
    none_observed = torch.zeros(2, MODALITIES, steps, dtype=torch.bool)
    all_observed = torch.ones(2, MODALITIES, steps, dtype=torch.bool)

    zeroed = gate(features, proxy, none_observed, content)
    assert torch.equal(
        zeroed, torch.zeros_like(zeroed)
    ), "an all-zero observed mask must return exactly zero everywhere"

    # The zero comes from the multiply, not from a zero sigmoid: the all-observed
    # twin has a strictly positive gate, so the sigmoid factor is alive.
    opened = gate(features, proxy, all_observed, content)
    assert bool((opened > 0.0).all()) and bool(
        (opened < 1.0).all()
    ), "an all-one observed mask must return strictly inside (0, 1)"
    assert float(opened.std()) > 0.0, "the gate must vary with its inputs, not be constant"


def test_gate_is_exactly_zero_on_padding_and_on_unobserved_positions():
    """Contract 4: ``content_mask`` closes the gate at padding positions."""
    model = build_model(small_config())
    batch = fake_batch()
    with torch.no_grad():
        output = model(batch)

    gate = output["gate"]
    observed = batch["observed_mask"]
    content = batch["content_mask"]
    assert gate.shape == observed.shape

    padding = ~content[:, None, :].expand_as(gate)
    assert bool((gate[padding] == 0.0).all()), "padding positions must carry gate 0"
    live = observed & content
    assert bool((gate[live] > 0.0).all()), "observed content positions must open the gate"
    assert bool((gate[content[:, None, :] & ~observed] == 0.0).all()), (
        "a content position that is not observed must be closed: the gate result"
        " is multiplied by the observed mask"
    )
    assert bool(live.any()), "the fixture must contain an observed content position"

    # On a well-formed batch every observed position is also a content position,
    # so the zeros above follow from the observed multiply alone and cannot tell
    # whether ``gate = gate * content`` (q2/model.py:336) is still there.  An
    # out-of-contract batch that observes padding positions does tell: only the
    # content multiply keeps those positions closed.
    hostile = dict(batch)
    hostile["observed_mask"] = observed | (~content)[:, None, :]
    with torch.no_grad():
        hostile_gate = model(hostile)["gate"]
    assert bool((hostile_gate[padding] == 0.0).all()), (
        "a padding position must stay closed even when the observed mask wrongly"
        " marks it observed: the content multiply is load-bearing, not decorative"
    )


def test_gate_coverage_is_the_observed_fraction_of_content_positions():
    """Contract 5: coverage is per (batch, modality), broadcast over time."""
    config = small_config()
    gate = ReliabilityGate(config)
    batch_size, steps, d_model = 2, 8, config.d_model
    content = torch.zeros(batch_size, steps, dtype=torch.bool)
    content[0, :6] = True
    content[1, :2] = True
    observed = torch.zeros(batch_size, MODALITIES, steps, dtype=torch.bool)
    observed[0, 0, :3] = True  # 3 of 6
    observed[0, 2, :6] = True  # 6 of 6
    observed[1, 0, :1] = True  # 1 of 2
    observed[1, 1, :2] = True  # 2 of 2
    torch.manual_seed(5)
    features = torch.randn(batch_size, MODALITIES, steps, d_model)
    proxy = torch.randn(batch_size, MODALITIES, steps, d_model)

    with _CapturedInput(gate.network[0]) as captured:
        gate(features, proxy, observed, content)
    column = captured.value[..., 2 * d_model + 1]
    expected = torch.tensor(
        [[3.0 / 6.0, 0.0 / 6.0, 6.0 / 6.0], [1.0 / 2.0, 2.0 / 2.0, 0.0 / 2.0]]
    )
    assert torch.allclose(
        column[:, :, 0], expected
    ), "coverage must be observed.sum(-1) / content.sum(-1) per (batch, modality)"
    assert torch.equal(column, column[:, :, :1].expand_as(column)), (
        "coverage must be a single scalar per (batch, modality), repeated over time"
    )

    # Behavioural twin: the denominator is the content count, so the same
    # features, proxy and observed mask with different content moves the gate.
    other_content = torch.zeros(batch_size, steps, dtype=torch.bool)
    other_content[:, :3] = True
    with torch.no_grad():
        first = gate(features, proxy, observed, content)
        second = gate(features, proxy, observed, other_content)
    assert not torch.allclose(
        first, second
    ), "coverage must depend on the content mask, not only on the observed mask"


def test_gate_coverage_floors_the_denominator_instead_of_clamping_at_one():
    """Contract 5 (edge case): the *denominator* is floored at 1, not coverage.

    ``q2/model.py:144`` clamps ``content.sum(-1)`` up to 1, so coverage is
    ``observed.sum / max(content.sum, 1)``.  For the real masks (observed is a
    subset of content) that is the same as "clamped at 1", but the two readings
    diverge when observed is not a subset of content -- documented here so a
    later edit cannot silently pick the other one.
    """
    config = small_config()
    gate = ReliabilityGate(config)
    steps, d_model = 4, config.d_model
    torch.manual_seed(7)
    features = torch.randn(1, 1, steps, d_model)
    observed = torch.zeros(1, 1, steps, dtype=torch.bool)
    observed[0, 0, :3] = True
    content = torch.zeros(1, steps, dtype=torch.bool)
    content[0, :2] = True

    with _CapturedInput(gate.network[0]) as captured:
        gate(features, features, observed, content)
    assert float(captured.value[0, 0, 0, 2 * d_model + 1]) == pytest.approx(1.5), (
        "3 observed over 2 content positions must give 3 / max(2, 1) = 1.5;"
        " an upper clamp on coverage would give 1.0"
    )

    empty_content = torch.zeros(1, steps, dtype=torch.bool)
    with _CapturedInput(gate.network[0]) as captured:
        gate(features, features, torch.zeros(1, 1, steps, dtype=torch.bool), empty_content)
    assert float(captured.value[0, 0, 0, 2 * d_model + 1]) == 0.0, (
        "an empty content slot must divide by the floor and give 0.0, not NaN"
    )


def test_global_proxy_modality_weights_are_a_softmax_that_grows_with_coverage():
    """Contract 6: weights sum to 1 over the modality axis and follow coverage."""
    config = small_config()
    fusion = GlobalProxyFusion(config).eval()
    steps, d_model = 6, config.d_model
    torch.manual_seed(13)
    features = torch.randn(2, MODALITIES, steps, d_model)
    content = torch.zeros(2, steps, dtype=torch.bool)
    content[:, :4] = True
    observed = torch.zeros(2, MODALITIES, steps, dtype=torch.bool)
    observed[:, :, :2] = True  # every modality observes 2 of the 4 content steps

    weights = fusion(features, content, observed)["modality_weights"]
    assert weights.shape == (2, MODALITIES)
    assert torch.allclose(
        weights.sum(dim=1), torch.ones(2)
    ), "modality weights must normalise over the modality axis"

    wider = observed.clone()
    wider[:, 1, :4] = True  # modality 1 now observes all 4 content steps
    boosted = fusion(features, content, wider)["modality_weights"]
    # ``features`` and ``content`` are unchanged between the two calls, so the
    # pooled latents, mu and logvar are identical: only the coverage term moves.
    assert bool((boosted[:, 1] > weights[:, 1]).all()), (
        "a larger observed coverage must strictly raise that modality's weight"
    )
    assert bool((boosted[:, [0, 2]] < weights[:, [0, 2]]).all()), (
        "the other modalities must lose weight to it"
    )


def test_global_proxy_weights_subtract_half_the_mean_log_variance():
    """Contract 6: the logits are ``log(coverage) - 0.5 * mean(logvar)``."""
    config = small_config()
    fusion = GlobalProxyFusion(config).eval()
    steps, d_model = 6, config.d_model
    torch.manual_seed(17)
    features = torch.randn(2, MODALITIES, steps, d_model)
    content = torch.zeros(2, steps, dtype=torch.bool)
    content[:, :4] = True
    observed = torch.zeros(2, MODALITIES, steps, dtype=torch.bool)
    observed[:, :, :2] = True

    # Make uncertainty a known per-modality constant instead of a function of
    # the latents, so the penalty term can be written down.
    constants = (1.0, 2.0, 3.0)
    for modality, constant in enumerate(constants):
        head = torch.nn.Linear(d_model, d_model)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.fill_(constant)
        fusion.logvar[modality] = head

    weights = fusion(features, content, observed)["modality_weights"]
    fraction = observed.float().sum(-1) / content.float().sum(-1, keepdim=True).clamp_min(1.0)
    logits = torch.log(fraction.clamp_min(1e-6)) - 0.5 * torch.tensor(constants)
    assert torch.allclose(weights, torch.softmax(logits, dim=1), atol=1e-6), (
        "weights must be softmax(log(coverage) - 0.5 * mean(logvar))"
    )
    # Sign and half-weight are both load-bearing: adding the penalty instead
    # gives different weights, as does using it at full weight.
    assert not torch.allclose(
        weights, torch.softmax(torch.log(fraction.clamp_min(1e-6)) + 0.5 * torch.tensor(constants), dim=1), atol=1e-6
    )


def test_forward_blends_gate_and_proxy_in_the_temporal_encoded_space(monkeypatch):
    """Contract 7: ``repaired == (gate * damaged + (1 - gate) * proxy) * content``.

    ``damaged`` is ``_encode(..., clean=False)``.  The intermediate tensors are
    captured where they are produced, so the identity is asserted exactly on the
    values the model actually used rather than on a reconstruction of them.
    """
    config = small_config()
    model = build_model(config)
    batch = fake_batch()
    captured = {}

    encode = model._encode

    def recording_encode(batch_arg, clean=False):
        encoded = encode(batch_arg, clean=clean)
        if not clean:
            captured["damaged"] = encoded.detach().clone()
        return encoded

    class RecordingFusion(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, features, content_mask, observed_mask):
            captured["repaired"] = features.detach().clone()
            return self.inner(features, content_mask, observed_mask)

    monkeypatch.setattr(model, "_encode", recording_encode)
    monkeypatch.setattr(model, "global_fusion", RecordingFusion(model.global_fusion))

    with _CapturedOutput(model.gate) as gate_output:
        with _CapturedOutput(model.local_proxy) as proxy_output:
            with torch.no_grad():
                output = model(batch)

    damaged = captured["damaged"]
    assert gate_output.value is not None, (
        "the learned gate must be active (ModelConfig.learned_gate) for this contract"
    )
    assert proxy_output.value is not None, (
        "the local proxy branch must be active (ModelConfig.use_local_proxy) for this contract"
    )
    gate = gate_output.value
    proxy = proxy_output.value
    content = batch["content_mask"][:, None, :, None].to(damaged.dtype)
    assert torch.equal(
        captured["repaired"], (gate * damaged + (1.0 - gate) * proxy) * content
    ), "the global branch must receive the blended, content-masked temporal encoding"

    assert torch.equal(output["gate"], (gate * content).squeeze(-1))
    assert torch.equal(output["local_proxy"], proxy * content)

    # The same expression, built the way a reader would from the returned gate
    # and local_proxy plus a fresh _encode call, must agree as well.
    with torch.no_grad():
        recomputed = encode(batch, clean=False)
    assert torch.allclose(recomputed, damaged, atol=1e-6), (
        "_encode is deterministic in eval mode, so it can be recomputed for the check"
    )
    returned_gate = output["gate"].unsqueeze(-1)
    rebuilt = (returned_gate * recomputed + (1.0 - returned_gate) * output["local_proxy"]) * content
    assert torch.allclose(rebuilt, captured["repaired"], atol=1e-6)

    # The blend must be a genuine mix: a gate that is 0 or 1 everywhere would
    # make one branch dead and the identity above trivial.
    live = (batch["observed_mask"] & batch["content_mask"][:, None, :]).unsqueeze(-1)
    assert bool((gate[live.expand_as(gate)] > 0.0).all())
    assert bool((gate[live.expand_as(gate)] < 1.0).all())


def test_gate_reaches_the_objective_but_not_the_local_proxy_loss(monkeypatch):
    """Contract 7 downstream: what the objective does and does not supervise.

    ``JointObjective`` reads ``local_proxy``, which is the proxy *before* the
    blend, so the auxiliary term is blind to the gate; the gate is only visible
    through ``repaired`` -> the global branch -> the task heads.
    """
    model = build_model(small_config())
    objective = JointObjective()
    batch = fake_batch()

    with torch.no_grad():
        reference = objective(model(batch, compute_clean_targets=True), batch)

    class ConstantGate(torch.nn.Module):
        def __init__(self, value: float) -> None:
            super().__init__()
            self.value = value

        def forward(self, features, proxy, observed_mask, content_mask):
            return torch.full(
                features.shape[:-1] + (1,), self.value, dtype=features.dtype
            )

    monkeypatch.setattr(model, "gate", ConstantGate(1.0))
    with torch.no_grad():
        closed = objective(model(batch, compute_clean_targets=True), batch)

    assert torch.isfinite(reference["loss"])
    assert not torch.isclose(reference["loss"], closed["loss"]), (
        "the gate output must reach the objective through the repaired encoding"
    )
    assert torch.allclose(reference["local_proxy_loss"], closed["local_proxy_loss"]), (
        "the local proxy loss is computed on the pre-blend proxy, so it must not"
        " move when the gate is replaced"
    )


def test_trainer_evaluation_path_is_deterministic_with_the_gate_active():
    """The gate's own dropout must sit out under ``q2.trainer.evaluate``.

    ``evaluate`` is what checkpoint selection reads, and the gate contains a
    ``Dropout`` when ``ModelConfig.dropout`` is non-zero.
    """
    model = build_model(small_config(dropout=0.2))
    model.train()
    loader = [fake_batch()]
    device = torch.device("cpu")

    first = evaluate(model, loader, device)
    second = evaluate(model, loader, device)

    assert first, "evaluate must return metrics"
    assert all(np.isfinite(value) for value in first.values())
    assert first == second, "evaluation metrics must be reproducible while the gate is active"
