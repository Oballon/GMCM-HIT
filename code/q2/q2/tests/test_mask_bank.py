"""Tests for the fixed validation mask bank (plan sections 3.3 and 9)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from q2.data import AlignedMultimodalDataset, FeatureNormalizer, content_mask_from_bert
from q2.mask_bank import (
    DEFAULT_BANK_SEED,
    MaskBank,
    build_mask_bank,
    load_mask_bank,
    mask_banks_equal,
    regenerate_mask_bank,
    sampler_for_bank,
    sample_content_and_observed,
    save_mask_bank,
)
from q2.masking import BlockMaskSampler
from q2.metrics import bank_selection_quality
from q2.trainer import Trainer, TrainerConfig


SEQ = 50
CONTENT = 8


class StubSplit:
    """Duck-typed stand-in for one split of an ``AlignedDataBundle``.

    Built directly rather than through ``AlignedDataBundle`` so the tests do
    not depend on the competition PKL being present.
    """

    def __init__(self, n: int = 4, content: int = CONTENT, seq: int = SEQ) -> None:
        self.ids = ["sample_%02d" % index for index in range(n)]
        self.raw_text = ["text %d" % index for index in range(n)]
        bert = np.zeros((n, 3, seq), dtype=np.int64)
        for index in range(n):
            bert[index, 0, 0] = 101
            bert[index, 0, 1 : 1 + content] = 1000 + np.arange(content)
            bert[index, 0, 1 + content] = 102
            bert[index, 1, : content + 2] = 1
        self.text_bert = bert
        rng = np.random.RandomState(1234)
        self.audio = rng.randn(n, seq, 74)
        self.vision = rng.randn(n, seq, 35)
        self.classification_labels = np.zeros(n, dtype=np.int64)
        self.regression_labels = np.zeros(n, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.ids)


def make_normalizer() -> FeatureNormalizer:
    return FeatureNormalizer(np.zeros(74), np.ones(74), np.zeros(35), np.ones(35))


@pytest.fixture
def split() -> StubSplit:
    return StubSplit()


@pytest.fixture
def bank(split: StubSplit) -> MaskBank:
    return build_mask_bank(split, base_seed=DEFAULT_BANK_SEED, repeats=3)


def test_bank_is_deterministic(split: StubSplit) -> None:
    first = build_mask_bank(split, base_seed=3131, repeats=3)
    second = build_mask_bank(split, base_seed=3131, repeats=3)
    assert mask_banks_equal(first, second)


def test_bank_members_differ_from_each_other(bank: MaskBank) -> None:
    identical = all(
        np.array_equal(bank.keep[0], bank.keep[member]) for member in range(1, bank.repeats)
    )
    assert not identical, "each repeat must be a distinct mask draw"


def test_bank_never_touches_padding_or_absent(bank: MaskBank, split: StubSplit) -> None:
    for index in range(len(split)):
        content = content_mask_from_bert(split.text_bert[index])
        for member in range(bank.repeats):
            keep = bank.keep[member, index]
            assert keep[:, ~content].all(), "padding must never be corrupted"


def test_bank_never_eliminates_an_available_modality(bank: MaskBank) -> None:
    artificial_missing = (~bank.keep).sum(axis=-1)
    eligible = bank.eligible[None, :, :]
    assert not np.any((eligible > 0) & (artificial_missing >= eligible))


def test_bank_has_no_avoidable_clean_sample_copy(bank: MaskBank) -> None:
    feasible = (bank.eligible >= 2).any(axis=1)
    assert not np.any(bank.clean_samples() & feasible[None, :])


def test_bank_has_no_trivially_clean_sample(bank: MaskBank) -> None:
    assert not bank.clean_samples().any(), "clean_probability=0.0 must leave no clean member"


def test_bank_realized_missing_rate_matches_manual(bank: MaskBank) -> None:
    rates = bank.realized_missing_rate()
    manual = (~bank.keep).sum(axis=(1, 3)).astype(float) / np.maximum(
        bank.eligible.sum(axis=0), 1
    )
    assert rates.shape == (bank.repeats, 3)
    assert np.allclose(rates, manual)
    assert (rates > 0.0).all()


def test_bank_save_load_roundtrip(bank: MaskBank, tmp_path) -> None:
    path = save_mask_bank(bank, tmp_path / "valid_mask_bank.npz")
    reloaded = load_mask_bank(path)
    assert mask_banks_equal(bank, reloaded)
    assert reloaded.distribution["base_seed"] == bank.base_seed
    assert reloaded.distribution["clean_probability"] == 0.0


def test_bank_regenerates_from_stored_provenance(bank: MaskBank, split: StubSplit) -> None:
    regenerated = regenerate_mask_bank(bank, split)
    assert mask_banks_equal(bank, regenerated)


def test_sampler_for_bank_reproduces_every_member(bank: MaskBank, split: StubSplit) -> None:
    sampler = sampler_for_bank(bank)
    for index in range(len(split)):
        sample_id = str(split.ids[index])
        content, original = sample_content_and_observed(split, index)
        for member in range(bank.repeats):
            keep, _ = sampler.sample_training(sample_id, member, content, original)
            assert np.array_equal(keep, bank.keep[member, index])


def test_mask_bank_rejects_malformed_shapes(bank: MaskBank) -> None:
    with pytest.raises(ValueError):
        MaskBank(
            keep=bank.keep[0],
            sample_ids=bank.sample_ids,
            base_seed=1,
            repeats=bank.repeats,
            distribution={},
            eligible=bank.eligible,
        )
    with pytest.raises(ValueError):
        MaskBank(
            keep=bank.keep,
            sample_ids=bank.sample_ids[:1],
            base_seed=1,
            repeats=bank.repeats,
            distribution={},
            eligible=bank.eligible,
        )
    with pytest.raises(ValueError):
        MaskBank(
            keep=bank.keep,
            sample_ids=bank.sample_ids,
            base_seed=1,
            repeats=bank.repeats,
            distribution={},
            eligible=bank.eligible[:-1],
        )


def test_dataset_uses_the_saved_member_exactly(bank: MaskBank, split: StubSplit) -> None:
    member = 1
    dataset = AlignedMultimodalDataset(
        split, make_normalizer(), keep_bank=bank.keep, bank_index=member
    )
    for index in range(len(split)):
        keep = dataset[index]["augmentation_keep_mask"].numpy()
        assert np.array_equal(keep, bank.keep[member, index])


def test_dataset_bank_corrupts_only_the_artificial_positions(
    bank: MaskBank, split: StubSplit
) -> None:
    dataset = AlignedMultimodalDataset(
        split, make_normalizer(), keep_bank=bank.keep, bank_index=0
    )
    item = dataset[0]
    artificial = ~bank.keep[0, 0]
    assert artificial.any(), "the fixture needs a member that actually corrupts sample 0"
    assert np.all(item["input_ids"].numpy()[artificial[0]] == 100)
    assert np.all(item["audio"].numpy()[artificial[1]] == 0.0)
    assert np.all(item["vision"].numpy()[artificial[2]] == 0.0)
    content = content_mask_from_bert(split.text_bert[0])
    clean_ids = split.text_bert[0][0]
    # CLS/SEP/padding are never rewritten; only content positions can become [UNK].
    assert np.all(content[artificial[0]]), "only content positions may be corrupted"
    assert np.array_equal(item["input_ids"].numpy()[~content], clean_ids[~content])


def test_keep_bank_and_sampler_are_mutually_exclusive(bank: MaskBank, split: StubSplit) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        AlignedMultimodalDataset(
            split, make_normalizer(), sampler=BlockMaskSampler(), keep_bank=bank.keep
        )


def test_keep_bank_index_is_bounds_checked(bank: MaskBank, split: StubSplit) -> None:
    with pytest.raises(IndexError):
        AlignedMultimodalDataset(
            split, make_normalizer(), keep_bank=bank.keep, bank_index=bank.repeats
        )


def test_bank_selection_quality_matches_plan_formula() -> None:
    clean = {"accuracy": 0.6, "macro_f1": 0.5, "mae": 0.6, "pearson": 0.5}
    member_a = dict(clean)
    member_b = {"accuracy": 0.4, "macro_f1": 0.3, "mae": 1.2, "pearson": 0.1}
    # Q = 1/4 [acc + f1 + (1 - mae/6) + (r+1)/2]
    q_clean = 0.25 * (0.6 + 0.5 + (1.0 - 0.1) + 0.75)
    q_a = q_clean
    q_b = 0.25 * (0.4 + 0.3 + (1.0 - 0.2) + 0.55)
    expected = 0.5 * q_clean + 0.5 * ((q_a + q_b) / 2.0)
    assert expected == pytest.approx(0.64375)
    assert bank_selection_quality(clean, [member_a, member_b]) == pytest.approx(expected)


def test_bank_selection_quality_rejects_empty_bank() -> None:
    clean = {"accuracy": 0.6, "macro_f1": 0.5, "mae": 0.6, "pearson": 0.5}
    with pytest.raises(ValueError):
        bank_selection_quality(clean, [])


def test_trainer_config_accepts_bank_mode() -> None:
    assert TrainerConfig().selection_mode == "joint"
    assert TrainerConfig(selection_mode="bank").selection_mode == "bank"


def test_trainer_config_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        TrainerConfig(selection_mode="bankz")


def test_fit_in_bank_mode_requires_bank_loaders(tmp_path) -> None:
    trainer = Trainer(
        torch.nn.Linear(3, 3),
        torch.nn.Linear(3, 3),
        torch.device("cpu"),
        TrainerConfig(selection_mode="bank"),
    )
    with pytest.raises(ValueError, match="bank_valid_loaders"):
        trainer.fit(None, None, None, tmp_path / "best.pt")
