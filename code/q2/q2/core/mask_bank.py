"""Pre-generated, on-disk validation mask bank (plan section 3.3 and 9).

The locked plan requires two things this module supplies:

* ``section 3.3`` a *fixed* Controlled Mask Bank, and
* ``section 9``  a validation mixed mask bank that is **pre-generated and saved**,
  over which ``Q_select`` is averaged::

      Q_select = 0.5 * Q(D_clean) + 0.5 * mean_{s in S_fixed} Q(D_s)

Before this module the masked validation side was a single deterministic
in-memory mask (``BlockMaskSampler(base_seed=9191, clean_probability=0.0)``,
regenerated each epoch because ``Trainer.evaluate`` never advances the dataset
epoch).  The mean over the bank therefore degenerated to one draw, and nothing
was persisted to disk.

A bank member is a boolean keep mask with the same shape as
``original_observed_mask``, i.e. ``(3, T)`` per sample.  Every member is drawn
from the Balanced Mixed training distribution with ``clean_probability=0.0`` so
no member is trivially clean; the clean term of ``Q_select`` is supplied
separately by the caller.

The bank is fully described by its provenance (seed, repeat count and the
sampler distribution), so it can be regenerated bit-for-bit from the saved
metadata.  ``save_mask_bank`` stores both the realised masks and that metadata.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np

from .data import content_mask_from_bert, original_observed_mask
from .masking import MODALITIES, BlockMaskConfig, BlockMaskSampler


#: Deliberately distinct from the training mask seed and from the legacy
#: single-mask validation seed 9191, so a bank evaluation cannot silently
#: reproduce a number that was already recorded under the old criterion.
DEFAULT_BANK_SEED = 3131
DEFAULT_REPEATS = 5

BANK_SCENARIO = "mask_bank"


@dataclass(frozen=True, eq=False)
class MaskBank:
    """A fixed set of corrupted copies of one split.

    ``keep`` has shape ``(repeats, N, 3, T)`` and holds ``True`` where the
    original value is retained.  Padding and natively absent positions are
    always ``True`` (never artificially corrupted).

    ``eligible`` has shape ``(N, 3)`` and counts, per sample and modality, the
    content positions that were originally observed.  It is the denominator of
    the plan's missing rate ``rho_m``.

    ``eq`` is disabled because the fields are arrays: the generated ``__eq__``
    would return an array and the generated ``__hash__`` would raise.  Compare
    banks with :func:`mask_banks_equal` instead.
    """

    keep: np.ndarray
    sample_ids: Tuple[str, ...]
    base_seed: int
    repeats: int
    distribution: Mapping[str, object]
    eligible: np.ndarray

    def __post_init__(self) -> None:
        keep = np.asarray(self.keep, dtype=bool)
        object.__setattr__(self, "keep", keep)
        eligible = np.asarray(self.eligible, dtype=np.int64)
        object.__setattr__(self, "eligible", eligible)
        if keep.ndim != 4 or keep.shape[2] != len(MODALITIES):
            raise ValueError("keep must have shape (repeats, N, 3, T)")
        if keep.shape[0] != int(self.repeats):
            raise ValueError(
                "keep.shape[0]=%d does not match repeats=%d" % (keep.shape[0], self.repeats)
            )
        if keep.shape[1] != len(self.sample_ids):
            raise ValueError(
                "keep.shape[1]=%d does not match %d sample ids"
                % (keep.shape[1], len(self.sample_ids))
            )
        if eligible.shape != (keep.shape[1], len(MODALITIES)):
            raise ValueError("eligible must have shape (N, 3)")

    @property
    def n_samples(self) -> int:
        return len(self.sample_ids)

    def member(self, index: int) -> np.ndarray:
        """Return bank member ``index`` as an ``(N, 3, T)`` boolean array."""

        if not 0 <= index < self.repeats:
            raise IndexError("bank member %d out of range (%d members)" % (index, self.repeats))
        return self.keep[index]

    def realized_missing_rate(self) -> np.ndarray:
        """Aggregate artificial missing rate, shape ``(repeats, 3)``.

        Sums artificially masked positions over the split and divides by the
        number of eligible positions, which is how the plan defines ``rho_m``.
        Because the bank always keeps padding and natively absent positions,
        ``~keep`` is exactly the artificial missing set.
        """

        missing = (~self.keep).sum(axis=(1, 3)).astype(float)
        denominator = np.maximum(self.eligible.sum(axis=0).astype(float), 1.0)
        return missing / denominator

    def clean_samples(self) -> np.ndarray:
        """Boolean ``(repeats, N)`` marking members left entirely uncorrupted."""

        return self.keep.all(axis=(2, 3))

    def avoidable_clean_copies(self) -> np.ndarray:
        """Boolean ``(repeats, N)`` marking members that should not be clean.

        A sample is *feasible* when at least one modality holds two or more
        observed content positions: that is what it takes to lay down a local
        interval and still retain an observation.  Any clean copy among the
        feasible samples is a generator bug -- the draw was requested non-clean
        and did produce no corruption.  Clean copies among the remaining,
        infeasible samples are unavoidable and allowed by the competition rules,
        which require that no sample be emptied entirely.
        """

        clean = self.clean_samples()
        feasible = (self.eligible >= 2).any(axis=1)
        return clean & feasible[None, :]


def mask_banks_equal(left: MaskBank, right: MaskBank) -> bool:
    return (
        np.array_equal(left.keep, right.keep)
        and np.array_equal(left.eligible, right.eligible)
        and tuple(left.sample_ids) == tuple(right.sample_ids)
        and int(left.base_seed) == int(right.base_seed)
        and int(left.repeats) == int(right.repeats)
        and dict(left.distribution) == dict(right.distribution)
    )


def bank_distribution(base_seed: int, repeats: int) -> Dict[str, object]:
    """Provenance of the bank: enough to regenerate it bit-for-bit."""

    config = BlockMaskConfig(base_seed=int(base_seed), clean_probability=0.0)
    return {
        "sampler": "BlockMaskSampler.sample_training",
        "call": "sample_training(sample_id, epoch=repeat, content_mask, original_observed)",
        "base_seed": int(base_seed),
        "repeats": int(repeats),
        "member_epochs": list(range(int(repeats))),
        "clean_probability": float(config.clean_probability),
        "rate_choices": [float(rate) for rate in config.rate_choices],
        "segment_choices": [int(k) for k in config.segment_choices],
        "synchronous_probability": float(config.synchronous_probability),
        "retains_at_least_one_observation_per_affected_modality": True,
        "nonempty_when_local_mask_is_feasible": True,
    }


def sampler_for_bank(bank: MaskBank) -> BlockMaskSampler:
    """Rebuild the sampler that generated ``bank`` from its stored provenance."""

    distribution = bank.distribution
    defaults = BlockMaskConfig()
    return BlockMaskSampler(
        BlockMaskConfig(
            base_seed=int(distribution.get("base_seed", bank.base_seed)),
            clean_probability=float(distribution.get("clean_probability", 0.0)),
            rate_choices=tuple(
                float(rate) for rate in distribution.get("rate_choices", defaults.rate_choices)
            ),
            segment_choices=tuple(
                int(k) for k in distribution.get("segment_choices", defaults.segment_choices)
            ),
            synchronous_probability=float(
                distribution.get("synchronous_probability", defaults.synchronous_probability)
            ),
        )
    )


def sample_content_and_observed(arrays, index: int) -> Tuple[np.ndarray, np.ndarray]:
    """Content mask and original-observed mask for one sample of a split.

    ``arrays`` is one split of an :class:`~q2.core.data.AlignedDataBundle`; the
    attribute access matches ``AlignedMultimodalDataset``.
    """

    bert = np.asarray(arrays.text_bert[index])
    content = content_mask_from_bert(bert)
    original = original_observed_mask(
        bert, np.asarray(arrays.audio[index]), np.asarray(arrays.vision[index])
    )
    return np.asarray(content, dtype=bool), np.asarray(original, dtype=bool)


def build_mask_bank(
    arrays,
    base_seed: int = DEFAULT_BANK_SEED,
    repeats: int = DEFAULT_REPEATS,
) -> MaskBank:
    """Materialise the fixed validation bank for one split."""

    if repeats < 1:
        raise ValueError("repeats must be positive")
    sampler = BlockMaskSampler(BlockMaskConfig(base_seed=int(base_seed), clean_probability=0.0))
    sample_ids = []
    eligible = []
    per_sample = []
    for index in range(len(arrays)):
        sample_id = str(arrays.ids[index])
        sample_ids.append(sample_id)
        content, original = sample_content_and_observed(arrays, index)
        eligible.append((content[None, :] & original).sum(axis=-1))
        per_sample.append(
            np.stack(
                [
                    sampler.sample_training(sample_id, repeat, content, original)[0]
                    for repeat in range(repeats)
                ],
                axis=0,
            )
        )
    keep = np.stack(per_sample, axis=1) if per_sample else np.zeros((repeats, 0, 3, 0), dtype=bool)
    return MaskBank(
        keep=keep,
        sample_ids=tuple(sample_ids),
        base_seed=int(base_seed),
        repeats=int(repeats),
        distribution=bank_distribution(base_seed, repeats),
        eligible=np.asarray(eligible, dtype=np.int64).reshape(len(sample_ids), len(MODALITIES)),
    )


def save_mask_bank(bank: MaskBank, path: Path) -> Path:
    """Persist the realised masks together with the provenance."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        keep=bank.keep.astype(np.uint8),
        eligible=bank.eligible.astype(np.int64),
        sample_ids=np.asarray(bank.sample_ids),
        base_seed=np.int64(bank.base_seed),
        repeats=np.int64(bank.repeats),
        distribution=np.asarray(json.dumps(bank.distribution, sort_keys=True)),
    )
    return path


def load_mask_bank(path: Path) -> MaskBank:
    """Load a bank saved by :func:`save_mask_bank`."""

    with np.load(Path(path), allow_pickle=False) as values:
        keep = values["keep"].astype(bool)
        eligible = values["eligible"].astype(np.int64)
        sample_ids = tuple(str(name) for name in values["sample_ids"])
        base_seed = int(values["base_seed"])
        repeats = int(values["repeats"])
        distribution = json.loads(str(values["distribution"]))
    return MaskBank(
        keep=keep,
        sample_ids=sample_ids,
        base_seed=base_seed,
        repeats=repeats,
        distribution=distribution,
        eligible=eligible,
    )


def regenerate_mask_bank(bank: MaskBank, arrays) -> MaskBank:
    """Rebuild the masks from stored provenance and assert they match.

    This is the reproducibility check the plan asks for: the bank must be
    recoverable from what was written down, not only from the saved array.
    """

    rebuilt = build_mask_bank(arrays, base_seed=bank.base_seed, repeats=bank.repeats)
    if tuple(rebuilt.sample_ids) != tuple(bank.sample_ids):
        raise ValueError("regenerated bank has different sample ids")
    if not np.array_equal(rebuilt.eligible, bank.eligible):
        raise ValueError("regenerated bank has different eligible-position counts")
    if not np.array_equal(rebuilt.keep, bank.keep):
        raise ValueError("regenerated bank does not reproduce the saved masks")
    return rebuilt
