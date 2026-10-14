"""Deterministic contiguous missing-block generation for Question 2.

The module only creates in-memory masks. It never writes to or changes the
competition PKL files. Modalities always use the order text, audio, vision.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np


MODALITIES: Tuple[str, ...] = ("text", "audio", "vision")
ALL_NONEMPTY_SUBSETS: Tuple[Tuple[int, ...], ...] = tuple(
    subset
    for size in range(1, len(MODALITIES) + 1)
    for subset in combinations(range(len(MODALITIES)), size)
)


def _stable_seed(*parts: object) -> int:
    """Return a process-independent uint32 seed."""

    message = "\x1f".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2s(message, digest_size=4).digest(), "little")


@dataclass(frozen=True)
class MaskScenario:
    """A controlled missing-data scenario.

    ``modalities`` is a tuple containing names from ``MODALITIES``. ``rate`` is
    the requested fraction of valid content time steps. ``location`` can be
    random, early, middle, or late.
    """

    name: str
    modalities: Tuple[str, ...]
    rate: float
    segments: int = 1
    synchronous: bool = True
    location: str = "random"

    def __post_init__(self) -> None:
        unknown = set(self.modalities) - set(MODALITIES)
        if not self.modalities or unknown:
            raise ValueError("modalities must be a non-empty subset of text/audio/vision")
        if not 0.0 <= self.rate < 1.0:
            raise ValueError("rate must be in [0, 1)")
        if self.segments < 1:
            raise ValueError("segments must be positive")
        if self.location not in {"random", "early", "middle", "late"}:
            raise ValueError("location must be random, early, middle, or late")


@dataclass(frozen=True)
class BlockMaskConfig:
    """Distribution used for dynamically sampled training masks."""

    base_seed: int = 1111
    clean_probability: float = 0.25
    rate_choices: Tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50)
    segment_choices: Tuple[int, ...] = (1, 2, 3)
    synchronous_probability: float = 0.50

    def __post_init__(self) -> None:
        if not 0.0 <= self.clean_probability <= 1.0:
            raise ValueError("clean_probability must be in [0, 1]")
        if not 0.0 <= self.synchronous_probability <= 1.0:
            raise ValueError("synchronous_probability must be in [0, 1]")
        if not self.rate_choices or any(rate <= 0.0 or rate >= 1.0 for rate in self.rate_choices):
            raise ValueError("rate_choices must lie in (0, 1)")
        if not self.segment_choices or any(k < 1 for k in self.segment_choices):
            raise ValueError("segment_choices must be positive")


def _positive_composition(total: int, parts: int, rng: np.random.Generator) -> np.ndarray:
    if parts == 1:
        return np.asarray([total], dtype=np.int64)
    cuts = np.sort(rng.choice(np.arange(1, total), size=parts - 1, replace=False))
    return np.diff(np.r_[0, cuts, total]).astype(np.int64)


def _weak_composition(total: int, parts: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly split a non-negative integer into non-negative parts."""

    if total == 0:
        return np.zeros(parts, dtype=np.int64)
    # Stars and bars. Sampling bar positions uniformly avoids a left/right bias.
    bars = np.sort(rng.choice(np.arange(total + parts - 1), size=parts - 1, replace=False))
    return np.diff(np.r_[-1, bars, total + parts - 1]) - 1


def _location_window(n: int, location: str) -> Tuple[int, int]:
    if location == "random":
        return 0, n
    width = max(1, int(np.ceil(n / 3.0)))
    if location == "early":
        return 0, width
    if location == "late":
        return n - width, n
    start = max(0, (n - width) // 2)
    return start, start + width


def _block_positions(
    n: int,
    rate: float,
    segments: int,
    location: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select approximately ``rate*n`` positions as separated blocks."""

    selected = np.zeros(n, dtype=bool)
    if n <= 1 or rate <= 0.0:
        return selected

    left, right = _location_window(n, location)
    window_n = right - left
    budget = min(max(1, int(round(rate * n))), window_n, n - 1)
    # Separate blocks by at least one retained position when the window permits.
    k = min(segments, budget, max(1, window_n - budget + 1))
    lengths = _positive_composition(budget, k, rng)
    spare = window_n - budget - (k - 1)
    gaps = _weak_composition(spare, k + 1, rng)
    cursor = left + int(gaps[0])
    for i, length in enumerate(lengths):
        selected[cursor : cursor + int(length)] = True
        cursor += int(length)
        if i < k - 1:
            cursor += 1 + int(gaps[i + 1])
    return selected


class BlockMaskSampler:
    """Generate dynamic balanced masks or deterministic controlled masks."""

    def __init__(self, config: Optional[BlockMaskConfig] = None) -> None:
        self.config = config or BlockMaskConfig()

    def _rng(self, sample_id: str, epoch: int, scenario: str, repeat: int) -> np.random.Generator:
        seed = _stable_seed(self.config.base_seed, sample_id, epoch, scenario, repeat)
        return np.random.default_rng(seed)

    @staticmethod
    def _available_modalities(original_observed: np.ndarray) -> Tuple[int, ...]:
        # A local-missing operation must leave at least one originally
        # observed position in the affected modality.  Modalities with fewer
        # than two observed content positions cannot satisfy that constraint.
        counts = np.asarray(original_observed, dtype=bool).sum(axis=1)
        return tuple(int(i) for i in np.flatnonzero(counts >= 2))

    @staticmethod
    def _retain_one_observation(
        relative_missing: np.ndarray,
        content_positions: np.ndarray,
        original_observed_row: np.ndarray,
    ) -> np.ndarray:
        """Shorten a block if it would erase a modality in its entirety.

        Native gaps can make a content-level interval cover every remaining
        observation even when the requested rate is below one.  The repair
        removes the shortest prefix or suffix of one selected run until an
        observed point is retained.  Consequently every artificial mask is
        still a union of continuous intervals and never becomes whole-modality
        deletion.
        """

        missing = np.asarray(relative_missing, dtype=bool).copy()
        observed_relative = np.asarray(original_observed_row, dtype=bool)[content_positions]
        if not observed_relative.any() or (observed_relative & ~missing).any():
            return missing

        best = None
        for position in np.flatnonzero(observed_relative & missing):
            left = int(position)
            right = int(position)
            while left > 0 and missing[left - 1]:
                left -= 1
            while right + 1 < len(missing) and missing[right + 1]:
                right += 1
            left_cost = int(position) - left + 1
            right_cost = right - int(position) + 1
            candidate = (min(left_cost, right_cost), int(position), left, right, left_cost <= right_cost)
            if best is None or candidate[:2] < best[:2]:
                best = candidate

        if best is None:
            return missing
        _, position, left, right, trim_left = best
        if trim_left:
            missing[left : position + 1] = False
        else:
            missing[position : right + 1] = False
        return missing

    def sample_training(
        self,
        sample_id: str,
        epoch: int,
        content_mask: np.ndarray,
        original_observed: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Sample the balanced mixed distribution used for training.

        Returns a boolean keep mask with shape (3, T) and metadata describing
        the requested and realised corruption.
        """

        rng = self._rng(sample_id, epoch, "balanced_training", 0)
        if rng.random() < self.config.clean_probability:
            keep = np.ones_like(original_observed, dtype=bool)
            return keep, self.describe(keep, content_mask, original_observed, "clean")

        available = self._available_modalities(original_observed)
        if not available:
            keep = np.ones_like(original_observed, dtype=bool)
            return keep, self.describe(
                keep, content_mask, original_observed, "insufficient_local_support"
            )
        subsets = tuple(
            subset
            for size in range(1, len(available) + 1)
            for subset in combinations(available, size)
        )
        selected = subsets[int(rng.integers(len(subsets)))]
        scenario = MaskScenario(
            name="balanced_training",
            modalities=tuple(MODALITIES[i] for i in selected),
            rate=float(rng.choice(self.config.rate_choices)),
            segments=int(rng.choice(self.config.segment_choices)),
            synchronous=bool(rng.random() < self.config.synchronous_probability),
        )
        # A requested non-clean draw can land entirely on native gaps.  Retry
        # the interval placement so every feasible draw actually introduces a
        # local missing segment.  The attempt index is part of the stable RNG
        # key, hence regeneration remains bit-for-bit deterministic.
        keep = np.ones_like(original_observed, dtype=bool)
        metadata: Dict[str, object] = {}
        for attempt in range(32):
            keep, metadata = self.sample_scenario(
                sample_id,
                content_mask,
                original_observed,
                scenario,
                repeat=attempt,
                epoch=epoch,
            )
            if (np.asarray(original_observed, dtype=bool) & ~keep).any():
                metadata["placement_attempt"] = attempt
                return keep, metadata
        # Deterministic last resort for extremely sparse native observations:
        # erase one observed point and retain the other(s).  A one-point block
        # is still a valid continuous local interval.
        fallback = np.ones_like(original_observed, dtype=bool)
        used_synchronous_fallback = False
        if scenario.synchronous:
            common = np.asarray(content_mask, dtype=bool).copy()
            for modality in selected:
                common &= np.asarray(original_observed[modality], dtype=bool)
            common_positions = np.flatnonzero(common)
            if len(common_positions):
                fallback[list(selected), int(common_positions[0])] = False
                used_synchronous_fallback = True
        if not used_synchronous_fallback:
            for modality in selected:
                candidates = np.flatnonzero(
                    np.asarray(content_mask, dtype=bool)
                    & np.asarray(original_observed[modality], dtype=bool)
                )
                if len(candidates) >= 2:
                    fallback[modality, int(candidates[0])] = False
        metadata = self.describe(
            fallback, content_mask, original_observed, scenario.name, scenario
        )
        metadata["placement_attempt"] = 32
        metadata["placement_fallback"] = "single_point_block"
        if scenario.synchronous and not used_synchronous_fallback:
            metadata["synchronous"] = False
        return fallback, metadata

    def sample_scenario(
        self,
        sample_id: str,
        content_mask: np.ndarray,
        original_observed: np.ndarray,
        scenario: MaskScenario,
        repeat: int = 0,
        epoch: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Create one deterministic mask from an explicit scenario."""

        content_mask = np.asarray(content_mask, dtype=bool)
        original_observed = np.asarray(original_observed, dtype=bool)
        if original_observed.shape != (3, len(content_mask)):
            raise ValueError("original_observed must have shape (3, T)")
        keep = np.ones_like(original_observed, dtype=bool)
        if scenario.rate == 0.0:
            return keep, self.describe(keep, content_mask, original_observed, scenario.name)

        content_positions = np.flatnonzero(content_mask)
        if len(content_positions) <= 1:
            return keep, self.describe(keep, content_mask, original_observed, scenario.name)

        rng = self._rng(sample_id, epoch, scenario.name, repeat)
        selected_modalities = tuple(MODALITIES.index(name) for name in scenario.modalities)
        shared = None
        if scenario.synchronous:
            shared = _block_positions(
                len(content_positions), scenario.rate, scenario.segments, scenario.location, rng
            )
            for modality in selected_modalities:
                shared = self._retain_one_observation(
                    shared, content_positions, original_observed[modality]
                )

        for modality in selected_modalities:
            relative_missing = shared
            if relative_missing is None:
                relative_missing = _block_positions(
                    len(content_positions), scenario.rate, scenario.segments, scenario.location, rng
                )
                relative_missing = self._retain_one_observation(
                    relative_missing, content_positions, original_observed[modality]
                )
            absolute_missing = content_positions[relative_missing]
            keep[modality, absolute_missing] = False

        # Artificial corruption has no meaning at padding or already absent data.
        keep[~np.broadcast_to(content_mask, keep.shape)] = True
        keep[~original_observed] = True
        return keep, self.describe(keep, content_mask, original_observed, scenario.name, scenario)

    @staticmethod
    def describe(
        keep: np.ndarray,
        content_mask: np.ndarray,
        original_observed: np.ndarray,
        name: str,
        scenario: Optional[MaskScenario] = None,
    ) -> Dict[str, object]:
        artificial_missing = np.asarray(original_observed, dtype=bool) & ~np.asarray(keep, dtype=bool)
        available = np.maximum(np.asarray(original_observed, dtype=bool).sum(axis=1), 1)
        rates = artificial_missing.sum(axis=1) / available
        return {
            "scenario": name,
            "requested_modalities": list(scenario.modalities) if scenario else [],
            "requested_rate": float(scenario.rate) if scenario else 0.0,
            "requested_segments": int(scenario.segments) if scenario else 0,
            "synchronous": bool(scenario.synchronous) if scenario else True,
            "location": scenario.location if scenario else "random",
            "realized_missing_count": artificial_missing.sum(axis=1).astype(int).tolist(),
            "realized_missing_rate": rates.astype(float).tolist(),
        }


@dataclass(frozen=True)
class IIDMaskConfig:
    """Distribution for independently erased (IID) per-position masks.

    Unlike block masking, every modality draws its own missing rate and every
    content position is erased independently. ``fixed_rate`` pins a single rate
    across all modalities for controlled scenarios (validation / sensitivity).
    """

    base_seed: int = 1111
    zero_probability: float = 0.5
    rate_low: float = 0.0
    rate_high: float = 1.0
    fixed_rate: Optional[float] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.zero_probability <= 1.0:
            raise ValueError("zero_probability must be in [0, 1]")
        if not 0.0 <= self.rate_low <= self.rate_high <= 1.0:
            raise ValueError("rate_low/rate_high must satisfy 0 <= rate_low <= rate_high <= 1")
        if self.fixed_rate is not None and not 0.0 <= self.fixed_rate < 1.0:
            raise ValueError("fixed_rate must be None or in [0, 1)")


class IIDMaskSampler:
    """Generate independent per-position masks, one rate per modality.

    Follows the P-RMF convention: for each modality ``m`` a rate ``p_m`` is
    drawn (or zeroed with probability ``zero_probability``), then every content
    position of that modality is erased independently with probability ``p_m``.
    """

    def __init__(self, config: Optional[IIDMaskConfig] = None) -> None:
        self.config = config or IIDMaskConfig()

    def _rng(self, sample_id: str, epoch: int, scenario: str, repeat: int) -> np.random.Generator:
        seed = _stable_seed(self.config.base_seed, sample_id, epoch, scenario, repeat)
        return np.random.default_rng(seed)

    @staticmethod
    def _validate(content_mask: np.ndarray, original_observed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        content_mask = np.asarray(content_mask, dtype=bool)
        original_observed = np.asarray(original_observed, dtype=bool)
        if original_observed.shape != (len(MODALITIES), len(content_mask)):
            raise ValueError("original_observed must have shape (3, T)")
        return content_mask, original_observed

    @staticmethod
    def _erase(
        rng: np.random.Generator,
        content_mask: np.ndarray,
        original_observed: np.ndarray,
        name: str,
        rates: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        keep = np.ones_like(original_observed, dtype=bool)
        steps = len(content_mask)
        for modality, rate in enumerate(rates):
            if rate <= 0.0:
                continue
            candidates = content_mask & original_observed[modality]
            erase = (rng.random(steps) < rate) & candidates
            keep[modality, erase] = False
        # Artificial corruption has no meaning at padding or already absent data.
        keep[~np.broadcast_to(content_mask, keep.shape)] = True
        keep[~original_observed] = True
        return keep, IIDMaskSampler.describe(keep, content_mask, original_observed, name, rates)

    @staticmethod
    def describe(
        keep: np.ndarray,
        content_mask: np.ndarray,
        original_observed: np.ndarray,
        name: str,
        rates: np.ndarray,
    ) -> Dict[str, object]:
        """Metadata mirroring ``BlockMaskSampler.describe`` for IID masks."""

        original = np.asarray(original_observed, dtype=bool)
        artificial_missing = original & ~np.asarray(keep, dtype=bool)
        available = np.maximum(original.sum(axis=1), 1)
        realized_rates = artificial_missing.sum(axis=1) / available
        rates = np.asarray(rates, dtype=float)
        active = [MODALITIES[i] for i in range(len(MODALITIES)) if rates[i] > 0.0]
        requested_rate = float(rates[rates > 0.0].mean()) if active else 0.0
        return {
            "scenario": name,
            "requested_modalities": active,
            "requested_rate": requested_rate,
            "requested_segments": 0,
            "synchronous": True,
            "location": "random",
            "realized_missing_count": artificial_missing.sum(axis=1).astype(int).tolist(),
            "realized_missing_rate": realized_rates.astype(float).tolist(),
        }

    def sample_training(
        self,
        sample_id: str,
        epoch: int,
        content_mask: np.ndarray,
        original_observed: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Sample an IID mask from the dynamically drawn per-modality rates."""

        content_mask, original_observed = self._validate(content_mask, original_observed)
        rng = self._rng(sample_id, epoch, "iid_training", 0)
        rates = np.empty(len(MODALITIES), dtype=float)
        for modality in range(len(MODALITIES)):
            rate = float(rng.uniform(self.config.rate_low, self.config.rate_high))
            if rng.random() < self.config.zero_probability:
                rate = 0.0
            rates[modality] = rate
        return self._erase(rng, content_mask, original_observed, "iid_training", rates)

    def sample_scenario(
        self,
        sample_id: str,
        content_mask: np.ndarray,
        original_observed: np.ndarray,
        scenario: MaskScenario,
        repeat: int = 0,
        epoch: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Create one deterministic IID mask from a fixed rate."""

        if self.config.fixed_rate is None:
            raise ValueError("sample_scenario requires IIDMaskConfig.fixed_rate to be set")
        content_mask, original_observed = self._validate(content_mask, original_observed)
        rng = self._rng(sample_id, epoch, scenario.name, repeat)
        rates = np.full(len(MODALITIES), float(self.config.fixed_rate), dtype=float)
        return self._erase(rng, content_mask, original_observed, scenario.name, rates)


def controlled_scenarios() -> Tuple[MaskScenario, ...]:
    """Return the fixed scenario bank used by validation and sensitivity tests."""

    scenarios = []
    for subset in ALL_NONEMPTY_SUBSETS:
        names = tuple(MODALITIES[i] for i in subset)
        scenarios.append(MaskScenario("modalities_" + "_".join(names), names, 0.30))
    # The 0.60/0.70 points are evaluation-only stress tests.  They do not
    # alter the training sampler or the fixed validation mask bank.
    for rate in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
        scenarios.append(MaskScenario("rate_%02d" % round(rate * 100), MODALITIES, rate))
    for location in ("early", "middle", "late"):
        scenarios.append(MaskScenario("location_" + location, MODALITIES, 0.30, location=location))
    for segments in (1, 2, 3, 5):
        scenarios.append(MaskScenario("segments_%d" % segments, MODALITIES, 0.30, segments=segments))
    scenarios.extend(
        [
            MaskScenario("sync", MODALITIES, 0.30, synchronous=True),
            MaskScenario("async", MODALITIES, 0.30, synchronous=False),
        ]
    )
    return tuple(scenarios)
