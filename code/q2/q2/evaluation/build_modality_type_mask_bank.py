"""Build fixed validation mask banks for the missing-modality type experiment.

Each output NPZ contains repeated local, single-block masks for one of the seven
non-empty Text/Audio/Vision combinations.  The files use the existing
``MaskBank`` format, so ``AlignedMultimodalDataset(..., keep_bank=bank.keep)``
can consume them without a second mask implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np

from q2.core.data import AlignedDataBundle
from q2.core.mask_bank import MaskBank, sample_content_and_observed, save_mask_bank
from q2.core.masking import MODALITIES, BlockMaskConfig, BlockMaskSampler, MaskScenario


DEFAULT_SEED = 7271
DEFAULT_REPEATS = 10
DEFAULT_RATE = 0.30
MAX_PLACEMENT_ATTEMPTS = 64


def modality_subsets() -> Iterable[Tuple[str, ...]]:
    for size in range(1, len(MODALITIES) + 1):
        yield from combinations(MODALITIES, size)


def scenario_slug(modalities: Tuple[str, ...]) -> str:
    return "missing_" + "_".join(modalities)


def _draw_nonempty(
    sampler: BlockMaskSampler,
    scenario: MaskScenario,
    sample_id: str,
    content: np.ndarray,
    original: np.ndarray,
    repeat: int,
) -> Tuple[np.ndarray, int]:
    """Draw deterministically until every feasible requested modality is hit."""

    indices = tuple(MODALITIES.index(name) for name in scenario.modalities)
    eligible = original.sum(axis=1)
    required = tuple(index for index in indices if eligible[index] >= 2)
    last = np.ones_like(original, dtype=bool)
    for attempt in range(MAX_PLACEMENT_ATTEMPTS):
        # Reserve a disjoint deterministic repeat-key range for every exported
        # repeat. This makes the retry policy fully reproducible.
        key = repeat * MAX_PLACEMENT_ATTEMPTS + attempt
        keep, _ = sampler.sample_scenario(
            sample_id, content, original, scenario, repeat=key
        )
        last = keep
        missing_counts = (original & ~keep).sum(axis=1)
        if all(missing_counts[index] > 0 for index in required):
            return keep, attempt
    # Extremely sparse native observations can make random placement miss the
    # only usable point repeatedly. Use one shared observed position when it
    # exists; for a single requested modality its first observation is enough.
    # A one-position interval is still a continuous local block.
    fallback = np.ones_like(original, dtype=bool)
    if required:
        common = np.asarray(content, dtype=bool).copy()
        for index in required:
            common &= original[index]
        positions = np.flatnonzero(common)
        if len(positions):
            fallback[list(required), int(positions[0])] = False
            return fallback, MAX_PLACEMENT_ATTEMPTS
        if len(required) == 1:
            positions = np.flatnonzero(original[required[0]])
            fallback[required[0], int(positions[0])] = False
            return fallback, MAX_PLACEMENT_ATTEMPTS
    return last, MAX_PLACEMENT_ATTEMPTS


def build_scenario_bank(arrays, modalities, rate, repeats, base_seed):
    modalities = tuple(modalities)
    slug = scenario_slug(modalities)
    scenario = MaskScenario(
        name=slug,
        modalities=modalities,
        rate=float(rate),
        segments=1,
        synchronous=True,
        location="random",
    )
    sampler = BlockMaskSampler(
        BlockMaskConfig(base_seed=int(base_seed), clean_probability=0.0)
    )
    sample_ids = tuple(str(value) for value in arrays.ids)
    eligible = []
    per_sample = []
    attempts = []
    for index, sample_id in enumerate(sample_ids):
        content, original = sample_content_and_observed(arrays, index)
        eligible.append(original.sum(axis=1))
        sample_masks = []
        sample_attempts = []
        for repeat in range(repeats):
            keep, attempt = _draw_nonempty(
                sampler, scenario, sample_id, content, original, repeat
            )
            sample_masks.append(keep)
            sample_attempts.append(attempt)
        per_sample.append(np.stack(sample_masks, axis=0))
        attempts.append(sample_attempts)

    keep = np.stack(per_sample, axis=1)
    eligible_array = np.asarray(eligible, dtype=np.int64)
    attempt_array = np.asarray(attempts, dtype=np.int64).T
    distribution: Dict[str, object] = {
        "experiment": "missing_modality_type",
        "sampler": "BlockMaskSampler.sample_scenario",
        "base_seed": int(base_seed),
        "repeats": int(repeats),
        "modalities": list(modalities),
        "rate": float(rate),
        "segments": 1,
        "synchronous": True,
        "location": "random",
        "placement_retry_limit": MAX_PLACEMENT_ATTEMPTS,
        "repeat_key": "repeat * 64 + placement_attempt",
        "split": "valid",
    }
    bank = MaskBank(
        keep=keep,
        sample_ids=sample_ids,
        base_seed=int(base_seed),
        repeats=int(repeats),
        distribution=distribution,
        eligible=eligible_array,
    )
    return bank, attempt_array


def validate_bank(bank: MaskBank, modalities: Tuple[str, ...]) -> Dict[str, object]:
    selected = tuple(MODALITIES.index(name) for name in modalities)
    unselected = tuple(index for index in range(3) if index not in selected)
    if unselected and not bank.keep[:, :, unselected, :].all():
        raise ValueError("an unrequested modality was artificially masked")

    missing = ~bank.keep
    # Local corruption must never erase every originally observed value.
    remaining = bank.eligible[None, :, :] - missing.sum(axis=-1)
    feasible = np.broadcast_to(bank.eligible[None, :, :] >= 2, remaining.shape)
    if np.any(remaining[feasible] < 1):
        raise ValueError("a local mask erased an affected modality entirely")

    rates = bank.realized_missing_rate()
    selected_feasible = (bank.eligible[:, selected] >= 2).all(axis=1)
    clean = bank.clean_samples()
    scenario_avoidable_clean = clean & selected_feasible[None, :]
    return {
        "scenario": scenario_slug(modalities),
        "modalities": "+".join(modalities),
        "repeats": bank.repeats,
        "samples": bank.n_samples,
        "text_missing_rate_mean": float(rates[:, 0].mean()),
        "audio_missing_rate_mean": float(rates[:, 1].mean()),
        "vision_missing_rate_mean": float(rates[:, 2].mean()),
        "clean_sample_copies": int(bank.clean_samples().sum()),
        "avoidable_clean_copies": int(scenario_avoidable_clean.sum()),
    }


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if not 0.0 < args.rate < 1.0:
        raise ValueError("rate must lie in (0, 1)")
    if args.repeats < 1:
        raise ValueError("repeats must be positive")

    valid = AlignedDataBundle.from_pickle(args.data)["valid"]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for modalities in modality_subsets():
        bank, attempts = build_scenario_bank(
            valid, modalities, args.rate, args.repeats, args.seed
        )
        row = validate_bank(bank, modalities)
        row["max_placement_retries"] = int(attempts.max())
        row["retry_limit_hits"] = int((attempts == MAX_PLACEMENT_ATTEMPTS).sum())
        path = args.output / (scenario_slug(modalities) + ".npz")
        save_mask_bank(bank, path)
        row["file"] = path.name
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "README.md").write_text(
        "# 缺失模态类型固定 Mask Bank\n\n"
        f"验证集；7 种非空模态组合；每种 {args.repeats} 次重复；"
        f"缺失率 {args.rate:.2f}；单个连续段；随机位置；同步掩码。\n\n"
        "每个 NPZ 均使用 `q2.core.mask_bank.MaskBank` 格式，`keep` 的形状为 "
        "`[repeats, N, 3, 50]`。后续模型必须读取相同文件进行公平比较。\n",
        encoding="utf-8",
    )
    print("manifest -> %s" % manifest)


if __name__ == "__main__":
    main()
