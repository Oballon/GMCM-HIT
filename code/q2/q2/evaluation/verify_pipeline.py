"""Meaningful invariant checks for the Question 2 data and mask pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from q2.core.data import AlignedDataBundle, AlignedMultimodalDataset, FeatureNormalizer
from q2.core.masking import BlockMaskConfig, BlockMaskSampler, MaskScenario, controlled_scenarios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, default=Path("q2_artifacts/normalizer.npz"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = AlignedDataBundle.from_pickle(args.data)
    normalizer = FeatureNormalizer.fit(bundle["train"])
    args.normalizer.parent.mkdir(parents=True, exist_ok=True)
    normalizer.save(args.normalizer)
    sampler = BlockMaskSampler(BlockMaskConfig(base_seed=1111))

    dynamic = AlignedMultimodalDataset(
        bundle["train"], normalizer, sampler=sampler, dynamic_training=True
    )
    dynamic.set_epoch(0)
    first = dynamic[0]
    repeated = dynamic[0]
    assert np.array_equal(first["augmentation_keep_mask"], repeated["augmentation_keep_mask"])
    dynamic.set_epoch(1)
    changed_across_epoch = any(
        not np.array_equal(dynamic[i]["augmentation_keep_mask"], AlignedMultimodalDataset(
            bundle["train"], normalizer, sampler=sampler, dynamic_training=True
        )[i]["augmentation_keep_mask"])
        for i in range(min(32, len(dynamic)))
    )
    assert changed_across_epoch, "dynamic training masks did not change across epochs"

    scenario = MaskScenario("verification", ("text", "audio", "vision"), 0.30, 2, True)
    fixed_a = AlignedMultimodalDataset(bundle["valid"], normalizer, sampler, scenario, repeat=3)
    fixed_b = AlignedMultimodalDataset(bundle["valid"], normalizer, sampler, scenario, repeat=3)
    for index in range(min(32, len(fixed_a))):
        a, b = fixed_a[index], fixed_b[index]
        assert np.array_equal(a["augmentation_keep_mask"], b["augmentation_keep_mask"])
        original = a["original_observed_mask"].numpy()
        keep = a["augmentation_keep_mask"].numpy()
        final = a["observed_mask"].numpy()
        missing = a["artificial_missing_mask"].numpy()
        assert np.array_equal(final, original & keep)
        assert np.array_equal(missing, original & ~keep)
        assert not np.any(missing & ~original)
        assert np.all(a["input_ids"].numpy()[missing[0]] == 100)
        assert np.all(a["audio"].numpy()[missing[1]] == 0)
        assert np.all(a["vision"].numpy()[missing[2]] == 0)
        assert not np.any(missing[:, ~a["content_mask"].numpy()])

    print("source:", bundle.source)
    print("split sizes:", {name: len(split) for name, split in bundle.splits.items()})
    print("normalizer:", args.normalizer)
    print("controlled scenarios:", len(controlled_scenarios()))
    print("all pipeline invariants passed")


if __name__ == "__main__":
    main()
