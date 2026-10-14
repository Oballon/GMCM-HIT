"""Materialise the fixed validation mask bank required by plan section 3.3/9.

Writes ``q2_artifacts/valid_mask_bank.npz`` holding the realised keep masks
plus the provenance needed to regenerate them.  Nothing is trained and the
competition PKL files are only read.

    python -m q2.evaluation.build_valid_mask_bank --data <aligned_50.pkl>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from q2.core.data import AlignedDataBundle
from q2.core.mask_bank import (
    DEFAULT_BANK_SEED,
    DEFAULT_REPEATS,
    build_mask_bank,
    regenerate_mask_bank,
    save_mask_bank,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("q2_artifacts/valid_mask_bank.npz"))
    parser.add_argument("--split", default="valid")
    parser.add_argument("--seed", type=int, default=DEFAULT_BANK_SEED)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    bundle = AlignedDataBundle.from_pickle(args.data)
    if args.split not in bundle.splits:
        raise KeyError("split %r not in %r" % (args.split, sorted(bundle.splits)))

    arrays = bundle[args.split]
    bank = build_mask_bank(arrays, base_seed=args.seed, repeats=args.repeats)

    # Both guards run *before* the write.  An unsound bank that reaches disk is
    # worse than no bank at all: training then selects checkpoints against a
    # criterion nobody validated, and the flaw is only found after the fact.
    #
    # 1. Reproducibility: the bank must be recoverable from its provenance.
    regenerate_mask_bank(bank, arrays)

    # 2. Soundness: no avoidable clean sample copies.
    unexpected_clean = bank.avoidable_clean_copies()
    if unexpected_clean.any():
        members, samples = np.nonzero(unexpected_clean)
        detail = ", ".join(
            "member %d / %s" % (int(member), bank.sample_ids[int(sample)])
            for member, sample in zip(members, samples)
        )
        raise AssertionError(
            "bank contains %d avoidable clean sample copies (%s)"
            % (int(unexpected_clean.sum()), detail)
        )

    save_mask_bank(bank, args.output)

    print("wrote", args.output)
    print("split:", args.split, "samples:", bank.n_samples, "repeats:", bank.repeats)
    print("base_seed:", bank.base_seed)
    print("distribution:", bank.distribution)
    rates = bank.realized_missing_rate()
    for member in range(bank.repeats):
        print("member %d realised missing rate per modality: %s" % (member, np.round(rates[member], 4).tolist()))
    print(
        "clean sample copies:",
        int(bank.clean_samples().sum()),
        "(all are unavoidable because every modality has <2 observations)",
    )


if __name__ == "__main__":
    main()
