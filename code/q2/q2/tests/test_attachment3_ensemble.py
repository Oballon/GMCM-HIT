"""The locked Attachment 3 ensemble: one or more checkpoints, averaged.

The interface document (section 10) fixes the combination rule -- mean of the
per-seed softmax probabilities, mean of the per-seed intensities, with the class
taken from the argmax of the *averaged* distribution.  These tests pin that rule
at the two places it can be got wrong:

* the command line, which has to accept several checkpoints while still
  accepting the single one the existing contract tests pass it; and
* the averaged arrays handed to the writer, which must be an average rather
  than a vote over per-seed argmaxes.

The writer itself needs no change for any of this: it already emits the
per-seed spread whenever it is given per-seed passes.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from q2.infer_attachment3 import (
    CLASS_NAMES,
    MAIN_COLUMNS,
    SEED_STD_COLUMNS,
    arguments,
    default_diagnostic_output,
    default_metadata_output,
    ensemble_sha256,
    relative_to_cwd,
    write_prediction_csvs,
)


def _argv(tmp_path: Path, checkpoints) -> list:
    return [
        "q2.infer_attachment3",
        "--data", str(tmp_path / "data"),
        "--normalizer", str(tmp_path / "normalizer.npz"),
        "--bert", "bert-base-uncased",
        "--checkpoint", *[str(item) for item in checkpoints],
        "--output", str(tmp_path / "attachment3_predictions.csv"),
    ]


def _parse(tmp_path: Path, checkpoints, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "argv", _argv(tmp_path, checkpoints))
    return arguments()


def _prediction(ids, probabilities) -> dict:
    """Synthetic arrays shaped like ``predict_loader`` output, no model needed."""

    probabilities = np.asarray(probabilities, dtype=float)
    return {
        "sample_id": list(ids),
        "probabilities": probabilities,
        "regression_prediction": np.zeros(len(ids)),
        "observed_rate": np.full((len(ids), 3), 0.5),
    }


def _read_rows(path: Path) -> list:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.reader(stream))


# --------------------------------------------------------------------------- #
# The command line: one checkpoint still works, several now do too
# --------------------------------------------------------------------------- #


def test_a_single_checkpoint_still_parses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The pre-ensemble invocation must keep working byte for byte."""

    args = _parse(tmp_path, [tmp_path / "best.pt"], monkeypatch)
    assert args.checkpoint == [tmp_path / "best.pt"]
    assert args.diagnostic_output == default_diagnostic_output(args.output)
    assert args.metadata_output == default_metadata_output(args.output)
    assert args.force is False


def test_several_checkpoints_parse_in_the_order_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seeds = [tmp_path / ("mtp_prmf_seed%d.pt" % seed) for seed in (1111, 2222, 3333)]
    args = _parse(tmp_path, seeds, monkeypatch)
    assert args.checkpoint == seeds


# --------------------------------------------------------------------------- #
# Provenance paths: archived records must not carry the machine's layout
# --------------------------------------------------------------------------- #


def test_relative_to_cwd_drops_the_machine_layout():
    spelling = relative_to_cwd(Path("q2_artifacts/runs/mtp_prmf_seed1111/best.pt"))
    assert not os.path.isabs(spelling)
    assert "\\" not in spelling
    assert spelling.endswith("q2_artifacts/runs/mtp_prmf_seed1111/best.pt")


def test_relative_to_cwd_falls_back_when_no_relative_form_exists(
    monkeypatch: pytest.MonkeyPatch,
):
    # os.path.relpath raises for a path on another Windows volume.  Inventing a
    # relative spelling there would record a path that does not resolve, so the
    # absolute form is kept instead.
    def _raise(*args, **kwargs):
        raise ValueError("path is on mount 'C:', start on mount 'D:'")

    monkeypatch.setattr(os.path, "relpath", _raise)
    spelling = relative_to_cwd(Path("q2_artifacts/runs/mtp_prmf_seed1111/best.pt"))
    assert os.path.isabs(spelling)


# --------------------------------------------------------------------------- #
# The folded identity: a real digest, order-insensitive, member-sensitive
# --------------------------------------------------------------------------- #


def test_the_folded_digest_is_a_real_digest():
    folded = ensemble_sha256(["a" * 64, "b" * 64, "c" * 64])
    # run_id slices the first 12 characters, so the shape is load-bearing.
    assert len(folded) == 64
    assert all(character in "0123456789abcdef" for character in folded)


def test_the_folded_digest_ignores_the_order_of_its_members():
    digests = ["a" * 64, "b" * 64, "c" * 64]
    # The averaged prediction is order-insensitive, so the identity derived from
    # it has to be too, or two runs of the same ensemble would disagree.
    assert ensemble_sha256(list(reversed(digests))) == ensemble_sha256(digests)


def test_the_folded_digest_moves_when_a_member_moves():
    base = ["a" * 64, "b" * 64, "c" * 64]
    changed = ["a" * 64, "b" * 64, "d" * 64]
    assert ensemble_sha256(base) != ensemble_sha256(changed)


def test_a_lone_checkpoint_is_not_folded():
    # main() passes the single digest through untouched; folding a one-element
    # list would replace a genuine checkpoint hash with a hash of a hash.
    single = "a" * 64
    assert single != ensemble_sha256([single])


# --------------------------------------------------------------------------- #
# The combination rule itself
# --------------------------------------------------------------------------- #


def test_the_submission_reports_the_argmax_of_the_averaged_probabilities(tmp_path: Path):
    """Mean-then-argmax, not a plurality vote over per-seed argmaxes.

    Two seeds prefer Negative and one prefers Neutral.  A vote would answer
    Negative; the mean of the three distributions peaks at Neutral.  The
    interface document prescribes the second, and this is the only construction
    that can tell the two apart.
    """

    ids = ["01"]
    members = [
        _prediction(ids, [[0.50, 0.30, 0.20]]),
        _prediction(ids, [[0.50, 0.30, 0.20]]),
        _prediction(ids, [[0.00, 0.70, 0.30]]),
    ]
    per_seed = [CLASS_NAMES[int(np.argmax(member["probabilities"][0]))] for member in members]
    assert per_seed == ["Negative", "Negative", "Neutral"]

    averaged = _prediction(ids, np.mean([member["probabilities"] for member in members], axis=0))
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    write_prediction_csvs(averaged, main, diagnostic, seed_predictions=members)

    rows = _read_rows(main)
    annotation = rows[1][MAIN_COLUMNS.index("predicted_annotation")]
    assert annotation == "Neutral"


def test_the_diagnostic_carries_the_per_seed_spread(tmp_path: Path):
    ids = ["01", "02"]
    members = [
        _prediction(ids, [[0.50, 0.30, 0.20], [0.10, 0.20, 0.70]]),
        _prediction(ids, [[0.40, 0.40, 0.20], [0.20, 0.20, 0.60]]),
        _prediction(ids, [[0.30, 0.50, 0.20], [0.30, 0.20, 0.50]]),
    ]
    averaged = _prediction(ids, np.mean([member["probabilities"] for member in members], axis=0))
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    write_prediction_csvs(averaged, main, diagnostic, seed_predictions=members)

    rows = _read_rows(diagnostic)
    header = rows[0]
    expected = np.std([member["probabilities"] for member in members], axis=0)
    for row, values in zip(rows[1:], expected):
        got = [float(row[header.index(name)]) for name in SEED_STD_COLUMNS]
        assert got == pytest.approx(list(values))
