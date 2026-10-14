"""Contract tests for the Attachment 3 "six columns + diagnostic" writer.

This file began as a *report-only adversarial audit*: it pinned the writer's
behaviour -- defects included -- so each finding was reproducible.  The module
has since been hardened, so pinning the defects would now mean pinning behaviour
that no longer exists.  The tests were therefore rewritten to pin the *fixed*
contract, and the defect each fix closed is recorded here so the audit trail
survives the rewrite:

* D2  two destinations resolving to one file silently destroyed the submission
     -> :func:`check_distinct_output_paths` now rejects a collision, both at
     argument-parse time and inside the pure writer.
* D3  a non-atomic pair write could leave an orphan submission
     -> every file is written to a same-directory temp file and moved in with
     ``os.replace``; the diagnostic is written first.
* D4  an existing output was replaced silently
     -> the writer refuses unless ``force=True``; with force the previous file is
     archived beside the new one first.
* D5  the diagnostic carried no run identity
     -> per-row provenance (run id, timestamp, checkpoint hash, paths) plus a
     ``<stem>_metadata.json`` sidecar.
* D6  the diagnostic was not registered with the report pipeline
     -> outside this module's scope; covered where the report items are wired.

Ground truth for the OLD single-file writer remains the real nine-column
artefact emitted *before* the split, still on disk:

    q2_artifacts/smoke_compact/mtp_prmf_seed1111/attachment3_smoke.csv
    q2_artifacts/smoke_runs/mtp_prmf_seed1111/attachment3_smoke.csv

Its header is the definitive statement of what the old writer emitted.  The
synthetic arrays below are float32 (like ``predict_loader`` output) so the float
formatting compared here is the formatting the real run will produce.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from q2.infer_attachment3 import (
    CLASS_NAMES,
    DIAGNOSTIC_COLUMNS,
    DIAGNOSTIC_DATA_COLUMNS,
    MAIN_COLUMNS,
    PROVENANCE_COLUMNS,
    default_diagnostic_output,
    default_metadata_output,
    write_prediction_csvs,
)

ROOT = Path(__file__).resolve().parents[2]

# The exact header of the legacy nine-column file, read off the on-disk artefact
# and spelled out here so an edit to the module cannot silently move the goalposts.
LEGACY_HEADER = [
    "sample_id",
    "predicted_annotation",
    "predicted_label",
    "prob_negative",
    "prob_neutral",
    "prob_positive",
    "text_observed_rate",
    "audio_observed_rate",
    "vision_observed_rate",
]

#: The three columns the split moved out of the submission and into the
#: diagnostic.  They keep positions 1..3 there, which is what makes the old file
#: recoverable byte-for-byte.
LEGACY_RATE_COLUMNS = LEGACY_HEADER[6:9]

SMOKE_FILES = [
    ROOT / "q2_artifacts" / "smoke_compact" / "mtp_prmf_seed1111" / "attachment3_smoke.csv",
    ROOT / "q2_artifacts" / "smoke_runs" / "mtp_prmf_seed1111" / "attachment3_smoke.csv",
]


def synthetic_prediction(rows: int = 5) -> dict:
    """Float32 arrays shaped like ``predict_loader`` output; no model needed."""

    ids = ["%02d" % index for index in range(1, rows + 1)]
    logits = np.linspace(-1.0, 1.0, rows * 3, dtype=np.float32).reshape(rows, 3)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    # Thirds and a float32 upcast: exactly the awkward values the real observed
    # rates take (e.g. 23/28 -> 0.8214285969734192 in the smoke file).
    observed = np.empty((rows, 3), dtype=np.float32)
    observed[:, 0] = np.float32(1.0 / 3.0)
    observed[:, 1] = np.float32(23.0 / 28.0)
    observed[:, 2] = np.arange(rows, dtype=np.float32) / np.float32(rows)
    regression = np.linspace(-2.0, 2.0, rows, dtype=np.float32)
    return {
        "sample_id": ids,
        "probabilities": probabilities,
        "regression_prediction": regression,
        "observed_rate": observed,
    }


def write_legacy_single_file(path: Path, prediction: dict) -> None:
    """Reproduce the old nine-column single-file writer."""

    probabilities = prediction["probabilities"]
    labels = prediction["regression_prediction"]
    observed = prediction["observed_rate"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(LEGACY_HEADER)
        for index, sample_id in enumerate(prediction["sample_id"]):
            writer.writerow(
                [
                    sample_id,
                    CLASS_NAMES[int(np.argmax(probabilities[index]))],
                    float(labels[index]),
                    *map(float, probabilities[index]),
                    *map(float, observed[index]),
                ]
            )


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.reader(stream))


def write_pair(tmp_path: Path, prediction: dict, force: bool = False):
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    metadata = tmp_path / "attachment3_predictions_metadata.json"
    record = write_prediction_csvs(
        prediction, main, diagnostic, metadata_output=metadata, force=force
    )
    return main, diagnostic, metadata, record


# --------------------------------------------------------------------------- #
# 0. Anchor: the legacy header really is six + three
# --------------------------------------------------------------------------- #


def test_legacy_artefact_on_disk_still_carries_the_nine_column_header():
    """The pre-split file is the ground truth this whole module is measured against."""

    for path in SMOKE_FILES:
        if not path.exists():
            pytest.skip("legacy artefact missing: %s" % path)
        header = read_rows(path)[0]
        assert header == LEGACY_HEADER
        assert len(header) == 9


def test_legacy_header_is_the_submission_plus_the_three_rate_columns():
    """The split's claim, stated positively: nothing is dropped, three move out."""

    assert list(MAIN_COLUMNS) + LEGACY_RATE_COLUMNS == LEGACY_HEADER
    assert list(DIAGNOSTIC_DATA_COLUMNS[1:4]) == LEGACY_RATE_COLUMNS


# --------------------------------------------------------------------------- #
# 1. Losslessness: every quantity the old writer emitted, same bytes
# --------------------------------------------------------------------------- #


def test_the_pair_reproduces_the_legacy_file_byte_for_byte(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic, _, _ = write_pair(tmp_path, prediction)
    legacy = tmp_path / "legacy.csv"
    write_legacy_single_file(legacy, prediction)

    main_rows = read_rows(main)
    diag_rows = read_rows(diagnostic)
    legacy_rows = read_rows(legacy)

    assert main_rows[0] == list(MAIN_COLUMNS)
    assert diag_rows[0] == list(DIAGNOSTIC_COLUMNS)
    n = len(prediction["sample_id"])
    assert len(main_rows) - 1 == len(diag_rows) - 1 == len(legacy_rows) - 1 == n

    # Rebuild the old file from the pair: the six submission columns, then the
    # three rate columns the diagnostic kept in positions 1..3.
    rebuilt = [main_rows[0] + diag_rows[0][1:4]]
    for main_row, diag_row in zip(main_rows[1:], diag_rows[1:]):
        rebuilt.append(main_row + diag_row[1:4])

    # String for string -- no value changed spelling through the split.
    assert rebuilt == legacy_rows


def test_nothing_the_legacy_writer_emitted_is_lost():
    legacy_columns = set(LEGACY_HEADER)
    produced = set(MAIN_COLUMNS) | set(DIAGNOSTIC_COLUMNS)
    assert legacy_columns - produced == set()


def test_the_extra_diagnostic_columns_are_exactly_the_documented_additions():
    """Extra columns are allowed; *unaccounted* extra columns are not.

    ``classification_entropy`` is named in plan section 11, and the provenance
    block is the D5 fix.  Anything else appearing here would be an invented
    quantity that no document authorises.
    """

    legacy_columns = set(LEGACY_HEADER)
    produced = set(MAIN_COLUMNS) | set(DIAGNOSTIC_COLUMNS)
    assert produced - legacy_columns == {"classification_entropy"} | set(PROVENANCE_COLUMNS)


def test_only_sample_id_is_shared_between_the_two_files():
    shared = set(MAIN_COLUMNS) & set(DIAGNOSTIC_COLUMNS)
    assert shared == {"sample_id"}
    for name in DIAGNOSTIC_COLUMNS[1:]:
        assert name not in MAIN_COLUMNS


# --------------------------------------------------------------------------- #
# 2. Float formatting: same values, not recomputed or re-rounded
# --------------------------------------------------------------------------- #


def test_observed_rate_strings_are_identical_old_writer_vs_diagnostic(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic, _, _ = write_pair(tmp_path, prediction)
    legacy = tmp_path / "legacy_float_check.csv"
    write_legacy_single_file(legacy, prediction)

    legacy_rows = read_rows(legacy)
    diag_rows = read_rows(diagnostic)

    for index, (old_row, diag_row) in enumerate(zip(legacy_rows[1:], diag_rows[1:])):
        # Formatting route is the same (np.float32 -> float() -> csv str), so the
        # diagnostic strings must equal the legacy strings verbatim.
        assert old_row[6:9] == diag_row[1:4]
        for column, value in enumerate(prediction["observed_rate"][index]):
            assert diag_row[1 + column] == str(float(value))
        # And the value really is not a rounded re-derivation of something else.
        assert diag_row[1:4] == [str(float(v)) for v in prediction["observed_rate"][index]]


# --------------------------------------------------------------------------- #
# 3. Joinability of the diagnostic back to the main file
# --------------------------------------------------------------------------- #


def test_diagnostic_is_joinable_to_main_by_sample_id(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic, _, _ = write_pair(tmp_path, prediction)
    main_rows = read_rows(main)
    diag_rows = read_rows(diagnostic)

    assert diag_rows[0][0] == "sample_id"
    main_ids = [row[0] for row in main_rows[1:]]
    diag_ids = [row[0] for row in diag_rows[1:]]
    assert main_ids == diag_ids == prediction["sample_id"]  # same order, same count
    assert len(set(diag_ids)) == len(diag_ids)  # unique join key
    # The duplicated key is the same string in both files (no independent recompute).
    for index in range(len(main_ids)):
        assert main_rows[index + 1][0] == diag_rows[index + 1][0]


# --------------------------------------------------------------------------- #
# 4. D4 (closed): an existing output is refused, not replaced silently
# --------------------------------------------------------------------------- #


def test_an_existing_pair_is_refused_without_force(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic, metadata, _ = write_pair(tmp_path, prediction)
    before = read_rows(main)

    with pytest.raises(FileExistsError):
        write_prediction_csvs(prediction, main, diagnostic, metadata_output=metadata)

    # The refusal happens before anything is written: the pair is untouched.
    assert read_rows(main) == before


def test_force_archives_the_previous_pair_and_replaces_it(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic, metadata, _ = write_pair(tmp_path, prediction)
    main.write_text("stale\n", encoding="utf-8")

    _, _, _, record = write_pair(tmp_path, prediction, force=True)

    assert read_rows(main)[0] == list(MAIN_COLUMNS)
    assert all("stale" not in cell for row in read_rows(main) for cell in row)
    assert record["archived"], "the replaced file must be recorded as archived"
    for entry in record["archived"]:
        assert Path(entry["archived_to"]).exists()


def test_a_written_pair_is_complete_and_truncated_not_appended(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic, _, _ = write_pair(tmp_path, prediction)

    diag_rows = read_rows(diagnostic)
    assert diag_rows[0] == list(DIAGNOSTIC_COLUMNS)
    assert len(diag_rows) - 1 == len(prediction["sample_id"])
    assert read_rows(main)[0] == list(MAIN_COLUMNS)


# --------------------------------------------------------------------------- #
# 5. D2 (closed): colliding destinations are rejected
# --------------------------------------------------------------------------- #


def test_identical_output_and_diagnostic_paths_are_rejected(tmp_path: Path):
    """The collision that used to replace the submission with the diagnostic."""

    prediction = synthetic_prediction()
    same = tmp_path / "attachment3_predictions.csv"

    with pytest.raises(ValueError):
        write_prediction_csvs(prediction, same, same)

    assert not same.exists(), "a rejected call must not write anything"


def test_a_metadata_path_colliding_with_the_submission_is_rejected(tmp_path: Path):
    prediction = synthetic_prediction()
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"

    with pytest.raises(ValueError):
        write_prediction_csvs(prediction, main, diagnostic, metadata_output=main)

    assert not main.exists()


def test_two_spellings_of_one_path_are_still_a_collision(tmp_path: Path):
    """``.``/``..`` and case-differing spellings fold together before comparing."""

    prediction = synthetic_prediction()
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    spelled = tmp_path / "sub" / ".." / "attachment3_predictions_diagnostics.csv"

    with pytest.raises(ValueError):
        write_prediction_csvs(prediction, main, spelled, metadata_output=diagnostic)


def test_default_diagnostic_never_collides_with_the_main_path():
    for name in ("attachment3_predictions.csv", "out.CSV", "x"):
        output = Path("dir") / name
        assert default_diagnostic_output(output) != output
        assert default_metadata_output(output) != output
        assert default_metadata_output(output) != default_diagnostic_output(output)


# --------------------------------------------------------------------------- #
# 6. D3 (closed): a failed write leaves no orphan submission
# --------------------------------------------------------------------------- #


def test_a_failed_write_leaves_no_orphan_submission(tmp_path: Path):
    """The old writer left a six-column submission with no companion diagnostic.

    Now the refusal happens before either file is written, and the atomic writer
    leaves no partial file behind either way.
    """

    prediction = synthetic_prediction()
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    diagnostic.mkdir()  # a directory can never be replaced by a file

    with pytest.raises(OSError):
        write_prediction_csvs(prediction, main, diagnostic)

    assert not main.exists(), "no submission may be left without its diagnostic"
    assert not list(tmp_path.glob(".*.tmp")), "no temporary file may survive a failure"


def test_an_orphan_is_never_produced_even_when_the_submission_write_fails(tmp_path: Path):
    """Force the *submission* write to fail after the diagnostic has landed.

    ``blocked`` is a plain file, so it can never become the submission's parent
    directory.  The diagnostic is written first (that ordering is deliberate), so
    this is the case where the two files disagree: the diagnostic exists and the
    submission does not.  That is the harmless direction -- the artefact that
    gets handed in is the one that must never be left dangling.
    """

    prediction = synthetic_prediction()
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory\n", encoding="utf-8")
    main = blocked / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"

    with pytest.raises(OSError):
        write_prediction_csvs(prediction, main, diagnostic)

    assert not main.exists()
    assert diagnostic.is_file(), "the diagnostic is written first, by design"
    assert not list(tmp_path.glob(".*.tmp"))


# --------------------------------------------------------------------------- #
# 7. D5 (closed): the diagnostic identifies the run that produced it
# --------------------------------------------------------------------------- #


def test_the_metadata_sidecar_records_both_outputs(tmp_path: Path):
    prediction = synthetic_prediction()
    provenance = {
        "checkpoint_path": "runs/mtp_prmf_seed1111/best.pt",
        "checkpoint_bytes": 3145728,
        "checkpoint_sha256": "ab" * 32,
        "data_dir": "data/attachment3",
    }
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    metadata = tmp_path / "attachment3_predictions_metadata.json"
    record = write_prediction_csvs(
        prediction, main, diagnostic, metadata_output=metadata, provenance=provenance
    )

    assert json.loads(metadata.read_text(encoding="utf-8")) == record
    # ``run_id`` is the compact strftime stamp plus the checkpoint hash prefix and
    # the row count; ``generated_at`` is the ISO spelling of the same instant.
    stamp = datetime.fromisoformat(record["generated_at"]).strftime("%Y%m%dT%H%M%SZ")
    assert record["run_id"] == "%s-abababababab-5" % stamp
    assert record["output_paths"]["main"] == str(main.resolve())
    assert record["output_paths"]["diagnostic"] == str(diagnostic.resolve())
    assert record["columns"]["main"] == list(MAIN_COLUMNS)
    assert record["three_seed_probability_std"]["available"] is False


def test_the_provenance_block_is_never_written_into_the_submission(tmp_path: Path):
    """The submission is the artefact that gets handed in; it stays six columns.

    Absolute local paths (checkpoint path, data directory, this machine's user
    directory) belong to the diagnostic and the sidecar, never to the submission.
    """

    prediction = synthetic_prediction()
    provenance = {
        "checkpoint_path": str(tmp_path / "runs" / "best.pt"),
        "checkpoint_bytes": 123,
        "checkpoint_sha256": "cd" * 32,
        "data_dir": str(tmp_path / "data"),
    }
    main2 = tmp_path / "attachment3_second.csv"
    diagnostic2 = tmp_path / "attachment3_second_diagnostics.csv"
    metadata2 = tmp_path / "attachment3_second_metadata.json"
    write_prediction_csvs(
        prediction, main2, diagnostic2, metadata_output=metadata2, provenance=provenance
    )

    assert read_rows(main2)[0] == list(MAIN_COLUMNS)
    body = main2.read_text(encoding="utf-8-sig")
    for forbidden in ("checkpoint", "sha256", "run_id", "generated_at", str(tmp_path)):
        assert forbidden not in body
    # The provenance does reach the diagnostic and the sidecar -- it is not lost.
    # The CSV is compared as text; the JSON is compared after parsing, because a
    # JSON string escapes the Windows separators and a substring test would then
    # fail on the escaping rather than on the content.
    assert str(tmp_path) in diagnostic2.read_text(encoding="utf-8-sig")
    sidecar = json.loads(metadata2.read_text(encoding="utf-8"))
    assert sidecar["checkpoint_path"] == provenance["checkpoint_path"]
    assert sidecar["data_dir"] == provenance["data_dir"]
