"""Contract tests for the split Attachment 3 outputs (submission + diagnostics).

Plan section 11 says the main submission file holds exactly six columns and the
Text/Audio/Vision observation rates go to a separately saved diagnostic file.
These tests pin that contract, and pin that splitting the old nine-column writer
into the pair of files loses nothing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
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
    SEED_STD_COLUMNS,
    _write_rows,
    arguments,
    default_diagnostic_output,
    default_metadata_output,
    file_sha256,
    validate_prediction,
    write_prediction_csvs,
)

# Deliberately spelled out again (not read off the module) so that a future edit
# which re-appends a rate column to the main file breaks the pin.
MAIN_HEADER = [
    "sample_id",
    "predicted_annotation",
    "predicted_label",
    "prob_negative",
    "prob_neutral",
    "prob_positive",
]
# The four columns the pre-split writer emitted, which the diagnostic file
# still begins with (positions 1..3 are the rates, unchanged).
DIAGNOSTIC_DATA_HEADER = [
    "sample_id",
    "text_observed_rate",
    "audio_observed_rate",
    "vision_observed_rate",
]
# Deliberately spelled out again (not read off the module) so the provenance
# block cannot drift or lose a field unnoticed.
PROVENANCE_HEADER = [
    "run_id",
    "generated_at",
    "checkpoint_path",
    "checkpoint_bytes",
    "checkpoint_sha256",
    "data_dir",
    "row_count",
    "main_output_path",
    "diagnostic_output_path",
]
DIAGNOSTIC_HEADER = DIAGNOSTIC_DATA_HEADER + ["classification_entropy"] + PROVENANCE_HEADER

DEFAULT_IDS = ["01", "02", "03", "04"]


def synthetic_prediction(ids=None) -> dict:
    """Synthetic arrays shaped like ``predict_loader`` output, no model needed."""

    ids = list(DEFAULT_IDS if ids is None else ids)
    rows = len(ids)
    probabilities = np.empty((rows, 3), dtype=float)
    for index in range(rows):
        probabilities[index] = [0.1 + 0.05 * index, 0.6 - 0.07 * index, 0.3 + 0.02 * index]
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    observed = (np.arange(1, rows * 3 + 1, dtype=float) / float(rows * 3)).reshape(rows, 3)
    return {
        "sample_id": ids,
        "probabilities": probabilities,
        "regression_prediction": np.linspace(-1.5, 1.5, rows),
        "observed_rate": observed,
    }


def write_pair(tmp_path: Path, prediction: dict):
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    write_prediction_csvs(prediction, main, diagnostic)
    return main, diagnostic


def read_rows(path: Path) -> list:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.reader(stream))


def write_legacy_single_file(path: Path, prediction: dict) -> None:
    """Write exactly what the previous nine-column single-file writer emitted."""

    probabilities = prediction["probabilities"]
    labels = prediction["regression_prediction"]
    observed = prediction["observed_rate"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(list(MAIN_HEADER) + list(DIAGNOSTIC_DATA_HEADER[1:]))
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


def valid_prediction(rows: int = 30) -> dict:
    probabilities = np.full((rows, 3), 1.0 / 3.0)
    return {
        "sample_id": ["%02d" % index for index in range(1, rows + 1)],
        "probabilities": probabilities,
        "regression_prediction": np.linspace(-2.0, 2.0, rows),
        "observed_rate": np.ones((rows, 3)),
    }


def test_main_file_has_exactly_the_six_contract_columns(tmp_path: Path):
    prediction = synthetic_prediction()
    main, _ = write_pair(tmp_path, prediction)
    rows = read_rows(main)

    assert rows[0] == MAIN_HEADER
    assert list(MAIN_COLUMNS) == MAIN_HEADER
    assert len(rows[0]) == 6
    assert all(len(row) == 6 for row in rows[1:])
    # A re-appended rate column (or any other extra) must fail here.
    assert not any("observed_rate" in name for name in rows[0])
    assert set(rows[0]) == set(MAIN_HEADER)


def test_main_file_values_are_the_predictions(tmp_path: Path):
    prediction = synthetic_prediction()
    main, _ = write_pair(tmp_path, prediction)
    rows = read_rows(main)

    assert len(rows) == len(prediction["sample_id"]) + 1
    for index, row in enumerate(rows[1:]):
        assert row[0] == prediction["sample_id"][index]
        assert row[1] == CLASS_NAMES[int(np.argmax(prediction["probabilities"][index]))]
        assert float(row[2]) == pytest.approx(float(prediction["regression_prediction"][index]))
        assert [float(value) for value in row[3:]] == pytest.approx(
            list(prediction["probabilities"][index])
        )


def test_diagnostic_file_holds_the_three_rates_keyed_by_sample_id(tmp_path: Path):
    prediction = synthetic_prediction()
    _, diagnostic = write_pair(tmp_path, prediction)
    rows = read_rows(diagnostic)

    assert rows[0] == DIAGNOSTIC_HEADER
    assert rows[0][:4] == DIAGNOSTIC_DATA_HEADER
    assert len(rows[0]) == 4 + 1 + len(PROVENANCE_HEADER)
    assert len(rows) == len(prediction["sample_id"]) + 1
    for index, row in enumerate(rows[1:]):
        assert row[0] == prediction["sample_id"][index]
        # The three rates keep the positions they had before the split; the
        # entropy and provenance columns were appended after them.
        assert [float(value) for value in row[1:4]] == pytest.approx(
            list(prediction["observed_rate"][index])
        )


def test_splitting_the_old_single_file_loses_nothing(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic = write_pair(tmp_path, prediction)
    main_rows = read_rows(main)
    diagnostic_rows = read_rows(diagnostic)

    legacy_path = tmp_path / "legacy_single_file.csv"
    write_legacy_single_file(legacy_path, prediction)
    legacy = read_rows(legacy_path)
    # Header: the pair covers the old header exactly, sample_id once per file.
    # The diagnostic file has since grown entropy + provenance columns, so the
    # legacy slice is its first three cells -- the rates, in the old order.
    assert legacy[0] == main_rows[0] + diagnostic_rows[0][1:4]
    # Every field the old writer emitted is still present, per sample, in order.
    assert len(legacy) - 1 == len(main_rows) - 1 == len(diagnostic_rows) - 1
    for old_row, main_row, diagnostic_row in zip(legacy[1:], main_rows[1:], diagnostic_rows[1:]):
        assert old_row == list(main_row) + list(diagnostic_row[1:4])
    # And the appended columns really are additions, not replacements.
    assert diagnostic_rows[0][1:4] == DIAGNOSTIC_DATA_HEADER[1:]
    assert len(diagnostic_rows[0]) > len(legacy[0]) - len(MAIN_HEADER) + 1


def test_default_diagnostic_output_sits_beside_the_main_output():
    output = Path("q2_artifacts") / "submission" / "attachment3_predictions.csv"
    assert default_diagnostic_output(output) == (
        Path("q2_artifacts") / "submission" / "attachment3_predictions_diagnostics.csv"
    )
    assert default_diagnostic_output(output).parent == output.parent
    assert default_diagnostic_output(Path("out.CSV")) == Path("out_diagnostics.CSV")


def test_rows_stay_in_the_sample_order_given(tmp_path: Path):
    ids = ["03", "01", "30", "02"]
    assert ids != sorted(ids)
    prediction = synthetic_prediction(ids=ids)
    main, diagnostic = write_pair(tmp_path, prediction)

    assert [row[0] for row in read_rows(main)[1:]] == ids
    assert [row[0] for row in read_rows(diagnostic)[1:]] == ids


def test_validator_still_accepts_the_locked_30_row_output():
    validate_prediction(valid_prediction())


def test_validator_still_rejects_29_rows():
    with pytest.raises(ValueError, match="30 unique rows"):
        validate_prediction(valid_prediction(rows=29))


def test_validator_still_rejects_31_rows():
    with pytest.raises(ValueError, match="30 unique rows"):
        validate_prediction(valid_prediction(rows=31))


def test_validator_still_rejects_duplicate_ids():
    prediction = valid_prediction()
    prediction["sample_id"][1] = prediction["sample_id"][0]
    with pytest.raises(ValueError, match="30 unique rows"):
        validate_prediction(prediction)


def test_validator_still_rejects_ids_in_the_wrong_format():
    prediction = valid_prediction()
    prediction["sample_id"] = ["%d" % index for index in range(1, 31)]  # 1..30, not 01..30
    with pytest.raises(ValueError, match="ordered"):
        validate_prediction(prediction)


# --------------------------------------------------------------------------- #
# D2 -- a colliding diagnostic path must never destroy the submission
# --------------------------------------------------------------------------- #


def test_writer_rejects_a_diagnostic_path_equal_to_the_output(tmp_path: Path):
    """Without the writer-level guard the 4-column diagnostic lands on the six-column submission."""

    prediction = synthetic_prediction()
    same = tmp_path / "attachment3_predictions.csv"

    with pytest.raises(ValueError, match="collide"):
        write_prediction_csvs(prediction, same, same)

    assert not same.exists()  # nothing at all was written
    assert list(tmp_path.iterdir()) == []


def test_writer_rejects_two_spellings_of_one_destination(tmp_path: Path):
    """The guard compares resolved paths, so '<dir>/../x' is still the same file as 'x'."""

    prediction = synthetic_prediction()
    output = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "nested" / ".." / "attachment3_predictions.csv"
    assert str(diagnostic) != str(output)

    with pytest.raises(ValueError, match="collide"):
        write_prediction_csvs(prediction, output, diagnostic)

    assert not output.exists()


def test_writer_rejects_a_metadata_path_colliding_with_an_output(tmp_path: Path):
    prediction = synthetic_prediction()
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"

    with pytest.raises(ValueError, match="collide"):
        write_prediction_csvs(prediction, main, diagnostic, metadata_output=diagnostic)

    assert list(tmp_path.iterdir()) == []


def test_argument_parsing_rejects_the_collision_before_any_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    """The failure must be reported at parse time, before any data or checkpoint is read."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "q2.infer_attachment3",
            "--data", str(tmp_path / "data"),
            "--normalizer", str(tmp_path / "normalizer.npz"),
            "--bert", "bert-base-uncased",
            "--checkpoint", str(tmp_path / "best.pt"),
            "--output", str(tmp_path / "out" / "attachment3_predictions.csv"),
            "--diagnostic-output",
            str(tmp_path / "out" / ".." / "out" / "attachment3_predictions.csv"),
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        arguments()

    assert exit_info.value.code == 2
    assert "collide" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []  # no directory created, no work done


def test_parser_resolves_the_default_destinations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "q2.infer_attachment3",
            "--data", str(tmp_path / "data"),
            "--normalizer", str(tmp_path / "normalizer.npz"),
            "--bert", "bert-base-uncased",
            "--checkpoint", str(tmp_path / "best.pt"),
            "--output", str(tmp_path / "attachment3_predictions.csv"),
        ],
    )

    args = arguments()

    assert args.diagnostic_output == default_diagnostic_output(args.output)
    assert args.metadata_output == default_metadata_output(args.output)
    assert args.force is False


# --------------------------------------------------------------------------- #
# D4 -- an existing output is never destroyed silently
# --------------------------------------------------------------------------- #


def test_existing_output_is_refused_not_silently_overwritten(tmp_path: Path):
    """mode='w' used to truncate the submission with no existence check and no message."""

    prediction = synthetic_prediction()
    main, diagnostic = write_pair(tmp_path, prediction)
    sentinel = "stale,submission\n"
    main.write_text(sentinel, encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_prediction_csvs(prediction, main, diagnostic)

    assert main.read_text(encoding="utf-8") == sentinel  # untouched
    assert read_rows(diagnostic)[1][0] == prediction["sample_id"][0]  # untouched too


def test_force_replaces_but_archives_what_was_there(tmp_path: Path):
    prediction = synthetic_prediction()
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    main.write_text("stale,submission\n", encoding="utf-8")
    diagnostic.write_text("stale,diagnostic\n", encoding="utf-8")

    result = write_prediction_csvs(prediction, main, diagnostic, force=True)

    archived = {entry["path"]: entry["archived_to"] for entry in result["archived"]}
    assert set(archived) == {str(main), str(diagnostic)}
    assert Path(archived[str(main)]).read_text(encoding="utf-8") == "stale,submission\n"
    assert Path(archived[str(diagnostic)]).read_text(encoding="utf-8") == "stale,diagnostic\n"
    assert all(".bak" in backup for backup in archived.values())
    assert read_rows(main)[0] == MAIN_HEADER  # the fresh submission, now in place


# --------------------------------------------------------------------------- #
# D3 -- atomic writes and verifiable provenance
# --------------------------------------------------------------------------- #


def test_atomic_write_leaves_no_partial_file_behind(tmp_path: Path):
    """mode='w' left a half-written CSV on disk whenever the row source raised."""

    target = tmp_path / "partial.csv"

    def rows():
        yield ["01", "ok"]
        raise RuntimeError("mid-write failure")

    with pytest.raises(RuntimeError, match="mid-write failure"):
        _write_rows(target, ["sample_id", "value"], rows())

    assert not target.exists()  # no truncated output
    assert list(tmp_path.iterdir()) == []  # and no temp file left behind


def test_failed_atomic_write_keeps_the_previous_file(tmp_path: Path):
    target = tmp_path / "keep.csv"
    _write_rows(target, ["a"], [["old"]])

    def rows():
        yield ["new"]
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _write_rows(target, ["a"], rows())

    assert read_rows(target) == [["a"], ["old"]]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["keep.csv"]


def test_a_successful_run_leaves_no_temp_files(tmp_path: Path):
    write_pair(tmp_path, synthetic_prediction())
    assert not [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")]


def test_file_sha256_is_a_real_sha256(tmp_path: Path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abc")
    assert file_sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_diagnostic_carries_the_run_provenance(tmp_path: Path):
    prediction = synthetic_prediction()
    provenance = {
        "checkpoint_path": str(tmp_path / "best.pt"),
        "checkpoint_bytes": 3145728,
        "checkpoint_sha256": "b" * 64,
        "data_dir": str(tmp_path / "data"),
    }
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"

    result = write_prediction_csvs(prediction, main, diagnostic, provenance=provenance)

    rows = read_rows(diagnostic)
    header = rows[0]
    assert header == list(DIAGNOSTIC_DATA_COLUMNS) + list(PROVENANCE_COLUMNS)
    for column in PROVENANCE_COLUMNS:
        assert column in header
    for row in rows[1:]:
        assert row[header.index("run_id")] == result["run_id"]
        assert row[header.index("checkpoint_path")] == provenance["checkpoint_path"]
        assert row[header.index("checkpoint_bytes")] == str(provenance["checkpoint_bytes"])
        assert row[header.index("checkpoint_sha256")] == provenance["checkpoint_sha256"]
        assert row[header.index("data_dir")] == provenance["data_dir"]
        assert row[header.index("row_count")] == str(len(prediction["sample_id"]))
        assert row[header.index("main_output_path")] == str(main.resolve())
        assert row[header.index("diagnostic_output_path")] == str(diagnostic.resolve())
        datetime.fromisoformat(row[header.index("generated_at")])
    # Two runs cannot share a run id: it mixes the instant with the checkpoint.
    assert result["run_id"].startswith(
        result["generated_at"].replace("-", "").replace(":", "")[:8]
    )


def test_provenance_metadata_names_both_output_paths(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic = write_pair(tmp_path, prediction)
    metadata = default_metadata_output(main)
    assert metadata.exists()
    record = json.loads(metadata.read_text(encoding="utf-8"))

    assert record["output_paths"]["main"] == str(main.resolve())
    assert record["output_paths"]["diagnostic"] == str(diagnostic.resolve())
    assert record["output_paths"]["metadata"] == str(metadata.resolve())
    assert record["row_count"] == len(prediction["sample_id"])
    for key in (
        "run_id",
        "generated_at",
        "checkpoint_path",
        "checkpoint_bytes",
        "checkpoint_sha256",
        "data_dir",
    ):
        assert key in record
    assert record["output_sha256"]["main"] == file_sha256(main)
    assert record["output_sha256"]["diagnostic"] == file_sha256(diagnostic)


# --------------------------------------------------------------------------- #
# The six-column contract survives every change above
# --------------------------------------------------------------------------- #


def test_main_file_still_holds_exactly_the_six_contract_columns(tmp_path: Path):
    prediction = synthetic_prediction()
    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    write_prediction_csvs(prediction, main, diagnostic, provenance={"data_dir": "d"})

    rows = read_rows(main)
    assert rows[0] == MAIN_HEADER
    assert list(MAIN_COLUMNS) == MAIN_HEADER
    assert len(rows[0]) == 6
    assert all(len(row) == 6 for row in rows[1:])
    assert "run_id" not in rows[0]
    assert "classification_entropy" not in rows[0]

    record = json.loads(default_metadata_output(main).read_text(encoding="utf-8"))
    assert record["columns"]["main"] == MAIN_HEADER
    # The diagnostic grew its own columns; the submission did not.
    assert len(read_rows(diagnostic)[0]) > len(MAIN_HEADER)


# --------------------------------------------------------------------------- #
# D5 -- the prognosis columns of plan section 11
# --------------------------------------------------------------------------- #


def test_classification_entropy_is_computed_from_the_probabilities(tmp_path: Path):
    prediction = synthetic_prediction()
    _, diagnostic = write_pair(tmp_path, prediction)
    rows = read_rows(diagnostic)
    index = rows[0].index("classification_entropy")

    for row, distribution in zip(rows[1:], prediction["probabilities"]):
        expected = float(-np.sum(distribution * np.log(distribution)))
        assert float(row[index]) == pytest.approx(expected, abs=1e-12)
    # ln(3) is the uniform maximum; every synthetic row is peaked, so below it.
    assert all(0.0 <= float(row[index]) <= np.log(3.0) for row in rows[1:])


def test_seed_std_columns_are_absent_unless_seeds_are_supplied(tmp_path: Path):
    prediction = synthetic_prediction()
    main, diagnostic = write_pair(tmp_path, prediction)

    header = read_rows(diagnostic)[0]
    assert not any("std" in column for column in header)
    availability = json.loads(default_metadata_output(main).read_text(encoding="utf-8"))[
        "three_seed_probability_std"
    ]
    assert availability["available"] is False
    # The reason has to say how the columns are obtained, not merely that they
    # are absent: the caller who supplies no per-seed passes is the only one who
    # will ever read it.
    assert "supply seed_predictions" in availability["reason"]


def test_seed_std_columns_appear_when_seed_predictions_are_supplied(tmp_path: Path):
    prediction = synthetic_prediction()
    seeds = []
    for offset in (0.0, 0.01, -0.01):
        member = synthetic_prediction()
        shifted = member["probabilities"] + offset
        member["probabilities"] = shifted / shifted.sum(axis=1, keepdims=True)
        seeds.append(member)

    main = tmp_path / "attachment3_predictions.csv"
    diagnostic = tmp_path / "attachment3_predictions_diagnostics.csv"
    write_prediction_csvs(prediction, main, diagnostic, seed_predictions=seeds)

    rows = read_rows(diagnostic)
    header = rows[0]
    expected = np.std([member["probabilities"] for member in seeds], axis=0)
    for row, values in zip(rows[1:], expected):
        got = [float(row[header.index(name)]) for name in SEED_STD_COLUMNS]
        assert got == pytest.approx(list(values))
    availability = json.loads(default_metadata_output(main).read_text(encoding="utf-8"))[
        "three_seed_probability_std"
    ]
    assert availability == {"available": True, "columns": list(SEED_STD_COLUMNS), "seeds": 3}
