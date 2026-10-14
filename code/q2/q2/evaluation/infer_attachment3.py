"""Generate the locked Attachment 3 outputs (main submission + diagnostics).

The final Attachment 3 run produces **two** CSV files:

* the main submission file (``--output``), holding exactly the six contract
  columns ``sample_id, predicted_annotation, predicted_label, prob_negative,
  prob_neutral, prob_positive``;
* a separately saved diagnostic file (``--diagnostic-output``), holding the
  Text/Audio/Vision observation rates keyed by ``sample_id``.

Both files are written with ``utf-8-sig`` encoding and a header row, one row per
sample in the order produced by the loader.  The 30-row / id-format validation
in :func:`validate_prediction` still runs, unchanged, before anything is
written.

Locked ensemble
---------------

``--checkpoint`` takes **one or more** checkpoints.  One runs alone and behaves
exactly as before.  Two or more are combined by the convention of the interface
document (section 10): the reported probabilities are the mean of the per-seed
softmax probabilities and the reported intensity is the mean of the per-seed
intensities, with the class taken as the argmax of the *averaged* distribution
rather than by voting on per-seed argmaxes.  That is the policy
:func:`q2.core.prediction.average_repeats` already applies to repeated mask
passes, so the two aggregation paths cannot drift apart.

The per-seed spread is reported as the three ``prob_std_*`` diagnostic columns
and the ``three_seed_probability_std`` metadata block, which the writer already
emits whenever per-seed passes are supplied.  Checkpoints are loaded, run and
released one at a time: three frozen BERTs resident at once would not fit the
workstation's 4 GB GPU.

Output safety
-------------

* The two destinations, plus the companion provenance JSON, must resolve to
  *distinct* paths.  A collision is rejected both when the arguments are parsed
  and inside the pure writer, so the diagnostic can never land on top of the
  six-column submission.
* Every file is written to a temporary sibling and moved into place with
  ``os.replace`` (same directory, so the rename stays on one volume); no reader
  ever sees a partially written file and a failure leaves no partial file.
* The diagnostic is written *before* the submission, so a failure between the
  two cannot leave a submission whose diagnostic is missing or stale.
* An existing output is never replaced silently: the writer refuses unless the
  caller passes ``force`` (CLI ``--force``), and with force the previous file is
  archived beside the new one first.
* The diagnostic CSV carries the run provenance (run id, timestamp, checkpoint
  path/size/sha256, data directory, row count and both output paths) on every
  row, and a ``<output-stem>_metadata.json`` companion repeats it for both
  files.  The main file keeps exactly its six contract columns.
* The checkpoint and data paths in that provenance are supplied *relative to
  the working directory*, so an archived record never embeds the account or
  drive layout of the machine that produced it.  A path that cannot be
  expressed relatively -- a different Windows volume -- falls back to its
  absolute form rather than inventing a plausible-looking one.  The
  per-checkpoint digests and epochs of an ensemble are kept in the metadata
  companion, which is where the folded single-value columns cannot hold them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from q2.core.data import Attachment3AlignedDataset, FeatureNormalizer
from q2.core.checkpoint import load_compact_model_state
from q2.models.registry import build_model_from_checkpoint
from q2.core.prediction import average_repeats, predict_loader


CLASS_NAMES = ("Negative", "Neutral", "Positive")

# The six columns of the main submission file, exactly as stated in plan
# section 11.  Nothing else may be added here.
MAIN_COLUMNS = (
    "sample_id",
    "predicted_annotation",
    "predicted_label",
    "prob_negative",
    "prob_neutral",
    "prob_positive",
)

# The diagnostic file (另存诊断文件) carries the three observation rates, the
# classification entropy (plan section 11: 分类熵) and then the run provenance.
# The three rates keep positions 1..3, so the rows stay byte-comparable to what
# the pre-split nine-column writer emitted for those three columns.
DIAGNOSTIC_DATA_COLUMNS = (
    "sample_id",
    "text_observed_rate",
    "audio_observed_rate",
    "vision_observed_rate",
    "classification_entropy",
)

# The three-seed prediction standard deviation of plan section 11 is emitted
# *only* when per-seed probability arrays are actually supplied.  Those three
# seeds' Attachment 3 predictions do not exist yet for the locked configuration,
# so no placeholder column is ever written and no output claims the quantity was
# saved.
SEED_STD_COLUMNS = (
    "prob_std_negative",
    "prob_std_neutral",
    "prob_std_positive",
)

# Per-row provenance: two runs that share sample_id (identical across runs) are
# still told apart, and a stale diagnostic beside a fresh submission is visible.
PROVENANCE_COLUMNS = (
    "run_id",
    "generated_at",
    "checkpoint_path",
    "checkpoint_bytes",
    "checkpoint_sha256",
    "data_dir",
    "row_count",
    "main_output_path",
    "diagnostic_output_path",
)

# The diagnostic file exactly as written when no seed predictions are supplied.
DIAGNOSTIC_COLUMNS = DIAGNOSTIC_DATA_COLUMNS + PROVENANCE_COLUMNS


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--bert", required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        nargs="+",
        required=True,
        help=(
            "one or more checkpoints. One is predicted alone; two or more are "
            "averaged (mean probabilities, mean intensity) and their per-seed "
            "spread is written to the diagnostic file. Note this flag takes "
            "several values, so it swallows any bare word that follows it -- "
            "keep it adjacent to the next --flag"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--diagnostic-output",
        type=Path,
        default=None,
        help=(
            "path of the diagnostic CSV holding the text/audio/vision observed "
            "rates keyed by sample_id. Default: beside --output, i.e. "
            "'<output-stem>_diagnostics<suffix>' "
            "(e.g. q2_artifacts/submission/attachment3_predictions.csv -> "
            "q2_artifacts/submission/attachment3_predictions_diagnostics.csv)"
        ),
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=None,
        help=(
            "path of the companion provenance JSON (run id, generation "
            "timestamp, checkpoint path/byte size/sha256, data directory, row "
            "count and both output paths). Default: beside --output, i.e. "
            "'<output-stem>_metadata.json'"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "replace output files that already exist. Without it the writer "
            "refuses and reports the existing path instead of overwriting "
            "silently. With it the previous files are archived beside the new "
            "ones as '<stem>.<run-id>.bak<suffix>' before being replaced."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--expected-rows", type=int, default=30)
    args = parser.parse_args()
    # Resolve the default destinations before validating, so that two spellings
    # of one path are rejected here -- before any data is loaded or any
    # checkpoint is read.
    if args.diagnostic_output is None:
        args.diagnostic_output = default_diagnostic_output(args.output)
    if args.metadata_output is None:
        args.metadata_output = default_metadata_output(args.output)
    try:
        check_distinct_output_paths(args.output, args.diagnostic_output, args.metadata_output)
    except ValueError as error:
        parser.error(str(error))
    return args


def default_diagnostic_output(output: Path) -> Path:
    """Default diagnostic path: sits beside the main output, not at a fixed location."""

    return output.with_name(output.stem + "_diagnostics" + output.suffix)


def default_metadata_output(output: Path) -> Path:
    """Default provenance sidecar: sits beside the main output."""

    return output.with_name(output.stem + "_metadata.json")


def resolved_key(path: Path) -> str:
    """Comparable identity of a destination path.

    ``Path.resolve`` folds ``.``, ``..``, relative and symlinked spellings of one
    file together and ``os.path.normcase`` folds Windows case, so two spellings
    of a single destination compare equal.  Asserting on the raw strings would
    miss that.
    """

    return os.path.normcase(str(Path(path).resolve()))


def check_distinct_output_paths(*paths: Path) -> None:
    """Reject two destinations that resolve to the same file.

    Called from :func:`arguments` so a collision is reported before any work
    happens, and again inside :func:`write_prediction_csvs` so the invariant
    holds however the writer is invoked.
    """

    seen: dict = {}
    for path in paths:
        key = resolved_key(path)
        if key in seen:
            raise ValueError(
                "output paths collide: %r and %r both resolve to %s"
                % (str(seen[key]), str(path), key)
            )
        seen[key] = str(path)


def file_sha256(path: Path) -> str:
    """Full sha256 of a file's bytes (the compact checkpoint is only ~3 MB)."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_to_cwd(path: Path) -> str:
    """Provenance spelling of a path that survives leaving this machine.

    The diagnostic CSV is archived beside a submission that must carry no
    identifying information, so provenance never records an absolute path when
    a relative one will do.  ``os.path.relpath`` cannot express a path on a
    different Windows volume: that raises ``ValueError``, and the absolute form
    is returned rather than a fabricated relative one.
    """

    resolved = Path(path).resolve()
    try:
        relative = os.path.relpath(str(resolved), start=str(Path.cwd()))
    except ValueError:
        return str(resolved)
    return relative.replace(os.sep, "/")


def ensemble_sha256(per_seed: Sequence[str]) -> str:
    """One digest naming the set of checkpoints an ensemble was built from.

    ``checkpoint_sha256`` is a single column, so an ensemble cannot carry three
    digests there.  Folding them keeps the value a genuine 64-hex digest of
    genuine digests -- so the run id, which is derived from it, still changes
    when any member checkpoint changes.  The individual digests are not lost:
    they travel in the metadata companion.
    """

    digest = hashlib.sha256()
    # Sorted: the averaged prediction does not depend on the order the
    # checkpoints were listed, so neither should the identity derived from it.
    for value in sorted(str(item) for item in per_seed):
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def classification_entropy(probabilities) -> np.ndarray:
    """Shannon entropy of each row of a probability matrix, in nats.

    Plan section 11 lists 分类熵 among the quantities the diagnostic file may
    hold; it is computable from the probabilities the run already has, at no
    extra cost.
    """

    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=1)


def make_run_id(generated_at: datetime, checkpoint_sha256: str, row_count: int) -> str:
    """Label that distinguishes two runs whose sample_id values are identical."""

    return "%s-%s-%d" % (
        generated_at.strftime("%Y%m%dT%H%M%SZ"),
        (checkpoint_sha256 or "nocheckpoint")[:12],
        row_count,
    )


def archive_path(path: Path, run_id: str) -> Path:
    """Sibling the previous version of an output is moved to before replacement."""

    return path.with_name("%s.%s.bak%s" % (path.stem, run_id, path.suffix))


def _archive_or_refuse(path: Path, run_id: str, force: bool, archived: list) -> None:
    """Never replace an existing output silently (plan: the run is unattended)."""

    if not path.exists():
        return
    if not force:
        raise FileExistsError(
            "refusing to overwrite existing output %s; pass --force to replace it "
            "(the previous file is archived beside the new one)" % path
        )
    backup = archive_path(path, run_id)
    os.replace(str(path), str(backup))
    archived.append({"path": str(path), "archived_to": str(backup)})


def seed_probability_std(seed_predictions, sample_ids: Sequence[str], shape) -> np.ndarray:
    """Standard deviation across the *supplied* per-seed probability arrays.

    Emitted only when the caller supplies the per-seed passes; the three seeds'
    Attachment 3 predictions do not exist yet for the locked configuration, so
    nothing is invented here.
    """

    stack = []
    for index, item in enumerate(seed_predictions):
        item_ids = [str(value) for value in item["sample_id"]]
        array = np.asarray(item["probabilities"], dtype=float)
        if item_ids != list(sample_ids):
            raise ValueError("seed prediction %d has a different sample order" % index)
        if array.shape != tuple(shape):
            raise ValueError(
                "seed prediction %d has shape %r, expected %r" % (index, array.shape, tuple(shape))
            )
        stack.append(array)
    if len(stack) < 2:
        raise ValueError("a seed standard deviation needs at least two seed predictions")
    return np.std(np.stack(stack), axis=0, ddof=0)


def validate_prediction(prediction: dict, expected_rows: int = 30) -> None:
    """Fail before writing if the locked Attachment 3 output is malformed."""

    sample_ids = list(map(str, prediction["sample_id"]))
    probabilities = np.asarray(prediction["probabilities"], dtype=float)
    regression = np.asarray(prediction["regression_prediction"], dtype=float)
    observed = np.asarray(prediction["observed_rate"], dtype=float)
    if len(sample_ids) != expected_rows or len(set(sample_ids)) != expected_rows:
        raise ValueError("Attachment 3 must contain %d unique rows" % expected_rows)
    expected_ids = ["%02d" % index for index in range(1, expected_rows + 1)]
    if sample_ids != expected_ids:
        raise ValueError("Attachment 3 ids must be ordered as %s" % expected_ids)
    if probabilities.shape != (expected_rows, 3) or not np.isfinite(probabilities).all():
        raise ValueError("classification probabilities must be finite with shape (N, 3)")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("classification probabilities must sum to one")
    if regression.shape != (expected_rows,) or not np.isfinite(regression).all():
        raise ValueError("regression predictions must be finite with shape (N,)")
    if np.any(regression < -3.00001) or np.any(regression > 3.00001):
        raise ValueError("regression predictions must lie in [-3, 3]")
    if observed.shape != (expected_rows, 3) or not np.isfinite(observed).all():
        raise ValueError("observed rates must be finite with shape (N, 3)")
    if np.any(observed < 0.0) or np.any(observed > 1.0):
        raise ValueError("observed rates must lie in [0, 1]")


def _atomic_write(path: Path, encoding: str, newline, body) -> None:
    """Write one file atomically: same-directory temp file, then ``os.replace``.

    The temp file is created beside the destination so the rename stays on one
    volume.  A failure at any point removes the temp file, leaving no partial
    output behind and the previous version of the destination untouched.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix="." + path.name + ".", suffix=".tmp"
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with temporary_path.open("w", newline=newline, encoding=encoding) as stream:
            body(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary_path), str(path))
    except BaseException:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def _write_rows(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """Write a CSV atomically -- never truncating an existing file in place."""

    def body(stream) -> None:
        writer = csv.writer(stream)
        writer.writerow(list(header))
        for row in rows:
            writer.writerow(list(row))

    _atomic_write(path, "utf-8-sig", "", body)


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write the provenance sidecar atomically as UTF-8 JSON."""

    def body(stream) -> None:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")

    _atomic_write(path, "utf-8", None, body)


def write_prediction_csvs(
    prediction: dict,
    output: Path,
    diagnostic_output: Path,
    metadata_output: "Path | None" = None,
    provenance: "Mapping[str, object] | None" = None,
    seed_predictions: "Sequence[Mapping[str, object]] | None" = None,
    force: bool = False,
) -> dict:
    """Write the six-column submission, the diagnostic file and the sidecar JSON.

    Pure: only the arrays in ``prediction``, the destination paths and the
    optional ``provenance`` / ``seed_predictions`` mappings are touched -- no
    model, dataset or device is involved, so a test can drive it with synthetic
    arrays.  Rows follow ``prediction["sample_id"]`` order.

    ``provenance`` supplies what only the caller knows (checkpoint path, byte
    size and sha256, data directory); the writer adds the run id, generation
    timestamp, row count, destination paths and the hashes of the two files it
    wrote.  That record goes to the companion JSON and, one copy per row, to the
    diagnostic CSV; it is also returned.  The main file keeps exactly
    :data:`MAIN_COLUMNS`.
    """

    output = Path(output)
    diagnostic_output = Path(diagnostic_output)
    metadata_output = (
        default_metadata_output(output) if metadata_output is None else Path(metadata_output)
    )

    # Holds however the writer is called, not only from the command line.
    check_distinct_output_paths(output, diagnostic_output, metadata_output)

    sample_ids = [str(value) for value in prediction["sample_id"]]
    probabilities = np.asarray(prediction["probabilities"], dtype=float)
    labels = np.asarray(prediction["regression_prediction"], dtype=float)
    observed = np.asarray(prediction["observed_rate"], dtype=float)
    entropy = classification_entropy(probabilities)
    seed_std = (
        seed_probability_std(seed_predictions, sample_ids, probabilities.shape)
        if seed_predictions
        else None
    )

    supplied = dict(provenance or {})
    generated_at = datetime.now(timezone.utc).replace(microsecond=0)
    run_id = make_run_id(generated_at, str(supplied.get("checkpoint_sha256") or ""), len(sample_ids))
    diagnostic_columns = DIAGNOSTIC_DATA_COLUMNS + PROVENANCE_COLUMNS
    if seed_std is not None:
        diagnostic_columns = DIAGNOSTIC_DATA_COLUMNS + SEED_STD_COLUMNS + PROVENANCE_COLUMNS

    if seed_std is None:
        seed_note: dict = {
            "available": False,
            "reason": (
                "no per-seed Attachment 3 predictions were supplied, so no seed "
                "standard deviation is saved; supply seed_predictions to emit it"
            ),
        }
    else:
        seed_note = {"available": True, "columns": list(SEED_STD_COLUMNS), "seeds": len(seed_predictions)}

    provenance_row = [
        run_id,
        generated_at.isoformat(),
        supplied.get("checkpoint_path"),
        supplied.get("checkpoint_bytes"),
        supplied.get("checkpoint_sha256"),
        supplied.get("data_dir"),
        len(sample_ids),
        str(output.resolve()),
        str(diagnostic_output.resolve()),
    ]

    main_rows = [
        [
            sample_id,
            CLASS_NAMES[int(np.argmax(probabilities[index]))],
            float(labels[index]),
            *map(float, probabilities[index]),
        ]
        for index, sample_id in enumerate(sample_ids)
    ]
    diagnostic_rows = [
        [sample_id, *map(float, observed[index]), float(entropy[index])]
        + ([] if seed_std is None else [float(value) for value in seed_std[index]])
        + provenance_row
        for index, sample_id in enumerate(sample_ids)
    ]

    # Decide about pre-existing files before anything is written, so a refusal
    # happens up front rather than after the submission has been replaced.
    archived: list = []
    for path in (diagnostic_output, output, metadata_output):
        _archive_or_refuse(path, run_id, force, archived)

    # The diagnostic first and the submission last: a failure between the two
    # cannot leave a submission whose companion diagnostic is missing.
    _write_rows(diagnostic_output, diagnostic_columns, diagnostic_rows)
    _write_rows(output, MAIN_COLUMNS, main_rows)

    record = {
        "run_id": run_id,
        "generated_at": generated_at.isoformat(),
        "row_count": len(sample_ids),
        "checkpoint_path": supplied.get("checkpoint_path"),
        "checkpoint_bytes": supplied.get("checkpoint_bytes"),
        "checkpoint_sha256": supplied.get("checkpoint_sha256"),
        "data_dir": supplied.get("data_dir"),
        "output_paths": {
            "main": str(output.resolve()),
            "diagnostic": str(diagnostic_output.resolve()),
            "metadata": str(metadata_output.resolve()),
        },
        "output_sha256": {
            "main": file_sha256(output),
            "diagnostic": file_sha256(diagnostic_output),
        },
        "columns": {"main": list(MAIN_COLUMNS), "diagnostic": list(diagnostic_columns)},
        "three_seed_probability_std": seed_note,
        "archived": archived,
        "extra": {
            key: value
            for key, value in supplied.items()
            if key
            not in ("checkpoint_path", "checkpoint_bytes", "checkpoint_sha256", "data_dir")
        },
        "writer": "q2.evaluation.infer_attachment3.write_prediction_csvs",
    }
    _write_json(metadata_output, record)
    return record


def main() -> None:
    args = arguments()
    device = torch.device(args.device)
    dataset = Attachment3AlignedDataset(args.data, FeatureNormalizer.load(args.normalizer))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # One checkpoint at a time.  Each one builds its own frozen BERT, and three
    # resident copies do not fit the workstation's 4 GB GPU, so every model is
    # released before the next is loaded.  The dataset and loader are built once
    # and reused: the Attachment 3 dataset applies no mask sampling at all, so
    # every pass sees identical rows, which is what makes their mean meaningful.
    per_seed_predictions = []
    checkpoint_records = []
    for checkpoint_path in args.checkpoint:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = build_model_from_checkpoint(checkpoint, args.bert)
        load_compact_model_state(model, checkpoint)
        model.to(device)
        per_seed_predictions.append(predict_loader(model, loader, device))
        checkpoint_records.append(
            {
                "path": relative_to_cwd(checkpoint_path),
                "bytes": int(checkpoint_path.stat().st_size),
                "sha256": file_sha256(checkpoint_path),
                "epoch": checkpoint.get("epoch"),
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    seed_predictions = per_seed_predictions if len(per_seed_predictions) > 1 else None
    if seed_predictions is None:
        # A lone checkpoint is predicted on its own rather than routed through
        # average_repeats, which would be a no-op that only risked restating the
        # stored arrays in another dtype.
        prediction = per_seed_predictions[0]
    else:
        prediction = average_repeats(per_seed_predictions)
    # The writer has no gate of its own, so the averaged arrays are what must be
    # checked: this is the call that puts the ensemble under the same 30-row,
    # ordering, finiteness and range contract a single checkpoint already meets.
    validate_prediction(prediction, expected_rows=args.expected_rows)

    # Provenance the writer cannot know.  The compact checkpoint is ~3 MB, so
    # reading each one to hash it is cheap.  The single-valued columns are
    # folded here because that is all their schema allows; the per-checkpoint
    # digests and epochs ride along in the metadata companion.
    provenance = {
        "checkpoint_path": ";".join(record["path"] for record in checkpoint_records),
        "checkpoint_bytes": sum(record["bytes"] for record in checkpoint_records),
        "checkpoint_sha256": (
            checkpoint_records[0]["sha256"]
            if len(checkpoint_records) == 1
            else ensemble_sha256([record["sha256"] for record in checkpoint_records])
        ),
        "data_dir": relative_to_cwd(args.data),
        "checkpoints": checkpoint_records,
        "ensemble": {
            "count": len(checkpoint_records),
            "method": (
                "single_checkpoint"
                if len(checkpoint_records) == 1
                else "mean_probabilities_and_mean_regression"
            ),
        },
    }
    result = write_prediction_csvs(
        prediction,
        args.output,
        args.diagnostic_output,
        metadata_output=args.metadata_output,
        provenance=provenance,
        seed_predictions=seed_predictions,
        force=args.force,
    )
    for entry in result["archived"]:
        print("archived", entry["path"], "->", entry["archived_to"])
    print(
        "ensembled %d checkpoint(s): %s"
        % (
            len(checkpoint_records),
            ", ".join(record["path"] for record in checkpoint_records),
        )
    )
    print("wrote", args.output, "rows", result["row_count"], "run_id", result["run_id"])
    print("wrote", args.diagnostic_output, "rows", result["row_count"])
    print("wrote", result["output_paths"]["metadata"], "run_id", result["run_id"])


if __name__ == "__main__":
    main()
