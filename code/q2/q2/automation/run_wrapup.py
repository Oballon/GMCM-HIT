"""Generate the derived artefacts once the training queue has drained.

The queue finishes in the small hours, and every artefact the paper needs --
prediction dumps, the unified bank re-evaluation, the controlled-scenario CSV,
the tables, the figures and the error attribution -- is derived from the
checkpoints it leaves behind.
Producing them by hand the next morning leaves the GPU idle overnight, which on
a one-GPU workstation is the most expensive mistake available.

This waits for the queue's own completion markers, refuses to run against a
partial queue, and then runs the chain in dependency order.

    python -m q2.run_wrapup --wait-hours 10

Refusing on a partial queue is deliberate.  The three renderers will happily
consume predictions from an older, smaller run set and emit a complete-looking
report describing experiments that never finished; a missing table is far
cheaper to notice than a plausible wrong one.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

from q2.run_queue import Job, default_jobs, is_complete
from q2.schedule_after import running_training_jobs


#: Directories under ``runs/`` whose checkpoints are real but are not reported
#: models.  The CMAD teacher is distilled *from*, never scored.
NON_REPORTED_PREFIXES = ("cmad_teacher",)

DEFAULT_POLL_SECONDS = 60.0


@dataclass(frozen=True)
class Step:
    """One command in the wrap-up chain.

    ``required`` marks the two steps that *produce* the arrays everything else
    reads.  A failed producer makes every later artefact describe stale inputs,
    so the chain stops.  A failed renderer only costs its own output, so the
    chain continues and the summary records the loss.
    """

    name: str
    module: str
    arguments: Tuple[str, ...] = ()
    required: bool = False


def reported_runs(runs: Path, prefixes: Sequence[str] = NON_REPORTED_PREFIXES) -> Tuple[str, ...]:
    """Run directory names that have a checkpoint and are reported models."""

    names = []
    for directory in sorted(Path(runs).iterdir()):
        if not directory.is_dir():
            continue
        if not (directory / "best.pt").exists():
            continue
        if any(directory.name.startswith(prefix) for prefix in prefixes):
            continue
        names.append(directory.name)
    return tuple(names)


def incomplete_jobs(runs: Path, jobs: Sequence[Job]) -> Tuple[Job, ...]:
    """Queue jobs that have not dropped their completion marker."""

    return tuple(job for job in jobs if not is_complete(runs, job))


#: report_tables, report_figures and error_analysis all default their
#: --bank-reeval / --reeval to this exact path.  Writing the re-evaluation
#: anywhere else leaves this path holding a stale file -- one that still carries
#: quarantined runs -- and every manual invocation that relies on the default
#: then reads it silently.  The chain writes here so that is not possible.
DEFAULT_BANK_REEVAL = Path("q2_artifacts/bank_reeval.csv")


def build_steps(args: argparse.Namespace) -> Tuple[Step, ...]:
    """The chain, in dependency order.

    ``--only`` is placed last in the dump step: it takes ``nargs="*"`` and would
    otherwise swallow the flags that follow it.
    """

    runs = reported_runs(args.runs)
    reeval = DEFAULT_BANK_REEVAL
    predictions = args.predictions
    shared = (
        "--data", str(args.data),
        "--bert", str(args.bert),
        "--bert-cache", str(args.bert_cache),
        "--normalizer", str(args.normalizer),
    )
    return (
        Step(
            "dump_predictions",
            "q2.dump_predictions",
            (
                "--runs", str(args.runs),
                "--bank", str(args.mask_bank),
                "--output", str(predictions),
            ) + shared + ("--only",) + runs,
            required=True,
        ),
        Step(
            "reeval_mask_bank",
            "q2.reeval_mask_bank",
            (
                "--runs", str(args.runs),
                "--bank", str(args.mask_bank),
                "--output", str(reeval),
            ) + shared,
            required=True,
        ),
        Step(
            "evaluate_controlled",
            "q2.evaluate_controlled",
            (
                # The locked main-model checkpoint: plan section 8 fixes the
                # controlled scenarios to one locked configuration, and
                # report_figures draws items 12.6-12.9 from this CSV.  It is
                # NOT required, so a failure costs those four figures rather
                # than the tables and error attribution behind it.
                "--data", str(args.data),
                "--normalizer", str(args.normalizer),
                "--bert", str(args.bert),
                "--checkpoint", str(args.runs / "mtp_prmf_seed1111" / "best.pt"),
                "--output", str(args.reports / "controlled_scenarios.csv"),
            ),
        ),
        Step(
            "report_tables",
            "q2.report_tables",
            (
                "--predictions", str(predictions),
                "--bank-reeval", str(reeval),
                "--output", str(args.reports / "tables"),
            ),
        ),
        Step(
            "report_figures",
            "q2.report_figures",
            (
                "--predictions", str(predictions),
                "--runs", str(args.runs),
                "--bank-reeval", str(reeval),
                "--data", str(args.data),
                "--outdir", str(args.reports / "figures"),
            ),
        ),
        Step(
            "error_analysis",
            "q2.error_analysis",
            (
                "--predictions", str(predictions),
                "--reeval", str(reeval),
                "--output", str(args.reports / "errors"),
                "--figures", str(args.reports / "figures"),
            ),
        ),
    )


def command(step: Step) -> list:
    return [sys.executable, "-m", step.module, *step.arguments]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("E题数据/附件2-数据集特征文件/aligned_50.pkl"))
    parser.add_argument("--bert", type=Path, default=Path("q2_artifacts/bert-base-uncased"))
    parser.add_argument("--bert-cache", type=Path, default=Path("q2_artifacts/bert_cache"))
    parser.add_argument("--normalizer", type=Path, default=Path("q2_artifacts/normalizer.npz"))
    parser.add_argument("--mask-bank", type=Path, default=Path("q2_artifacts/valid_mask_bank.npz"))
    parser.add_argument("--runs", type=Path, default=Path("q2_artifacts/runs"))
    parser.add_argument("--predictions", type=Path, default=Path("q2_artifacts/predictions"))
    parser.add_argument("--reports", type=Path, default=Path("q2_artifacts/report"))
    parser.add_argument("--teacher", type=Path, default=Path("q2_artifacts/runs/cmad_teacher_seed1111/best.pt"))
    parser.add_argument("--log-dir", type=Path, default=Path("train_logs"))
    parser.add_argument(
        "--wait-hours",
        type=float,
        default=0.0,
        help="wait this long for the queue; 0 checks once and refuses if incomplete",
    )
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    parser.add_argument("--dry-run", action="store_true", help="print the chain and exit")
    return parser.parse_args()


def await_queue(args: argparse.Namespace, jobs: Sequence[Job]) -> int:
    """Return 0 once every queue job is complete, 2 if that never happens."""

    deadline = time.monotonic() + args.wait_hours * 3600.0
    while True:
        pending = incomplete_jobs(args.runs, jobs)
        if not pending:
            return 0
        if args.wait_hours <= 0 or time.monotonic() >= deadline:
            print("refusing to run: %d queue job(s) incomplete" % len(pending), flush=True)
            for job in pending:
                print("  incomplete  %s" % job, flush=True)
            return 2
        # Whether a training process is alive distinguishes "still working" from
        # "the queue died", which is the difference between waiting and acting.
        alive = running_training_jobs()
        print(
            "waiting on %d job(s): %s | %d training process(es) alive"
            % (len(pending), [job.name for job in pending], len(alive)),
            flush=True,
        )
        time.sleep(args.poll_seconds)


def main() -> int:
    args = arguments()
    jobs = default_jobs(args.teacher)
    steps = build_steps(args)

    print("interpreter: %s" % sys.executable, flush=True)
    print("reported runs: %d" % len(reported_runs(args.runs)), flush=True)
    for step in steps:
        print("  %-18s %s%s" % (step.name, step.module, "  [required]" if step.required else ""), flush=True)
    if args.dry_run:
        print("dry run: no waiting, nothing generated", flush=True)
        return 0

    args.log_dir.mkdir(parents=True, exist_ok=True)
    status = await_queue(args, jobs)
    if status != 0:
        return status

    # Rebuild the chain now that the queue has drained.  The run set is read off
    # the filesystem, so the steps built at startup describe the runs that
    # existed *then*.  Any run finishing during the wait would be absent from
    # the dump step's --only whitelist and would silently never get a prediction
    # dump -- while reeval_mask_bank, which has no whitelist and globs every
    # checkpoint, would still score it.  The result was tables whose rows
    # disagreed with their own re-evaluation, and figures drawn from a run set
    # nobody had dumped.  Taking the list again here is what keeps the dump, the
    # re-evaluation and the summary describing one and the same set of runs.
    steps = build_steps(args)
    drained = reported_runs(args.runs)
    print("after the queue drained: %d reported run(s)" % len(drained), flush=True)
    for name in drained:
        print("  run %s" % name, flush=True)

    environment = dict(__import__("os").environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    records = []
    stopped_at = None
    for step in steps:
        log = args.log_dir / ("wrapup_%s.log" % step.name)
        started = time.monotonic()
        print("running %s -> %s" % (step.name, log), flush=True)
        with log.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(
                command(step), stdout=stream, stderr=subprocess.STDOUT, env=environment
            )
        record = {
            "name": step.name,
            "module": step.module,
            "required": step.required,
            "returncode": int(completed.returncode),
            "seconds": round(time.monotonic() - started, 1),
            "log": str(log),
        }
        records.append(record)
        if completed.returncode != 0:
            print("FAILED %s (exit %d)" % (step.name, completed.returncode), flush=True)
            if step.required:
                stopped_at = step.name
                break
        else:
            print("done %s (%.1fs)" % (step.name, record["seconds"]), flush=True)

    summary = {
        "reported_runs": list(reported_runs(args.runs)),
        "steps": records,
        "stopped_at": stopped_at,
        "failed": [record["name"] for record in records if record["returncode"] != 0],
    }
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "wrapup_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("summary -> %s" % (args.reports / "wrapup_summary.json"), flush=True)

    if stopped_at or summary["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
