"""Serial training queue for the Question 2 experiments.

The workstation exposes a single 4 GB GPU, so every training run has to be
serialised.  This module holds the run list implied by the locked plan -- the
main model under three seeds, the corrected CMAD-Local student and the
structural ablations of section 7 -- and drives one job at a time.

A finished job drops ``queue_done.json`` beside its checkpoint, and the queue
skips any job that already carries one, so an interrupted night resumes without
repeating work.  The queue stops at the first failure instead of carrying on,
because a silently corrupted experiment plan is worse than a short one.

    python -m q2.run_queue --data E题数据/附件2-数据集特征文件/aligned_50.pkl --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple


DONE_MARKER = "queue_done.json"

#: Main model seeds.  The time budget capped multi-seed repetition at the main
#: model, so the corrected student and the ablations run once each.
MAIN_MODEL_SEEDS = (2222, 3333)

#: Structural ablations of plan section 7, all at the screening seed.
ABLATION_VARIANTS = ("no_gate", "no_local_loss", "same_time_proxy", "no_global_proxy")

#: Baselines whose stored checkpoints predate the gate-input widening
#: (2*d_model+1 -> 2*d_model+2) and carry no ``model_type``, so
#: ``build_model_from_checkpoint`` cannot rebuild them and both
#: ``dump_predictions`` and ``reeval_mask_bank`` skip them outright.
#:
#: Their RECORDED numbers are still sound: with ``use_local_proxy=False`` the
#: gate is never called, so the width is vestigial and the forward computation
#: is unaffected.  What breaks is everything downstream of a reload -- a
#: regenerated ``bank_reeval.csv`` would silently drop both rows, and B5 is the
#: ablation backbone (A0) as well as the paired-bootstrap partner plan section 9
#: requires.  Retraining makes them loadable and reproducible again.
REPRODUCIBILITY_RERUNS = ("prmf_block", "prmf_iid")

#: Progressive build-up ladder (plan Experiment 1, P0-P4), all at the screening
#: seed.  P5 is the full model, already run under MAIN_MODEL_SEEDS.
#:
#: ``fixed_gate`` is deliberately absent.  It was the C1 of the plan's
#: Experiment 3 gate ablation; that ladder was dropped in favour of the
#: build-up and removal ladders, so nothing consumes the run:
#: ``report_tables.BUILDUP_ORDER`` stops at P4 and no table, figure or error
#: artefact references ``fixed_gate`` at all.  Queuing it would spend ~45
#: minutes of the single GPU training a checkpoint no report ever reads.  The
#: variant itself stays defined in ``q2.train_core.VARIANTS`` (and
#: ``ModelConfig.fixed_gate_alpha`` stays in the model) so the run can be
#: requested explicitly, but it is not part of the plan's job list.
BUILDUP_VARIANTS = (
    "bare",
    "temporal_only",
    "local_proxy_only",
    "local_proxy_gate",
    "global_nounc",
)

SCREENING_SEED = 1111

DEFAULT_TEACHER = Path("q2_artifacts/runs/cmad_teacher_seed1111/best.pt")


@dataclass(frozen=True)
class Job:
    """One training invocation."""

    name: str
    module: str
    arguments: Tuple[str, ...] = ()

    def __str__(self) -> str:
        return self.name


def variant_job(variant: str, seed: int) -> Job:
    """A ``q2.train_core`` job: full model, baseline or structural ablation."""

    return Job(
        name="%s_seed%d" % (variant, seed),
        module="q2.train_core",
        arguments=("--variant", variant, "--seed", str(seed)),
    )


def cmad_student_job(seed: int, teacher: Path) -> Job:
    """The CMAD-Local student, retrained under the bank selection criterion.

    Plan section 6 requires every multimodal model to share one mask bank; the
    first student run was selected on the legacy single-draw criterion instead,
    which the section-7 audit flagged as a major deviation.
    """

    return Job(
        name="cmad_student_seed%d" % seed,
        module="q2.cmad_local.train_student",
        arguments=("--seed", str(seed), "--teacher", str(teacher)),
    )


def default_jobs(teacher: Path) -> Tuple[Job, ...]:
    """The remaining plan work, in execution order.

    The main model leads because every downstream artefact -- error
    attribution, the paired bootstrap against B5 and the Attachment 3
    submission -- waits on its checkpoints.
    """

    jobs = [variant_job("mtp_prmf", seed) for seed in MAIN_MODEL_SEEDS]
    if Path(teacher).exists():
        jobs.append(cmad_student_job(SCREENING_SEED, teacher))
    jobs.extend(variant_job(variant, SCREENING_SEED) for variant in ABLATION_VARIANTS)
    jobs.extend(variant_job(variant, SCREENING_SEED) for variant in REPRODUCIBILITY_RERUNS)
    jobs.extend(variant_job(variant, SCREENING_SEED) for variant in BUILDUP_VARIANTS)
    return tuple(jobs)


def parse_job(text: str) -> Job:
    """Parse a ``variant:seed`` command-line job."""

    variant, _, seed = text.partition(":")
    if not variant or not seed:
        raise argparse.ArgumentTypeError("job must look like variant:seed, got %r" % text)
    try:
        return variant_job(variant, int(seed))
    except ValueError:
        raise argparse.ArgumentTypeError("seed must be an integer, got %r" % seed)


def run_directory(output: Path, job: Job) -> Path:
    """Directory the job's module writes for it.

    This mirrors the naming in ``q2.train_core.main`` and
    ``q2.cmad_local.train_student.main``.  A drift would make the queue skip or
    repeat the wrong runs, so ``test_run_queue`` pins the convention.
    """

    return Path(output) / job.name


def is_complete(output: Path, job: Job) -> bool:
    return (run_directory(output, job) / DONE_MARKER).exists()


def mark_complete(output: Path, job: Job, returncode: int, log: Path) -> None:
    """Record a successful job so a restart can skip it."""

    marker = run_directory(output, job) / DONE_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps({"job": job.name, "returncode": int(returncode), "log": str(log)}, indent=2),
        encoding="utf-8",
    )


def plan(jobs: Sequence[Job], output: Path, force: bool = False) -> List[Job]:
    """The jobs still to run, in the order they were declared."""

    if force:
        return list(jobs)
    return [job for job in jobs if not is_complete(output, job)]


def command(args: argparse.Namespace, job: Job) -> List[str]:
    return [
        sys.executable,
        "-m",
        job.module,
        "--data",
        str(args.data),
        "--bert",
        str(args.bert),
        "--bert-cache",
        str(args.bert_cache),
        "--mask-bank",
        str(args.mask_bank),
        "--output",
        str(args.output),
        *job.arguments,
    ]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bert", type=Path, default=Path("q2_artifacts/bert-base-uncased"))
    parser.add_argument("--bert-cache", type=Path, default=Path("q2_artifacts/bert_cache"))
    parser.add_argument("--mask-bank", type=Path, default=Path("q2_artifacts/valid_mask_bank.npz"))
    parser.add_argument("--output", type=Path, default=Path("q2_artifacts/runs"))
    parser.add_argument("--log-dir", type=Path, default=Path("train_logs"))
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument(
        "--jobs",
        nargs="*",
        type=parse_job,
        default=None,
        help="subset of variant:seed jobs; defaults to the built-in plan",
    )
    parser.add_argument("--force", action="store_true", help="rerun jobs that already finished")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    jobs = tuple(args.jobs) if args.jobs else default_jobs(args.teacher)
    pending = plan(jobs, args.output, force=args.force)

    print("queue: %d job(s), %d already finished" % (len(jobs), len(jobs) - len(pending)))
    for job in pending:
        print("  pending  %s (%s)" % (job, job.module))
    if not pending:
        print("nothing to do")
        return 0
    if args.dry_run:
        print("dry run: no training started")
        return 0

    args.log_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    for index, job in enumerate(pending, start=1):
        log = args.log_dir / ("%s.log" % job.name)
        print("[%d/%d] %s -> %s" % (index, len(pending), job, log), flush=True)
        with log.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(
                command(args, job), stdout=stream, stderr=subprocess.STDOUT, env=environment
            )
        if completed.returncode != 0:
            # Deliberately no completion marker: a failed job has to be picked
            # up again on the next run rather than silently counted as done.
            print("FAILED %s (exit %d); stopping queue" % (job, completed.returncode), flush=True)
            return int(completed.returncode)
        mark_complete(args.output, job, completed.returncode, log)
        print("done %s" % job, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
