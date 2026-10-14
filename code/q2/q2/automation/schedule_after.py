"""Start the serial queue once no training job is running.

The workstation fits one model at a time on a 4 GB GPU.  When a run is already
in flight the queue must not start, and guessing an ETA for a training job is
unreliable -- convergence checks stretch or shorten the run by an hour either
way.  This supervisor watches the process table instead, and starts the queue
after several consecutive checks have found no training process.

Why not ask the GPU directly: on this machine's WDDM driver,
``nvidia-smi --query-compute-apps`` lists every process that has ever touched
the GPU in the desktop session -- it reported 30 PIDs while exactly one
training run was live -- and ``used_gpu_memory`` comes back ``[N/A]``, so there
is no way to tell the real consumer from the desktop's incidental ones.  The
process table answers the question the queue actually cares about -- "is a
training job already running" -- and answers it exactly.

    python -m q2.schedule_after --dry-run
    python -m q2.schedule_after

Once nothing is training this hands over to ``q2.run_queue`` and stays in the
foreground relaying its exit code, so a detached launch writes one log.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence, Tuple


#: A single clear reading proves nothing -- a process can exit between the
#: moment its replacement is spawned and the moment it appears in the process
#: table.  Three spaced readings make that race vanishingly unlikely.
DEFAULT_FREE_CHECKS = 3
DEFAULT_POLL_SECONDS = 20

#: Mirrors the queue's own defaults, so a bare invocation is the intended one.
DEFAULT_DATA = Path("E题数据/附件2-数据集特征文件/aligned_50.pkl")
DEFAULT_OUTPUT = Path("q2_artifacts/runs")

#: Any of these appearing in an interpreter's command line means a training job
#: owns the GPU.  ``q2.run_queue`` is included so a queue someone else started
#: is not duplicated.  These are matched as plain ASCII substrings: the Chinese
#: data path arrives mojibake'd through the PowerShell pipe, so nothing here may
#: depend on the non-ASCII part of the command line.
TRAINING_MODULE_MARKERS = (
    "q2.train_core",
    "q2.cmad_local.train_student",
    "q2.train_baselines",
    "q2.run_queue",
)

_CIM_QUERY = (
    "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" "
    "| Select-Object -ExpandProperty CommandLine"
)


class FreeStreak:
    """Counts consecutive clear observations and latches once satisfied.

    Latching matters: once the streak is reached the answer cannot change back,
    so a caller cannot start the queue and then be told the machine is busy.
    """

    def __init__(self, required: int) -> None:
        if required < 1:
            raise ValueError("required must be at least 1, got %r" % required)
        self.required = int(required)
        self._streak = 0
        self._satisfied = False

    @property
    def streak(self) -> int:
        return self._streak

    def observe(self, clear: bool) -> bool:
        """Record one reading; returns whether the streak has been reached."""

        if self._satisfied:
            return True
        if clear:
            self._streak += 1
            self._satisfied = self._streak >= self.required
        else:
            self._streak = 0
        return self._satisfied


def running_training_jobs(markers: Sequence[str] = TRAINING_MODULE_MARKERS) -> Tuple[str, ...]:
    """Command lines of interpreters currently running a training job.

    The returned lines are ASCII-only: they exist to be matched and logged, and
    the log stream on this machine is GBK, so handing back the replacement
    characters the pipe produces would crash the caller that prints them.

    An unreadable process table raises rather than reporting an empty result:
    "cannot tell" must never be mistaken for "clear", or the supervisor would
    start a second training run on an occupied GPU.
    """

    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _CIM_QUERY],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as error:
        raise RuntimeError("could not run powershell to read the process table: %s" % error)
    if completed.returncode != 0:
        raise RuntimeError(
            "process query failed (%d): %s"
            % (completed.returncode, completed.stderr.decode("utf-8", "replace").strip())
        )

    # The command lines carry a non-ASCII path that survives this pipe as
    # mojibake; nothing below looks at that part.
    text = completed.stdout.decode("utf-8", "replace")
    jobs = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if any(marker in line for marker in markers):
            collapsed = re.sub(r"\s+", " ", line)
            jobs.append(collapsed.encode("ascii", "replace").decode("ascii"))
    return tuple(jobs)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mask-bank", type=Path, default=Path("q2_artifacts/valid_mask_bank.npz"))
    parser.add_argument("--bert", type=Path, default=Path("q2_artifacts/bert-base-uncased"))
    parser.add_argument("--bert-cache", type=Path, default=Path("q2_artifacts/bert_cache"))
    parser.add_argument("--log-dir", type=Path, default=Path("train_logs"))
    parser.add_argument(
        "--teacher",
        type=Path,
        default=Path("q2_artifacts/runs/cmad_teacher_seed1111/best.pt"),
    )
    parser.add_argument("--free-checks", type=int, default=DEFAULT_FREE_CHECKS)
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    parser.add_argument(
        "--max-wait-hours",
        type=float,
        default=12.0,
        help="give up rather than wait forever on a machine that never clears",
    )
    parser.add_argument("--dry-run", action="store_true", help="report one reading and exit")
    return parser.parse_args()


def queue_command(args: argparse.Namespace) -> list:
    return [
        sys.executable,
        "-m",
        "q2.run_queue",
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
        "--log-dir",
        str(args.log_dir),
        "--teacher",
        str(args.teacher),
    ]


def main() -> int:
    args = arguments()
    print("interpreter: %s" % sys.executable, flush=True)

    if args.dry_run:
        jobs = running_training_jobs()
        for job in jobs:
            print("training : %s" % job)
        print(
            "dry run: %d training job(s) found, no waiting, no training started" % len(jobs),
            flush=True,
        )
        return 0

    streak = FreeStreak(args.free_checks)
    deadline = time.monotonic() + args.max_wait_hours * 3600.0
    while True:
        jobs = running_training_jobs()
        if streak.observe(not jobs):
            print(
                "no training job for %d consecutive checks; starting the queue"
                % args.free_checks,
                flush=True,
            )
            break
        if time.monotonic() >= deadline:
            print(
                "gave up after %.1f h; %d job(s) still running: %s"
                % (args.max_wait_hours, len(jobs), list(jobs)),
                flush=True,
            )
            return 1
        print("waiting on %d job(s): %s" % (len(jobs), list(jobs)), flush=True)
        time.sleep(args.poll_seconds)

    issued = queue_command(args)
    print("exec: %s" % " ".join(issued), flush=True)
    return int(subprocess.run(issued).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
