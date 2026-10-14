"""The supervisor must not start the queue on a single lucky reading.

These tests pin the latching streak, the "cannot tell is not clear" rule, the
marker matching, and the exact command handed to the queue.  They never start a
training run: the process-table query is stubbed.
"""

from __future__ import annotations

import argparse
import subprocess

import pytest

from q2 import schedule_after
from q2.schedule_after import FreeStreak, queue_command, running_training_jobs


def test_streak_requires_consecutive_clear_readings():
    streak = FreeStreak(3)
    assert streak.observe(True) is False
    assert streak.observe(True) is False
    assert streak.observe(True) is True


def test_a_busy_reading_resets_the_streak():
    # Two clear readings interrupted by a busy one must not count as three.
    streak = FreeStreak(3)
    streak.observe(True)
    streak.observe(True)
    assert streak.observe(False) is False
    assert streak.streak == 0
    assert streak.observe(True) is False
    assert streak.observe(True) is False
    assert streak.observe(True) is True


def test_the_streak_latches_once_reached():
    # The caller starts a training run as soon as this returns True; a later
    # busy reading must not be able to revoke that decision.
    streak = FreeStreak(1)
    assert streak.observe(True) is True
    assert streak.observe(False) is True


def test_a_single_check_is_allowed():
    assert FreeStreak(1).observe(True) is True


def test_zero_required_checks_is_rejected():
    with pytest.raises(ValueError):
        FreeStreak(0)


def _fake_powershell(monkeypatch, returncode=0, stdout="", stderr=""):
    monkeypatch.setattr(
        schedule_after.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            a, returncode, stdout.encode("utf-8"), stderr.encode("utf-8")
        ),
    )


def test_no_matching_process_means_clear(monkeypatch):
    _fake_powershell(monkeypatch, stdout="\n\n")
    assert running_training_jobs() == ()


def test_a_running_trainer_is_reported(monkeypatch):
    _fake_powershell(
        monkeypatch,
        stdout="C:\\py.exe -m q2.train_core --variant mtp_prmf --seed 1111\n",
    )
    jobs = running_training_jobs()
    assert len(jobs) == 1
    assert "q2.train_core" in jobs[0]


def test_unrelated_python_processes_are_ignored(monkeypatch):
    # The desktop's own processes must not be mistaken for training runs.  This
    # is what makes the process table usable where nvidia-smi was not.
    _fake_powershell(
        monkeypatch,
        stdout="C:\\py.exe -m http.server\nC:\\py.exe -c print(1)\n",
    )
    assert running_training_jobs() == ()


def test_every_queue_managed_module_is_detected(monkeypatch):
    for module in schedule_after.TRAINING_MODULE_MARKERS:
        _fake_powershell(monkeypatch, stdout="C:\\py.exe -m %s\n" % module)
        assert len(running_training_jobs()) == 1, module


def test_matching_survives_a_mojibake_path(monkeypatch):
    # The Chinese data path arrives through the PowerShell pipe with broken
    # encoding; the marker match must not depend on any of it.
    _fake_powershell(
        monkeypatch,
        stdout="D:\\py.exe -m q2.train_core --data E\xef\xbf\xbd\xef\xbf\xbd/xx.pkl --seed 1111\n",
    )
    jobs = running_training_jobs()
    assert len(jobs) == 1
    # The supervisor logs these lines to a GBK-redirected file; an unencodable
    # character here would crash it on the first busy reading.
    assert jobs[0].isascii()
    assert "q2.train_core" in jobs[0]


def test_a_failed_query_raises_rather_than_reporting_clear(monkeypatch):
    _fake_powershell(monkeypatch, returncode=1, stderr="Access denied")
    with pytest.raises(RuntimeError):
        running_training_jobs()


def test_missing_powershell_raises_rather_than_reporting_clear(monkeypatch):
    def explode(*args, **kwargs):
        raise OSError("powershell not found")

    monkeypatch.setattr(schedule_after.subprocess, "run", explode)
    with pytest.raises(RuntimeError):
        running_training_jobs()


def test_queue_command_pins_every_shared_path():
    args = argparse.Namespace(
        data="data.pkl",
        bert="bert",
        bert_cache="cache",
        mask_bank="bank.npz",
        output="runs",
        log_dir="logs",
        teacher="teacher.pt",
    )
    issued = queue_command(args)
    assert issued[1:3] == ["-m", "q2.run_queue"]
    for flag, value in (
        ("--data", "data.pkl"),
        ("--bert", "bert"),
        ("--bert-cache", "cache"),
        ("--mask-bank", "bank.npz"),
        ("--output", "runs"),
        ("--log-dir", "logs"),
        ("--teacher", "teacher.pt"),
    ):
        assert issued[issued.index(flag) + 1] == value


def test_the_default_data_path_matches_the_queues_target():
    # A bare invocation has to be the intended one, since the detached launch
    # passes no arguments at all.
    assert schedule_after.DEFAULT_DATA.name == "aligned_50.pkl"
    assert "附件2" in str(schedule_after.DEFAULT_DATA)
