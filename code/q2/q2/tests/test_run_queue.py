"""The serial queue must find the right runs and never double-book them."""

from __future__ import annotations

import argparse

import pytest

from q2.run_queue import (
    DONE_MARKER,
    cmad_student_job,
    command,
    default_jobs,
    is_complete,
    mark_complete,
    parse_job,
    plan,
    run_directory,
    variant_job,
)


def _paths(tmp_path):
    return argparse.Namespace(
        data=tmp_path / "aligned_50.pkl",
        bert=tmp_path / "bert",
        bert_cache=tmp_path / "cache",
        mask_bank=tmp_path / "bank.npz",
        output=tmp_path / "runs",
    )


def test_parse_job_builds_a_train_core_job():
    job = parse_job("mtp_prmf:2222")
    assert job == variant_job("mtp_prmf", 2222)
    assert job.module == "q2.train_core"
    assert job.arguments == ("--variant", "mtp_prmf", "--seed", "2222")


@pytest.mark.parametrize("text", ["mtp_prmf", ":1111", "mtp_prmf:", "mtp_prmf:abc"])
def test_parse_job_rejects_malformed_input(text):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_job(text)


def test_run_directory_matches_both_module_naming_conventions(tmp_path):
    # q2.train_core writes variant_seed<seed>; q2.cmad_local.train_student writes
    # cmad_student_seed<seed>.  If either convention moves, this is the tripwire.
    assert run_directory(tmp_path, variant_job("mtp_prmf", 2222)) == tmp_path / "mtp_prmf_seed2222"
    assert (
        run_directory(tmp_path, cmad_student_job(1111, tmp_path / "t.pt"))
        == tmp_path / "cmad_student_seed1111"
    )


def test_absent_marker_means_unfinished(tmp_path):
    assert is_complete(tmp_path, variant_job("no_gate", 1111)) is False


def test_marker_means_finished(tmp_path):
    mark_complete(tmp_path, variant_job("no_gate", 1111), 0, tmp_path / "no_gate_seed1111.log")
    assert (tmp_path / "no_gate_seed1111" / DONE_MARKER).exists()
    assert is_complete(tmp_path, variant_job("no_gate", 1111)) is True


def test_plan_skips_finished_jobs_and_keeps_order(tmp_path):
    jobs = (
        variant_job("mtp_prmf", 2222),
        variant_job("mtp_prmf", 3333),
        variant_job("no_gate", 1111),
    )
    mark_complete(tmp_path, variant_job("mtp_prmf", 2222), 0, tmp_path / "log")
    assert plan(jobs, tmp_path) == [variant_job("mtp_prmf", 3333), variant_job("no_gate", 1111)]


def test_force_reruns_finished_jobs(tmp_path):
    jobs = (variant_job("mtp_prmf", 2222),)
    mark_complete(tmp_path, variant_job("mtp_prmf", 2222), 0, tmp_path / "log")
    assert plan(jobs, tmp_path, force=True) == list(jobs)


def test_command_pins_shared_paths_and_the_job_arguments(tmp_path):
    issued = command(_paths(tmp_path), variant_job("no_local_loss", 1111))
    assert issued[1:3] == ["-m", "q2.train_core"]
    for flag, value in (
        ("--variant", "no_local_loss"),
        ("--seed", "1111"),
        ("--mask-bank", str(tmp_path / "bank.npz")),
        ("--data", str(tmp_path / "aligned_50.pkl")),
        ("--output", str(tmp_path / "runs")),
    ):
        assert issued[issued.index(flag) + 1] == value


def test_command_routes_the_student_job_to_its_own_module(tmp_path):
    issued = command(_paths(tmp_path), cmad_student_job(1111, tmp_path / "teacher.pt"))
    assert issued[1:3] == ["-m", "q2.cmad_local.train_student"]
    assert issued[issued.index("--teacher") + 1] == str(tmp_path / "teacher.pt")
    assert issued[issued.index("--mask-bank") + 1] == str(tmp_path / "bank.npz")


def test_default_jobs_adds_the_student_only_when_the_teacher_exists(tmp_path):
    names_without = [job.name for job in default_jobs(tmp_path / "missing.pt")]
    assert "cmad_student_seed1111" not in names_without
    assert "mtp_prmf_seed2222" in names_without

    teacher = tmp_path / "teacher.pt"
    teacher.write_bytes(b"stub")
    names_with = [job.name for job in default_jobs(teacher)]
    assert "cmad_student_seed1111" in names_with
    # The main model still leads: every downstream artefact waits on it.
    assert names_with[0] == "mtp_prmf_seed2222"
