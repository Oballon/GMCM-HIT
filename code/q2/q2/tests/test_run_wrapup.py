"""The wrap-up chain must refuse a partial queue and keep its step order.

A report generated from half a queue looks exactly like a report generated from
all of it, so the gate is the part worth pinning.
"""

from __future__ import annotations

import argparse

from q2 import run_wrapup
from q2.run_queue import variant_job
from q2.run_wrapup import Step, await_queue, build_steps, command, incomplete_jobs, reported_runs


class _Args(argparse.Namespace):
    def __init__(self, tmp_path):
        super().__init__(
            data=tmp_path / "data.pkl",
            bert=tmp_path / "bert",
            bert_cache=tmp_path / "cache",
            normalizer=tmp_path / "normalizer.npz",
            mask_bank=tmp_path / "bank.npz",
            runs=tmp_path / "runs",
            predictions=tmp_path / "predictions",
            reports=tmp_path / "report",
            teacher=tmp_path / "teacher.pt",
            log_dir=tmp_path / "logs",
            wait_hours=0.0,
            poll_seconds=0.0,
            dry_run=True,
        )


def _make_run(runs, name, checkpoint=True):
    directory = runs / name
    directory.mkdir(parents=True)
    if checkpoint:
        (directory / "best.pt").write_bytes(b"stub")
    return directory


def test_reported_runs_skips_checkpointless_directories(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "b3_late_fusion_seed1111")
    _make_run(runs, "mtp_prmf_seed1111")
    _make_run(runs, "half_written_seed9", checkpoint=False)
    assert reported_runs(runs) == ("b3_late_fusion_seed1111", "mtp_prmf_seed1111")


def test_reported_runs_excludes_the_teacher(tmp_path):
    # The teacher is distilled from, never scored; a row for it would be a lie.
    runs = tmp_path / "runs"
    _make_run(runs, "cmad_teacher_seed1111")
    _make_run(runs, "cmad_student_seed1111")
    assert reported_runs(runs) == ("cmad_student_seed1111",)


def test_incomplete_jobs_lists_only_unmarked_jobs(tmp_path):
    runs = tmp_path / "runs"
    jobs = (variant_job("mtp_prmf", 2222), variant_job("mtp_prmf", 3333))
    (runs / "mtp_prmf_seed2222").mkdir(parents=True)
    (runs / "mtp_prmf_seed2222" / "queue_done.json").write_text("{}", encoding="utf-8")
    assert incomplete_jobs(runs, jobs) == (variant_job("mtp_prmf", 3333),)


def test_await_queue_refuses_immediately_when_not_waiting(tmp_path):
    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    status = await_queue(args, (variant_job("mtp_prmf", 2222),))
    assert status == 2


def test_await_queue_passes_when_every_job_is_marked(tmp_path):
    args = _Args(tmp_path)
    job = variant_job("mtp_prmf", 2222)
    directory = args.runs / job.name
    directory.mkdir(parents=True)
    (directory / "queue_done.json").write_text("{}", encoding="utf-8")
    assert await_queue(args, (job,)) == 0


def test_the_chain_runs_in_dependency_order(tmp_path):
    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    names = [step.name for step in build_steps(args)]
    assert names == [
        "dump_predictions",
        "reeval_mask_bank",
        "evaluate_controlled",
        "report_tables",
        "report_figures",
        "error_analysis",
    ]


def test_the_controlled_scenarios_feed_the_figures_from_the_locked_checkpoint(tmp_path):
    # report_figures draws plan items 12.6-12.9 from this CSV, so it has to be
    # produced before the figures run and from the one locked configuration.
    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    steps = {step.name: step for step in build_steps(args)}
    controlled = steps["evaluate_controlled"].arguments
    assert controlled[controlled.index("--output") + 1] == str(
        args.reports / "controlled_scenarios.csv"
    )
    assert controlled[controlled.index("--checkpoint") + 1] == str(
        args.runs / "mtp_prmf_seed1111" / "best.pt"
    )
    assert [step.name for step in build_steps(args)].index("evaluate_controlled") < [
        step.name for step in build_steps(args)
    ].index("report_figures")


def test_only_the_producers_are_required(tmp_path):
    # A failed renderer must not abort the chain; a failed producer must.
    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    required = {step.name for step in build_steps(args) if step.required}
    assert required == {"dump_predictions", "reeval_mask_bank"}


def test_only_is_placed_last_so_it_cannot_swallow_flags(tmp_path):
    # --only takes nargs="*"; anything after it would be eaten as a run name.
    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    _make_run(args.runs, "mtp_prmf_seed1111")
    dump = build_steps(args)[0]
    assert dump.arguments[-2:] == ("--only", "mtp_prmf_seed1111")


def test_dump_step_filters_to_the_reported_runs(tmp_path):
    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    _make_run(args.runs, "b3_late_fusion_seed1111")
    _make_run(args.runs, "cmad_teacher_seed1111")
    dump = build_steps(args)[0]
    assert "--only" in dump.arguments
    tail = dump.arguments[dump.arguments.index("--only") + 1 :]
    assert tail == ("b3_late_fusion_seed1111",)


def test_reeval_writes_the_single_shared_csv(tmp_path):
    # The three renderers all read this one path; a drift here would silently
    # score them against different criteria.  evaluate_controlled is excluded on
    # purpose -- it consumes the locked checkpoint, not the bank re-evaluation.
    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    steps = {step.name: step for step in build_steps(args)}
    reeval = steps["reeval_mask_bank"].arguments
    reeval_output = reeval[reeval.index("--output") + 1]
    assert reeval_output == str(run_wrapup.DEFAULT_BANK_REEVAL)
    for name in ("report_tables", "report_figures", "error_analysis"):
        assert reeval_output in steps[name].arguments, name


def test_the_reeval_output_is_the_canonical_path_the_consumers_default_to():
    # report_tables, report_figures and error_analysis all default their
    # --bank-reeval / --reeval to q2_artifacts/bank_reeval.csv.  Writing the
    # re-evaluation anywhere else -- notably under report/ -- would leave that
    # canonical path holding a stale file full of quarantined runs, which any
    # manual invocation would then read without noticing.
    canonical = run_wrapup.DEFAULT_BANK_REEVAL
    assert canonical.name == "bank_reeval.csv"
    # The parent is the artefact root, NOT the report/ subtree.
    assert canonical.parent == run_wrapup.DEFAULT_BANK_REEVAL.parent
    assert "report" not in canonical.parts


def test_command_prefixes_the_module(tmp_path):
    issued = command(Step("x", "q2.dump_predictions", ("--runs", "r")))
    assert issued[1:3] == ["-m", "q2.dump_predictions"]
    assert issued[-2:] == ["--runs", "r"]


def test_build_steps_rereads_the_run_set_so_the_chain_can_be_rebuilt(tmp_path):
    """main() calls build_steps a second time, after the queue has drained.

    The run set lives on the filesystem and grows while this process waits.  If
    build_steps cached anything, a run that finished during the wait would stay
    out of the dump step's --only whitelist and would never be dumped -- while
    reeval_mask_bank, which has no whitelist, would still score it.  The
    recomputation is only sound if a second call sees the second run.
    """

    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    _make_run(args.runs, "mtp_prmf_seed1111")
    first = build_steps(args)[0].arguments
    assert first[first.index("--only") + 1 :] == ("mtp_prmf_seed1111",)

    _make_run(args.runs, "global_nounc_seed1111")
    second = build_steps(args)[0].arguments
    assert second[second.index("--only") + 1 :] == (
        "global_nounc_seed1111",
        "mtp_prmf_seed1111",
    )


def test_every_step_reads_the_same_shared_inputs(tmp_path):
    # A drift in one step's --data/--bert/--normalizer would make that single
    # artefact describe a different dataset, which is close to invisible in the
    # rendered output.  The two feature-reading steps must agree exactly.
    args = _Args(tmp_path)
    args.runs.mkdir(parents=True)
    steps = {step.name: step for step in build_steps(args)}
    for name in ("dump_predictions", "reeval_mask_bank"):
        issued = steps[name].arguments
        for flag, value in (
            ("--data", args.data),
            ("--bert", args.bert),
            ("--normalizer", args.normalizer),
            ("--bert-cache", args.bert_cache),
        ):
            assert issued[issued.index(flag) + 1] == str(value), (name, flag)
