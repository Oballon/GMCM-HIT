"""Plan Experiment 1: the progressive build-up ablation table builder.

Pins the three things that make this second ladder trustworthy: it never shares
a code with the removal ladder in table 12-5 (two differently-defined ladders
under one code space is how a reader cites the wrong row), the two delta columns
answer two different questions rather than repeating one number twice, and
queued-but-untrained rows render as pending instead of crashing or going blank.
No trained artifact is required; every number below is synthetic and set by hand.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from q2.report_tables import (
    ABLATION_MAIN_CODE,
    ABLATION_ORDER,
    BUILDUP_MAIN_CODE,
    BUILDUP_ORDER,
    PENDING,
    build_buildup,
)


def bank_row(run: str, q_select: float, q_clean: Optional[float] = None) -> Dict[str, str]:
    def cell(value: Optional[float]) -> str:
        return "" if value is None else "%.6f" % value

    return {
        "run": run,
        "status": "ok",
        "Q_clean": cell(q_clean),
        "Q_masked_bank_mean": "",
        "Q_select_bank": "%.6f" % q_select,
    }


def row_of(table, code: str):
    return next(row for row in table.rows if row[0] == code)


#: A hand-set ladder where every step moves by a different amount, so a builder
#: that reported the same delta twice would be caught by the assertions below.
LADDER = {
    "bare_seed1111": 0.7000,
    "temporal_only_seed1111": 0.7100,
    "local_proxy_only_seed1111": 0.7200,
    "local_proxy_gate_seed1111": 0.7250,
    "global_nounc_seed1111": 0.7280,
    "mtp_prmf_seed1111": 0.7300,
    "mtp_prmf_seed2222": 0.7100,
    "mtp_prmf_seed3333": 0.7200,
}


def test_the_two_ladders_never_share_a_code():
    """12_05 owns A0-A5; this ladder must not reuse that space."""

    buildup_codes = {code for code, _, _, _ in BUILDUP_ORDER} | {BUILDUP_MAIN_CODE}
    removal_codes = {code for code, _, _, _ in ABLATION_ORDER} | {ABLATION_MAIN_CODE}
    assert buildup_codes & removal_codes == set()
    assert buildup_codes == {"P0", "P1", "P2", "P3", "P4", "P5"}
    assert removal_codes == {"A0", "A1", "A2", "A3", "A4", "A5"}


def test_missing_buildup_runs_render_pending(tmp_path: Path):
    table = build_buildup({}, {}, tmp_path)  # empty runs dir: nothing trained yet
    assert len(table.rows) == len(BUILDUP_ORDER) + 1
    assert all(len(row) == len(table.headers) for row in table.rows)
    for row in table.rows:
        assert row[3] == PENDING  # Q_clean
        assert row[5] == PENDING  # Q_select(bank)
        assert row[9] == PENDING  # 状态
    # The reference row measures itself, so both of its deltas are a real 0.
    assert row_of(table, "P0")[6] == "0.0000"
    assert row_of(table, "P0")[7] == "0.0000"
    for code in ("P1", "P2", "P3", "P4", "P5"):
        assert row_of(table, code)[6] == PENDING
        assert row_of(table, code)[7] == PENDING


def test_trained_but_undumped_run_is_distinguished(tmp_path: Path):
    (tmp_path / "bare_seed1111").mkdir()
    (tmp_path / "bare_seed1111" / "best.pt").write_bytes(b"")
    table = build_buildup({}, {}, tmp_path)
    row = row_of(table, "P0")
    assert row[9] == "已训练，dump 待导出"
    assert row[5] == PENDING  # no dump still means no number


def test_cumulative_and_increment_deltas_answer_different_questions():
    bank = {run: bank_row(run, value) for run, value in LADDER.items()}
    table = build_buildup({}, bank, None)

    # Cumulative: measured against the P0 start.
    assert row_of(table, "P1")[6] == "0.0100"
    assert row_of(table, "P2")[6] == "0.0200"
    assert row_of(table, "P3")[6] == "0.0250"
    assert row_of(table, "P4")[6] == "0.0280"

    # Increment: measured against the row above, so the single module this row
    # adds is isolated.  P3 adds only 0.0050 on top of P2 even though its
    # cumulative gain is 0.0250 -- exactly the distinction the column exists for.
    assert row_of(table, "P1")[7] == "0.0100"
    assert row_of(table, "P2")[7] == "0.0100"
    assert row_of(table, "P3")[7] == "0.0050"
    assert row_of(table, "P4")[7] == "0.0030"

    # P5 is the main model's multi-seed mean (0.7300, 0.7100, 0.7200 -> 0.7200).
    assert row_of(table, "P5")[5].startswith("0.7200±")
    assert row_of(table, "P5")[6] == "0.0200"
    assert row_of(table, "P5")[7] == "-0.0080"


def test_the_uncertainty_row_can_lose_to_the_stage_before_it():
    """The last step is not assumed to help.

    Summing the per-stage increments of a *removal* ladder always returns the
    total gain because each row is one model.  On a build-up ladder the final
    row replaces the previous row's configuration entirely, so the last
    increment may be negative -- and the table must say so rather than clamp it.
    """

    bank = {run: bank_row(run, value) for run, value in LADDER.items()}
    table = build_buildup({}, bank, None)
    assert float(row_of(table, "P5")[7]) < 0.0


def test_a_partial_main_model_is_never_read_as_complete():
    bank = {
        "bare_seed1111": bank_row("bare_seed1111", 0.7000),
        "mtp_prmf_seed1111": bank_row("mtp_prmf_seed1111", 0.7300),
    }
    table = build_buildup({}, bank, None)
    row = row_of(table, "P5")
    assert row[9] == "主模型多种子 1/3 已产出（未齐，暂不作完成结果）"
    assert "±" not in row[5], "one seed has no spread and must not fake one"
