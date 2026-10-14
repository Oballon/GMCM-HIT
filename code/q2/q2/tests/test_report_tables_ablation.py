"""Plan section 12 item 5: the ablation table builder.

Pins the three things that make the ablation table trustworthy: A0 and B5 stay
distinct even though they are one run directory, a delta below the main model's
seed spread is never sold as a significant improvement, and the queued but
untrained ablations render as pending instead of crashing or going blank.  No
trained artifact is required; every number below is synthetic and set by hand.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from q2.report_tables import (
    ABLATION_MAIN_CODE,
    ABLATION_ORDER,
    ABLATION_REFERENCE_CODE,
    PENDING,
    SECTION12_STATUS,
    build_item5,
    code_of,
    emit,
)


def bank_row(
    run: str,
    q_select: float,
    q_clean: Optional[float] = None,
    q_masked: Optional[float] = None,
) -> Dict[str, str]:
    def cell(value: Optional[float]) -> str:
        return "" if value is None else "%.6f" % value

    return {
        "run": run,
        "status": "ok",
        "Q_clean": cell(q_clean),
        "Q_masked_bank_mean": cell(q_masked),
        "Q_select_bank": "%.6f" % q_select,
    }


def row_of(table, code: str):
    return next(row for row in table.rows if row[0] == code)


def test_a0_and_b5_are_the_same_directory_but_different_rows():
    # The shared run directory is B5 in the baseline tables ...
    assert code_of("prmf_block_seed1111") == "B5"
    # ... and only A0 in the ablation table, which carries its own code rather
    # than going through code_of.
    table = build_item5({}, {}, None)
    codes = [row[0] for row in table.rows]
    assert codes == [code for code, _, _, _ in ABLATION_ORDER] + [ABLATION_MAIN_CODE]
    assert codes[0] == ABLATION_REFERENCE_CODE == "A0"
    assert "B5" not in codes


def test_absent_ablation_runs_render_pending(tmp_path: Path):
    table = build_item5({}, {}, tmp_path)  # empty runs dir: nothing trained yet
    assert len(table.rows) == len(ABLATION_ORDER) + 1
    assert all(len(row) == len(table.headers) for row in table.rows)
    for row in table.rows:
        assert row[3] == PENDING  # Q_clean
        assert row[5] == PENDING  # Q_select(bank)
        assert row[8] == PENDING  # 状态
    # The reference row measures itself, so its Δ is a real 0 and not pending.
    assert row_of(table, "A0")[6] == "0.0000"
    for code in ("A1", "A2", "A3", "A4", "A5"):
        assert row_of(table, code)[6] == PENDING


def test_trained_but_undumped_main_run_is_distinguished(tmp_path: Path):
    (tmp_path / "mtp_prmf_seed1111").mkdir()
    (tmp_path / "mtp_prmf_seed1111" / "best.pt").write_bytes(b"")
    table = build_item5({}, {}, tmp_path)
    row = row_of(table, "A5")
    assert row[8] == "已训练，dump 待导出"
    assert row[5] == PENDING  # no dump still means no number


def test_total_gain_and_component_attribution():
    bank = {
        "prmf_block_seed1111": bank_row("prmf_block_seed1111", 0.7000, 0.7100, 0.6900),
        "no_gate_seed1111": bank_row("no_gate_seed1111", 0.6600),
        "no_local_loss_seed1111": bank_row("no_local_loss_seed1111", 0.6970),
        "same_time_proxy_seed1111": bank_row("same_time_proxy_seed1111", 0.7200),
        "no_global_proxy_seed1111": bank_row("no_global_proxy_seed1111", 0.5000),
        "mtp_prmf_seed1111": bank_row("mtp_prmf_seed1111", 0.7300),
        "mtp_prmf_seed2222": bank_row("mtp_prmf_seed2222", 0.7100),
        "mtp_prmf_seed3333": bank_row("mtp_prmf_seed3333", 0.7200),
    }
    table = build_item5({}, bank, None)
    # Total gain = mean(main seeds) - A0 = 0.7200 - 0.7000.
    assert row_of(table, "A5")[6] == "0.0200"
    assert row_of(table, "A5")[5].startswith("0.7200±0.0082")
    # Per-component attribution relative to A0.
    assert row_of(table, "A0")[6] == "0.0000"
    assert row_of(table, "A1")[6] == "-0.0400"
    assert row_of(table, "A3")[6] == "0.0200"


def test_delta_below_the_seed_spread_is_not_a_significant_improvement():
    bank = {
        "prmf_block_seed1111": bank_row("prmf_block_seed1111", 0.7000),
        # |Δ|=0.0030, well inside the 0.0082 seed spread of the main model.
        "no_local_loss_seed1111": bank_row("no_local_loss_seed1111", 0.6970),
        # |Δ|=0.0200, above the spread.
        "same_time_proxy_seed1111": bank_row("same_time_proxy_seed1111", 0.7200),
        "mtp_prmf_seed1111": bank_row("mtp_prmf_seed1111", 0.7300),
        "mtp_prmf_seed2222": bank_row("mtp_prmf_seed2222", 0.7100),
        "mtp_prmf_seed3333": bank_row("mtp_prmf_seed3333", 0.7200),
    }
    table = build_item5({}, bank, None)
    assert row_of(table, "A2")[7] == "|Δ|<σ：不判定显著提升（plan §9）"
    assert row_of(table, "A3")[7] == "|Δ|≥σ"
    assert row_of(table, "A0")[7] == "基准（起点）"


def test_significance_needs_more_than_one_main_seed():
    bank = {
        "prmf_block_seed1111": bank_row("prmf_block_seed1111", 0.7000),
        "no_gate_seed1111": bank_row("no_gate_seed1111", 0.6600),
        "mtp_prmf_seed1111": bank_row("mtp_prmf_seed1111", 0.7300),  # one seed only
    }
    table = build_item5({}, bank, None)
    # A single draw has no spread, so the gate refuses to judge.
    assert row_of(table, "A1")[7] == "σ 不可用：不判定显著提升"
    assert row_of(table, "A5")[7] == "σ 不可用：不判定显著提升"


def test_emit_writes_csv_and_markdown(tmp_path: Path):
    table = build_item5({}, {}, tmp_path)
    csv_path, md_path = emit(tmp_path / "out", "12_05_ablation", table)
    assert csv_path.name == "12_05_ablation.csv"
    assert md_path.name == "12_05_ablation.md"
    assert PENDING in csv_path.read_text(encoding="utf-8-sig")
    assert table.title in md_path.read_text(encoding="utf-8-sig")


def test_section12_status_matches_the_plotting_convention():
    status = {item: state for item, _, state in SECTION12_STATUS}
    assert status["5"] == "12_05_ablation"
    for item in ("6", "7", "8", "9"):
        assert status[item] == "另由绘图模块产出"
    assert status["2"] == PENDING
    assert status["12"] == PENDING
