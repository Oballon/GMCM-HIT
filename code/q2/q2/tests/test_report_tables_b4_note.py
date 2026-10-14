"""The B4-vs-B5 sentence must be read off the re-evaluation, never quoted.

It used to be a literal repeated in five places across two modules.  When the
fixed bank was re-run the numbers moved: B4 led on the masked mean alone, while
the primary Q_select criterion reversed the ordering -- so the report ended up
asserting a result its own table contradicted.  These tests pin the property
that makes that impossible, plus the absence of the literals themselves.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from q2.reporting.report_tables import B4_VS_B5_PAIR, b4_vs_b5_note

ROOT = Path(__file__).resolve().parents[2]


def _rows(b4_select, b5_select, b4_masked, b5_masked) -> Dict[str, Dict[str, str]]:
    b4, b5 = B4_VS_B5_PAIR
    return {
        b4: {"Q_select_bank": str(b4_select), "Q_masked_bank_mean": str(b4_masked)},
        b5: {"Q_select_bank": str(b5_select), "Q_masked_bank_mean": str(b5_masked)},
    }


def test_both_criteria_are_reported_in_order():
    # The real shape after the re-run: B4 behind on Q_select, ahead on the
    # masked mean.  The sentence has to say both, rather than repeating the
    # remembered win on whichever column happened to favour B4.
    text = b4_vs_b5_note(_rows(0.7326, 0.7364, 0.7275, 0.7272))
    assert "Q_select" in text and "B4=0.7326 低于 B5=0.7364" in text
    assert "Q_masked_bank_mean" in text and "B4=0.7275 高于 B5=0.7272" in text


def test_the_sentence_follows_the_numbers_whichever_way_they_go():
    lead = b4_vs_b5_note(_rows(0.80, 0.70, 0.80, 0.70))
    behind = b4_vs_b5_note(_rows(0.70, 0.80, 0.70, 0.80))
    assert "B4=0.8000 高于 B5=0.7000" in lead
    assert "B4=0.7000 低于 B5=0.8000" in behind
    assert lead != behind


def test_a_missing_reeval_refuses_to_invent_a_comparison():
    # No row at all, one row only, and a blank cell: none of them may produce a
    # number, because there is no column to have read it from.
    assert "待复评产出" in b4_vs_b5_note({})
    assert "待复评产出" in b4_vs_b5_note({B4_VS_B5_PAIR[0]: {"Q_select_bank": "0.5"}})
    assert "待复评产出" in b4_vs_b5_note(
        {B4_VS_B5_PAIR[0]: {"Q_select_bank": ""}, B4_VS_B5_PAIR[1]: {"Q_select_bank": "0.5"}}
    )


def test_the_literals_are_gone_from_both_modules():
    """The regression itself: no module may quote a B4/B5 decimal again."""

    for name in ("q2/reporting/report_tables.py", "q2/evaluation/error_analysis.py"):
        source = (ROOT / name).read_text(encoding="utf-8")
        assert "0.7277" not in source, name
        assert "0.7242" not in source, name


def test_no_module_asserts_a_run_or_grid_state_in_a_constant():
    """The same failure in prose: a literal claiming work has not been done.

    These two sentences described the tree on the night they were written.  By
    the time the ablation runs and the controlled grid existed they were simply
    false, and nothing in the code could notice.  A reason may say what a module
    does not build; it may not assert whether someone else's work happened.

    Comment lines are skipped, so the comment explaining the removal is free to
    quote the phrases it removed.
    """

    source = (ROOT / "q2/evaluation/error_analysis.py").read_text(encoding="utf-8")
    code = "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith("#")
    )
    assert "无训练 run" not in code
    assert "控制网格未执行" not in code
