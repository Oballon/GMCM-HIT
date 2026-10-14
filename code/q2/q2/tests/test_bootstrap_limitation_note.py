"""The bootstrap caveat must state the run's evidence, not remember it.

``LIMITATION_ZH`` used to embed the seed figures as literals ("主模型两个已完成
的种子", "0.7311 vs 0.7256") together with a Q_select for B5.  When a third seed
finished and B5 was retrained, the caveat went on quoting numbers that no longer
existed -- from inside a freshly generated file, which is the worst place for a
stale figure to sit.  These tests pin the property that rules that out: the
numbers follow the evidence handed to the composer.
"""

from __future__ import annotations

from pathlib import Path

from q2.evaluation.bootstrap_ci import (
    LIMITATION_CONCLUSION_ZH,
    LIMITATION_ZH,
    limitation_note,
)

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("accuracy", "macro_f1", "mae", "pearson")


def _summary(excludes_zero=(), better=None) -> dict:
    """A summarize()-shaped mapping: every metric, none of them a winner by default."""

    better = better or {}
    return {
        metric: {
            "label_zh": metric,
            "ci_excludes_zero": metric in excludes_zero,
            "better_model": better.get(metric),
        }
        for metric in METRICS
    }


def _seed(run, score, done=True):
    return {"run": run, "queue_done": done, "stored_selection_quality": score}


def test_the_spread_is_read_from_the_seeds_it_was_given():
    note = limitation_note(
        728,
        _summary(),
        [
            _seed("mtp_prmf_seed1111", 0.7311),
            _seed("mtp_prmf_seed2222", 0.7205),
            _seed("mtp_prmf_seed3333", 0.7224),
        ],
    )
    assert "3 个主模型种子" in note
    assert "mtp_prmf_seed1111（0.7311）" in note
    assert "mtp_prmf_seed2222（0.7205）" in note
    assert "跨度 0.0106" in note  # computed: 0.7311 - 0.7205
    assert "728" in note


def test_the_seeds_are_named_not_counted_by_marker():
    """A marker count reads as a count of finished seeds, and misleads.

    The shipped main model carries no queue marker -- it predates the queue -- so
    counting markers made the caveat look like it was calling the model that
    produced the report unfinished.
    """

    marked = limitation_note(
        728, _summary(), [_seed("mtp_prmf_seed1111", 0.7311, done=False)]
        + [_seed("mtp_prmf_seed2222", 0.7205, done=True)]
    )
    assert "带完成标记" not in marked
    assert "mtp_prmf_seed1111（0.7311）" in marked


def test_the_seed_count_moves_when_the_seeds_do():
    """The regression itself: the note may not remember how many seeds exist."""

    one = limitation_note(728, _summary(), [_seed("mtp_prmf_seed1111", 0.7)])
    three = limitation_note(
        728,
        _summary(),
        [_seed("mtp_prmf_seed1%d11" % index, 0.7) for index in (1, 2, 3)],
    )
    assert "只取到 1 个主模型种子" in one
    assert "3 个主模型种子" in three
    assert one != three


def test_only_metrics_whose_interval_excluded_zero_are_named():
    named = limitation_note(
        728, _summary(excludes_zero=("mae",), better={"mae": "B5"}), []
    )
    assert "mae 偏向 B5" in named
    assert "accuracy" not in named

    silent = limitation_note(728, _summary(), [])
    assert "均包含 0" in silent


def test_the_rule_survives_every_branch():
    """The existing contract test greps for this phrase; it must always be there."""

    for note in (
        limitation_note(728, _summary(), []),
        limitation_note(728, _summary(excludes_zero=("accuracy",), better={"accuracy": "M"}), []),
        limitation_note(728, _summary(), [_seed("mtp_prmf_seed1111", 0.7)]),
    ):
        assert "种子间差异" in note
        assert LIMITATION_ZH in note
        assert LIMITATION_CONCLUSION_ZH in note


def test_no_seed_history_degrades_instead_of_inventing_a_span():
    note = limitation_note(728, _summary(), [])
    assert "无法给出" in note
    assert "0.0" not in note
