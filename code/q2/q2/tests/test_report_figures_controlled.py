"""Tests for the plan-section-12 controlled figures (items 6-9).

The controlled bank is produced later by ``q2.evaluate_controlled`` from a
locked checkpoint, so every test here hands the plotting path a **synthetic**
CSV written in the real layout.  Nothing in this file needs a trained artifact,
and no number asserted below is a measurement.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
from matplotlib.text import Text

from q2.masking import controlled_scenarios
from q2.metrics import task_metrics
from q2.report_figures import (
    CONTROLLED_CLEAN_SCENARIO,
    CONTROLLED_COLUMNS,
    CONTROLLED_ITEMS,
    CONTROLLED_METRIC_COLUMNS,
    CONTROLLED_MISSING_NOTE,
    CONTROLLED_RATE_COLUMNS,
    CONTROLLED_SCENARIO_COLUMN,
    DELTA_SIGN,
    METRIC_PANELS,
    build_controlled_series,
    controlled_item,
    controlled_note,
    declared_scenario_names,
    figure_item06_modalities,
    figure_item07_rate_curves,
    figure_item08_locations,
    figure_item09_segments,
    load_controlled_metrics,
    write_controlled_csv,
)
from q2.report_style import PLACEHOLDER_TEXT

#: Clean-baseline numbers for the synthetic rows, chosen round so an expected
#: delta can be written down by hand instead of recomputed by the code under test.
CLEAN: Dict[str, float] = {"accuracy": 0.600, "macro_f1": 0.560, "mae": 1.000, "pearson": 0.400}

#: ``(item id, renderer)`` for the four section-12 controlled figures.
WRITERS: Tuple[Tuple[str, object], ...] = (
    ("6", figure_item06_modalities),
    ("7", figure_item07_rate_curves),
    ("8", figure_item08_locations),
    ("9", figure_item09_segments),
)


def synthetic_rows(**per_scenario: Dict[str, float]) -> List[Dict[str, object]]:
    """One full CSV row per declared scenario, with per-scenario overrides."""

    rows: List[Dict[str, object]] = []
    for name in declared_scenario_names():
        values = dict(CLEAN)
        values.update(per_scenario.get(name, {}))
        row: Dict[str, object] = {"scenario": name}
        row.update(values)
        row.update(
            {
                "text_observed_rate": 0.70,
                "audio_observed_rate": 0.70,
                "vision_observed_rate": 0.70,
            }
        )
        rows.append(row)
    return rows


def load_rows(tmp_path: Path, rows: List[Dict[str, object]]):
    data, reason = load_controlled_metrics(write_controlled_csv(tmp_path / "controlled.csv", rows))
    assert reason is None, reason
    return data


def texts_of(fig) -> List[str]:
    return [text.get_text() for text in fig.findobj(Text)]


def title_of(ax) -> str:
    """``loc="left"`` titles are a separate artist; ``get_title()`` reads the centre one."""

    return ax.get_title(loc="left")


def legend_labels(fig) -> List[str]:
    return [
        text.get_text()
        for ax in fig.get_axes()
        if ax.get_legend() is not None
        for text in ax.get_legend().get_texts()
    ]


def absolute_panels(fig):
    """The four metric panels, i.e. every titled axes except the Δ panel."""

    return [
        ax
        for ax in fig.get_axes()
        if title_of(ax).startswith("(") and not title_of(ax).startswith("(e)")
    ]


def baseline_lines(ax) -> List:
    """``axhline`` leaves a two-point line with a constant y; curves do not."""

    return [
        line
        for line in ax.get_lines()
        if len(line.get_ydata()) == 2 and line.get_ydata()[0] == line.get_ydata()[1]
    ]


@pytest.fixture
def captured_figure(monkeypatch):
    """Capture each rendered figure, before ``save_figure`` closes it."""

    import q2.report_figures as rf

    captured: List[Tuple[str, object]] = []
    real = rf.save_figure

    def spy(fig, stem, outdir, **kwargs):
        captured.append((stem, fig))
        return real(fig, stem, outdir, **kwargs)

    monkeypatch.setattr(rf, "save_figure", spy)
    return captured


@pytest.fixture(autouse=True)
def _shared_style():
    """Install the shared CJK font stack, exactly as the CLI entry point does."""

    from q2.report_style import configure_matplotlib

    configure_matplotlib()


# --------------------------------------------------------------------------
# contract: the CSV the figures read is the one evaluate_controlled writes
# --------------------------------------------------------------------------


def test_csv_metric_columns_match_what_task_metrics_returns() -> None:
    logits = np.asarray([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [2.0, 0.0, 0.0]])
    labels = np.asarray([0, 1, 2, 0])
    values = np.asarray([-1.0, 0.0, 1.0, -0.5])
    metrics = task_metrics(logits, values, labels, values)
    assert tuple(metrics) == CONTROLLED_METRIC_COLUMNS


def test_controlled_columns_are_scenario_then_metrics_then_rates() -> None:
    assert CONTROLLED_COLUMNS[0] == CONTROLLED_SCENARIO_COLUMN == "scenario"
    assert CONTROLLED_COLUMNS[1:5] == ("accuracy", "macro_f1", "mae", "pearson")
    assert CONTROLLED_COLUMNS[5:] == CONTROLLED_RATE_COLUMNS
    assert len(CONTROLLED_COLUMNS) == 8


def test_declared_scenarios_match_the_mask_generator() -> None:
    generated = tuple(scenario.name for scenario in controlled_scenarios())
    assert declared_scenario_names() == generated
    assert len(generated) == 24


def test_every_figure_group_draws_from_generated_scenarios() -> None:
    generated = {scenario.name for scenario in controlled_scenarios()}
    for spec in CONTROLLED_ITEMS:
        assert set(spec.names) <= generated, spec.item
    assert [spec.item for spec in CONTROLLED_ITEMS] == ["6", "7", "8", "9"]
    assert len(controlled_item("6").names) == 7
    assert len(controlled_item("7").names) == 8
    assert len(controlled_item("8").names) == 3
    assert len(controlled_item("9").names) == 4


def test_clean_baseline_is_the_zero_rate_scenario() -> None:
    assert CONTROLLED_CLEAN_SCENARIO == "rate_00"
    assert controlled_item("7").names[0] == "rate_00"
    assert controlled_item("7").labels[0] == "0%"


def test_delta_sign_only_flips_for_mae() -> None:
    assert DELTA_SIGN == {"accuracy": 1.0, "macro_f1": 1.0, "mae": -1.0, "pearson": 1.0}
    assert {key for key, sign in DELTA_SIGN.items() if sign < 0} == {"mae"}


def test_curves_items_use_the_numeric_condition_as_x() -> None:
    assert list(controlled_item("7").x_values) == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    assert list(controlled_item("9").x_values) == [1.0, 2.0, 3.0, 5.0]
    assert list(controlled_item("8").x_values) == [0.0, 1.0, 2.0]


# --------------------------------------------------------------------------
# reading the CSV
# --------------------------------------------------------------------------


def test_written_csv_uses_the_evaluate_controlled_layout(tmp_path: Path) -> None:
    path = write_controlled_csv(tmp_path / "controlled.csv", synthetic_rows())
    assert path.read_bytes().startswith(b"\xef\xbb\xbf"), "evaluate_controlled 写 utf-8-sig"
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        assert tuple(next(csv.reader(stream))) == CONTROLLED_COLUMNS


def test_loader_reads_every_scenario_and_metric(tmp_path: Path) -> None:
    data = load_rows(tmp_path, synthetic_rows(rate_30={"accuracy": 0.500}))
    assert len(data.rows) == 24
    assert data.metric("rate_30", "accuracy") == pytest.approx(0.500)
    assert data.metric("rate_30", "macro_f1") == pytest.approx(CLEAN["macro_f1"])
    assert data.metric("rate_50", "mae") == pytest.approx(CLEAN["mae"])
    assert data.clean("accuracy") == pytest.approx(CLEAN["accuracy"])
    assert data.rows["sync"].observed_rate["text_observed_rate"] == pytest.approx(0.70)


def test_loader_reports_a_missing_file(tmp_path: Path) -> None:
    data, reason = load_controlled_metrics(tmp_path / "not_there.csv")
    assert data is None
    assert "不存在" in reason


def test_loader_rejects_a_header_without_the_metric_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("scenario,accuracy\nrate_00,0.6\n", encoding="utf-8")
    data, reason = load_controlled_metrics(path)
    assert data is None
    assert "缺少指标列" in reason


def test_loader_reports_a_file_without_scenario_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text(",".join(CONTROLLED_COLUMNS) + "\n", encoding="utf-8")
    data, reason = load_controlled_metrics(path)
    assert data is None
    assert "没有场景行" in reason


def test_loader_never_raises_on_a_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.csv"
    path.write_bytes(b"\xff\xfe\x00binary not a csv")
    data, reason = load_controlled_metrics(path)
    assert data is None
    assert reason


# --------------------------------------------------------------------------
# absolute values and the drop from clean
# --------------------------------------------------------------------------


def test_delta_follows_the_plan_sign_convention(tmp_path: Path) -> None:
    data = load_rows(
        tmp_path,
        synthetic_rows(
            rate_30={"accuracy": 0.500, "macro_f1": 0.400, "mae": 1.500, "pearson": 0.250}
        ),
    )
    series = build_controlled_series(controlled_item("7"), data)
    assert series is not None
    index = series.item.names.index("rate_30")
    assert series.absolute["accuracy"][index] == pytest.approx(0.500)
    # clean - missing for Accuracy / Macro-F1 / Pearson
    assert series.delta["accuracy"][index] == pytest.approx(0.600 - 0.500)
    assert series.delta["macro_f1"][index] == pytest.approx(0.560 - 0.400)
    assert series.delta["pearson"][index] == pytest.approx(0.400 - 0.250)
    # missing - clean for MAE, the flipped one
    assert series.delta["mae"][index] == pytest.approx(1.500 - 1.000)
    # all four are positive here, i.e. "worse", despite the sign flip
    assert all(series.delta[key][index] > 0 for key, _, _ in METRIC_PANELS)


def test_delta_is_zero_at_the_clean_scenario(tmp_path: Path) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    series = build_controlled_series(controlled_item("7"), data)
    index = series.item.names.index(CONTROLLED_CLEAN_SCENARIO)
    assert series.has_clean
    for key, _, _ in METRIC_PANELS:
        assert series.delta[key][index] == pytest.approx(0.0)


def test_every_item_covers_its_whole_group(tmp_path: Path) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    for spec in CONTROLLED_ITEMS:
        series = build_controlled_series(spec, data)
        assert series is not None
        assert series.present == spec.names
        assert series.absent == ()
        for key, _, _ in METRIC_PANELS:
            assert len(series.absolute[key]) == len(spec.names)
            assert all(math.isfinite(value) for value in series.absolute[key])


def test_absent_scenario_stays_nan_instead_of_zero(tmp_path: Path) -> None:
    rows = [row for row in synthetic_rows() if row["scenario"] != "rate_50"]
    data = load_rows(tmp_path, rows)
    series = build_controlled_series(controlled_item("7"), data)
    index = series.item.names.index("rate_50")
    assert series.absent == ("rate_50",)
    assert "rate_50" not in series.present
    assert math.isnan(series.absolute["accuracy"][index])
    assert math.isnan(series.delta["accuracy"][index])


def test_series_is_none_when_no_scenario_matches(tmp_path: Path) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    without = data.__class__(rows={"unknown_scenario": data.rows["rate_00"]}, source=data.source)
    assert build_controlled_series(controlled_item("6"), without) is None
    assert build_controlled_series(controlled_item("9"), without) is None


def test_series_without_the_clean_row_has_no_baseline(tmp_path: Path) -> None:
    rows = [row for row in synthetic_rows() if row["scenario"] != CONTROLLED_CLEAN_SCENARIO]
    data = load_rows(tmp_path, rows)
    series = build_controlled_series(controlled_item("6"), data)
    assert series is not None
    assert not series.has_clean
    assert all(math.isnan(series.delta[key][0]) for key, _, _ in METRIC_PANELS)


# --------------------------------------------------------------------------
# the figures themselves
# --------------------------------------------------------------------------


@pytest.mark.parametrize("item_id,writer", WRITERS)
def test_each_figure_writes_a_pdf_and_a_png(tmp_path: Path, item_id: str, writer) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    spec = controlled_item(item_id)
    note = controlled_note(spec, build_controlled_series(spec, data), data.source)
    written = writer(tmp_path, data, note)
    assert len(written) == 2
    assert {path.suffix for path in written} == {".pdf", ".png"}
    for path in written:
        assert path.exists() and path.stat().st_size > 1000
        assert spec.stem in str(path)


@pytest.mark.parametrize("item_id,writer", WRITERS)
def test_each_figure_reserves_its_structure_without_the_csv(
    tmp_path: Path, captured_figure, item_id: str, writer
) -> None:
    written = writer(tmp_path, None, "测试用注释", reason="测试强制缺席")
    assert len(written) == 2
    assert len(captured_figure) == 1
    _, fig = captured_figure[0]
    texts = texts_of(fig)
    assert PLACEHOLDER_TEXT in texts, "占位面板必须显式写出 %s" % PLACEHOLDER_TEXT
    assert CONTROLLED_MISSING_NOTE in texts
    # The reason now sits inside the multi-line footnote, so match the substring.
    assert any("测试强制缺席" in text for text in texts)
    for index, (_, panel, _) in enumerate(METRIC_PANELS):
        assert "(%s) %s" % ("abcd"[index], panel) in texts
    assert "(e) 相对完整输入的下降量（Δ）" in texts
    assert any("尚未产出" in text for text in texts)


@pytest.mark.parametrize("item_id,writer", WRITERS)
def test_absolute_panels_and_the_clean_baseline_are_drawn(
    tmp_path: Path, captured_figure, item_id: str, writer
) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    spec = controlled_item(item_id)
    note = controlled_note(spec, build_controlled_series(spec, data), data.source)
    writer(tmp_path, data, note)
    _, fig = captured_figure[0]
    panels = absolute_panels(fig)
    assert len(panels) == len(METRIC_PANELS)
    for index, (key, panel, _) in enumerate(METRIC_PANELS):
        ax = panels[index]
        assert title_of(ax) == "(%s) %s｜完整输入 %.3f" % ("abcd"[index], panel, CLEAN[key])
        lines = baseline_lines(ax)
        assert lines, "%s 缺少完整输入基准线" % panel
        assert lines[0].get_ydata()[0] == pytest.approx(CLEAN[key])
    assert len(panels[0].get_xticklabels()) == len(spec.names)


def test_delta_panel_lists_all_four_drops(tmp_path: Path, captured_figure) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    spec = controlled_item("6")
    note = controlled_note(spec, build_controlled_series(spec, data), data.source)
    figure_item06_modalities(tmp_path, data, note)
    _, fig = captured_figure[0]
    assert {"ΔAcc", "ΔF1", "ΔMAE", "Δr"} <= set(legend_labels(fig))
    delta_axes = [ax for ax in fig.get_axes() if title_of(ax).startswith("(e)")]
    assert len(delta_axes) == 1
    assert title_of(delta_axes[0]) == "(e) 相对完整输入（%s）的下降量" % CONTROLLED_CLEAN_SCENARIO


def test_delta_panel_falls_back_to_a_placeholder_without_the_clean_row(
    tmp_path: Path, captured_figure
) -> None:
    rows = [row for row in synthetic_rows() if row["scenario"] != CONTROLLED_CLEAN_SCENARIO]
    data = load_rows(tmp_path, rows)
    spec = controlled_item("6")
    series = build_controlled_series(spec, data)
    note = controlled_note(spec, series, data.source)
    figure_item06_modalities(tmp_path, data, note)
    _, fig = captured_figure[0]
    texts = texts_of(fig)
    assert any("缺少完整输入基准行" in text for text in texts)
    assert any("没有基准就无法计算下降量" in text for text in texts)
    for ax in absolute_panels(fig):
        assert not baseline_lines(ax), "无基准行时不得画基准线"
        assert ax.get_legend() is None, "无基准行时不画图例"


def test_absent_scenario_is_reported_on_the_figure(tmp_path: Path, captured_figure) -> None:
    rows = [row for row in synthetic_rows() if row["scenario"] != "modalities_vision"]
    data = load_rows(tmp_path, rows)
    spec = controlled_item("6")
    series = build_controlled_series(spec, data)
    figure_item06_modalities(tmp_path, data, controlled_note(spec, series, data.source), reason=None)
    _, fig = captured_figure[0]
    assert any("modalities_vision" in text for text in texts_of(fig))


# --------------------------------------------------------------------------
# footnotes
# --------------------------------------------------------------------------


def test_note_says_not_yet_produced_without_data() -> None:
    note = controlled_note(controlled_item("9"), None, "")
    assert PLACEHOLDER_TEXT in note
    assert "数据源" in note


def test_note_states_the_sign_convention(tmp_path: Path) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    spec = controlled_item("8")
    note = controlled_note(spec, build_controlled_series(spec, data), data.source)
    assert "ΔMAE = 缺失 - 完整" in note
    assert "完整输入" in note and CONTROLLED_CLEAN_SCENARIO in note
    assert "3/3 个场景已产出" in note


def test_note_flags_the_setting_shared_between_items_6_and_7(tmp_path: Path) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    for item_id in ("6", "7"):
        spec = controlled_item(item_id)
        note = controlled_note(spec, build_controlled_series(spec, data), data.source)
        assert "掩码种子" in note, item_id
    spec = controlled_item("8")
    assert "掩码种子" not in controlled_note(spec, build_controlled_series(spec, data), data.source)


def test_surplus_scenarios_are_reported_once(tmp_path: Path) -> None:
    data = load_rows(tmp_path, synthetic_rows())
    first = controlled_note(
        controlled_item("6"),
        build_controlled_series(controlled_item("6"), data),
        data.source,
        surplus=("async", "sync"),
    )
    assert "async、sync" in first
    later = controlled_note(
        controlled_item("8"),
        build_controlled_series(controlled_item("8"), data),
        data.source,
        surplus=("async", "sync"),
    )
    assert "async" not in later


# --------------------------------------------------------------------------
# the --synthetic-check path
# --------------------------------------------------------------------------


def test_synthetic_check_covers_the_controlled_figures(tmp_path: Path) -> None:
    import q2.report_figures as rf

    written = rf.run_synthetic_check(tmp_path)
    stems = {Path(path).stem for path in written}
    for spec in rf.CONTROLLED_ITEMS:
        assert "synthetic_%s" % spec.stem in stems
    assert "synthetic_fig06_modality_combinations_placeholder" in stems
    assert len(written) == 2 * len(stems)
