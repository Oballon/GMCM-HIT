"""Contract test: the items-6..9 remediation command must actually run.

Each placeholder of the four controlled figures (plan section 12 items 6-9)
advertises the command that produces
``q2_artifacts/report/controlled_scenarios.csv``.  An earlier revision printed
only ``--output``, so a reader who copied it aborted on argparse: ``--data``,
``--normalizer``, ``--bert`` and ``--checkpoint`` are all required by
``q2.evaluate_controlled``.

This test renders a placeholder, reads the advertised command straight off the
figure, and checks it against the *actual* parser in
``q2/evaluation/evaluate_controlled.py``.  That parser's option set is read with
:mod:`ast` rather than by importing the module, so this check needs no CUDA
device (a live parse of the same argument list was also run separately against
the real parser).  It does not, however, avoid importing torch: importing
``q2.report_figures`` executes ``q2/__init__.py`` and then ``q2/data.py``, which
imports torch, so torch must be importable even though the test never allocates
a CUDA context.
"""

from __future__ import annotations

import ast
import shlex
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
from matplotlib.text import Text

from q2.report_figures import CONTROLLED_CSV, DATA_PICKLE, figure_item06_modalities

EVALUATE_SOURCE = Path(__file__).resolve().parents[1] / "evaluation" / "evaluate_controlled.py"
COMMAND_MARKER = "python -m q2.evaluate_controlled"
#: The four options the fix restored; every one is ``required=True`` upstream.
RESTORED_OPTIONS = ("--data", "--normalizer", "--bert", "--checkpoint")


def parser_options(path: Path) -> Tuple[List[str], List[str]]:
    """The ``(required, known)`` option strings of the argparse parser in ``path``.

    Options are recognised by ``parser.add_argument("--...", ...)``; a call is
    ``required`` when it passes ``required=True``.
    """

    tree = ast.parse(path.read_text(encoding="utf-8"))
    required: List[str] = []
    known: List[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        name = node.args[0].value
        if not (isinstance(name, str) and name.startswith("--")):
            continue
        known.append(name)
        demanded = any(
            keyword.arg == "required"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in node.keywords
        )
        if demanded:
            required.append(name)
    return sorted(set(required)), sorted(set(known))


def advertised_command(tmp_path: Path, monkeypatch) -> str:
    """The evaluate_controlled command printed on a missing-CSV placeholder."""

    import q2.report_figures as report_figures

    captured: List[object] = []

    def spy(fig, stem, outdir, **kwargs):
        captured.append(fig)
        return []

    monkeypatch.setattr(report_figures, "save_figure", spy)
    figure_item06_modalities(tmp_path, None, "测试用注释", reason="测试强制缺席")
    assert len(captured) == 1, "占位渲染应恰好产出一张图"
    # ``figure_note`` writes the whole multi-line note as one Text artist.
    for text in captured[0].findobj(Text):
        for line in text.get_text().splitlines():
            if COMMAND_MARKER in line:
                return line[line.index(COMMAND_MARKER) :]
    raise AssertionError("占位面板未打印 evaluate_controlled 命令")


@pytest.fixture(autouse=True)
def _shared_style():
    """Install the shared CJK font stack, exactly as the CLI entry point does."""

    from q2.report_style import configure_matplotlib

    configure_matplotlib()


def test_placeholder_advertises_a_runnable_command(tmp_path: Path, monkeypatch) -> None:
    required, known = parser_options(EVALUATE_SOURCE)
    # Guard the guard: these four must remain required, or the test proves nothing.
    assert set(RESTORED_OPTIONS) <= set(required)

    tokens = shlex.split(advertised_command(tmp_path, monkeypatch))
    assert tokens[:3] == ["python", "-m", "q2.evaluate_controlled"]

    options: Dict[str, str] = {}
    index = 3
    while index < len(tokens):
        option = tokens[index]
        assert option.startswith("--"), "命令中 %r 不是选项名" % option
        assert option in known, "命令含解析器不认识的选项 %s" % option
        assert index + 1 < len(tokens), "选项 %s 缺少取值" % option
        options[option] = tokens[index + 1]
        index += 2

    missing = [option for option in required if option not in options]
    assert not missing, "命令缺少必需选项：%s" % " ".join(missing)
    assert options["--output"] == CONTROLLED_CSV.as_posix()
    assert options["--data"] == DATA_PICKLE.as_posix()
    assert options["--bert"] == "q2_artifacts/bert-base-uncased"
    assert options["--checkpoint"] == "q2_artifacts/runs/mtp_prmf_seed1111/best.pt"
