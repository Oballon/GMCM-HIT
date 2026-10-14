"""Convert the Question-2 markdown section into a paper-formatted Word document.

Formatting follows the standard Chinese degree-thesis layout:

* 正文 宋体 小四(12pt)，1.5 倍行距，首行缩进 2 字符，两端对齐
* 各级标题 黑体，逐级缩小；一级标题居中
* 公式 居中、右侧自动编号 ``(5-n)``，使用 Word 原生上下标
* 表题在表上方居中，图题在图下方居中，均为五号黑体
* 表格 宋体 小五(9pt)，表头加粗并加底纹

LaTeX is not written out verbatim: each formula is parsed into styled runs so the
printed page shows real superscripts, subscripts, Greek letters and fractions
instead of ``$`` noise.  Nothing is dropped silently -- any construct the parser
cannot interpret falls back to a readable plain-text form.

Usage::

    python -m q2.reporting.build_paper_doc
    python -m q2.reporting.build_paper_doc --source a.md --output b.doc
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from q2.reporting.latex_omml import latex_to_omml

# --------------------------------------------------------------------------- #
# Typography constants (Chinese thesis standard)
# --------------------------------------------------------------------------- #

SONG = "宋体"
HEI = "黑体"
KAI = "楷体"
LATIN = "Times New Roman"
MONO = "Consolas"

SIZE_TITLE = Pt(16)       # 章标题 三号
SIZE_H1 = Pt(15)          # 一级标题 小三
SIZE_H2 = Pt(14)          # 二级标题 四号
SIZE_H3 = Pt(13)          # 三级标题 小四
SIZE_BODY = Pt(12)        # 正文 小四
SIZE_CAPTION = Pt(10.5)   # 表题/图题 五号
SIZE_TABLE = Pt(9)        # 表内文字 小五
SIZE_NOTE = Pt(10.5)      # 说明文字 五号
SIZE_CODE = Pt(9)
SIZE_MATH = Pt(11.5)

GRAY = RGBColor(0x40, 0x40, 0x40)
RULE_COLOR = "808080"

# --------------------------------------------------------------------------- #
# LaTeX -> styled tokens
# --------------------------------------------------------------------------- #

RAW, TEXT, SUP, SUB, FRAC = "raw", "text", "sup", "sub", "frac"


class MathPiece(list):
    """Inline run group that optionally carries the LaTeX it came from.

    Subclassing list keeps every existing ``for tokens, bold in pieces`` loop
    working unchanged; the extra attribute lets the emitter upgrade a piece to a
    native equation when it originated from ``$...$``.
    """

    latex: str = ""

    def __init__(self, tokens: List[Token], bold: bool = False) -> None:
        super().__init__((tokens, bold))
        self.latex = ""
Token = Tuple[str, object]

GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι",
    "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ",
    "Omega": "Ω",
}

#: Relations / operators rendered as a single upright glyph.
GLYPHS = {
    "times": "×", "cdot": "·", "odot": "⊙", "pm": "±", "mp": "∓",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "equiv": "≡", "sim": "~", "propto": "∝",
    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆",
    "cup": "∪", "cap": "∩", "setminus": "\\", "smallsetminus": "\\",
    "emptyset": "∅", "varnothing": "∅", "forall": "∀", "exists": "∃",
    "infty": "∞", "partial": "∂", "nabla": "∇", "ast": "*",
    "leftarrow": "←", "rightarrow": "→", "to": "→", "Rightarrow": "⇒",
    "leftrightarrow": "↔", "mapsto": "↦",
    "sum": "Σ", "prod": "Π", "int": "∫",
    "ldots": "…", "dots": "…", "cdots": "…",
    "colon": ": ",
}

#: Named operators: upright text, spelling preserved.
OPERATORS = {
    "log": "log", "ln": "ln", "exp": "exp", "tanh": "tanh", "sin": "sin",
    "cos": "cos", "softmax": "softmax", "sigmoid": "σ", "arg": "arg",
    "max": "max", "min": "min", "mean": "mean", "sg": "sg", "det": "det",
    "lim": "lim", "mod": "mod",
}

#: Purely typographic commands that must disappear.
INVISIBLE = {
    "left", "right", "bigl", "bigr", "Bigl", "Bigr", "big", "Big",
    "biggl", "biggr", "bigg", "Bigg", "displaystyle", "textstyle",
    "limits", "nolimits", "quad", "qquad",
}

TEXT_WRAPPERS = {"text", "mathrm", "operatorname", "textrm", "mbox", "textnormal"}
MATH_WRAPPERS = {"mathbb", "mathcal", "mathbf", "boldsymbol", "mathit",
                 "mathsf", "mathtt", "mathfrak"}

COMMAND = re.compile(r"\\([A-Za-z]+)\s*")
DOUBLE_BACKSLASH = re.compile(r"\\\\")


def parse_latex(tex: str) -> List[Token]:
    """Parse a LaTeX fragment into styled tokens."""

    return _parse(tex.replace("\n", " "))


def _parse(s: str) -> List[Token]:
    s = DOUBLE_BACKSLASH.sub(" ", s)
    tokens: List[Token] = []
    buffer: List[str] = []

    def flush() -> None:
        if buffer:
            tokens.append((RAW, "".join(buffer)))
            buffer.clear()

    def take_group(at: int) -> Tuple[Optional[str], int]:
        """Read a brace group without skipping spaces (TeX space semantics)."""

        if at < len(s) and s[at] == "{":
            depth, cursor = 0, at
            while cursor < len(s):
                if s[cursor] == "{":
                    depth += 1
                elif s[cursor] == "}":
                    depth -= 1
                    if depth == 0:
                        return s[at + 1:cursor], cursor + 1
                cursor += 1
            return s[at + 1:], len(s)
        return None, at

    def take_operand(at: int) -> Tuple[str, int]:
        """Read one ``{...}`` group, or a single token when braces are absent.

        Handles both ``\\frac{1}{4}`` and the terse ``\\tfrac12``.
        """

        group, after = take_group(at)
        if group is not None:
            return group, after
        while at < len(s) and s[at] == " ":
            at += 1
        if at >= len(s):
            return "", at
        if s[at] == "\\":
            match = COMMAND.match(s, at)
            if match:
                return "\\" + match.group(1), match.end()
        return s[at], at + 1

    index, length = 0, len(s)
    while index < length:
        char = s[index]

        # ---- backslash commands ------------------------------------------- #
        if char == "\\":
            match = COMMAND.match(s, index)
            if match:
                name = match.group(1)
                cursor = match.end()
                # TeX swallows the whitespace that terminates a control word.
                while cursor < length and s[cursor] == " ":
                    cursor += 1

                if name in TEXT_WRAPPERS:
                    payload, cursor = take_group(cursor)
                    flush()
                    tokens.append((TEXT, _clean_text(payload or "")))

                elif name in MATH_WRAPPERS:
                    payload, cursor = take_group(cursor)
                    flush()
                    tokens.extend(_parse(payload or ""))

                elif name in ("frac", "dfrac", "tfrac"):
                    flush()
                    numerator, cursor = take_operand(cursor)
                    denominator, cursor = take_operand(cursor)
                    tokens.append((FRAC, (_parse(numerator), _parse(denominator))))

                elif name == "sqrt":
                    payload, cursor = take_operand(cursor)
                    flush()
                    tokens.append((RAW, "√("))
                    tokens.extend(_parse(payload))
                    tokens.append((RAW, ")"))

                elif name in ("overline", "bar"):
                    payload, cursor = take_operand(cursor)
                    flush()
                    # A combining macron keeps the bar attached to its symbol,
                    # which is the conventional notation (O with a bar rather
                    # than an explicit mean() call).
                    tokens.extend(_apply_accent(_parse(payload), "bar"))

                elif name in ("hat", "widehat", "tilde", "widetilde", "dot"):
                    payload, cursor = take_operand(cursor)
                    flush()
                    inner = _parse(payload)
                    if name == "dot":
                        tokens.append((RAW, "d("))
                        tokens.extend(inner)
                        tokens.append((RAW, ")/dt"))
                    else:
                        tokens.extend(_apply_accent(inner, "hat" if "hat" in name else "tilde"))

                elif name in GREEK:
                    buffer.append(GREEK[name])

                elif name in GLYPHS:
                    buffer.append(GLYPHS[name])

                elif name == "quad" or name == "qquad":
                    # Spacing commands are invisible but must still separate
                    # their neighbours, or `W_T\,\text{BERT}` would glue.
                    buffer.append(" ")

                elif name in OPERATORS:
                    flush()
                    tokens.append((TEXT, OPERATORS[name]))

                elif name in INVISIBLE:
                    pass

                else:
                    buffer.append(name)      # unknown command: keep the name
                index = cursor
                continue

            # Escaped literals.
            if index + 1 < length:
                nxt = s[index + 1]
                if nxt in "{}%&_#":
                    buffer.append(nxt)
                    index += 2
                    continue
                if nxt == "|":
                    buffer.append("‖")
                    index += 2
                    continue
                if nxt == "\\":
                    buffer.append(" ")
                    index += 2
                    continue
            if index + 1 < length and s[index + 1] in ",;:!":
                # A thin space still separates two adjacent symbols.
                buffer.append(" ")
                index += 2
                continue
            index += 1
            continue

        # ---- scripts ------------------------------------------------------- #
        if char in "^_":
            kind = SUP if char == "^" else SUB
            cursor = index + 1
            payload, after = take_group(cursor)
            if payload is None:
                payload, after = take_operand(cursor)
            flush()
            tokens.append((kind, _parse(payload)))
            index = after
            continue

        # ---- braces and whitespace ----------------------------------------- #
        if char in "{}":
            index += 1
            continue
        if char == "~":
            buffer.append(" ")
            index += 1
            continue
        if char == " ":
            # Keep one separating space so `\qquad`-free LaTeX still reads well.
            if buffer and not buffer[-1].endswith(" "):
                buffer.append(" ")
            index += 1
            continue

        buffer.append(char)
        index += 1

    flush()
    return _tidy(tokens)


#: Combining diacritics keep accents attached to their letter, which reads far
#: better in print than a trailing ``^`` (no Unicode precomposed forms exist for
#: most capital letters).
_ACCENTS = {
    "hat": "\u0302",
    "tilde": "\u0303",
    "bar": "\u0304",
}

#: Letters with a Unicode precomposed accent form, used when available.
_PRECOMPOSED = {
    ("hat", "y"): "\u0177", ("hat", "Y"): "\u0176",
    ("tilde", "n"): "\u00f1", ("tilde", "N"): "\u00d1",
}


def _apply_accent(tokens: Sequence[Token], accent: str) -> List[Token]:
    """Attach an accent to the first character of the first text run."""

    result: List[Token] = []
    applied = False
    for kind, value in tokens:
        if not applied and kind == RAW and str(value):
            text = str(value)
            head, tail = text[0], text[1:]
            precomposed = _PRECOMPOSED.get((accent, head))
            head = precomposed if precomposed else head + _ACCENTS[accent]
            result.append((RAW, head + tail))
            applied = True
        elif not applied and kind in (SUP, SUB, FRAC):
            # Accent on a compound expression: wrap it instead of misattaching.
            result.append((RAW, "(" ))
            result.append((kind, value))
            result.append((RAW, ")" + _ACCENTS[accent]))
            applied = True
        else:
            result.append((kind, value))
    if not applied:
        result.append((RAW, _ACCENTS[accent]))
    return result


def _tidy(tokens: Sequence[Token]) -> List[Token]:
    """Collapse duplicated and dangling spaces introduced by parsing."""

    tidied: List[Token] = []
    for kind, value in tokens:
        if kind in (RAW, TEXT):
            text = re.sub(r" +", " ", str(value))
            if not text:
                continue
            # A pure-space run must never be dropped: it may be the only thing
            # separating two tokens (e.g. the gap in "表 5-3-1").  Only collapse
            # it when the previous run already ends with whitespace.
            if (
                not text.strip()
                and tidied
                and tidied[-1][0] in (RAW, TEXT)
                and str(tidied[-1][1]).endswith(" ")
            ):
                continue
            tidied.append((kind, text))
        else:
            tidied.append((kind, value))
    while tidied and tidied[-1][0] in (RAW, TEXT) and not tidied[-1][1].strip():
        tidied.pop()
    if tidied and tidied[0][0] in (RAW, TEXT):
        tidied[0] = (tidied[0][0], tidied[0][1].lstrip(" "))
    return tidied

def _take_group(s: str, index: int) -> Tuple[Optional[str], int]:
    """Read a ``{...}`` group; return (None, index) when absent."""

    while index < len(s) and s[index] == " ":
        index += 1
    if index >= len(s) or s[index] != "{":
        return None, index
    depth, start = 0, index
    while index < len(s):
        if s[index] == "{":
            depth += 1
        elif s[index] == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1:index], index + 1
        index += 1
    return s[start + 1:], len(s)


def _clean_text(payload: str) -> str:
    """Flatten a ``\\text{...}`` payload."""

    text = re.sub(r"\\([A-Za-z]+)\s*", lambda m: GREEK.get(m.group(1), m.group(1)), payload)
    return text.replace("\\", "").strip()


def token_plain(tokens: Sequence[Token]) -> str:
    """Collapse tokens to one readable string (tables, notes)."""

    parts: List[str] = []
    for kind, value in tokens:
        if kind in (RAW, TEXT):
            parts.append(str(value))
        elif kind == SUP:
            parts.append("^" + token_plain(value))
        elif kind == SUB:
            parts.append("_" + token_plain(value))
        elif kind == FRAC:
            numerator, denominator = value
            parts.append("(%s)/(%s)" % (token_plain(numerator), token_plain(denominator)))
    return "".join(parts)


def latex_to_text(tex: str) -> str:
    """Plain single-line rendering for table cells and short notes."""

    text = re.sub(r"\s+", " ", token_plain(parse_latex(tex)))
    return text.replace(" ^", "^").replace(" _", "_").strip()


# --------------------------------------------------------------------------- #
# Word run helpers
# --------------------------------------------------------------------------- #


def apply_font(run, latin: str, cjk: str, size: Pt, *, bold: bool = False,
               italic: bool = False, superscript: bool = False,
               subscript: bool = False) -> None:
    run.bold = bold
    run.italic = italic
    run.font.size = size
    if superscript:
        run.font.superscript = True
    if subscript:
        run.font.subscript = True
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:ascii"), latin)
    fonts.set(qn("w:hAnsi"), latin)
    fonts.set(qn("w:eastAsia"), cjk)


def emit_runs(paragraph, tokens: Sequence[Token], size: Pt, *, latin: str = LATIN,
              cjk: str = SONG, bold: bool = False, script: Optional[str] = None) -> None:
    """Render tokens, using real Word superscript/subscript.

    ``script`` is passed down so a nested script is applied to every run it
    produces (mathematical notation such as ``x^{a^{b}}`` stays legible).
    """

    for kind, value in tokens:
        if kind == RAW:
            run = paragraph.add_run(str(value))
            apply_font(run, latin, cjk, size, bold=bold,
                       superscript=(script == "sup"), subscript=(script == "sub"))
        elif kind == TEXT:
            run = paragraph.add_run(str(value))
            apply_font(run, latin, cjk, size, bold=bold,
                       superscript=(script == "sup"), subscript=(script == "sub"))
        elif kind == SUP:
            _emit_script(paragraph, value, size, latin, cjk, bold, "sup")
        elif kind == SUB:
            _emit_script(paragraph, value, size, latin, cjk, bold, "sub")
        elif kind == FRAC:
            numerator, denominator = value
            run = paragraph.add_run("(")
            apply_font(run, latin, cjk, size, bold=bold)
            emit_runs(paragraph, numerator, size, latin=latin, cjk=cjk, bold=bold, script=script)
            run = paragraph.add_run(")/(")
            apply_font(run, latin, cjk, size, bold=bold)
            emit_runs(paragraph, denominator, size, latin=latin, cjk=cjk, bold=bold, script=script)
            run = paragraph.add_run(")")
            apply_font(run, latin, cjk, size, bold=bold)


def emit_rich(paragraph, pieces, size: Pt, *, latin: str = LATIN, cjk: str = SONG) -> None:
    """Render ``(tokens, bold)`` pairs produced by :meth:`Renderer.inline`.

    A piece carrying LaTeX is emitted as a real equation so inline symbols such
    as ``Q_{select}`` render with a true subscript instead of an underscore.
    """

    for tokens, bold in pieces:
        latex = getattr(tokens, "latex", None)
        if latex and not bold:
            if append_math(paragraph, latex):
                continue
        emit_runs(paragraph, tokens, size, latin=latin, cjk=cjk, bold=bold)


def _emit_script(paragraph, tokens, size: Pt, latin: str, cjk: str, bold: bool,
                 script: str) -> None:
    """Scripts shrink and inherit the script state onto every produced run."""

    start = len(paragraph.runs)
    emit_runs(paragraph, tokens, Pt(max(size.pt * 0.72, 7.0)),
              latin=latin, cjk=cjk, bold=bold, script=script)
    for run in paragraph.runs[start:]:
        if script == "sup":
            run.font.superscript = True
        else:
            run.font.subscript = True


# --------------------------------------------------------------------------- #
# Markdown parsing
# --------------------------------------------------------------------------- #

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
BULLET = re.compile(r"^([-*])\s+(.*)$")
NUMBERED = re.compile(r"^(\d+)\.\s+(.*)$")
TABLE_SEP = re.compile(r"^\|[\s:\-|]+\|$")
RULE = re.compile(r"^-{3,}$")
CODE_FENCE = re.compile(r"^```")
MATH_INLINE = re.compile(r"\$([^$]+)\$")
INLINE_CODE = re.compile(r"`([^`]+)`")
CAPTION = re.compile(r"^\*\*(表|图)\s*(\d+(?:\.\d+)*)\s+(.+?)\*\*$")


class Renderer:
    """Stateful markdown -> Word renderer."""

    def __init__(self, document: Document) -> None:
        self.doc = document
        self.equation_index = 0
        self.equation_chapter = 1
        self._equation_chapter_set = False
        self.equations: List[Dict[str, str]] = []

    # -- inline --------------------------------------------------------- #

    def inline(self, text: str) -> List[Tuple[List[Token], bool]]:
        """Convert markdown emphasis and inline math into ``(tokens, bold)`` pairs."""

        # Each stash slot records (tokens, latex); latex is set for $...$ so the
        # piece can later be emitted as a native equation.
        stash: List[Tuple[List[Token], str]] = []

        def keep(tokens: List[Token], latex: str = "") -> str:
            stash.append((tokens, latex))
            return "\x00%d\x00" % (len(stash) - 1)

        text = INLINE_CODE.sub(lambda m: keep([(TEXT, m.group(1))]), text)
        text = MATH_INLINE.sub(lambda m: keep(parse_latex(m.group(1)), m.group(1)), text)

        pieces: List[Tuple[List[Token], bool]] = []
        for piece in re.split(r"(\*\*.+?\*\*|(?<!\*)\*[^*]+\*(?!\*))", text):
            if not piece:
                continue
            strong = piece.startswith("**") and piece.endswith("**") and len(piece) > 4
            light = (not strong) and piece.startswith("*") and piece.endswith("*") and len(piece) > 2
            body = piece[2:-2] if strong else (piece[1:-1] if light else piece)
            for position, chunk in enumerate(re.split(r"\x00(\d+)\x00", body)):
                if position % 2 == 1:
                    # A stashed formula cannot carry emphasis itself, so bold
                    # emphasis collapses to plain text at this point.
                    restored, latex = stash[int(chunk)]
                    target = [(TEXT, token_plain(restored))] if strong else restored
                    piece = MathPiece(target, strong)
                    if latex and not strong:
                        piece.latex = latex
                    pieces.append(piece)
                elif chunk:
                    pieces.append(MathPiece([(RAW, chunk)], strong))
        return pieces

    def plain(self, text: str) -> str:
        """Flatten inline markup to plain text (for captions and notes)."""

        return "".join(token_plain(tokens) for tokens, _ in self.inline(text))

    # -- blocks --------------------------------------------------------- #

    def body(self, pieces, *, indent: bool = True,
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, size: Pt = SIZE_BODY,
             cjk: str = SONG, space_after: Pt = Pt(3), spacing: float = 1.5) -> None:
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = align
        fmt = paragraph.paragraph_format
        fmt.space_after = space_after
        fmt.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
        fmt.line_spacing = spacing
        if indent:
            fmt.first_line_indent = size * 2
        emit_rich(paragraph, pieces, size, cjk=cjk)

    def heading(self, level: int, text: str) -> None:
        # 一级章标题形如 "2 鲁棒性模型…"：公式编号跟随所在章
        if level == 2 or (level == 1 and text[:1].isdigit()):
            import re as _re
            m = _re.match(r"(\d+)\s", text)
            if m:
                self.equation_chapter = int(m.group(1))
                self.equation_index = 0
        sizes = {1: SIZE_TITLE, 2: SIZE_H1, 3: SIZE_H2, 4: SIZE_H3}
        paragraph = self.doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.line_spacing = 1.5
        if level == 1:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fmt.space_before = Pt(0)
            fmt.space_after = Pt(18)
        else:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            fmt.space_before = Pt(12 if level == 2 else 9)
            fmt.space_after = Pt(6)
            fmt.keep_with_next = True
        size = sizes.get(level, SIZE_H3)
        for tokens, _ in self.inline(text):
            emit_runs(paragraph, tokens, size, latin=LATIN, cjk=HEI, bold=True)

    def equation(self, latex: str) -> None:
        """Centred formula plus right-aligned ``(5-n)`` number."""

        self.equation_index += 1
        number = "(%d.%d)" % (self.equation_chapter, self.equation_index)
        self.equations.append({"number": number, "latex": latex})

        table = self.doc.add_table(rows=1, cols=2)
        table.autofit = False
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for column, width in zip(table.columns, (Cm(13.2), Cm(2.4))):
            column.width = width
        for cell, width in zip(table.rows[0].cells, (Cm(13.2), Cm(2.4))):
            cell.width = width
            cell.text = ""

        formula = table.rows[0].cells[0].paragraphs[0]
        formula.alignment = WD_ALIGN_PARAGRAPH.CENTER
        formula.paragraph_format.space_before = Pt(6)
        formula.paragraph_format.space_after = Pt(6)
        formula.paragraph_format.line_spacing = 1.3
        # A real OMML equation is the whole point of this branch: the previous
        # Unicode approximation lost every fraction and limit structure.
        if not append_math(formula, latex):
            emit_runs(formula, parse_latex(latex), SIZE_MATH)

        label = table.rows[0].cells[1].paragraphs[0]
        label.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        label.paragraph_format.space_before = Pt(6)
        label.paragraph_format.space_after = Pt(6)
        run = label.add_run(number)
        apply_font(run, LATIN, SONG, SIZE_MATH)

    def table(self, rows: Sequence[Sequence[str]]) -> None:
        header, *body = rows
        table = self.doc.add_table(rows=1, cols=len(header))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        for index, value in enumerate(header):
            cell = table.rows[0].cells[index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            emit_mixed(paragraph, value.replace("**", ""), SIZE_TABLE,
                       latin=LATIN, cjk=HEI, bold=True)
            shade_cell(cell, "EDEDED")

        for row in body:
            cells = table.add_row().cells
            for index in range(len(header)):
                value = row[index] if index < len(row) else ""
                cells[index].text = ""
                paragraph = cells[index].paragraphs[0]
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                bold = value.startswith("**") and value.endswith("**")
                emit_mixed(paragraph, value.replace("**", ""), SIZE_TABLE,
                           latin=LATIN, cjk=SONG, bold=bold)

        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(4)
        spacer.paragraph_format.line_spacing = 1.0

    def caption(self, kind: str, number: str, rest: str) -> None:
        """表题在表上方、图题在图下方：五号黑体居中。"""

        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fmt = paragraph.paragraph_format
        fmt.space_before = Pt(8)
        fmt.space_after = Pt(4)
        fmt.line_spacing = 1.2
        fmt.keep_with_next = True
        emit_runs(paragraph, parse_latex("%s %s %s" % (kind, number, rest)), SIZE_CAPTION,
                  cjk=HEI, bold=True)

    def note(self, lines: Sequence[str]) -> None:
        for line in lines:
            if not line.strip():
                continue
            paragraph = self.doc.add_paragraph()
            fmt = paragraph.paragraph_format
            fmt.left_indent = Cm(0.6)
            fmt.space_after = Pt(3)
            fmt.line_spacing = 1.25
            emit_rich(paragraph, self.inline(line), SIZE_NOTE, cjk=KAI)
            for run in paragraph.runs:
                run.font.color.rgb = GRAY
            left_rule(paragraph)

    def code(self, lines: Sequence[str]) -> None:
        paragraph = self.doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.left_indent = Cm(0.8)
        fmt.space_before = Pt(4)
        fmt.space_after = Pt(8)
        fmt.line_spacing = 1.0
        shade_paragraph(paragraph, "F5F5F5")
        run = paragraph.add_run("\n".join(lines))
        apply_font(run, MONO, MONO, SIZE_CODE)
        run.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    def list_item(self, marker: str, text: str) -> None:
        paragraph = self.doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.left_indent = Cm(1.0)
        fmt.first_line_indent = Cm(-0.5)
        fmt.space_after = Pt(2)
        fmt.line_spacing = 1.4
        run = paragraph.add_run(marker + " ")
        apply_font(run, LATIN, SONG, SIZE_BODY)
        emit_rich(paragraph, self.inline(text), SIZE_BODY)

    def rule(self) -> None:
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(6)
        bottom_rule(paragraph)


# --------------------------------------------------------------------------- #
# XML helpers
# --------------------------------------------------------------------------- #


def shade_cell(cell, fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def shade_paragraph(paragraph, fill: str) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    ppr.append(shd)


def emit_mixed(paragraph, text: str, size: Pt, *, latin: str = LATIN,
               cjk: str = SONG, bold: bool = False) -> None:
    """Write text that may contain ``$...$`` mathematics.

    Segments outside the math delimiters are emitted as ordinary runs, and each
    ``$...$`` segment becomes a native equation, so table cells and captions no
    longer leak literal dollar signs or un-rendered LaTeX.
    """

    for index, segment in enumerate(re.split(r"\$([^$]+)\$", text)):
        if not segment:
            continue
        if index % 2 == 1:
            if not append_math(paragraph, segment):
                run = paragraph.add_run(segment)
                apply_font(run, latin, cjk, size, bold=bold, italic=True)
            continue
        run = paragraph.add_run(segment)
        apply_font(run, latin, cjk, size, bold=bold)


def append_math(paragraph, latex: str) -> bool:
    """Append a native Word equation built from LaTeX.  False when unusable."""

    tex = (latex or "").strip()
    if not tex:
        return False
    try:
        from docx.oxml import parse_xml

        element = parse_xml(latex_to_omml(tex))
    except Exception:  # noqa: BLE001 - a malformed formula must not kill the run
        return False
    paragraph._p.append(element)
    return True


def _paragraph_border(paragraph, side: str, size: str, color: str) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    borders = ppr.find(qn("w:pBdr"))
    if borders is None:
        borders = OxmlElement("w:pBdr")
        ppr.append(borders)
    edge = OxmlElement("w:" + side)
    edge.set(qn("w:val"), "single")
    edge.set(qn("w:sz"), size)
    edge.set(qn("w:space"), "6" if side == "left" else "1")
    edge.set(qn("w:color"), color)
    borders.append(edge)


def left_rule(paragraph) -> None:
    _paragraph_border(paragraph, "left", "12", RULE_COLOR)


def bottom_rule(paragraph) -> None:
    _paragraph_border(paragraph, "bottom", "6", "AAAAAA")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def convert(source: Path, output: Path,
            equations_path: Optional[Path] = None) -> None:
    lines = source.read_text(encoding="utf-8").split("\n")
    document = Document()

    section = document.sections[0]
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.6)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)

    normal = document.styles["Normal"]
    normal.font.name = LATIN
    normal.font.size = SIZE_BODY
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    normal.paragraph_format.line_spacing = 1.5

    renderer = Renderer(document)
    index, total = 0, len(lines)
    in_code = False
    code_buffer: List[str] = []

    while index < total:
        line = lines[index]
        stripped = line.strip()

        if CODE_FENCE.match(stripped):
            if in_code:
                renderer.code(code_buffer)
                code_buffer = []
            in_code = not in_code
            index += 1
            continue
        if in_code:
            code_buffer.append(line)
            index += 1
            continue

        if not stripped:
            index += 1
            continue
        if RULE.match(stripped):
            renderer.rule()
            index += 1
            continue

        # ---- table / figure captions --------------------------------------- #
        # Must be tested before inline emphasis: ``**表 5-3-1 ...**`` would
        # otherwise be consumed as a bold paragraph and lose the 表 prefix.
        caption = CAPTION.match(stripped)
        if caption:
            renderer.caption(caption.group(1), caption.group(2), caption.group(3))
            index += 1
            continue

        # ---- display math -------------------------------------------------- #
        if stripped.startswith("$$"):
            block: List[str] = []
            remainder = stripped[2:]
            if remainder.endswith("$$") and len(remainder) > 2:
                block.append(remainder[:-2])
                index += 1
            else:
                if remainder:
                    block.append(remainder)
                index += 1
                while index < total and "$$" not in lines[index]:
                    block.append(lines[index].strip())
                    index += 1
                if index < total:
                    index += 1
            renderer.equation(" ".join(part for part in block if part))
            continue

        heading = HEADING.match(stripped)
        if heading:
            renderer.heading(len(heading.group(1)), heading.group(2).strip())
            index += 1
            continue

        # ---- tables -------------------------------------------------------- #
        if stripped.startswith("|") and index + 1 < total and TABLE_SEP.match(lines[index + 1].strip()):
            rows: List[List[str]] = [[c.strip() for c in stripped.strip("|").split("|")]]
            index += 2
            while index < total and lines[index].strip().startswith("|"):
                rows.append([c.strip() for c in lines[index].strip().strip("|").split("|")])
                index += 1
            renderer.table(rows)
            continue

        # ---- drafting notes ------------------------------------------------ #
        if stripped.startswith(">"):
            block: List[str] = []
            while index < total and lines[index].strip().startswith(">"):
                block.append(lines[index].strip().lstrip(">").strip())
                index += 1
            renderer.note(block)
            continue

        bullet = BULLET.match(stripped)
        numbered = NUMBERED.match(stripped)
        if bullet or numbered:
            marker = "•" if bullet else (numbered.group(1) + ".")
            text = bullet.group(2) if bullet else numbered.group(2)
            renderer.list_item(marker, text)
            index += 1
            continue

        renderer.body(renderer.inline(stripped))
        index += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(output))

    if equations_path is not None:
        equations_path.parent.mkdir(parents=True, exist_ok=True)
        equations_path.write_text(
            json.dumps(renderer.equations, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("wrote %s (%d bytes)" % (output, output.stat().st_size))
    print("display equations numbered: %d" % renderer.equation_index)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=Path("readme/问题2论文正文.md"))
    parser.add_argument("--output", type=Path, default=Path("readme/问题2论文正文.doc"))
    parser.add_argument("--equations-tex", type=Path,
                        default=Path("readme/问题2公式清单.json"))
    return parser.parse_args()


if __name__ == "__main__":
    config = arguments()
    convert(config.source, config.output, config.equations_tex)
