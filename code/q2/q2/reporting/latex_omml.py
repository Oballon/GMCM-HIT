"""Convert LaTeX mathematics into OMML, the native Word equation format.

Word stores equations as Office Math Markup Language (``m:oMath``) inside the
document body.  Writing real OMML -- rather than Unicode approximations such as
``H_m,t`` or ``x^2`` -- is what makes the formulas render as stacked fractions,
true superscripts and stretchy delimiters in Word.

This module implements the subset of LaTeX used by the Question-2 section and
emits OMML with the ``m:`` namespace.  Where a construct has a canonical OMML
form the element names follow ECMA-376 Part 1 §22.1.2 exactly:

    m:f / m:num / m:den          fraction
    m:sSup / m:sSub / m:sSubSup  scripts
    m:nary                       n-ary operator (sum, integral)
    m:rad                        radical
    m:d                          delimiter
    m:acc                        accent (bar, hat, tilde)
    m:func                       function application
    m:r / m:t                    run and text

Usage::

    from q2.reporting.latex_omml import latex_to_omml
    xml = latex_to_omml(r"\\rho_m=\\frac{|A|}{|B|}")
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple
from xml.sax.saxutils import escape

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

#: Greek letters and other symbols that live in OMML as literal characters.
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

#: Relation and operator glyphs.
GLYPHS = {
    "times": "×", "cdot": "·", "odot": "⊙", "pm": "±", "mp": "∓",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "equiv": "≡", "sim": "∼", "propto": "∝",
    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆",
    "cup": "∪", "cap": "∩", "setminus": "\\", "emptyset": "∅",
    "forall": "∀", "exists": "∃", "infty": "∞", "partial": "∂", "nabla": "∇",
    "leftarrow": "←", "rightarrow": "→", "to": "→", "Rightarrow": "⇒",
    "leftrightarrow": "↔", "mapsto": "↦", "ast": "∗",
    "cdots": "⋯", "ldots": "…", "dots": "…", "colon": ":",
}

#: N-ary operators: LaTeX name -> (OMML chr, has explicit limits by default).
NARY = {
    "sum": ("∑", True),
    "prod": ("∏", True),
    "int": ("∫", False),
    "oint": ("∮", False),
}

#: Function names rendered upright, as m:func.
FUNCTIONS = {
    "log", "ln", "exp", "tanh", "sin", "cos", "tan", "softmax", "sigmoid",
    "arg", "max", "min", "mean", "det", "lim", "mod", "sup", "inf",
    "CE", "MSE", "KL", "GELU", "ReLU", "BERT", "LN", "FFN", "sg",
}

#: Accent characters per OMML m:acc chr attribute.
ACCENTS = {
    "hat": "^", "widehat": "^", "bar": "¯", "overline": "¯",
    "tilde": "~", "widetilde": "~", "dot": "˙", "ddot": "¨", "vec": "⃗",
}

#: Commands that carry no visual meaning in OMML.
#: Delimiter-sizing commands carry no glyph of their own: the parenthesis that
#: follows is the actual delimiter.
INVISIBLE = {
    "left", "right", "bigl", "bigr", "Bigl", "Bigr", "big", "Big",
    "biggl", "biggr", "bigg", "Bigg", "displaystyle", "textstyle",
    "limits", "nolimits", "!", ",", ";", ":", "quad", "qquad", " ",
}

TEXT_WRAPPERS = {"text", "mathrm", "operatorname", "textrm", "mbox",
                 "textnormal", "textup"}
MATH_WRAPPERS = {"mathbb", "mathcal", "mathbf", "boldsymbol", "mathit",
                 "mathsf", "mathtt", "mathfrak", "mathnormal"}

COMMAND = re.compile(r"\\([A-Za-z]+)")

#: The LaTeX escape character, named so no literal backslash is needed.
BACKSLASH = chr(92)
SPACING_COMMANDS = re.compile(r"\\[,;:!]|\\q?quad\b")


# --------------------------------------------------------------------------- #
# Minimal node model
# --------------------------------------------------------------------------- #

class Node:
    """A LaTeX construct carrying parsed children."""

    __slots__ = ("kind", "children", "value")

    def __init__(self, kind: str, children=None, value: Optional[str] = None) -> None:
        self.kind = kind
        self.children: List["Node"] = children or []
        self.value = value


def _run(text: str, normal: bool = False) -> str:
    """A literal run of characters."""

    if text == "":
        return ""
    props = "<m:rPr><m:sty m:val=\"p\"/></m:rPr>" if normal else ""
    return "<m:r>%s<m:t xml:space=\"preserve\">%s</m:t></m:r>" % (props, escape(text))


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #

def parse(tex: str) -> List[Node]:
    """Parse a LaTeX fragment into nodes."""

    return _parse(tex.replace("\n", " "))


def _take_group(s: str, index: int) -> Tuple[Optional[str], int]:
    """Read a balanced ``{...}`` group starting at ``index``."""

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


def _take_operand(s: str, index: int) -> Tuple[str, int]:
    """Read one ``{...}`` group, or a single token when braces are absent.

    A backslash followed by a letter is a named command; a backslash followed by
    a symbol (``\\|``, ``\\{``) is a one-character command.  Both consume input,
    so the caller always makes progress -- returning an empty string without
    advancing previously left n-ary bodies empty.
    """

    group, after = _take_group(s, index)
    if group is not None:
        return group, after
    while index < len(s) and s[index] == " ":
        index += 1
    if index >= len(s):
        return "", index
    if s[index] == "\\":
        match = COMMAND.match(s, index)
        if match:
            return "\\" + match.group(1), match.end()
        if index + 1 < len(s):
            return s[index:index + 2], index + 2
        return s[index], index + 1
    return s[index], index + 1


def _parse(s: str) -> List[Node]:
    nodes: List[Node] = []
    buffer: List[str] = []

    def flush() -> None:
        if not buffer:
            return
        text = "".join(buffer)
        buffer.clear()
        # Split binary operators onto their own runs.  Word renders `=Q` and
        # `=` + `Q` the same way, but separate runs let it apply operator
        # spacing and keep the markup readable.
        for chunk in re.split(r"([=+\-·×≈≤≥∈→])", text):
            if chunk:
                nodes.append(Node("run", value=chunk))

    index, length = 0, len(s)
    while index < length:
        char = s[index]

        # ---- commands ------------------------------------------------------ #
        if char == "\\":
            match = COMMAND.match(s, index)
            if match:
                name = match.group(1)
                cursor = match.end()
                while cursor < length and s[cursor] == " ":
                    cursor += 1

                if name == "frac" or name == "dfrac" or name == "tfrac":
                    flush()
                    numerator, cursor = _take_operand(s, cursor)
                    denominator, cursor = _take_operand(s, cursor)
                    nodes.append(Node("frac", [_parse(numerator), _parse(denominator)]))
                elif name == "sqrt":
                    flush()
                    payload, cursor = _take_operand(s, cursor)
                    nodes.append(Node("rad", [_parse(payload)]))
                elif name in ACCENTS:
                    flush()
                    payload, cursor = _take_operand(s, cursor)
                    nodes.append(Node("acc", [_parse(payload)], value=ACCENTS[name]))
                elif name in NARY:
                    # Limits, body and nesting are all handled by the shared
                    # helper so the main loop and recursion cannot drift apart.
                    flush()
                    node, cursor = _parse_nary(s, index)
                    nodes.append(node)
                elif name in TEXT_WRAPPERS:
                    flush()
                    payload, cursor = _take_group(s, cursor)
                    nodes.append(Node("text", value=payload or ""))
                elif name in MATH_WRAPPERS:
                    flush()
                    payload, cursor = _take_group(s, cursor)
                    nodes.extend(_parse(payload or ""))
                elif name in GREEK:
                    buffer.append(GREEK[name])
                elif name in GLYPHS:
                    buffer.append(GLYPHS[name])
                elif name in FUNCTIONS:
                    # Render the name upright and let whatever follows be parsed
                    # normally; consuming a brace group here would eat an
                    # exponent and silently change the formula.
                    flush()
                    nodes.append(Node("func", [], value=name))
                elif name in INVISIBLE:
                    if name in ("quad", "qquad", " ", ",", ";", ":"):
                        buffer.append(" ")
                else:
                    buffer.append(name)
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
            index += 1
            continue

        # ---- scripts ------------------------------------------------------- #
        # LaTeX attaches ^/_ to the preceding symbol, and OMML requires every
        # script to carry a base (m:e), so the base is taken from the nodes
        # already emitted: a run, or the symbol just closed by a brace.
        if char in "^_":
            flush()
            sub_tex: Optional[str] = None
            sup_tex: Optional[str] = None
            cursor = index
            while cursor < length and s[cursor] in "^_":
                marker = s[cursor]
                cursor += 1
                while cursor < length and s[cursor] == " ":
                    cursor += 1
                payload, cursor = _take_operand(s, cursor)
                if marker == "^":
                    sup_tex = payload
                else:
                    sub_tex = payload
                while cursor < length and s[cursor] == " ":
                    cursor += 1
            nodes = _attach_script(nodes, sub_tex, sup_tex)
            index = cursor
            continue

        # ---- braces, spaces ------------------------------------------------ #
        if char == "{":
            # A group can be the base of a following script; parse it as a node
            # so `{a+b}^2` keeps its base instead of losing it.
            payload, after = _take_group(s, index)
            probe = after
            while probe < length and s[probe] == " ":
                probe += 1
            if probe < length and s[probe] in "^_":
                flush()
                nodes.append(Node("group", [_parse(payload or "")]))
                index = after
                continue
            buffer.append("")
            index = after
            for inner in _parse(payload or ""):
                if inner.kind == "run":
                    buffer.append(inner.value or "")
                else:
                    flush()
                    nodes.append(inner)
            continue
        if char == "}":
            index += 1
            continue
        if char in " ~":
            if buffer and not buffer[-1].endswith(" "):
                buffer.append(" ")
            index += 1
            continue

        buffer.append(char)
        index += 1

    flush()
    return _coalesce(nodes)


def _parse_nary(s: str, start: int) -> Tuple[Node, int]:
    """Parse an n-ary operator starting at ``start`` and return (node, cursor).

    Used both from the main loop and recursively, so a sum whose limits are
    followed by another sum nests the inner one as its body.  Whatever remains
    of the string is parsed and taken as the body, which matches LaTeX's habit
    of writing ``\\sum_{m}\\sum_{t} \\|P\\|_2^2`` without explicit braces.
    """

    match = COMMAND.match(s, start)
    if not match or match.group(1) not in NARY:
        return Node("run", value=""), start
    name = match.group(1)
    glyph, _ = NARY[name]
    cursor = match.end()

    sub_tex: Optional[str] = None
    sup_tex: Optional[str] = None
    while cursor < len(s) and s[cursor] in "_^":
        marker = s[cursor]
        cursor += 1
        while cursor < len(s) and s[cursor] == " ":
            cursor += 1
        payload, cursor = _take_operand(s, cursor)
        if marker == "_":
            sub_tex = payload
        else:
            sup_tex = payload
        while cursor < len(s) and s[cursor] == " ":
            cursor += 1

    node = Node("nary", [
        _parse(sub_tex or ""), _parse(sup_tex or ""), [],
    ], value=glyph)

    # A nested n-ary operator becomes the body.
    probe = cursor
    while probe < len(s) and s[probe] == " ":
        probe += 1
    following = COMMAND.match(s, probe) if probe < len(s) else None
    if following and following.group(1) in NARY:
        inner, cursor = _parse_nary(s, probe)
        node.children[2] = [inner]
        return node, cursor

    # Otherwise the remainder is the summand.
    body_tex: Optional[str] = None
    if probe < len(s) and s[probe] == "{":
        body_tex, cursor = _take_group(s, probe)
    elif probe < len(s) and s[probe] != BACKSLASH:
        body_tex, cursor = _take_operand(s, probe)
    if body_tex is not None:
        node.children[2] = _parse(body_tex)
    return node, cursor


def _attach_script(nodes: List[Node], sub_tex: Optional[str],
                   sup_tex: Optional[str]) -> List[Node]:
    """Attach a subscript/superscript to the last node, or to a space holder.

    OMML demands a base for every script.  When no base precedes (for example a
    leading ``_{m}``), an empty run is used as the base so the script still
    emits valid markup.
    """

    base: Node
    if nodes and nodes[-1].kind in ("run", "group", "frac", "rad", "acc",
                                    "func", "nary", "delim"):
        base = nodes.pop()
    else:
        base = Node("run", value="")
    nodes.append(Node("script", [
        [base],
        _parse(sub_tex or ""),
        _parse(sup_tex or ""),
    ]))
    return nodes


def _coalesce(nodes: List[Node]) -> List[Node]:
    """Merge adjacent runs and drop empty ones."""

    out: List[Node] = []
    for node in nodes:
        if node.kind == "run":
            text = re.sub(r" +", " ", node.value or "")
            if not text:
                continue
            if out and out[-1].kind == "run":
                out[-1].value = (out[-1].value or "") + text
            else:
                out.append(Node("run", value=text))
        else:
            node.children = [_coalesce(group) for group in node.children]
            out.append(node)
    return out


# --------------------------------------------------------------------------- #
# OMML emitter
# --------------------------------------------------------------------------- #

def emit(nodes: List[Node]) -> str:
    parts: List[str] = []
    for node in nodes:
        parts.append(_emit_node(node))
    return "".join(parts)


def _emit_node(node: Node) -> str:
    kind = node.kind

    if kind == "run":
        return _run(node.value or "")

    if kind == "text":
        return _run(node.value or "", normal=True)

    if kind == "frac":
        numerator, denominator = node.children
        return (
            "<m:f><m:fPr><m:type m:val=\"bar\"/></m:fPr>"
            "<m:num>%s</m:num><m:den>%s</m:den></m:f>"
            % (emit(numerator), emit(denominator))
        )

    if kind == "rad":
        return "<m:rad><m:radPr><m:degHide m:val=\"1\"/></m:radPr>" \
               "<m:deg/><m:e>%s</m:e></m:rad>" % emit(node.children[0])

    if kind == "acc":
        return (
            "<m:acc><m:accPr><m:chr m:val=\"%s\"/></m:accPr>"
            "<m:e>%s</m:e></m:acc>" % (escape(node.value or "^"), emit(node.children[0]))
        )

    if kind == "func":
        name = _run(node.value or "", normal=True)
        argument = emit(node.children[0]) if node.children else ""
        # A function name with no argument is emitted as a plain upright run so
        # that `\log\sigma^2` reads as log σ² rather than an empty call.
        if not argument:
            return name
        return "<m:func><m:fName>%s</m:fName><m:e>%s</m:e></m:func>" % (name, argument)

    if kind == "nary":
        sub, sup = node.children[0], node.children[1]
        body = node.children[2] if len(node.children) > 2 else []
        return (
            "<m:nary><m:naryPr><m:chr m:val=\"%s\"/><m:limLoc m:val=\"undOvr\"/>"
            "<m:subHide m:val=\"%d\"/><m:supHide m:val=\"%d\"/></m:naryPr>"
            "<m:sub>%s</m:sub><m:sup>%s</m:sup><m:e>%s</m:e></m:nary>"
            % (escape(node.value or "∑"),
               0 if sub else 1, 0 if sup else 1,
               emit(sub), emit(sup), emit(body))
        )

    if kind == "script":
        base_group, sub, sup = node.children
        base = emit(base_group) or _run("")
        if sub and sup:
            return ("<m:sSubSup><m:e>%s</m:e><m:sub>%s</m:sub><m:sup>%s</m:sup>"
                    "</m:sSubSup>" % (base, emit(sub), emit(sup)))
        if sub:
            return "<m:sSub><m:e>%s</m:e><m:sub>%s</m:sub></m:sSub>" % (base, emit(sub))
        return "<m:sSup><m:e>%s</m:e><m:sup>%s</m:sup></m:sSup>" % (base, emit(sup))

    if kind == "group":
        return emit(node.children[0])

    return ""


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def latex_to_omml(tex: str, display: bool = True) -> str:
    """Convert a LaTeX fragment into an ``m:oMath`` element.

    The bare ``m:oMath`` element is returned (not wrapped in ``m:oMathPara``) so
    the caller can place it inside a normal paragraph, which keeps the equation
    number in the same line.
    """

    body = emit(parse(tex))
    return '<m:oMath xmlns:m="%s">%s</m:oMath>' % (M_NS, body)


def latex_to_omml_paragraph(tex: str) -> str:
    """Convert into an ``m:oMathPara`` wrapper for a standalone display line."""

    body = emit(parse(tex))
    return ('<m:oMathPara xmlns:m="%s"><m:oMath>%s</m:oMath></m:oMathPara>'
            % (M_NS, body))


def has_math(tex: str) -> bool:
    return bool(tex.strip())
