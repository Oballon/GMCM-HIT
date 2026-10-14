"""Shared matplotlib style for the question-2 paper figures (plan section 12).

This module is the single owner of every visual decision the report figures
share, so the whole paper reads as one system:

* a CJK font resolved *by name at run time* with a fallback chain, so the
  script never crashes on a machine that has none of the preferred fonts;
* a colourblind-safe categorical palette in a **fixed order** - colour follows
  the entity, never its rank, and is never cycled;
* one single-hue sequential ramp (blue, light -> dark) for magnitude;
* one diverging pair (blue <-> red) with a neutral grey midpoint for polarity;
* recessive grid/axis chrome and thin marks: 2px lines, >=8px markers, a real
  surface gap between touching bars;
* :func:`save_figure`, which writes a vector PDF plus a >=200 dpi PNG preview.

Palette provenance
------------------
The hex values are the documented light-surface reference palette.  The first
three categorical slots were re-validated all-pairs with the palette validator
before use (OKLab x100, Machado-Oliveira-Fernandes severity 1.0):

    worst all-pairs CVD dE 9.2 (deutan) / normal-vision dE 24.0   -> PASS
    slot 3 aqua contrast 2.74:1 vs the light surface               -> WARN

The WARN is not dismissable: aqua (and any <=3:1 slot) is only ever used
together with visible direct labels, never colour alone.  Because only three
simultaneous series appear anywhere in this report (three classes, three
splits), three slots is all the figures need and the all-pairs test is met.

The diverging map interpolates between documented anchors only - the dark end
of the blue sequential ramp, the documented neutral grey, and the documented
red slot - rather than eyeballed hues.  No emitted figure currently needs it;
it exists so a signed-residual chart can slot in without a new palette.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # print pipeline: no display, deterministic previews

from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


# --------------------------------------------------------------------------
# fonts
# --------------------------------------------------------------------------

#: Preferred CJK faces, best first.  All names are checked against the fonts
#: actually installed before any of them reaches rcParams.
CJK_FONT_CANDIDATES: Tuple[str, ...] = (
    "SimHei",
    "Microsoft YaHei",
    "SimSun",
    "KaiTi",
    "DengXian",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
)

#: matplotlib always ships this one, so it is the guaranteed backstop.
FALLBACK_FONT = "DejaVu Sans"


# --------------------------------------------------------------------------
# palette (documented reference instance, light chart surface)
# --------------------------------------------------------------------------

#: Fixed categorical order.  Never reorder per chart, never cycle past the end.
CATEGORICAL: Tuple[str, ...] = (
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
)

#: Single-hue sequential ramp, light -> dark (magnitude).
SEQUENTIAL_BLUE: Tuple[str, ...] = (
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)

#: Diverging poles plus the neutral grey midpoint ("nothing" must read as grey).
DIVERGING_ANCHORS: Tuple[str, str, str] = ("#0d366b", "#f0efec", "#e34948")

SURFACE = "#fcfcfb"
PAGE_PLANE = "#f9f9f7"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE_COLOR = SURFACE


# --------------------------------------------------------------------------
# mark specs (fixed across every chart)
# --------------------------------------------------------------------------

FIGURE_DPI = 200
LINE_WIDTH = 2.0
#: matplotlib markersize is in points; 7pt ~ 9.3px at 96 dpi, clear of the
#: ">=8px marker" floor once anti-aliasing is accounted for.
MARKER_SIZE = 7.0
GRID_WIDTH = 0.7
SPINE_WIDTH = 0.8
#: Width of the surface-coloured separator drawn between touching fills.
SURFACE_GAP_WIDTH = 1.5
#: Minimum air between two adjacent bars in a group, in inches.
BAR_MIN_GAP_INCHES = 0.018
#: Fraction of a group band the bars may occupy, leaving air inside the band.
GROUP_SPAN = 0.8

PLACEHOLDER_TEXT = "尚未产出"

_CONFIGURED: Dict[str, object] = {}


def installed_font_names() -> set:
    """Names of every font matplotlib can see, across all font managers."""

    return {entry.name for entry in font_manager.fontManager.ttflist}


def resolve_cjk_font(candidates: Sequence[str] = CJK_FONT_CANDIDATES) -> Optional[str]:
    """First preferred CJK face that is actually installed, else ``None``."""

    try:
        available = installed_font_names()
    except Exception:  # noqa: BLE001 - a broken font cache must not kill the run
        return None
    for name in candidates:
        if name in available:
            return name
    return None


def configure_matplotlib(dpi: int = FIGURE_DPI) -> Dict[str, object]:
    """Install the shared rcParams and return what was resolved.

    Idempotent.  The returned mapping records the resolved font so a caller can
    print it (and so a reviewer can see whether the CJK fallback engaged).
    """

    resolved = resolve_cjk_font()
    available = installed_font_names()
    stack = [name for name in CJK_FONT_CANDIDATES if name in available]
    if FALLBACK_FONT not in stack:
        stack.append(FALLBACK_FONT)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": stack,
            # CJK text plus a real minus sign must not fall back to a tofu box.
            "axes.unicode_minus": False,
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "savefig.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "figure.autolayout": False,
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titlecolor": INK,
            "axes.titlepad": 8.0,
            "axes.labelsize": 10.5,
            "axes.labelcolor": INK_SECONDARY,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": SPINE_WIDTH,
            "ytick.major.width": SPINE_WIDTH,
            "axes.edgecolor": AXIS,
            "axes.linewidth": SPINE_WIDTH,
            "axes.grid": False,
            "axes.axisbelow": True,
            "lines.linewidth": LINE_WIDTH,
            "lines.markersize": MARKER_SIZE,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "grid.color": GRID,
            "grid.linewidth": GRID_WIDTH,
            "grid.linestyle": "-",
            "grid.alpha": 1.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.facecolor": SURFACE,
            "legend.edgecolor": GRID,
            "legend.fontsize": 9.5,
            "legend.borderpad": 0.5,
        }
    )

    _CONFIGURED.clear()
    _CONFIGURED.update(
        font=resolved,
        fallback_engaged=resolved is None,
        font_stack=tuple(stack),
        dpi=dpi,
    )
    return dict(_CONFIGURED)


def configured_style() -> Dict[str, object]:
    return dict(_CONFIGURED)


# --------------------------------------------------------------------------
# colour entry points
# --------------------------------------------------------------------------


def categorical_color(index: int) -> str:
    """Colour for categorical slot ``index`` (0-based).

    Raises rather than cycling: a ninth series must be folded into "other",
    faceted, or given composite encoding, never assigned a generated hue.
    """

    if not 0 <= index < len(CATEGORICAL):
        raise ValueError(
            "categorical slot %r out of range 0..%d; fold the tail into 'other' "
            "or facet instead of cycling hues" % (index, len(CATEGORICAL) - 1)
        )
    return CATEGORICAL[index]


def sequential_cmap(name: str = "gmcm_sequential_blue") -> LinearSegmentedColormap:
    """One hue, light -> dark, for magnitude (heatmaps)."""

    return LinearSegmentedColormap.from_list(name, list(SEQUENTIAL_BLUE), N=256)


def diverging_cmap(name: str = "gmcm_diverging_blue_grey_red") -> LinearSegmentedColormap:
    """Two opposite hues around a neutral grey midpoint, for polarity."""

    return LinearSegmentedColormap.from_list(name, list(DIVERGING_ANCHORS), N=256)


# --------------------------------------------------------------------------
# axes chrome
# --------------------------------------------------------------------------


def style_axes(ax, grid_axis: Optional[str] = "y"):
    """Recessive grid and axis styling: hide top/right, hairline grid behind."""

    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(SPINE_WIDTH)
    if grid_axis:
        ax.grid(
            True,
            axis=grid_axis,
            color=GRID,
            linewidth=GRID_WIDTH,
            linestyle="-",
            zorder=0,
        )
    ax.tick_params(colors=INK_MUTED, length=3.0, width=SPINE_WIDTH)
    return ax


def apply_headroom(ax, fraction: float = 0.14):
    """Leave room above the tallest mark for a direct label, never clipping."""

    low, high = ax.get_ylim()
    if high <= low:
        low, high = min(low, 0.0), max(high, 1.0)
    ax.set_ylim(low, high + (high - low) * fraction)
    return ax


# --------------------------------------------------------------------------
# shared mark helpers
# --------------------------------------------------------------------------


def grouped_bars(
    ax,
    group_positions: Sequence[float],
    values_by_series: Sequence[Sequence[float]],
    colors: Sequence[str],
    axes_width_inches: float,
    labels: Optional[Sequence[str]] = None,
    group_span: float = GROUP_SPAN,
    min_gap_inches: float = BAR_MIN_GAP_INCHES,
):
    """Grouped bars whose thickness is derived from the *rendered* axes width.

    Expressed in data units a fixed bar width silently ignores figure size, so
    two adjacent bars can end up touching.  Here the bar thickness is
    ``slot_inches - min_gap_inches``, which guarantees a real surface gap
    between neighbours at any figure size.
    """

    n_series = len(values_by_series)
    n_groups = len(group_positions)
    if n_series == 0 or n_groups == 0:
        raise ValueError("grouped_bars needs at least one group and one series")
    if len(colors) != n_series:
        raise ValueError("one colour per series required")
    if any(len(series) != n_groups for series in values_by_series):
        raise ValueError("every series must supply one value per group")

    if n_groups > 1:
        step = (group_positions[-1] - group_positions[0]) / float(n_groups - 1)
    else:
        step = 1.0
    xmin = group_positions[0] - step * 0.5
    xmax = group_positions[-1] + step * 0.5
    unit_inches = axes_width_inches / (xmax - xmin)

    slot_units = group_span * step / float(n_series)
    slot_inches = slot_units * unit_inches
    width_inches = max(slot_inches - min_gap_inches, slot_inches * 0.45)
    width_units = width_inches / unit_inches

    handles = []
    for index in range(n_series):
        offset = (index - (n_series - 1) / 2.0) * slot_units
        positions = [position + offset for position in group_positions]
        handle = ax.bar(
            positions,
            list(values_by_series[index]),
            width=width_units,
            color=colors[index],
            edgecolor="none",
            linewidth=0.0,
            label=(list(labels)[index] if labels is not None else None),
            zorder=3,
        )
        handles.append(handle)

    ax.set_xlim(xmin, xmax)
    return handles


def label_columns(
    ax,
    bars_by_series: Sequence[Sequence],
    values_by_series: Sequence[Sequence[float]],
    color: str = INK,
    fontsize: float = 8.5,
):
    """Direct value labels on the cap of every column, in ink (never series colour)."""

    apply_headroom(ax)
    for handle, values in zip(bars_by_series, values_by_series):
        for bar, value in zip(handle, values):
            ax.annotate(
                "%d" % int(value) if float(value).is_integer() else "%.2f" % float(value),
                xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=color,
                fontsize=fontsize,
                zorder=4,
            )
    return ax


def curve_labels(ax, entries: Sequence[Tuple[float, float, str, str]], fontsize: float = 9.0):
    """One direct label per curve for series that converge on the right edge.

    ``entries`` is ``(x_anchor, y_anchor, label, colour)``.  Labels stack in a
    column just outside the axes and a thin grey leader connects each to its
    own curve - the treatment for converging series, where nudging labels apart
    in place would detach them from their lines.
    """

    top = 0.94
    step = 0.11
    for index, (x_anchor, y_anchor, label, color) in enumerate(entries):
        ax.plot(
            [x_anchor],
            [y_anchor],
            marker="o",
            markersize=MARKER_SIZE - 1.0,
            color=color,
            markeredgecolor=SURFACE,
            markeredgewidth=0.8,
            linestyle="none",
            zorder=5,
        )
        ax.annotate(
            label,
            xy=(x_anchor, y_anchor),
            xycoords="data",
            xytext=(1.03, top - index * step),
            textcoords="axes fraction",
            ha="left",
            va="center",
            color=INK,
            fontsize=fontsize,
            annotation_clip=False,
            arrowprops=dict(
                arrowstyle="-",
                color=INK_MUTED,
                linewidth=0.9,
                shrinkA=1.0,
                shrinkB=3.0,
            ),
        )
    return ax


# --------------------------------------------------------------------------
# placeholder panels and figures
# --------------------------------------------------------------------------


def draw_placeholder(ax, title: Optional[str] = None, detail: Sequence[str] = (), note: Optional[str] = None):
    """Reserved panel that says "not produced yet" instead of inventing data."""

    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.add_patch(
        Rectangle(
            (0.02, 0.02),
            0.96,
            0.96,
            transform=ax.transAxes,
            facecolor=PAGE_PLANE,
            edgecolor=GRID,
            linewidth=1.0,
            zorder=0,
        )
    )
    if title:
        ax.text(
            0.5,
            0.85,
            title,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            color=INK_SECONDARY,
            zorder=2,
        )
    ax.text(
        0.5,
        0.60,
        PLACEHOLDER_TEXT,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=16.0,
        color=INK_MUTED,
        zorder=2,
    )
    y = 0.42
    for line in detail:
        ax.text(
            0.5,
            y,
            line,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.5,
            color=INK_MUTED,
            zorder=2,
        )
        y -= 0.09
    if note:
        ax.text(
            0.5,
            0.12,
            note,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.0,
            color=INK_MUTED,
            zorder=2,
        )
    return ax


def figure_note(fig, text: str, y: float = 0.01, fontsize: float = 8.5):
    """One-line source/comparability note along the bottom of a figure."""

    fig.text(0.5, y, text, ha="center", va="bottom", color=INK_MUTED, fontsize=fontsize)
    return fig


def save_figure(
    fig,
    stem: str,
    outdir,
    vector: bool = True,
    raster: bool = True,
    dpi: int = FIGURE_DPI,
):
    """Write ``<stem>.pdf`` (vector) and ``<stem>.png`` (>=200 dpi), then close.

    Returns the list of absolute paths actually written.
    """

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    if vector:
        path = outdir / ("%s.pdf" % stem)
        fig.savefig(path, format="pdf")
        written.append(path.resolve())
    if raster:
        path = outdir / ("%s.png" % stem)
        fig.savefig(path, format="png", dpi=dpi)
        written.append(path.resolve())
    plt.close(fig)
    return written
