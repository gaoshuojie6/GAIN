"""Matplotlib helpers for publication-quality scientific figures.

Usage:
    from mpl_style import set_publication_style, save_figure
    set_publication_style()
    fig, ax = plt.subplots(figsize=fig_size("double", aspect=0.76))
    ...
    save_figure(fig, "figure1")
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping
from contextlib import contextmanager
import hashlib
import json
import copy
import math

import matplotlib as mpl
import matplotlib.pyplot as plt

Width = Literal["single", "double", "nature_single", "nature_double"]


WIDTH_IN = {
    "single": 3.35,
    "double": 7.2,
    "nature_single": 3.54,
    "nature_double": 7.09,
}


STYLE_VERSION = "academic-2026-11-08-bottom-legend-contract"
PANEL_LABEL_PT = 12.0
CONDITION_LABEL_PT = 9.0
PANEL_LABEL_WEIGHT = "bold"
CONDITION_LABEL_WEIGHT = PANEL_LABEL_WEIGHT
SERIES_STYLES = {
    "primary": {"color": "#2f6f9f", "linewidth": 1.0, "linestyle": "-"},
    "reference": {"color": "0.1", "linewidth": 1.2, "linestyle": "-"},
    "control": {"color": "0.55", "linewidth": 1.0, "linestyle": "--"},
    "enhanced": {"color": "#d97719", "linewidth": 1.1, "linestyle": "-"},
}


MAP_STYLE = {
    "coordinates": {"format": "compact_degree_hemisphere", "regional_step_deg": 10.0},
    "coastline": {"resolution": "10m", "linewidth": 0.60, "color": "0.40"},
    "graticule": {"visible": True, "color": "0.78", "linewidth": 0.25,
                   "linestyle": (0, (1, 3)), "alpha": 0.65},
    "case_titles": False,
    "group_conditions": False,
}


def map_style() -> dict:
    """Independent author-preferred map defaults; geometry/data stay project-owned.

    Natural Earth's10m is the1:10million map scale,not10metres on the ground.
    The coastline dictionary can be passed to Cartopy GeoAxes.coastlines;
    offline renderers can apply it to their frozen geometry instead.
    """
    return copy.deepcopy(MAP_STYLE)


def geographic_ticks(minimum: float, maximum: float, step: float | None = None) -> list[float]:
    """Regular round-degree positions for lon-lat axes; choose step for the domain."""
    step = map_style()["coordinates"]["regional_step_deg"] if step is None else float(step)
    minimum, maximum = float(minimum), float(maximum)
    if not all(math.isfinite(value) for value in (minimum, maximum, step)) or step <= 0:
        raise ValueError("geographic limits and positive tick step must be finite")
    if maximum < minimum:
        raise ValueError("unwrap a dateline-crossing domain before choosing ticks")
    first, last = math.ceil(minimum / step), math.floor(maximum / step)
    return [index * step for index in range(first, last + 1)]


def format_geographic_tick(value: float, axis: Literal["lon", "lat"] = "lon") -> str:
    """Compact geographic labels:130°E,30°N,0°,180°; no direction-word spacing."""
    value = float(value)
    if axis not in {"lon", "lat"} or not math.isfinite(value):
        raise ValueError("use a finite longitude or latitude value")
    if axis == "lon":
        value = (value + 180.0) % 360.0 - 180.0
        if math.isclose(abs(value), 180.0, abs_tol=1e-10):
            return "180°"
    elif abs(value) > 90:
        raise ValueError("latitude must lie between-90and90degrees")
    if math.isclose(value, 0.0, abs_tol=1e-10):
        return "0°"
    direction = ("E" if value > 0 else "W") if axis == "lon" else ("N" if value > 0 else "S")
    return f"{abs(value):g}°{direction}"


def add_map_case_title(ax, text: str, *, enabled: bool | None = None, **kwargs):
    """Case/regime headings are omitted unless an explicit override enables them."""
    if enabled is None:
        enabled = map_style()["case_titles"]
    return ax.set_title(text, **kwargs) if enabled else None


def series_style(role: str) -> dict:
    """Return an independent semantic line style; method names stay project-owned."""
    if role not in SERIES_STYLES:
        raise ValueError(f"unknown series role: {role!r}")
    return dict(SERIES_STYLES[role])


def publication_rcparams(base_font_size: float = 9.0) -> dict:
    """Academic defaults; layout, units and scientific transformations stay outside."""
    if base_font_size <= 0:
        raise ValueError("base_font_size must be positive")
    return {
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": base_font_size,
        "font.weight": "normal",
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "axes.labelsize": base_font_size,
        "axes.titlesize": base_font_size,
        "xtick.labelsize": base_font_size,
        "ytick.labelsize": base_font_size,
        "legend.fontsize": base_font_size,
        "figure.titlesize": base_font_size,
        "axes.linewidth": 0.5,
        "lines.linewidth": 1.0,
        "lines.markersize": 2.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.02,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": STYLE_VERSION,
        "image.cmap": "viridis",
    }


def set_publication_style(
    base_font_size: float = 9.0, *, overrides: Mapping | None = None
) -> None:
    """Apply the shared academic profile; explicit project/journal overrides win."""
    params = publication_rcparams(base_font_size)
    if overrides:
        params.update(overrides)
    mpl.rcParams.update(params)


@contextmanager
def publication_context(base_font_size: float = 9.0, *, overrides: Mapping | None = None):
    """Apply style for one figure without leaking rcParams into other work."""
    with mpl.rc_context():
        set_publication_style(base_font_size, overrides=overrides)
        yield


def style_manifest() -> dict:
    """Record applied typography plus the exact reusable-kernel source identity."""
    return {
        "style_version": STYLE_VERSION,
        "canonical_resource": "plot/scripts/mpl_style.py",
        "kernel_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "matplotlib_version": mpl.__version__,
        "font": mpl.rcParams["font.family"][0],
        "font_pt": float(mpl.rcParams["font.size"]),
        "tick_pt": mpl.rcParams["xtick.labelsize"],
        "axes_pt": float(mpl.rcParams["axes.linewidth"]),
        "group_letter_pt": PANEL_LABEL_PT,
        "condition_label_pt": CONDITION_LABEL_PT,
        "group_letter_weight": PANEL_LABEL_WEIGHT,
        "condition_label_weight": CONDITION_LABEL_WEIGHT,
        "title_weight": mpl.rcParams["axes.titleweight"],
        "series": {role: series_style(role) for role in SERIES_STYLES},
        "map": map_style(),
        "svg_hashsalt": mpl.rcParams["svg.hashsalt"],
    }


def freeze_style(output_dir: str | Path) -> dict:
    """Materialize an immutable runtime snapshot for SSH/offline figure bundles.

    These are execution artifacts, not additional maintained implementations.
    A different existing snapshot is never overwritten.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    for name in ("mpl_style.py", "geometry_qa.py"):
        source = Path(__file__).with_name(name)
        target = output / name
        payload = source.read_bytes()
        if target.exists():
            if target.read_bytes() != payload:
                raise FileExistsError(f"use a new versioned snapshot directory: {target}")
        else:
            with target.open("xb") as handle:
                handle.write(payload)
        records[name] = {
            "source_resource": "plot/scripts/" + name,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
    manifest = {"schema_version": 1, "style_version": STYLE_VERSION, "files": records}
    target = output / "plot_kernel_manifest.json"
    encoded = json.dumps(manifest, indent=2) + "\n"
    if target.exists() and target.read_text() != encoded:
        raise FileExistsError("snapshot manifest differs")
    if not target.exists():
        target.write_text(encoded)
    return manifest


def fig_size(width: Width = "single", aspect: float = 0.72) -> tuple[float, float]:
    """Return a figure size in inches for the requested journal width."""
    w = WIDTH_IN[width]
    return w, w * aspect


def label_panels(
    axes,
    labels=None,
    *,
    style: str = "bare",
    x: float = -0.12,
    y: float = 1.06,
    fontsize: float | None = None,
    fontweight: str = PANEL_LABEL_WEIGHT,
    label_single: bool | None = None,
) -> None:
    """Place consistent lowercase labels at each subplot's outer upper-left.

    Parameters
    ----------
    axes:
        A flat iterable or nested array of Matplotlib axes.
    labels:
        Optional custom labels. Multipart figures default to ``a``, ``b``,
        ``c``, ...; an automatic single-panel call adds no label. Explicit
        labels retain their meaning for callers building a larger composition.
    label_single:
        Override automatic single-panel handling. ``True`` forces a label;
        ``False`` suppresses even an explicit single label. The export layout
        contract checks the logical panel count for the complete figure.
    style:
        ``"bare"`` (AGU-compatible default) or ``"parenthesized"``.
    x, y:
        Axes coordinates. The defaults place the label outside the upper-left
        of the full subplot, above the plotting region and its contents.
    """
    if style not in {"bare", "parenthesized"}:
        raise ValueError("style must be 'bare' or 'parenthesized'")
    axes = list(axes.flat) if hasattr(axes, "flat") else list(axes)
    if label_single is not None and type(label_single) is not bool:
        raise ValueError("label_single must be a boolean or None")
    # Automatic labels apply to multipart figures. Explicit labels preserve
    # legacy component-building calls; label_single overrides either choice.
    if len(axes) == 1 and (label_single is False or (label_single is None and labels is None)):
        return
    if labels is None:
        labels = [chr(ord("a") + i) for i, _ in enumerate(axes)]
    for ax, label in zip(axes, labels):
        label = str(label)
        if style == "parenthesized" and not (
            label.startswith("(") and label.endswith(")")
        ):
            label = f"({label})"
        ax.text(
            x,
            y,
            label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=PANEL_LABEL_PT if fontsize is None else fontsize,
            fontweight=fontweight,
            clip_on=False,
        )


def add_group_label(
    fig,
    label: str,
    condition: str | None = None,
    *,
    xy: tuple[float, float] = (0.01, 0.97),
    transform=None,
    style: str = "bare",
    label_size: float = PANEL_LABEL_PT,
    condition_size: float | None = None,
    fontweight: str = PANEL_LABEL_WEIGHT,
    condition_fontweight: str | None = None,
    include_condition: bool | None = None,
):
    """Add one compact group marker and return its artist for geometry QA.

    Position is owned by the figure; the kernel owns typography and packing.
    Conditions belong in the caption by default; include_condition is an
    explicit user/journal override for older or specially requested layouts.
    A shown condition defaults to 9pt and inherits the label weight;
    both properties can be explicitly overridden.
    """
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

    if style not in {"bare", "parenthesized"}:
        raise ValueError("style must be 'bare' or 'parenthesized'")
    label = str(label)
    if style == "parenthesized" and not (
        label.startswith("(") and label.endswith(")")
    ):
        label = f"({label})"
    font = mpl.rcParams["font.family"][0]
    parts = [TextArea(label, textprops={
        "fontsize": label_size, "fontweight": fontweight, "fontfamily": font
    })]
    if include_condition is None:
        include_condition = map_style()["group_conditions"]
    if include_condition and condition not in (None, ""):
        parts.append(TextArea(str(condition), textprops={
            "fontsize": CONDITION_LABEL_PT if condition_size is None else condition_size,
            "fontweight": fontweight if condition_fontweight is None else condition_fontweight,
            "fontfamily": font,
        }))
    box = HPacker(children=parts, align="baseline", pad=0, sep=4)
    artist = AnchoredOffsetbox(
        loc="upper left", child=box, frameon=False, pad=0, borderpad=0,
        bbox_to_anchor=xy,
        bbox_transform=fig.transFigure if transform is None else transform,
    )
    fig.add_artist(artist)
    return artist


def label_panel_groups(
    group_axes,
    labels=None,
    conditions=None,
    *,
    style: str = "bare",
    x: float = -0.16,
    y: float = 1.04,
    fontsize: float | None = None,
    fontweight: str = PANEL_LABEL_WEIGHT,
    condition_size: float | None = None,
    condition_fontweight: str | None = None,
    include_condition: bool | None = None,
    left_artists=None,
    gap_pt: float = 2.0,
    label_single: bool | None = None,
):
    """Return panel markers, optionally placing them left of full group content.

    Register outside row/column titles in left_artists, one sequence per
    anchor. The anchor's tight box and these artists determine the marker's
    right edge with a small physical gap. This overrides x; y and the axes
    geometry remain caller-owned. Existing explicit axis-offset calls retain
    their placement when left_artists is omitted.

    Automatic labels apply to multipart compositions. A single anchor returns
    no label unless labels are explicit or label_single=True. Use
    label_single=False to suppress an explicit single label. Anchors represent
    logical groups, not every axes, colorbar or inset in the figure.
    Shown conditions default to 9pt and inherit the label weight unless
    explicitly overridden. The label typography applies across all groups.
    """
    anchors = list(group_axes.flat) if hasattr(group_axes, "flat") else list(group_axes)
    automatic_labels = labels is None
    if style not in {"bare", "parenthesized"}:
        raise ValueError("style must be 'bare' or 'parenthesized'")
    if label_single is not None and type(label_single) is not bool:
        raise ValueError("label_single must be a boolean or None")
    if labels is None:
        labels = [chr(ord("a") + i) for i, _ in enumerate(anchors)]
    if conditions is None:
        conditions = [None] * len(anchors)
    if len(labels) != len(anchors) or len(conditions) != len(anchors):
        raise ValueError("every group needs exactly one label and condition slot")
    if left_artists is not None and len(left_artists) != len(anchors):
        raise ValueError("every group needs one left_artists sequence")
    if not math.isfinite(gap_pt) or gap_pt < 0:
        raise ValueError("gap_pt must be finite and nonnegative")
    if len(anchors) == 1 and (label_single is False or (label_single is None and automatic_labels)):
        return []
    artists = [
        add_group_label(
            ax.figure, label, condition, xy=(x, y), transform=ax.transAxes,
            style=style, label_size=PANEL_LABEL_PT if fontsize is None else fontsize,
            fontweight=fontweight, condition_size=condition_size,
            condition_fontweight=condition_fontweight,
            include_condition=include_condition,
        )
        for ax, label, condition in zip(anchors, labels, conditions)
    ]
    if left_artists is not None:
        for fig in {ax.figure for ax in anchors}:
            fig.canvas.draw()
        for ax, artist, decorations in zip(anchors, artists, left_artists):
            fig = ax.figure
            renderer = fig.canvas.get_renderer()
            bounds = [ax.get_tightbbox(renderer)]
            for decoration in decorations or ():
                if decoration.figure is not fig:
                    raise ValueError("left_artists must belong to the anchor's figure")
                bounds.append(decoration.get_window_extent(renderer))
            left = min(box.x0 for box in bounds if box is not None)
            label_width = artist.get_window_extent(renderer).width
            target_x = left - gap_pt * fig.dpi / 72.0 - label_width
            target_y = ax.transAxes.transform((0, y))[1]
            xy = fig.transFigure.inverted().transform((target_x, target_y))
            artist.set_bbox_to_anchor(xy, transform=fig.transFigure)
    return artists


def clear_titles(fig) -> None:
    """Remove figure-level and axes titles for strict journal artwork exports."""
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_text("")
    for ax in fig.axes:
        ax.set_title("")


def save_figure(
    fig,
    path_stem: str | Path,
    *,
    dpi: int = 300,
    vector: bool = True,
    raster: bool = True,
    creator: str = "Academic plotting kernel",
    deterministic: bool = True,
    final_width_in: float | None = None,
    minimum_font_pt: float = 8.0,
    font_size_exception: str | None = None,
    layout: Mapping | None = None,
) -> dict:
    """Export a fixed canvas and return the outputs' content identities.

    ``layout`` supplies the keyword arguments for
    geometry_qa.validate_figure_layout: registered data_axes, logical_panel_count,
    panel_labels, legend_groups and optional policy/limits. Validate before writing any output
    and save a deterministic .layout.json alongside the figures. Limits belong
    to the caller's composition; no universal density threshold is imposed.
    Omit layout only for legacy callers or exports without an academic layout
    contract. Font readability is checked in either case. The layout contract
    checks registered legend placement but does not replace data checks, general
    collision checks or final-size visual review.
    """
    from geometry_qa import assert_readable_text
    if minimum_font_pt < 8.0 and not (font_size_exception and font_size_exception.strip()):
        raise ValueError("Sub-8pt text requires an explicit journal/user exception")
    assert_readable_text(fig,final_width_in=final_width_in,minimum_font_pt=minimum_font_pt)
    layout_report = None
    if layout is not None:
        if not isinstance(layout, Mapping):
            raise TypeError("layout must be a mapping")
        from geometry_qa import validate_figure_layout
        layout_report = validate_figure_layout(fig, **dict(layout))
    path = Path(path_stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    exported = []
    if vector:
        pdf_meta = {"Creator": creator}
        svg_meta = {"Creator": creator}
        if deterministic:
            pdf_meta.update(CreationDate=None, ModDate=None)
            svg_meta["Date"] = None
        fig.savefig(path.with_suffix(".pdf"), metadata=pdf_meta)
        fig.savefig(path.with_suffix(".svg"), metadata=svg_meta)
        exported.extend([path.with_suffix(".pdf"), path.with_suffix(".svg")])
    if raster:
        target = path.with_suffix(".png")
        fig.savefig(target, dpi=dpi, metadata={"Software": creator + " deterministic renderer"})
        exported.append(target)
    if layout_report is not None:
        report_path = path.with_suffix(".layout.json")
        report_path.write_text(json.dumps(layout_report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        exported.append(report_path)
    return {
        p.name: {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in exported
    }


def add_colorbar_label(cbar, variable: str, unit: str | None = None) -> None:
    """Set a compact colorbar label with optional units."""
    label = variable if unit is None else f"{variable} ({unit})"
    cbar.set_label(label)


def strip_spines(ax, keep_left: bool = True, keep_bottom: bool = True) -> None:
    """Apply a clean plot frame for metric plots."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(keep_left)
    ax.spines["bottom"].set_visible(keep_bottom)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    set_publication_style()
    print(json.dumps(freeze_style(args.snapshot) if args.snapshot else style_manifest(), indent=2))
