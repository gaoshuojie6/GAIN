"""Deterministic row-height budgeting and rendered-layout checks for figures."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Mapping, Sequence


@dataclass(frozen=True)
class RowSpec:
    """The intended evidence budget for one logical figure row."""

    role: str
    weight: float
    min_height_pt: float


def normalized_height_ratios(rows: Mapping[str, RowSpec]) -> dict[str, float]:
    """Return GridSpec-ready ratios after validating the row budget."""

    validate_row_budget(rows)
    total = sum(spec.weight for spec in rows.values())
    return {name: spec.weight / total for name, spec in rows.items()}


def validate_row_budget(
    rows: Mapping[str, RowSpec],
    *,
    compact_to_primary_max: float = 0.75,
) -> None:
    """Reject row budgets that can make a summary row dominate evidence.

    ``primary`` is the row carrying the controlled comparison. ``summary`` and
    ``support`` rows are intentionally compact. The check is structural and
    runs before Matplotlib is called, so an accidental equal-row layout fails
    early rather than being discovered after publication rendering.
    """

    if not rows:
        raise ValueError("row budget is empty")
    allowed_roles = {"primary", "map", "summary", "support"}
    for name, spec in rows.items():
        if spec.role not in allowed_roles:
            raise ValueError(f"{name}: unknown row role {spec.role!r}")
        if spec.weight <= 0:
            raise ValueError(f"{name}: row weight must be positive")
        if spec.min_height_pt <= 0:
            raise ValueError(f"{name}: min_height_pt must be positive")
    primary_weights = [
        spec.weight for spec in rows.values() if spec.role == "primary"
    ]
    if not primary_weights:
        raise ValueError("row budget must declare at least one primary row")
    primary_reference = min(primary_weights)
    for name, spec in rows.items():
        if spec.role in {"summary", "support"}:
            if spec.weight > compact_to_primary_max * primary_reference:
                raise ValueError(
                    f"{name}: compact row weight {spec.weight:g} exceeds "
                    f"{compact_to_primary_max:g} times the smallest primary "
                    f"row weight {primary_reference:g}"
                )


def rendered_row_heights_px(
    fig,
    axes_by_row: Mapping[str, Sequence],
) -> dict[str, float]:
    """Measure median data-box heights after the figure has been laid out."""

    fig.canvas.draw()
    heights: dict[str, float] = {}
    for name, axes in axes_by_row.items():
        if not axes:
            raise ValueError(f"{name}: row has no axes")
        heights[name] = float(median(ax.get_window_extent().height for ax in axes))
    return heights


def assert_rendered_row_heights(
    fig,
    axes_by_row: Mapping[str, Sequence],
    rows: Mapping[str, RowSpec],
    *,
    compact_to_primary_max: float = 0.85,
) -> dict[str, float]:
    """Fail if the rendered geometry violates the declared evidence budget.

    This catches the failure that a valid-looking ``height_ratios`` array can
    still produce after labels, legends, and layout engines resize the axes.
    The returned pixel heights are suitable for an audit JSON record.
    """

    validate_row_budget(rows, compact_to_primary_max=1.0)
    measured = rendered_row_heights_px(fig, axes_by_row)
    missing = set(rows) - set(measured)
    if missing:
        raise AssertionError(f"row geometry missing rows: {sorted(missing)}")

    dpi = float(fig.dpi)
    failures: list[str] = []
    for name, spec in rows.items():
        minimum_px = spec.min_height_pt * dpi / 72.0
        if measured[name] < minimum_px:
            failures.append(
                f"{name} height {measured[name]:.1f}px < "
                f"minimum {minimum_px:.1f}px"
            )

    primary_reference = min(
        measured[name] for name, spec in rows.items() if spec.role == "primary"
    )
    for name, spec in rows.items():
        if spec.role in {"summary", "support"}:
            if measured[name] > compact_to_primary_max * primary_reference:
                failures.append(
                    f"{name} height {measured[name]:.1f}px > "
                    f"{compact_to_primary_max:g} times primary "
                    f"{primary_reference:.1f}px"
                )
    if failures:
        raise AssertionError("; ".join(failures))
    return measured


def rendered_artist_bboxes(fig, artists: Mapping[str, object], *, pad_px: float = 0.0):
    """Return rendered pixel boxes for registered layout artists.

    Register only layout-bearing artists: axes data boxes, legends,
    colorbars, panel labels, figure annotations, and reserved text blocks.
    Data marks that intentionally overlap inside an axes are not layout
    collisions and should not be registered here.
    """

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = {}
    for name, artist in artists.items():
        box = artist.get_window_extent(renderer)
        if pad_px:
            box = box.expanded(
                (box.width + 2 * pad_px) / box.width,
                (box.height + 2 * pad_px) / box.height,
            )
        boxes[name] = box
    return boxes


def assert_left_to_right_order(
    fig,
    left_artists: Mapping[str, object],
    right_artists: Mapping[str, object],
    *,
    min_gap_pt: float = 0.0,
    max_gap_pt: float | None = None,
):
    """Check horizontal hierarchy and optional compact gaps in rendered points.

    Pair panel IDs with their retained row titles, then titles with nearby
    tick/axis content when needed. Gap budgets belong to the particular
    layout; no fixed figure-margin fraction is imposed.
    """
    import math

    if set(left_artists) != set(right_artists):
        raise ValueError("left and right artist keys must match")
    if not math.isfinite(min_gap_pt) or min_gap_pt < 0:
        raise ValueError("min_gap_pt must be finite and nonnegative")
    if max_gap_pt is not None and (
        not math.isfinite(max_gap_pt) or max_gap_pt < min_gap_pt
    ):
        raise ValueError("max_gap_pt must be finite and at least min_gap_pt")
    registered = {f"left:{key}": value for key, value in left_artists.items()}
    registered.update({f"right:{key}": value for key, value in right_artists.items()})
    boxes = rendered_artist_bboxes(fig, registered)
    gaps = {}
    failures = []
    for key in left_artists:
        gap = (boxes[f"right:{key}"].x0 - boxes[f"left:{key}"].x1) * 72.0 / fig.dpi
        gaps[key] = float(gap)
        if gap < min_gap_pt - 1e-8:
            failures.append(f"{key}: left item does not precede right item by {min_gap_pt:g}pt")
        if max_gap_pt is not None and gap > max_gap_pt + 1e-8:
            failures.append(f"{key}: horizontal gap {gap:.2f}pt exceeds {max_gap_pt:g}pt")
    if failures:
        raise AssertionError("; ".join(failures))
    return gaps


def _data_artist_intersects_bbox(artist, bbox, renderer) -> bool:
    """Return whether a common Matplotlib data artist crosses ``bbox``."""

    get_paths = getattr(artist, "get_paths", None)
    if callable(get_paths):
        paths = get_paths()
        transform = getattr(artist, "get_transform", lambda: None)()
        if paths and transform is not None:
            try:
                return any(
                    path.transformed(transform).intersects_bbox(bbox, filled=False)
                    for path in paths
                )
            except (AttributeError, TypeError, ValueError):
                pass

    get_path = getattr(artist, "get_path", None)
    if callable(get_path):
        path = get_path()
        transform = getattr(artist, "get_transform", lambda: None)()
        if path is not None and transform is not None:
            try:
                return path.transformed(transform).intersects_bbox(
                    bbox, filled=False
                )
            except (AttributeError, TypeError, ValueError):
                pass

    try:
        return bool(artist.get_window_extent(renderer).overlaps(bbox))
    except (AttributeError, TypeError, ValueError):
        return False


def assert_legends_clear_of_data(
    fig,
    legends: Mapping[str, object],
    data_artists: Mapping[str, object],
    *,
    padding_px: float = 2.0,
    allowed_pairs: set[frozenset[str]] | None = None,
) -> None:
    """Reject legends that cover rendered lines/marks in the data region.

    Register the actual ``Legend`` objects and the plotted data artists after
    all layout calls.  This check is separate from axes/legend bbox collision:
    a legend inside an axes can be fully inside the axes bbox while still
    obscuring a curve. Use assert_legend_placement for the group layout.
    """

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    allowed_pairs = allowed_pairs or set()
    failures: list[str] = []
    for legend_name, legend in legends.items():
        bbox = legend.get_window_extent(renderer)
        if padding_px:
            bbox = bbox.expanded(
                (bbox.width + 2 * padding_px) / bbox.width,
                (bbox.height + 2 * padding_px) / bbox.height,
            )
        for data_name, artist in data_artists.items():
            if frozenset((legend_name, data_name)) in allowed_pairs:
                continue
            if _data_artist_intersects_bbox(artist, bbox, renderer):
                failures.append(f"{legend_name} overlaps data artist {data_name}")
    if failures:
        raise AssertionError("; ".join(failures))


def assert_legends_below_groups(
    fig,
    data_axes,
    legend_groups: Mapping[str, tuple[object, Sequence]] | None = None,
    *,
    collision_artists: Mapping[str, object] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Keep the below-group check for existing callers."""
    return assert_legend_placement(
        fig, data_axes, legend_groups, collision_artists=collision_artists
    )


def assert_legend_placement(
    fig,
    data_axes,
    legend_groups: Mapping[str, tuple[object, Sequence]] | None = None,
    *,
    position: str = "below",
    collision_artists: Mapping[str, object] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Check registered legends below their groups or in a right-hand column.

    Map each legend name to ``(legend, [associated data axes])``. A legend
    shared by a whole figure uses all relevant data axes; a per-row legend uses
    that row's axes. Every visible Legend must be registered exactly once. All
    data axes, visible text, colorbar axes, other legends, and optional
    ``collision_artists`` are collision obstacles. Colorbars and text are not
    treated as legends. Run after the final layout call.
    """
    import math
    from matplotlib.axes import Axes
    from matplotlib.legend import Legend
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    if position not in ("below", "right"):
        raise ValueError("legend position must be 'below' or 'right'")

    entries = _axes_entries(data_axes)
    axes_by_id = {}
    for name, ax in entries:
        if not isinstance(ax, Axes) or ax.figure is not fig or not ax.get_visible():
            raise ValueError(f"{name}: data axes must be visible and belong to the figure")
        axes_by_id[id(ax)] = ax
    if legend_groups is None:
        legend_groups = {}
    if not isinstance(legend_groups, Mapping):
        raise TypeError("legend_groups must map names to (legend, associated data axes)")
    if collision_artists is not None and not isinstance(collision_artists, Mapping):
        raise TypeError("collision_artists must be a mapping")

    visible = {
        id(legend): legend for legend in fig.findobj(match=Legend)
        if legend.get_visible() and (legend.axes is None or legend.axes.get_visible())
    }
    registered = {}
    groups = {}
    for name, entry in legend_groups.items():
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"{name}: provide (legend, associated data axes)")
        legend, associated = entry
        if not isinstance(legend, Legend):
            raise TypeError(f"{name}: expected a Matplotlib Legend")
        if id(legend) not in visible:
            raise ValueError(f"{name}: legend must be visible and belong to the figure")
        if id(legend) in registered:
            raise ValueError(f"{name}: legend is registered more than once")
        associated_entries = _axes_entries(associated)
        if any(id(ax) not in axes_by_id for _, ax in associated_entries):
            raise ValueError(f"{name}: associated axes must be registered data axes")
        registered[id(legend)] = str(name)
        groups[str(name)] = (legend, [ax for _, ax in associated_entries])
    if len(groups) != len(legend_groups):
        raise ValueError("legend group names must be unique after conversion to strings")
    if set(visible) != set(registered):
        raise AssertionError("every visible legend needs a legend_groups registration")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_boxes = {name: legend.get_window_extent(renderer) for name, (legend, _) in groups.items()}
    legend_text_ids = {
        id(text) for legend in visible.values() for text in legend.findobj(match=Text)
    }
    obstacles = [(f"data axes {name}", ax.get_window_extent(renderer)) for name, ax in entries]
    obstacles.extend(
        ("colorbar", ax.get_window_extent(renderer))
        for ax in fig.axes if ax.get_visible() and getattr(ax, "_colorbar", None) is not None
    )
    for text in fig.findobj(match=Text):
        if id(text) in legend_text_ids or not text.get_visible() or not text.get_text().strip():
            continue
        if text.axes is not None and not text.axes.get_visible():
            continue
        if text.get_alpha() == 0:
            continue
        box = text.get_window_extent(renderer)
        if box.width > 0 and box.height > 0:
            obstacles.append((f"text {text.get_text()!r}", box))
    for name, artist in (collision_artists or {}).items():
        if getattr(artist, "figure", None) is not fig:
            raise ValueError(f"{name}: collision artist must belong to the figure")
        if artist.get_visible():
            obstacles.append((str(name), artist.get_window_extent(renderer)))

    def overlaps(a, b):
        return min(a.x1, b.x1) - max(a.x0, b.x0) > 1e-6 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1e-6

    failures = []
    report = {}
    for name, (legend, associated) in groups.items():
        box = legend_boxes[name]
        edges = (box.x0, box.y0, box.x1, box.y1)
        if not all(math.isfinite(value) for value in edges) or box.width <= 0 or box.height <= 0:
            raise ValueError(f"{name}: legend bounds must be finite and nonempty")
        if box.x0 < fig.bbox.x0 or box.y0 < fig.bbox.y0 or box.x1 > fig.bbox.x1 or box.y1 > fig.bbox.y1:
            failures.append(f"{name} exceeds the figure canvas")
        group = Bbox.union([ax.get_window_extent(renderer) for ax in associated])
        if position == "right":
            clearance_px = box.x0 - group.x1
            if clearance_px < -1e-6:
                failures.append(f"{name} is not right of its associated panel group")
            if box.y0 < group.y0 - 1e-6 or box.y1 > group.y1 + 1e-6:
                failures.append(f"{name} extends outside its associated row")
        else:
            clearance_px = group.y0 - box.y1
            center_x = (box.x0 + box.x1) / 2
            if clearance_px < -1e-6 or not group.x0 <= center_x <= group.x1:
                failures.append(f"{name} is not below its associated panel group")
        for obstacle_name, obstacle_box in obstacles:
            if overlaps(box, obstacle_box):
                failures.append(f"{name} overlaps {obstacle_name}")
        report[name] = {"axes_count": len(associated), "clearance_pt": float(clearance_px * 72.0 / fig.dpi)}
    names = list(legend_boxes)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            if overlaps(legend_boxes[name], legend_boxes[other]):
                failures.append(f"{name} overlaps legend {other}")
    if failures:
        raise AssertionError("; ".join(failures))
    return report


def assert_bboxes_inside_canvas(fig, boxes: Mapping[str, object], *, margin_px: float = 0.0):
    """Fail when a registered layout element is clipped by the canvas."""

    width_px, height_px = fig.canvas.get_width_height()
    failures = []
    for name, box in boxes.items():
        if (
            box.x0 < margin_px
            or box.y0 < margin_px
            or box.x1 > width_px - margin_px
            or box.y1 > height_px - margin_px
        ):
            failures.append(
                f"{name} bbox [{box.x0:.1f}, {box.y0:.1f}, "
                f"{box.x1:.1f}, {box.y1:.1f}] exceeds canvas "
                f"[{width_px}, {height_px}]"
            )
    if failures:
        raise AssertionError("; ".join(failures))


def assert_no_bbox_overlaps(
    boxes: Mapping[str, object],
    *,
    allowed_pairs: set[frozenset[str]] | None = None,
    min_overlap_px: float = 1.0,
):
    """Fail on unintended overlap between registered layout elements.

    Intended overlaps must be named explicitly in ``allowed_pairs``. This
    makes an intentional annotation-over-data decision visible in the audit
    rather than silently accepted by geometry code.
    """

    allowed_pairs = allowed_pairs or set()
    names = list(boxes)
    failures = []
    for index, left_name in enumerate(names):
        left = boxes[left_name]
        for right_name in names[index + 1 :]:
            pair = frozenset((left_name, right_name))
            if pair in allowed_pairs:
                continue
            width = min(left.x1, boxes[right_name].x1) - max(left.x0, boxes[right_name].x0)
            height = min(left.y1, boxes[right_name].y1) - max(left.y0, boxes[right_name].y0)
            if width > min_overlap_px and height > min_overlap_px:
                failures.append(f"{left_name} overlaps {right_name}")
    if failures:
        raise AssertionError("; ".join(failures))


def effective_canvas_font_pt(font_size_units, canvas_width_units, final_width_in):
    """Return base-text points after scaling a uniform vector canvas to print.

    Font size and canvas width must use the same rendered coordinate units,
    after any group transforms. This does not inspect overlap or math scripts.
    """
    import math
    values = (font_size_units, canvas_width_units, final_width_in)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('font size, canvas width and final width must be finite and positive')
    return 72.0 * font_size_units * final_width_in / canvas_width_units


def assert_readable_text(fig, *, final_width_in=None, minimum_font_pt=8.0):
    """Reject visible text too small at the declared final publication width.

    Size is a base-text check, not OCR or proof of visual legibility. Math
    subscripts retain their normal typesetting; final-size raster review remains
    required. Ignore empty/hidden text and text under a hidden axes.
    """
    import math
    from matplotlib.text import Text
    width=fig.get_figwidth() if final_width_in is None else final_width_in
    if not math.isfinite(width) or width<=0 or not math.isfinite(minimum_font_pt) or minimum_font_pt<=0:
        raise ValueError('final width and minimum font size must be finite and positive')
    fig.canvas.draw()
    scale=width/fig.get_figwidth();sizes=[];failures=[]
    for artist in fig.findobj(match=Text):
        if not artist.get_visible() or not artist.get_text().strip():continue
        if artist.axes is not None and not artist.axes.get_visible():continue
        size=float(artist.get_fontsize())*scale;sizes.append(size)
        if size+1e-8<minimum_font_pt:
            failures.append(f'{artist.get_text()[:60]!r}: {size:.2f}pt')
    if failures:raise AssertionError('Unreadable publication text: '+'; '.join(failures))
    return dict(final_width_in=width,minimum_required_pt=minimum_font_pt,
                minimum_effective_pt=min(sizes) if sizes else None,text_count=len(sizes))


_LAYOUT_MARGIN_SIDES = ("left", "right", "bottom", "top")


def _layout_float(value, name: str) -> float:
    """Return a finite plain Python float for a layout measurement."""

    import math

    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    rounded = round(converted, 6)
    return 0.0 if rounded == 0 else rounded


def _layout_bbox(bounds, name: str, *, require_area: bool = False) -> tuple[float, float, float, float]:
    """Validate a Matplotlib-like bbox and return its four pixel edges."""

    import math

    try:
        edges = tuple(float(value) for value in (bounds.x0, bounds.y0, bounds.x1, bounds.y1))
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} has invalid bounds") from exc
    if not all(math.isfinite(value) for value in edges):
        raise ValueError(f"{name} has nonfinite bounds")
    x0, y0, x1, y1 = edges
    if x1 < x0 or y1 < y0 or (require_area and (x1 <= x0 or y1 <= y0)):
        raise ValueError(f"{name} has invalid bounds")
    return edges


def _axes_entries(data_axes) -> list[tuple[str, object]]:
    """Normalize a named axes mapping or flat iterable into stable entries."""

    if isinstance(data_axes, Mapping):
        entries = [(str(name), axes) for name, axes in data_axes.items()]
    else:
        if isinstance(data_axes, (str, bytes)):
            raise TypeError("data_axes must be a flat sequence, NumPy array, or name-to-Axes mapping")
        if hasattr(data_axes, "flat"):
            try:
                axes_items = list(data_axes.flat)
            except TypeError as exc:
                raise TypeError("data_axes NumPy array must be flat or array-like") from exc
        else:
            try:
                axes_items = list(data_axes)
            except TypeError as exc:
                raise TypeError("data_axes must be a flat sequence, NumPy array, or name-to-Axes mapping") from exc
        entries = [(f"axis_{index}", axes) for index, axes in enumerate(axes_items)]

    if not entries:
        raise ValueError("data_axes must not be empty")
    names = [name for name, _ in entries]
    if len(set(names)) != len(names):
        raise ValueError("data_axes names must be unique after conversion to strings")

    unique: list[tuple[str, object]] = []
    seen: set[int] = set()
    for name, axes in entries:
        if id(axes) in seen:
            continue
        seen.add(id(axes))
        unique.append((name, axes))
    return unique


def _bbox_envelope(boxes: Sequence[tuple[float, float, float, float]]):
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _union_area_fraction(
    boxes: Sequence[tuple[float, float, float, float]],
    canvas: tuple[float, float, float, float],
) -> float:
    """Compute rectangle union area clipped to the canvas, without overlap inflation."""

    canvas_x0, canvas_y0, canvas_x1, canvas_y1 = canvas
    clipped = [
        (max(canvas_x0, x0), max(canvas_y0, y0), min(canvas_x1, x1), min(canvas_y1, y1))
        for x0, y0, x1, y1 in boxes
    ]
    clipped = [box for box in clipped if box[2] > box[0] and box[3] > box[1]]
    x_edges = sorted({edge for box in clipped for edge in (box[0], box[2])})
    area = 0.0
    for left, right in zip(x_edges, x_edges[1:]):
        if right <= left:
            continue
        intervals = sorted(
            (box[1], box[3]) for box in clipped if box[0] < right and box[2] > left
        )
        if not intervals:
            continue
        covered = 0.0
        start, end = intervals[0]
        for lower, upper in intervals[1:]:
            if lower <= end:
                end = max(end, upper)
            else:
                covered += end - start
                start, end = lower, upper
        covered += end - start
        area += (right - left) * covered
    return area / ((canvas_x1 - canvas_x0) * (canvas_y1 - canvas_y0))


def _bbox_pt_dict(box, scale: float) -> dict[str, float]:
    x0, y0, x1, y1 = box
    return {
        "x0": _layout_float(x0 * scale, "bbox x0"),
        "y0": _layout_float(y0 * scale, "bbox y0"),
        "x1": _layout_float(x1 * scale, "bbox x1"),
        "y1": _layout_float(y1 * scale, "bbox y1"),
        "width": _layout_float((x1 - x0) * scale, "bbox width"),
        "height": _layout_float((y1 - y0) * scale, "bbox height"),
    }


def _margin_pt_dict(box, canvas: tuple[float, float, float, float], scale: float) -> dict[str, float]:
    x0, y0, x1, y1 = box
    canvas_x0, canvas_y0, canvas_x1, canvas_y1 = canvas
    return {
        "left": _layout_float((x0 - canvas_x0) * scale, "left margin"),
        "right": _layout_float((canvas_x1 - x1) * scale, "right margin"),
        "bottom": _layout_float((y0 - canvas_y0) * scale, "bottom margin"),
        "top": _layout_float((canvas_y1 - y1) * scale, "top margin"),
    }


def _nearest_horizontal_gutters(records, scale: float) -> list[dict[str, object]]:
    """Find each registered axes' nearest separated neighbor in either direction."""

    candidates: dict[tuple[int, int], float] = {}
    for index, (_, box) in enumerate(records):
        x0, y0, x1, y1 = box
        for other_index, (_, other) in enumerate(records):
            if index == other_index:
                continue
            overlap_y = min(y1, other[3]) - max(y0, other[1])
            if overlap_y <= 1e-6:
                continue
            if other[0] >= x1 - 1e-6:
                candidates[(index, other_index)] = max(0.0, other[0] - x1)
    nearest: dict[tuple[int, int], float] = {}
    for source in range(len(records)):
        options = [
            (gap, target)
            for (candidate_source, target), gap in candidates.items()
            if candidate_source == source
        ]
        if options:
            gap, target = min(options, key=lambda item: (item[0], records[item[1]][0]))
            nearest[(source, target)] = gap
        # Also consider the nearest neighbor to the left and emit it in reading order.
        options = [
            (gap, left)
            for (left, candidate_target), gap in candidates.items()
            if candidate_target == source
        ]
        if options:
            gap, left = min(options, key=lambda item: (item[0], records[item[1]][0]))
            nearest[(left, source)] = gap
    return [
        {"from": records[left][0], "to": records[right][0], "gap": _layout_float(gap * scale, "horizontal gutter")}
        for (left, right), gap in sorted(nearest.items(), key=lambda item: (item[0][0], item[0][1]))
    ]


def _nearest_vertical_gutters(records, scale: float) -> list[dict[str, object]]:
    """Find each registered axes' nearest vertically separated neighbor."""

    candidates: dict[tuple[int, int], float] = {}
    for index, (_, box) in enumerate(records):
        x0, y0, x1, y1 = box
        for other_index, (_, other) in enumerate(records):
            if index == other_index:
                continue
            overlap_x = min(x1, other[2]) - max(x0, other[0])
            if overlap_x <= 1e-6:
                continue
            # ``from`` is the upper axes and ``to`` is the lower axes.
            if other[3] <= y0 + 1e-6:
                candidates[(index, other_index)] = max(0.0, y0 - other[3])
    nearest: dict[tuple[int, int], float] = {}
    for source in range(len(records)):
        options = [
            (gap, target)
            for (candidate_source, target), gap in candidates.items()
            if candidate_source == source
        ]
        if options:
            gap, target = min(options, key=lambda item: (item[0], records[item[1]][0]))
            nearest[(source, target)] = gap
        options = [
            (gap, upper)
            for (upper, candidate_target), gap in candidates.items()
            if candidate_target == source
        ]
        if options:
            gap, upper = min(options, key=lambda item: (item[0], records[item[1]][0]))
            nearest[(upper, source)] = gap
    return [
        {"from": records[upper][0], "to": records[lower][0], "gap": _layout_float(gap * scale, "vertical gutter")}
        for (upper, lower), gap in sorted(nearest.items(), key=lambda item: (item[0][0], item[0][1]))
    ]


def rendered_layout_report(fig, data_axes) -> dict[str, object]:
    """Measure rendered geometry for caller-declared data axes.

    The helper draws the figure once and reports dimensions in physical points.
    ``data_axes`` may be a flat sequence/NumPy array or a name-to-Axes mapping;
    non-data axes such as colorbars can be omitted from the occupancy list and
    still contribute to the content envelope. The data-area fraction is the
    union of registered axes boxes clipped to the canvas, while the data
    envelope and margins remain unclipped so overflow stays visible. This is a
    geometry report, not an aesthetic score or a white-pixel occupancy metric.
    No default density, gutter, or margin threshold is applied.
    """

    import math

    entries = _axes_entries(data_axes)
    dpi = float(fig.dpi)
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError("figure dpi must be finite and positive")
    # All artist bounds below refer to the same renderer state.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas_bounds = _layout_bbox(fig.bbox, "figure canvas", require_area=True)
    canvas_x0, canvas_y0, canvas_x1, canvas_y1 = canvas_bounds
    width_px = canvas_x1 - canvas_x0
    height_px = canvas_y1 - canvas_y0
    if not math.isfinite(width_px) or not math.isfinite(height_px) or width_px <= 0 or height_px <= 0:
        raise ValueError("figure canvas must have finite positive bounds")
    scale = 72.0 / dpi
    from matplotlib.axes import Axes

    axes_records: list[tuple[str, object, tuple[float, float, float, float]]] = []
    for name, axes in entries:
        if not isinstance(axes, Axes):
            raise TypeError(f"{name}: data_axes entry is not a Matplotlib Axes")
        if getattr(axes, "figure", None) is not fig:
            raise ValueError(f"{name}: data axes do not belong to the supplied figure")
        if not axes.get_visible():
            raise ValueError(f"{name}: data axes must be visible")
        box = _layout_bbox(axes.get_window_extent(renderer), f"{name} data axes", require_area=True)
        axes_records.append((name, axes, box))

    data_boxes = [record[2] for record in axes_records]
    data_envelope = _bbox_envelope(data_boxes)
    assert data_envelope is not None
    area_fraction = _union_area_fraction(data_boxes, canvas_bounds)
    outside_axes = [
        name
        for name, _, (x0, y0, x1, y1) in axes_records
        if (
            x0 < canvas_x0 - 1e-6
            or y0 < canvas_y0 - 1e-6
            or x1 > canvas_x1 + 1e-6
            or y1 > canvas_y1 + 1e-6
        )
    ]

    content_boxes: list[tuple[float, float, float, float]] = []
    for axes in fig.axes:
        if not axes.get_visible():
            continue
        axes_box = _layout_bbox(axes.get_window_extent(renderer), "figure axes", require_area=True)
        content_boxes.append(axes_box)
        tight_getter = getattr(axes, "get_tightbbox", None)
        if callable(tight_getter):
            tight_box = tight_getter(renderer)
            if tight_box is not None:
                checked = _layout_bbox(tight_box, "axes tight bounds")
                if checked[2] > checked[0] and checked[3] > checked[1]:
                    content_boxes.append(checked)

    # Text contributes to the envelope even when it sits outside an axes box.
    from matplotlib.text import Text

    for artist in fig.findobj(match=Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        parent_axes = getattr(artist, "axes", None)
        if parent_axes is not None and not parent_axes.get_visible():
            continue
        if getattr(artist, "get_alpha", lambda: None)() == 0:
            continue
        text_box = _layout_bbox(artist.get_window_extent(renderer), "visible text bounds")
        if text_box[2] > text_box[0] and text_box[3] > text_box[1]:
            content_boxes.append(text_box)

    # Legend handles can extend beyond the text labels, so include the legend boxes.
    legends = list(fig.legends)
    legends.extend(axes.get_legend() for axes in fig.axes if axes.get_legend() is not None)
    seen_legends: set[int] = set()
    for legend in legends:
        if id(legend) in seen_legends or not legend.get_visible():
            continue
        seen_legends.add(id(legend))
        legend_box = _layout_bbox(legend.get_window_extent(renderer), "visible legend bounds")
        if legend_box[2] > legend_box[0] and legend_box[3] > legend_box[1]:
            content_boxes.append(legend_box)

    content_envelope = _bbox_envelope(content_boxes)
    if content_envelope is None:
        raise ValueError("figure has no visible axes, text, or legend bounds")

    axes_by_name = [(name, box) for name, _, box in axes_records]
    return {
        "figure_size_pt": {
            "width": _layout_float(float(fig.get_figwidth()) * 72.0, "figure width"),
            "height": _layout_float(float(fig.get_figheight()) * 72.0, "figure height"),
        },
        "data_axes_count": len(axes_records),
        "data_axes": [
            {"name": name, **_bbox_pt_dict(box, scale)} for name, box in axes_by_name
        ],
        "data_area_fraction": _layout_float(area_fraction, "data area fraction"),
        "data_envelope_pt": _bbox_pt_dict(data_envelope, scale),
        "data_outer_margins_pt": _margin_pt_dict(data_envelope, canvas_bounds, scale),
        "outside_data_axes": outside_axes,
        "content_envelope_pt": _bbox_pt_dict(content_envelope, scale),
        "content_margins_pt": _margin_pt_dict(content_envelope, canvas_bounds, scale),
        "horizontal_gutters_pt": _nearest_horizontal_gutters(axes_by_name, scale),
        "vertical_gutters_pt": _nearest_vertical_gutters(axes_by_name, scale),
    }


def _validate_layout_limit(value, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    """Validate a caller-owned finite scalar budget."""

    import math

    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and converted < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}")
    if maximum is not None and converted > maximum:
        raise ValueError(f"{name} must be at most {maximum:g}")
    return converted


def assert_layout_budget(
    report: Mapping[str, object],
    *,
    min_data_area_fraction: float | None = None,
    max_horizontal_gutter_pt: float | None = None,
    max_vertical_gutter_pt: float | None = None,
    max_content_margins_pt: float | Mapping[str, float] | None = None,
) -> Mapping[str, object]:
    """Assert only the explicit geometry limits supplied by the caller.

    There is no universal minimum occupancy or maximum gutter. A scalar
    ``max_content_margins_pt`` applies to all four sides; a partial side mapping
    checks only the named sides. The unchanged report is returned for audit
    serialization.
    """

    if not isinstance(report, Mapping):
        raise TypeError("report must be a rendered layout report mapping")
    if min_data_area_fraction is not None:
        minimum_area = _validate_layout_limit(
            min_data_area_fraction, "min_data_area_fraction", minimum=0.0, maximum=1.0
        )
        try:
            measured_area = _validate_layout_limit(
                report["data_area_fraction"], "report data_area_fraction", minimum=0.0
            )
        except KeyError as exc:
            raise ValueError("report is missing data_area_fraction") from exc
        if measured_area + 1e-9 < minimum_area:
            raise AssertionError(
                f"data_area_fraction {measured_area:.4f} is below minimum {minimum_area:.4f}"
            )

    for metric, limit, limit_name in (
        ("horizontal_gutters_pt", max_horizontal_gutter_pt, "max_horizontal_gutter_pt"),
        ("vertical_gutters_pt", max_vertical_gutter_pt, "max_vertical_gutter_pt"),
    ):
        if limit is None:
            continue
        maximum = _validate_layout_limit(limit, limit_name, minimum=0.0)
        try:
            gutters = report[metric]
        except KeyError as exc:
            raise ValueError(f"report is missing {metric}") from exc
        if not isinstance(gutters, Sequence) or isinstance(gutters, (str, bytes)):
            raise ValueError(f"report {metric} must be a sequence")
        for gutter in gutters:
            if not isinstance(gutter, Mapping) or "gap" not in gutter:
                raise ValueError(f"report {metric} contains an invalid gutter record")
            gap = _validate_layout_limit(gutter["gap"], f"report {metric} gap", minimum=0.0)
            if gap > maximum + 1e-9:
                direction = "horizontal" if metric.startswith("horizontal") else "vertical"
                pair = f"{gutter.get('from', '?')}->{gutter.get('to', '?')}"
                raise AssertionError(
                    f"{direction} gutter {pair} is {gap:.2f}pt, exceeding maximum {maximum:g}pt"
                )

    if max_content_margins_pt is not None:
        if isinstance(max_content_margins_pt, Mapping):
            if not max_content_margins_pt:
                raise ValueError("max_content_margins_pt mapping must not be empty")
            unknown = set(max_content_margins_pt) - set(_LAYOUT_MARGIN_SIDES)
            if unknown:
                raise ValueError(f"unknown content margin sides: {sorted(map(str, unknown))}")
            margin_limits = {
                side: _validate_layout_limit(value, f"max_content_margins_pt[{side!r}]", minimum=0.0)
                for side, value in max_content_margins_pt.items()
            }
        else:
            scalar_limit = _validate_layout_limit(max_content_margins_pt, "max_content_margins_pt", minimum=0.0)
            margin_limits = {side: scalar_limit for side in _LAYOUT_MARGIN_SIDES}
        try:
            measured_margins = report["content_margins_pt"]
        except KeyError as exc:
            raise ValueError("report is missing content_margins_pt") from exc
        if not isinstance(measured_margins, Mapping):
            raise ValueError("report content_margins_pt must be a side mapping")
        for side, maximum in margin_limits.items():
            if side not in measured_margins:
                raise ValueError(f"report content_margins_pt is missing {side}")
            margin = _validate_layout_limit(
                measured_margins[side], f"report content_margins_pt[{side!r}]"
            )
            if margin > maximum + 1e-9:
                raise AssertionError(
                    f"{side} content margin {margin:.2f}pt exceeds maximum {maximum:g}pt"
                )
    return report


def _panel_label_items(panel_labels) -> list[object]:
    if panel_labels is None:
        return []
    if isinstance(panel_labels, (str, bytes, Mapping)):
        raise TypeError("panel_labels must be a sequence of Matplotlib artists")
    try:
        return list(panel_labels)
    except TypeError as exc:
        raise TypeError("panel_labels must be a sequence of Matplotlib artists") from exc


def assert_panel_label_policy(
    fig,
    logical_panel_count: int,
    panel_labels,
    *,
    policy: str = "auto",
) -> int:
    """Check visible panel-label artists against logical panel groups.

    ``auto`` expects no labels for one logical panel and one per group for a
    multipart figure. ``always`` requires one per group, including a single
    panel; ``none`` requires zero. Group count is caller-declared and is never
    inferred from the number of Matplotlib axes. Label text and artist type do
    not affect the policy.
    """

    from numbers import Integral

    if isinstance(logical_panel_count, bool) or not isinstance(logical_panel_count, Integral):
        raise ValueError("logical_panel_count must be a positive integer")
    logical_panel_count = int(logical_panel_count)
    if logical_panel_count <= 0:
        raise ValueError("logical_panel_count must be a positive integer")
    if policy not in {"auto", "always", "none"}:
        raise ValueError("panel label policy must be 'auto', 'always', or 'none'")

    labels = _panel_label_items(panel_labels)
    if policy == "none":
        expected = 0
    elif policy == "always":
        expected = logical_panel_count
    else:
        expected = 0 if logical_panel_count == 1 else logical_panel_count

    seen: set[int] = set()
    for index, artist in enumerate(labels, start=1):
        if id(artist) in seen:
            raise ValueError("panel_labels contains the same artist more than once")
        seen.add(id(artist))
        get_figure = getattr(artist, "get_figure", None)
        owner = get_figure() if callable(get_figure) else getattr(artist, "figure", None)
        if owner is not fig:
            raise ValueError(f"panel label {index} does not belong to the supplied figure")
        visible = getattr(artist, "get_visible", None)
        if not callable(visible):
            raise TypeError(f"panel label {index} is not a Matplotlib artist")
        if not visible():
            raise AssertionError(f"panel label {index} is not visible")
    if len(labels) != expected:
        raise AssertionError(
            f"panel label policy {policy!r} with {logical_panel_count} logical panels "
            f"expects {expected} visible labels, got {len(labels)}"
        )
    return len(labels)


def _normalize_layout_limits(limits: Mapping[str, object]) -> dict[str, object]:
    """Validate and JSON-normalize the budget arguments recorded in a report."""

    allowed = {
        "min_data_area_fraction",
        "max_horizontal_gutter_pt",
        "max_vertical_gutter_pt",
        "max_content_margins_pt",
    }
    unknown = set(limits) - allowed
    if unknown:
        raise ValueError(f"unknown layout budget keys: {sorted(map(str, unknown))}")
    normalized: dict[str, object] = {}
    for key, value in limits.items():
        if value is None:
            normalized[key] = None
        elif key == "min_data_area_fraction":
            normalized[key] = _validate_layout_limit(value, key, minimum=0.0, maximum=1.0)
        elif key in {"max_horizontal_gutter_pt", "max_vertical_gutter_pt"}:
            normalized[key] = _validate_layout_limit(value, key, minimum=0.0)
        elif isinstance(value, Mapping):
            if not value:
                raise ValueError("max_content_margins_pt mapping must not be empty")
            unknown_sides = set(value) - set(_LAYOUT_MARGIN_SIDES)
            if unknown_sides:
                raise ValueError(f"unknown content margin sides: {sorted(map(str, unknown_sides))}")
            normalized[key] = {
                side: _validate_layout_limit(limit, f"max_content_margins_pt[{side!r}]", minimum=0.0)
                for side, limit in value.items()
            }
        else:
            normalized[key] = _validate_layout_limit(value, key, minimum=0.0)
    return normalized


def validate_figure_layout(
    fig,
    *,
    data_axes,
    logical_panel_count: int,
    panel_labels=(),
    panel_label_policy: str = "auto",
    limits: Mapping[str, object] | None = None,
    legend_groups: Mapping[str, tuple[object, Sequence]] | None = None,
    legend_collision_artists: Mapping[str, object] | None = None,
    legend_position: str = "below",
) -> dict[str, object]:
    """Compose rendered geometry, logical label policy, and optional budgets.

    This convenience gate rejects registered data axes that extend beyond the
    figure canvas. Content decorations may still extend beyond the canvas; use
    explicit content-margin budgets and the visual export review to decide
    whether those are acceptable. A passing report is audit metadata, not an
    aesthetic or scientific judgment.
    """

    if limits is None:
        budget: dict[str, object] = {}
    elif isinstance(limits, Mapping):
        budget = _normalize_layout_limits(limits)
    else:
        raise TypeError("limits must be a mapping of assert_layout_budget arguments")

    # Materialize once so a caller's one-shot axes iterable serves both checks.
    registered_axes = dict(_axes_entries(data_axes))
    geometry = rendered_layout_report(fig, registered_axes)
    if geometry["outside_data_axes"]:
        raise AssertionError(
            "data axes extend beyond the figure canvas: "
            + ", ".join(geometry["outside_data_axes"])
        )
    legend_placement = assert_legend_placement(
        fig, registered_axes, legend_groups, position=legend_position,
        collision_artists=legend_collision_artists,
    )
    label_count = assert_panel_label_policy(
        fig, logical_panel_count, panel_labels, policy=panel_label_policy
    )
    assert_layout_budget(geometry, **budget)
    return {
        "geometry": geometry,
        "logical_panel_count": int(logical_panel_count),
        "panel_label_policy": panel_label_policy,
        "panel_label_count": label_count,
        "layout_budget": budget,
        "legend_position": legend_position,
        "legend_placement": legend_placement,
    }
