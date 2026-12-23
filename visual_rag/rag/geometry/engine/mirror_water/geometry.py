"""Deterministic mirror/water-image geometry engine.

Role in the pipeline: the mirror_water analogue of
`engine/fold_punch/geometry.py` — same "correctness by construction, not
correctness by sampling" principle, scaled down to what
this family actually needs: a base figure and a real reflection across a
chosen mirror line, never a guessed or hand-picked "correct answer" image.

Deliberately reuses `engine.fold_punch.geometry`'s reflection primitives
(`reflect_polygon`, `bbox_diagonal_line`, `unit_square`)
rather than reimplementing them — they're pure, shape-agnostic geometry
with no fold-specific coupling, exactly the kind of already-in-the-codebase
utility to reuse rather than duplicate. A full shared `engine/common/`
transform library is a larger, separate refactor this
module doesn't attempt.

Every figure is confined to the canvas's bottom-left quadrant
([0.15, 0.4] x [0.15, 0.4]) so its reflection across *any* of the 4 mirror
axes below lands in a different quadrant with no overlap — a layout
choice, not a geometric requirement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from shapely.geometry import Polygon

from engine.fold_punch.geometry import Line, bbox_diagonal_line, reflect_polygon, unit_square

MirrorAxis = Literal["vertical", "horizontal", "diagonal_main", "diagonal_anti"]
MIRROR_AXES: tuple[MirrorAxis, ...] = ("vertical", "horizontal", "diagonal_main", "diagonal_anti")

# how far a vertical/horizontal mirror line may sit from
# the canvas center. Diagonal axes don't take an offset -- a parallel
# diagonal line no longer runs corner-to-corner, which would break the
# "mirror line is a fixed, recognizable feature of the page" property
# mirror_line_for_axis's docstring already establishes, so that richness
# axis is deliberately left to vertical/horizontal only.
AXIS_OFFSET_RANGE: tuple[float, float] = (-0.15, 0.15)
# Same line-extension convention engine.fold_punch.geometry uses (a
# module-private constant there, so duplicated here rather than reaching
# into that module's private name for one float).
_EXTENSION_MARGIN = 10.0

# Figure library (Phase 2: "start with a small set of base shapes/letters/
# patterns, expand later"). Each is a hand-designed, deliberately
# asymmetric simple polygon confined to [0.15, 0.4] x [0.15, 0.4], so a
# reflection is always visually distinguishable from the original (a
# symmetric figure would make some axes degenerate — reflecting it would
# reproduce itself, the same "mirrored_wrong is degenerate under a
# vertical fold" trap fold_punch's distractor rules already ran into).
FIGURES: dict[str, list[tuple[float, float]]] = {
    "hook": [(0.15, 0.15), (0.30, 0.15), (0.30, 0.25), (0.40, 0.25), (0.40, 0.40), (0.15, 0.40)],
    "flag": [(0.15, 0.15), (0.40, 0.15), (0.15, 0.40)],
    "arrow": [
        (0.15, 0.20), (0.32, 0.20), (0.32, 0.15), (0.40, 0.275),
        (0.32, 0.40), (0.32, 0.35), (0.15, 0.35),
    ],
    "step": [(0.15, 0.15), (0.25, 0.15), (0.25, 0.25), (0.35, 0.25), (0.35, 0.40), (0.15, 0.40)],
    "notch": [(0.15, 0.15), (0.40, 0.15), (0.40, 0.40), (0.30, 0.40), (0.30, 0.30), (0.15, 0.30)],
}
FIGURE_IDS: tuple[str, ...] = tuple(FIGURES.keys())


def make_figure_polygon(figure_id: str) -> Polygon:
    """Build the named figure's `Polygon`.

    Raises:
        ValueError: if `figure_id` isn't in `FIGURES`.
    """
    if figure_id not in FIGURES:
        raise ValueError(f"Unknown figure: {figure_id!r}")
    return Polygon(FIGURES[figure_id])


def mirror_line_for_axis(axis: MirrorAxis, offset: float = 0.0) -> Line:
    """The canvas-fixed mirror line for `axis` — through the unit square's
    own center by default (not the figure's bbox), so the mirror line is a
    fixed feature of the page, the same way a real mirror/water-surface
    line would be drawn at a fixed position relative to the figure next
    to it.

    Args:
        offset: shifts a vertical/horizontal line
            parallel to itself by `offset` (within `AXIS_OFFSET_RANGE`);
            0.0 (the default) reproduces the exact centered line every
            pre-task-2 caller already gets. Ignored for diagonal axes
            (see `AXIS_OFFSET_RANGE`'s docstring for why).

    Raises:
        ValueError: if `axis` isn't one of `MIRROR_AXES`.
    """
    canvas = unit_square()
    minx, miny, maxx, maxy = canvas.bounds
    if axis == "vertical":
        cx = (minx + maxx) / 2 + offset
        return ((cx, miny - _EXTENSION_MARGIN), (cx, maxy + _EXTENSION_MARGIN))
    if axis == "horizontal":
        cy = (miny + maxy) / 2 + offset
        return ((minx - _EXTENSION_MARGIN, cy), (maxx + _EXTENSION_MARGIN, cy))
    if axis == "diagonal_main":
        return bbox_diagonal_line(canvas, "main")
    if axis == "diagonal_anti":
        return bbox_diagonal_line(canvas, "anti")
    raise ValueError(f"Unknown mirror axis: {axis!r}")


@dataclass
class MirrorWaterGeometry:
    """The complete solved geometry for one record: which figure, across
    which axis (at what offset), and the ground-truth reflected answer."""

    figure_id: str
    axis: MirrorAxis
    original: Polygon
    answer: Polygon
    # 0.0 for every earlier record (a centered axis).
    axis_offset: float = 0.0


def _reflect(figure_id: str, original: Polygon, axis: MirrorAxis, offset: float) -> MirrorWaterGeometry:
    line = mirror_line_for_axis(axis, offset)
    answer = reflect_polygon(original, line)
    return MirrorWaterGeometry(figure_id=figure_id, axis=axis, original=original, answer=answer, axis_offset=offset)


def generate_from_polygon(
    original: Polygon, axis: MirrorAxis, offset: float = 0.0, figure_id: str = "procedural"
) -> MirrorWaterGeometry:
    """Like `generate()`, but for a figure that isn't in the named
    `FIGURES` library (a procedural figure from
    `engine.mirror_water.figures.generate_random_figure`) — same
    reflection logic, the figure itself supplied directly instead of
    looked up by name.
    """
    return _reflect(figure_id, original, axis, offset)


def reconstruct_geometry_from_points(
    original_points: list[tuple[float, float]], axis: MirrorAxis, offset: float = 0.0
) -> MirrorWaterGeometry:
    """Audit entry point for a procedural figure:
    rebuild from the figure's persisted vertex list rather than a
    `FIGURES` name lookup, since a procedural figure has no fixed name to
    look up by.
    """
    return generate_from_polygon(Polygon(original_points), axis, offset)
