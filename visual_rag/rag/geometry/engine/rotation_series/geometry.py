"""Deterministic rotation/series geometry engine.

Role in the pipeline: the rotation_series analogue of
`engine/fold_punch/geometry.py` and `engine/mirror_water/geometry.py` —
same "correctness by construction, not correctness by sampling"
principle: a figure rotates by a fixed step angle each frame, and the
"correct answer" is simply the next exact rotation in that sequence,
never guessed or hand-picked.

Deliberately reuses `engine.mirror_water`'s figure library
(`FIGURES`/`FIGURE_IDS`/`make_figure_polygon`) and procedural generator
(`engine.mirror_water.figures.generate_random_figure`) rather than
building a third one — the "figure must be deliberately asymmetric so a
transform is visually distinguishable from the original" requirement is
identical to mirror_water's, and mirror_water already solved it (see that
module's docstring). A larger shared `engine/common/` extraction is a
separate refactor this module doesn't attempt, same call this project
made when mirror_water reused fold_punch's reflection primitives instead
of a shared library.

A figure rotates about its own centroid (not the canvas center, unlike
mirror_water's fixed mirror line) so it visibly "spins in place" across
the panel sequence — the standard layout for this question type.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from shapely.affinity import rotate
from shapely.geometry import Polygon

RotationDirection = Literal["cw", "ccw"]
ROTATION_DIRECTIONS: tuple[RotationDirection, ...] = ("cw", "ccw")

# Phase 2: allowed rotation-step sizes (degrees) and how many panels are
# shown before the test-taker must supply the next one. Smaller steps and
# longer sequences are both real difficulty levers (Section on difficulty
# in engine/rotation_series/difficulty.py).
ROTATION_STEPS: tuple[int, ...] = (30, 45, 60, 90, 120)
SEQUENCE_LENGTHS: tuple[int, ...] = (3, 4)


def _signed_angle(step_degrees: float, direction: RotationDirection, n: int) -> float:
    """Total rotation angle after `n` steps, signed for `shapely.affinity.rotate`
    (positive = counter-clockwise, matching shapely's own convention)."""
    magnitude = step_degrees * n
    return magnitude if direction == "ccw" else -magnitude


def rotate_by_steps(original: Polygon, step_degrees: float, direction: RotationDirection, n: int) -> Polygon:
    """Rotate `original` by `n` steps of `step_degrees` in `direction`,
    about its own centroid. Public (not module-private) since
    `distractors/rotation_series.py` reuses it directly for its
    `wrong_direction`/`wrong_step_size` rules — same rotation math, not a
    reimplementation."""
    return rotate(original, _signed_angle(step_degrees, direction, n), origin=original.centroid)


@dataclass
class RotationSeriesGeometry:
    """The complete solved geometry for one record: which figure, the
    rotation rule (step size + direction), the shown panel sequence, and
    the ground-truth next rotation."""

    figure_id: str
    original: Polygon
    step_degrees: int
    direction: RotationDirection
    sequence_length: int
    panels: list[Polygon]
    answer: Polygon


def _build(
    figure_id: str, original: Polygon, step_degrees: int, direction: RotationDirection, sequence_length: int
) -> RotationSeriesGeometry:
    panels = [rotate_by_steps(original, step_degrees, direction, n) for n in range(sequence_length)]
    answer = rotate_by_steps(original, step_degrees, direction, sequence_length)
    return RotationSeriesGeometry(
        figure_id=figure_id,
        original=original,
        step_degrees=step_degrees,
        direction=direction,
        sequence_length=sequence_length,
        panels=panels,
        answer=answer,
    )


def generate_from_polygon(
    original: Polygon,
    step_degrees: int,
    direction: RotationDirection,
    sequence_length: int,
    figure_id: str = "procedural",
) -> RotationSeriesGeometry:
    """Like `generate()`, but for a figure that isn't in the named
    `FIGURES` library (a procedural one from
    `engine.mirror_water.figures.generate_random_figure`) — same
    rotation logic, the figure itself supplied directly instead of
    looked up by name.
    """
    return _build(figure_id, original, step_degrees, direction, sequence_length)


def reconstruct_geometry_from_points(
    original_points: list[tuple[float, float]],
    step_degrees: int,
    direction: RotationDirection,
    sequence_length: int,
) -> RotationSeriesGeometry:
    """Audit entry point for a procedural figure: rebuild from the
    figure's persisted vertex list rather than a `FIGURES` name lookup,
    the same split mirror_water's `reconstruct_geometry_from_points`
    established.
    """
    return generate_from_polygon(Polygon(original_points), step_degrees, direction, sequence_length)
