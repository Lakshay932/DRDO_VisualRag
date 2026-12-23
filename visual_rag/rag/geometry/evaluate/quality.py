"""Quality gates: independent per-record checks that run after dedup.

A second check on what the distractor generators already try to guarantee (no
distractor equals the answer, all 4 options distinct) -- so a generator bug can't
silently ship a broken question -- plus render sanity and solvability (the stored
params must reproduce the stored answer).
"""
from __future__ import annotations

import os

from PIL import Image

from engine.fold_punch.geometry import Point, from_params
from engine.mirror_water.geometry import MirrorAxis
from engine.mirror_water.geometry import reconstruct_geometry_from_points as _mw_reconstruct_geometry_from_points
from engine.rotation_series.geometry import RotationDirection
from engine.rotation_series.geometry import reconstruct_geometry_from_points as _rs_reconstruct_geometry_from_points

_ROUND_NDIGITS = 6
MAX_IMAGE_BYTES = 50_000  # per-image size budget


def _round_all(points: list[Point], ndigits: int = _ROUND_NDIGITS) -> frozenset[Point]:
    """Canonicalize a point set for equality comparison — same convention
    as `distractors.fold_punch._round_all`."""
    return frozenset((round(x, ndigits), round(y, ndigits)) for x, y in points)


def correct_answer_unique(correct_points: list[Point], distractor_point_sets: list[list[Point]]) -> bool:
    """True iff no distractor's point set equals the correct answer's —
    guards the degenerate case where a distractor rule accidentally
    reproduces the right answer (a question with two correct options)."""
    correct_key = _round_all(correct_points)
    return all(_round_all(points) != correct_key for points in distractor_point_sets)


def options_pairwise_distinct(option_point_sets: list[list[Point]]) -> bool:
    """True iff every pair among all 4 options (correct + 3 distractors)
    is geometrically distinct — guards "two options look the same"."""
    keys = [_round_all(points) for points in option_point_sets]
    return len(set(keys)) == len(keys)


def render_sanity(image_path: str, max_bytes: int = MAX_IMAGE_BYTES) -> bool:
    """True iff `image_path` exists, is under `max_bytes`, and isn't a
    blank (single flat color) image."""
    if not os.path.exists(image_path):
        return False
    if os.path.getsize(image_path) > max_bytes:
        return False
    grayscale = Image.open(image_path).convert("L")
    darkest, lightest = grayscale.getextrema()
    return darkest != lightest


def solvability_check(params: dict, expected_answer_points: list[Point]) -> bool:
    """Rebuild the fold_punch geometry purely from the stored `params` and confirm it
    reproduces the exact stored answer (every record must be independently re-derivable)."""
    return from_params(params).answer_points == expected_answer_points


def mirror_water_solvability_check(
    original_points: list[Point],
    axis: MirrorAxis,
    axis_offset: float,
    expected_answer_points: list[Point],
) -> bool:
    """The mirror_water analogue of `solvability_check`: rebuild
    geometry purely from a record's persisted `params` (via
    `reconstruct_geometry_from_points`, which works uniformly whether the
    figure was one of the 5 hand-designed `FIGURES` or a
    procedurally-generated one — every record stores its own
    `original_points`, not just a name) and confirm it reproduces the
    exact stored answer."""
    rebuilt = _mw_reconstruct_geometry_from_points(original_points, axis, axis_offset)
    actual = list(rebuilt.answer.exterior.coords)[:-1]
    return actual == expected_answer_points


def rotation_series_solvability_check(
    original_points: list[Point],
    step_degrees: int,
    direction: RotationDirection,
    sequence_length: int,
    expected_answer_points: list[Point],
) -> bool:
    """The rotation_series analogue of `mirror_water_solvability_check`
    (Phase R2): rebuild geometry purely from a record's persisted
    `original_points` (via `reconstruct_geometry_from_points`, which works
    uniformly for both hand-designed and procedural figures) and confirm
    it reproduces the exact stored answer."""
    rebuilt = _rs_reconstruct_geometry_from_points(original_points, step_degrees, direction, sequence_length)
    actual = list(rebuilt.answer.exterior.coords)[:-1]
    return actual == expected_answer_points
