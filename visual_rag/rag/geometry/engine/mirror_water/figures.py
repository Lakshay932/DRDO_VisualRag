"""Procedural figure generation for mirror_water.

`engine/mirror_water/geometry.py`'s 5 hand-designed `FIGURES` cap the whole
family at 5 figures x 4 axes = 20 unique question configurations -- smaller
than most single batches this project generates, so any batch beyond ~20
records is guaranteed duplicates without this module. `generate_random_figure`
replaces "hand-pick a new shape" with "draw one from a continuous space,"
the same role `sample_fold_punch_geometry_v2` played in blowing open
fold_punch's parameter space.

Construction technique: vertices are placed at monotonically increasing
angles around a fixed center (a "star-shaped polygon" by construction) --
this guarantees a simple (non-self-intersecting) polygon for free, with no
separate intersection check needed, as long as consecutive angle jitter
never reverses the ordering (enforced by bounding the jitter to a fraction
of the even angular spacing).
"""
from __future__ import annotations

import math

import numpy as np
from shapely.affinity import rotate, scale
from shapely.geometry import Polygon

from .geometry import FIGURE_IDS, FIGURES

# Same quadrant the 5 hand-designed FIGURES are confined to (geometry.py's
# module docstring) -- keeps every mirror axis's reflection landing in a
# different, non-overlapping quadrant.
_CENTER = (0.275, 0.275)
_MIN_RADIUS = 0.05
_MAX_RADIUS = 0.11  # 0.275 +/- 0.11 stays inside [0.15, 0.4] with margin
_ANGLE_JITTER_FRAC = 0.35  # < 0.5 keeps angles strictly increasing
MIN_VERTICES = 5
MAX_VERTICES = 8

MIN_AREA = 0.0015
MIN_EDGE_LENGTH = 0.02
# Minimum area difference (symmetric difference / figure area) between a
# figure and each of its own 7 non-trivial flips/rotations about its centroid.
# Below this, some reflection looks like a rotation or like the original, so
# distractors (rotated_90/180, identical_copy, reflected_instead...) collide
# with the answer. 0.15 keeps option pairs under ~0.86 aligned IoU, clear of
# the 0.90 "looks alike" line in evaluate/option_similarity.py.
MIN_ASYMMETRY = 0.15

MAX_RETRIES = 30


def _draw_candidate(rng: np.random.Generator, num_vertices: int) -> Polygon:
    """Build one star-shaped candidate polygon: `num_vertices` points at
    monotonically increasing angles (evenly spaced + bounded jitter) and
    randomized radii around `_CENTER`."""
    base_step = 2 * math.pi / num_vertices
    points = []
    for i in range(num_vertices):
        jitter = rng.uniform(-_ANGLE_JITTER_FRAC, _ANGLE_JITTER_FRAC) * base_step
        angle = i * base_step + jitter
        radius = rng.uniform(_MIN_RADIUS, _MAX_RADIUS)
        points.append((_CENTER[0] + radius * math.cos(angle), _CENTER[1] + radius * math.sin(angle)))
    return Polygon(points)


def _min_edge_length(polygon: Polygon) -> float:
    coords = list(polygon.exterior.coords)
    return min(
        math.hypot(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1])
        for i in range(len(coords) - 1)
    )


SELF_SYMMETRIES = {
    "a flip about its vertical axis": lambda p, c: scale(p, -1, 1, origin=c),
    "a flip about its horizontal axis": lambda p, c: scale(p, 1, -1, origin=c),
    "a flip about a diagonal": lambda p, c: rotate(scale(p, -1, 1, origin=c), 90, origin=c),
    "a flip about the other diagonal": lambda p, c: rotate(scale(p, -1, 1, origin=c), -90, origin=c),
    "its own 90 degree rotation": lambda p, c: rotate(p, 90, origin=c),
    "its own 180 degree rotation": lambda p, c: rotate(p, 180, origin=c),
    "its own 270 degree rotation": lambda p, c: rotate(p, 270, origin=c),
}


def symmetry_scores(polygon: Polygon) -> dict[str, float]:
    """Area difference (symmetric difference / area) to each flip/rotation of itself about its centroid."""
    c = polygon.centroid
    return {name: polygon.symmetric_difference(op(polygon, c)).area / polygon.area for name, op in SELF_SYMMETRIES.items()}


def _is_too_symmetric(polygon: Polygon, min_asymmetry: float = MIN_ASYMMETRY) -> bool:
    """True if `polygon` (nearly) matches any flip or rotation of itself about
    its own centroid. Translation-invariant on purpose: the old check
    reflected across the fixed panel axes, which moves a figure sitting at
    ~(0.275, 0.275) far away, so it almost never fired (and missed that
    hook/flag/arrow are exactly symmetric)."""
    return min(symmetry_scores(polygon).values()) < min_asymmetry


def generate_random_figure(
    rng: np.random.Generator,
    num_vertices_range: tuple[int, int] = (MIN_VERTICES, MAX_VERTICES),
    max_retries: int = MAX_RETRIES,
) -> Polygon:
    """Draw a random, valid, sufficiently-asymmetric polygon confined to
    the same quadrant the hand-designed `FIGURES` use.

    Retries (same rejection-sampling pattern `sample_fold_punch_geometry`
    uses) until a candidate passes: simple polygon (guaranteed by
    construction), minimum area, minimum edge length, and no near-symmetry
    under any flip/rotation about its own centroid.

    Raises:
        RuntimeError: if no valid candidate is found within `max_retries`.
    """
    low, high = num_vertices_range
    for _ in range(max_retries):
        num_vertices = int(rng.integers(low, high + 1))
        candidate = _draw_candidate(rng, num_vertices)
        if not candidate.is_valid:
            continue
        if candidate.area < MIN_AREA:
            continue
        if _min_edge_length(candidate) < MIN_EDGE_LENGTH:
            continue
        if _is_too_symmetric(candidate):
            continue
        return candidate
    raise RuntimeError(f"Failed to generate a valid random figure after {max_retries} retries")


# Hand-designed figures that are actually asymmetric (hook, flag and arrow are
# exactly symmetric, so they stay in FIGURES only to reconstruct old records).
USABLE_FIGURE_IDS: tuple[str, ...] = tuple(f for f in FIGURE_IDS if not _is_too_symmetric(Polygon(FIGURES[f])))
