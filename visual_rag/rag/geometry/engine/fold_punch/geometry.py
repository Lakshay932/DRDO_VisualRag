"""Deterministic fold/punch geometry engine (correctness by construction).

The paper is a stack of *layers*. Each layer is a polygon in the current
(folded) frame plus the affine map that takes a point in that frame back to
where it sits on the original, unfolded unit square. A fold along a line moves
every layer piece on the folding side across the line (reflecting its polygon
and composing its map with the reflection); everything else stays put.

This handles both fold styles of the exam pattern:
- symmetrical folds (the crease is a symmetry line of the current paper, so the
  flap covers the other side exactly), and
- asymmetrical folds (an off-centre crease or a corner fold: the flap is smaller
  than the part it lands on, so only part of the paper is doubled).

A fold is valid only if the flap lands entirely on the paper (it may not stick
out past the edge). Punching a point makes one hole per layer under it, mapped
back to the unfolded sheet -- exactly what happens physically.

The reflection primitives at the top are shared with mirror_water.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import shapely
from shapely.geometry import Point as ShapelyPoint
from shapely.geometry import Polygon
from shapely.ops import unary_union

Point = tuple[float, float]
Line = tuple[Point, Point]

_EXTENSION_MARGIN = 10.0
_AREA_TOL = 1e-7
_GRID = 1e-9  # snap folded polygons to this grid; avoids GEOS topology errors from float noise
_ROUND_NDIGITS = 6
PARAM_NDIGITS = 4  # fold positions and punch points are stored (and used) at this precision


class InvalidFoldError(ValueError):
    """The requested fold can't be made on the current paper."""


def unit_square() -> Polygon:
    """The starting paper: a unit square with corners at (0,0)-(1,1)."""
    return Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])


def reflect_point(point: Point, line: Line) -> Point:
    """Reflect a point across the infinite line through `line`'s two points."""
    p = np.array(point, dtype=float)
    a = np.array(line[0], dtype=float)
    d = np.array(line[1], dtype=float) - a
    d = d / np.linalg.norm(d)
    r = 2 * (a + np.dot(p - a, d) * d) - p
    return (float(r[0]), float(r[1]))


def reflect_polygon(polygon: Polygon, line: Line) -> Polygon:
    """Reflect every exterior vertex of `polygon` across `line`."""
    return Polygon([reflect_point(pt, line) for pt in polygon.exterior.coords])


def bbox_diagonal_line(polygon: Polygon, variant: Literal["main", "anti"]) -> Line:
    """One of the polygon's bbox diagonals ("main": bottom-left to top-right,
    "anti": top-left to bottom-right), extended well past the corners."""
    minx, miny, maxx, maxy = polygon.bounds
    a, b = ((minx, miny), (maxx, maxy)) if variant == "main" else ((minx, maxy), (maxx, miny))
    d = np.array(b, dtype=float) - np.array(a, dtype=float)
    d = d / np.linalg.norm(d)
    return (tuple(np.array(a) - d * _EXTENSION_MARGIN), tuple(np.array(b) + d * _EXTENSION_MARGIN))


# ---- folds ----

AXES: tuple[str, ...] = ("vertical", "horizontal", "diagonal_main", "diagonal_anti")
# Crease line per axis, as f(x, y) = at:  vertical x = at, horizontal y = at,
# diagonal_main (parallel to bottom-left -> top-right) y - x = at,
# diagonal_anti (parallel to top-left -> bottom-right) x + y = at.
# SIDES[axis] = (side where f < at, side where f > at).
SIDES: dict[str, tuple[str, str]] = {
    "vertical": ("left", "right"),
    "horizontal": ("bottom", "top"),
    "diagonal_main": ("bottom_right", "top_left"),
    "diagonal_anti": ("bottom_left", "top_right"),
}
_GRADIENT = {"vertical": (1.0, 0.0), "horizontal": (0.0, 1.0), "diagonal_main": (-1.0, 1.0), "diagonal_anti": (1.0, 1.0)}


def crease_value(axis: str, p: Point) -> float:
    """f(p) for the axis's crease family (see SIDES)."""
    gx, gy = _GRADIENT[axis]
    return gx * p[0] + gy * p[1]


@dataclass(frozen=True)
class Fold:
    """Fold the `fold_from` side of the crease `axis` = `at` over onto the other side."""

    axis: str
    at: float
    fold_from: str

    def line(self) -> Line:
        gx, gy = _GRADIENT[self.axis]
        n2 = gx * gx + gy * gy
        p0 = np.array([gx, gy]) * self.at / n2  # closest point of the line to the origin
        d = np.array([-gy, gx]) / np.sqrt(n2)
        return (tuple(p0 - d * _EXTENSION_MARGIN), tuple(p0 + d * _EXTENSION_MARGIN))

    def flap_halfplane(self) -> Polygon:
        """A huge polygon covering the `fold_from` side of the crease."""
        (ax, ay), (bx, by) = self.line()
        gx, gy = _GRADIENT[self.axis]
        sign = 1.0 if self.fold_from == SIDES[self.axis][1] else -1.0
        n = np.array([gx, gy]) / np.hypot(gx, gy) * sign * 2 * _EXTENSION_MARGIN
        return Polygon([(ax, ay), (bx, by), (bx + n[0], by + n[1]), (ax + n[0], ay + n[1])])

    def to_dict(self) -> dict:
        return {"axis": self.axis, "at": self.at, "fold_from": self.fold_from}


def _reflection_matrix(line: Line) -> np.ndarray:
    a = np.array(line[0], dtype=float)
    d = np.array(line[1], dtype=float) - a
    d = d / np.linalg.norm(d)
    m = 2 * np.outer(d, d) - np.eye(2)
    t = a - m @ a
    return np.array([[m[0, 0], m[0, 1], t[0]], [m[1, 0], m[1, 1], t[1]], [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Layer:
    polygon: Polygon  # in the current folded frame
    to_sheet: np.ndarray  # 3x3 affine: current frame -> original sheet

    def sheet_point(self, p: Point) -> Point:
        x, y, _ = self.to_sheet @ np.array([p[0], p[1], 1.0])
        return (float(x), float(y))


def _snap(geom):
    return shapely.set_precision(geom, _GRID)


def _pieces(geom) -> list[Polygon]:
    geom = _snap(geom)
    parts = geom.geoms if hasattr(geom, "geoms") else [geom]
    return [g for g in parts if isinstance(g, Polygon) and g.area > _AREA_TOL]


def outline(layers: list[Layer]) -> Polygon:
    return _snap(unary_union([layer.polygon for layer in layers]))


def apply_fold(layers: list[Layer], fold: Fold) -> tuple[list[Layer], bool]:
    """Fold the paper; returns (new layers, whether the fold was symmetrical).

    Raises InvalidFoldError if the crease misses the paper or the flap would
    stick out past the edge of the part it folds onto."""
    if fold.axis not in SIDES:
        raise InvalidFoldError(f"axis must be one of {list(AXES)}, got {fold.axis!r}")
    if fold.fold_from not in SIDES[fold.axis]:
        raise InvalidFoldError(f"fold_from for a {fold.axis} fold must be one of {list(SIDES[fold.axis])}")
    shape = outline(layers)
    half = fold.flap_halfplane()
    flap, rest = shape.intersection(half), shape.difference(half)
    if flap.area < 1e-4 or rest.area < 1e-4:
        raise InvalidFoldError(f"the {fold.axis} crease at {fold.at} does not cut across the current paper")
    line = fold.line()
    landed = _snap(unary_union([reflect_polygon(p, line) for p in _pieces(flap)]))
    if landed.difference(rest).area > 1e-6:
        raise InvalidFoldError(
            f"folding the {fold.fold_from} part over the {fold.axis} crease at {fold.at} sticks out past the paper "
            f"(the flap is bigger than the part it folds onto) - fold the smaller side")
    symmetric = landed.symmetric_difference(rest).area < 1e-6
    r = _reflection_matrix(line)
    stay, moved = [], []
    for layer in layers:
        stay += [Layer(p, layer.to_sheet) for p in _pieces(layer.polygon.difference(half))]
        moved += [Layer(q, layer.to_sheet @ r) for p in _pieces(layer.polygon.intersection(half))
                  for q in _pieces(reflect_polygon(p, line))]
    return stay + moved, symmetric


# ---- punching ----

HOLE_MARGIN = 0.06  # punch centre to any paper edge / crease / flap edge
HOLE_SEPARATION = 0.09  # between any two holes on the unfolded sheet
MAX_HOLES = 16


def _round_point(p: Point) -> Point:
    return (round(p[0], _ROUND_NDIGITS), round(p[1], _ROUND_NDIGITS))


def punch_problem(layers: list[Layer], p: Point) -> str | None:
    """Why a punch at `p` (current frame) is not clean, or None if it is."""
    pt = ShapelyPoint(p)
    if not outline(layers).contains(pt):
        return "is not on the folded paper"
    edge = min(layer.polygon.exterior.distance(pt) for layer in layers)
    if edge < HOLE_MARGIN:
        return f"is only {edge:.3f} from a paper edge, crease or flap edge (need >= {HOLE_MARGIN})"
    return None


def holes_for(layers: list[Layer], p: Point) -> list[Point]:
    """One hole per layer under `p`, mapped back to the unfolded sheet."""
    pt = ShapelyPoint(p)
    return [_round_point(layer.sheet_point(p)) for layer in layers if layer.polygon.contains(pt)]


def spacing_problem(holes: list[Point]) -> str | None:
    if len(holes) > MAX_HOLES:
        return f"gives {len(holes)} holes when unfolded (max {MAX_HOLES})"
    for i in range(len(holes)):
        for j in range(i + 1, len(holes)):
            if np.hypot(holes[i][0] - holes[j][0], holes[i][1] - holes[j][1]) < HOLE_SEPARATION:
                return f"unfolds to holes {list(holes[i])} and {list(holes[j])} closer than {HOLE_SEPARATION}"
    return None


# ---- full question ----


@dataclass
class FoldPunchGeometry:
    stages: list[list[Fold]]
    snapshots: list[list[Layer]]  # snapshots[k] = layers after the first k folds (0 = flat sheet)
    symmetric: list[bool]  # per fold, in order
    punch_points: list[Point]  # in the final folded frame
    answer_points: list[Point]  # holes on the unfolded sheet, sorted

    @property
    def folds(self) -> list[Fold]:
        return [f for stage in self.stages for f in stage]

    @property
    def final_layers(self) -> list[Layer]:
        return self.snapshots[-1]


def fold_stages(stages: list[list[Fold]]) -> tuple[list[list[Layer]], list[bool]]:
    layers = [Layer(unit_square(), np.eye(3))]
    snapshots, symmetric = [layers], []
    for k, fold in enumerate(f for stage in stages for f in stage):
        try:
            layers, sym = apply_fold(layers, fold)
        except InvalidFoldError as exc:
            raise InvalidFoldError(f"fold {k + 1}: {exc}") from None
        snapshots.append(layers)
        symmetric.append(sym)
    return snapshots, symmetric


def build(stages: list[list[Fold]], punch_points: list[Point]) -> FoldPunchGeometry:
    """Fold, punch and unfold. Raises InvalidFoldError / ValueError with a
    human-readable reason (fed back to the LLM by rag/generate.py)."""
    stages = [[Fold(f.axis, round(f.at, PARAM_NDIGITS), f.fold_from) for f in stage] for stage in stages]
    punch_points = [(round(p[0], PARAM_NDIGITS), round(p[1], PARAM_NDIGITS)) for p in punch_points]
    snapshots, symmetric = fold_stages(stages)
    final = snapshots[-1]
    holes: list[Point] = []
    for p in punch_points:
        problem = punch_problem(final, p)
        if problem:
            raise ValueError(f"punch {list(p)} {problem}")
        holes += holes_for(final, p)
    holes = sorted(set(holes))
    problem = spacing_problem(holes)
    if problem:
        raise ValueError(f"the punches {problem}")
    return FoldPunchGeometry(stages, snapshots, symmetric, punch_points, holes)


def stages_from_params(params: dict) -> list[list[Fold]]:
    return [[Fold(f["axis"], float(f["at"]), f["fold_from"]) for f in stage] for stage in params["stages"]]


def from_params(params: dict) -> FoldPunchGeometry:
    """Rebuild a record's exact geometry from its stored params (no randomness)."""
    return build(stages_from_params(params), [tuple(p) for p in params["punch_points"]])


# ---- difficulty (the Easy / Moderate / Difficult pattern, on the 1-5 scale) ----

LEVEL_BAND = {1: "easy", 2: "easy", 3: "moderate", 4: "difficult", 5: "difficult"}


def difficulty_of(geometry: FoldPunchGeometry) -> int:
    """Easy (1-2): all folds symmetrical (1 = 2 folds, 2 = 3 folds).
    Moderate (3): at least one asymmetrical fold.
    Difficult (4-5): 3+ folds with at least two asymmetrical (5 = 4+ folds)."""
    n, asym = len(geometry.symmetric), geometry.symmetric.count(False)
    if asym >= 2 and n >= 4:
        return 5
    if asym >= 2 and n >= 3:
        return 4
    if asym >= 1:
        return 3
    return 1 if n <= 2 else 2


def describe_params(geometry: FoldPunchGeometry) -> dict:
    """The params a record stores: the recipe plus derived, human-readable counts."""
    return {
        "level": LEVEL_BAND[difficulty_of(geometry)],
        "fold_count": len(geometry.folds),
        "stage_count": len(geometry.stages),
        "asymmetric_folds": geometry.symmetric.count(False),
        "punch_count": len(geometry.punch_points),
        "hole_count": len(geometry.answer_points),
        "stages": [[f.to_dict() for f in stage] for stage in geometry.stages],
        "punch_points": [list(p) for p in geometry.punch_points],
    }
