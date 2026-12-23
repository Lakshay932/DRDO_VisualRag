"""Wrong options for fold_punch, each modelling a real student mistake.

- missing_hole: one hole of the true pattern left out.
- extra_hole: one extra hole, mirrored from a real one.
- forgot_one_fold: unfolded as if one of the folds had never been made.
- unfolded_as_symmetric: every hole mirrored across every crease, as if each fold
  covered the whole paper -- the classic mistake on an off-centre / corner fold
  (only possible when the question has an asymmetrical fold).
- mirrored_pattern: the whole true pattern flipped left-right or top-bottom.
- rotated_90: the whole true pattern turned a quarter turn.
- one_hole_misplaced: one hole moved to its mirror position.

Every option must still be a clean drawing (holes on the sheet, not touching
each other) and differ from the answer and from the other options.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from engine.fold_punch.geometry import (
    HOLE_MARGIN,
    FoldPunchGeometry,
    InvalidFoldError,
    Point,
    fold_stages,
    holes_for,
    reflect_point,
    spacing_problem,
)

RULE_POOL = [
    "missing_hole",
    "extra_hole",
    "forgot_one_fold",
    "unfolded_as_symmetric",
    "mirrored_pattern",
    "rotated_90",
    "one_hole_misplaced",
]

_SHEET_FLIPS = (lambda x, y: (1 - x, y), lambda x, y: (x, 1 - y), lambda x, y: (y, x), lambda x, y: (1 - y, 1 - x))


@dataclass
class Distractor:
    points: list[Point]
    rule: str


def _key(points: list[Point]) -> frozenset:
    return frozenset((round(x, 6), round(y, 6)) for x, y in points)


def _clean(points: list[Point]) -> list[Point] | None:
    points = sorted({(round(x, 6), round(y, 6)) for x, y in points})
    if not points or spacing_problem(points):
        return None
    if any(not (HOLE_MARGIN - 1e-9 <= c <= 1 - HOLE_MARGIN + 1e-9) for p in points for c in p):
        return None
    return points


def _missing_hole(g: FoldPunchGeometry, rng):
    holes = g.answer_points
    if len(holes) < 2:
        return None
    drop = int(rng.integers(0, len(holes)))
    return [p for i, p in enumerate(holes) if i != drop]


def _extra_hole(g: FoldPunchGeometry, rng):
    base = g.answer_points[int(rng.integers(0, len(g.answer_points)))]
    flip = _SHEET_FLIPS[int(rng.integers(0, len(_SHEET_FLIPS)))]
    return g.answer_points + [flip(*base)]


def _forgot_one_fold(g: FoldPunchGeometry, rng):
    if len(g.folds) < 2:
        return None
    skip = int(rng.integers(0, len(g.folds)))
    try:
        snapshots, _ = fold_stages([[f for i, f in enumerate(g.folds) if i != skip]])
    except InvalidFoldError:
        return None
    return [h for p in g.punch_points for h in holes_for(snapshots[-1], p)]


def _unfolded_as_symmetric(g: FoldPunchGeometry, rng):
    if all(g.symmetric):
        return None
    holes = list(g.punch_points)
    for fold in reversed(g.folds):
        holes += [reflect_point(p, fold.line()) for p in holes]
    on_sheet = [p for p in holes if all(HOLE_MARGIN <= c <= 1 - HOLE_MARGIN for c in p)]
    return on_sheet  # mirrors that land off the sheet are simply not drawn


def _mirrored_pattern(g: FoldPunchGeometry, rng):
    flip = _SHEET_FLIPS[int(rng.integers(0, 2))]
    return [flip(*p) for p in g.answer_points]


def _rotated_90(g: FoldPunchGeometry, rng):
    return [(1 - y, x) for x, y in g.answer_points]


def _one_hole_misplaced(g: FoldPunchGeometry, rng):
    i = int(rng.integers(0, len(g.answer_points)))
    flip = _SHEET_FLIPS[int(rng.integers(0, len(_SHEET_FLIPS)))]
    return [flip(*p) if j == i else p for j, p in enumerate(g.answer_points)]


_RULES = {
    "missing_hole": _missing_hole,
    "extra_hole": _extra_hole,
    "forgot_one_fold": _forgot_one_fold,
    "unfolded_as_symmetric": _unfolded_as_symmetric,
    "mirrored_pattern": _mirrored_pattern,
    "rotated_90": _rotated_90,
    "one_hole_misplaced": _one_hole_misplaced,
}


def generate_distractors(g: FoldPunchGeometry, rng: np.random.Generator, count: int = 3,
                         attempts_per_rule: int = 6) -> list[Distractor]:
    """`count` distinct wrong options, each from a different rule.

    Raises RuntimeError if the rules can't produce enough clean, distinct options."""
    seen = {_key(g.answer_points)}
    pool = list(RULE_POOL)
    rng.shuffle(pool)
    results = []
    for rule in pool:
        if len(results) == count:
            break
        for _ in range(attempts_per_rule):
            raw = _RULES[rule](g, rng)
            points = _clean(raw) if raw is not None else None
            if points is None:
                if raw is None:
                    break
                continue
            if _key(points) in seen:
                continue
            seen.add(_key(points))
            results.append(Distractor(points, rule))
            break
    if len(results) < count:
        raise RuntimeError(f"only {len(results)}/{count} distinct distractors for this question")
    return results
