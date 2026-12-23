"""Random fold/punch questions for a target difficulty level (1-5).

Level recipes follow the exam pattern (Easy / Moderate / Difficult):

| level | band      | stages (folds per panel) | asymmetrical folds | punches |
|-------|-----------|--------------------------|--------------------|---------|
| 1     | easy      | 1 + 1                    | 0                  | 2-3     |
| 2     | easy      | 1 + 1 + 1                | 0                  | 2-3     |
| 3     | moderate  | 1-2 + 1-2 (2-3 folds)    | 1                  | 2-3     |
| 4     | difficult | 2 + 1                    | 2-3                | 3-4     |
| 5     | difficult | 2 + 2                    | 2-4                | 3-4     |

Easy uses 2 punches only rarely. `geometry.difficulty_of` re-derives the level
from any params, so LLM-proposed questions are graded by the same rules.
"""
from __future__ import annotations

import numpy as np

from .geometry import (
    AXES,
    SIDES,
    FoldPunchGeometry,
    Fold,
    InvalidFoldError,
    Layer,
    PARAM_NDIGITS,
    apply_fold,
    build,
    crease_value,
    difficulty_of,
    holes_for,
    outline,
    punch_problem,
    spacing_problem,
    unit_square,
)

ASYMMETRIC_FRACTIONS = (0.25, 1 / 3, 2 / 3, 0.75)  # where an off-centre crease cuts the paper
MIN_FLAP_SHARE = 0.1  # a fold must move at least this share of the paper (visible in the diagram)
MIN_FOLDED_AREA = 0.04  # leave room to punch
EASY_TWO_PUNCH_PROBABILITY = 0.2


def _fold(axis: str, at: float, low_side: bool) -> Fold:
    return Fold(axis, round(at, PARAM_NDIGITS), SIDES[axis][0 if low_side else 1])


def candidate_folds(layers: list[Layer], symmetric: bool) -> list[Fold]:
    """Every valid fold of the requested kind on the current paper."""
    shape = outline(layers)
    values = {axis: [crease_value(axis, p) for p in shape.exterior.coords] for axis in AXES}
    found = []
    for axis in AXES:
        lo, hi = min(values[axis]), max(values[axis])
        if symmetric:
            options = [_fold(axis, (lo + hi) / 2, side) for side in (True, False)]
        else:  # off-centre: always fold the smaller side over
            options = [_fold(axis, lo + f * (hi - lo), f < 0.5) for f in ASYMMETRIC_FRACTIONS]
        for fold in options:
            try:
                after, is_symmetric = apply_fold(layers, fold)
            except InvalidFoldError:
                continue
            moved = shape.area - outline(after).area
            if is_symmetric == symmetric and moved >= MIN_FLAP_SHARE * shape.area and outline(after).area >= MIN_FOLDED_AREA:
                found.append(fold)
    return found


def _recipe(level: int, rng: np.random.Generator) -> tuple[list[int], int, int]:
    """(folds per stage, asymmetrical fold count, punch count) for a level."""
    if level in (1, 2):
        punches = 2 if rng.random() < EASY_TWO_PUNCH_PROBABILITY else 3
        return [1] * (level + 1), 0, punches
    if level == 3:
        return [[1, 1], [1, 2], [2, 1]][int(rng.integers(0, 3))], 1, int(rng.integers(2, 4))
    if level == 4:
        return [2, 1], int(rng.integers(2, 4)), int(rng.integers(3, 5))
    return [2, 2], int(rng.integers(2, 5)), int(rng.integers(3, 5))


def sample_punches(layers: list[Layer], count: int, rng: np.random.Generator, tries: int = 400):
    minx, miny, maxx, maxy = outline(layers).bounds
    points, holes = [], []
    for _ in range(tries):
        if len(points) == count:
            return points
        p = (round(float(rng.uniform(minx, maxx)), PARAM_NDIGITS), round(float(rng.uniform(miny, maxy)), PARAM_NDIGITS))
        if punch_problem(layers, p):
            continue
        new_holes = holes + holes_for(layers, p)
        if spacing_problem(sorted(set(new_holes))):
            continue
        points.append(p)
        holes = new_holes
    return None


def sample_question(level: int, rng: np.random.Generator, max_retries: int = 60) -> FoldPunchGeometry:
    """A random, valid question at exactly `level`."""
    for _ in range(max_retries):
        per_stage, n_asym, n_punches = _recipe(level, rng)
        n_folds = sum(per_stage)
        asym_at = set(rng.choice(n_folds, size=min(n_asym, n_folds), replace=False).tolist())
        layers = [Layer(unit_square(), np.eye(3))]
        folds = []
        for k in range(n_folds):
            options = candidate_folds(layers, symmetric=k not in asym_at)
            if not options:
                break
            fold = options[int(rng.integers(0, len(options)))]
            layers, _ = apply_fold(layers, fold)
            folds.append(fold)
        if len(folds) < n_folds:
            continue
        punches = sample_punches(layers, n_punches, rng)
        if punches is None:
            continue
        stages, i = [], 0
        for size in per_stage:
            stages.append(folds[i:i + size])
            i += size
        geometry = build(stages, punches)
        if difficulty_of(geometry) == level:
            return geometry
    raise RuntimeError(f"could not sample a level-{level} fold_punch question in {max_retries} tries")
