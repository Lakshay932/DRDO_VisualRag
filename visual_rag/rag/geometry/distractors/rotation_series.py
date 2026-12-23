"""Distractor generator for rotation_series: exactly 3
wrong options, each breaking one specific, tagged rule — same "every
wrong answer is wrong for a named, explainable reason" principle
`distractors/fold_punch.py` and `distractors/mirror_water.py` established.

Rule pool:
- wrong_direction: continue the sequence rotating the *opposite* way
  (cw instead of ccw or vice versa) — the classic real mistake of
  confusing rotation direction.
- wrong_step_size: continue in the correct direction, but with a
  different step angle than the one the shown panels actually establish.
- reflected_instead: reflect the last shown panel instead of rotating it
  further — confusing rotation with reflection, the rotation-series
  counterpart of mirror_water's `rotated_180` rule (which confuses the
  opposite way: rotation instead of reflection).
- stale_repeat: show the last panel again, completely unrotated —
  "forgot to continue the pattern."
- skipped_a_step: correct direction and step size, but two steps ahead
  instead of one — "miscounted," a subtler mistake than the other four
  since the rotation amount is still a plausible multiple of the step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import Polygon

from engine.rotation_series.geometry import ROTATION_STEPS, RotationDirection, rotate_by_steps

RULE_POOL = ["wrong_direction", "wrong_step_size", "reflected_instead", "stale_repeat", "skipped_a_step"]

_ROUND_NDIGITS = 6


@dataclass
class RotationSeriesDistractor:
    """One generated wrong option: its polygon and the rule that broke it."""

    shape: Polygon
    rule: str


def _signature(shape: Polygon, ndigits: int = _ROUND_NDIGITS) -> tuple:
    """Canonical, order-independent vertex signature for equality checks
    -- same convention as `distractors.mirror_water._signature`."""
    return tuple(sorted((round(x, ndigits), round(y, ndigits)) for x, y in shape.exterior.coords[:-1]))


def _wrong_direction(
    original: Polygon, step_degrees: int, direction: RotationDirection, sequence_length: int
) -> Polygon:
    """Continue the sequence rotating the opposite way."""
    opposite: RotationDirection = "ccw" if direction == "cw" else "cw"
    return rotate_by_steps(original, step_degrees, opposite, sequence_length + 1)


def _wrong_step_size(
    original: Polygon, step_degrees: int, direction: RotationDirection, sequence_length: int, rng: np.random.Generator
) -> Polygon:
    """Continue in the correct direction, but with a different step angle
    than the one the shown panels actually establish."""
    other_steps = [s for s in ROTATION_STEPS if s != step_degrees]
    wrong_step = other_steps[int(rng.integers(0, len(other_steps)))]
    return rotate_by_steps(original, wrong_step, direction, sequence_length + 1)


def _reflected_instead(last_panel: Polygon) -> Polygon:
    """Reflect the last shown panel across a vertical line through its
    own centroid, instead of rotating it further."""
    cx = last_panel.centroid.x
    return Polygon([(2 * cx - x, y) for x, y in last_panel.exterior.coords])


def _stale_repeat(last_panel: Polygon) -> Polygon:
    """The last shown panel again, completely unrotated."""
    return Polygon(last_panel.exterior.coords)


def _skipped_a_step(
    original: Polygon, step_degrees: int, direction: RotationDirection, sequence_length: int
) -> Polygon:
    """Correct direction and step size, but two steps ahead instead of
    one -- "miscounted the steps"."""
    return rotate_by_steps(original, step_degrees, direction, sequence_length + 2)


def _apply_rule(
    rule: str,
    original: Polygon,
    panels: list[Polygon],
    step_degrees: int,
    direction: RotationDirection,
    sequence_length: int,
    rng: np.random.Generator,
) -> Polygon | None:
    if rule == "wrong_direction":
        return _wrong_direction(original, step_degrees, direction, sequence_length)
    if rule == "wrong_step_size":
        return _wrong_step_size(original, step_degrees, direction, sequence_length, rng)
    if rule == "reflected_instead":
        return _reflected_instead(panels[-1])
    if rule == "stale_repeat":
        return _stale_repeat(panels[-1])
    if rule == "skipped_a_step":
        return _skipped_a_step(original, step_degrees, direction, sequence_length)
    raise ValueError(f"Unknown distractor rule: {rule}")


def generate_distractors(
    original: Polygon,
    panels: list[Polygon],
    answer: Polygon,
    step_degrees: int,
    direction: RotationDirection,
    sequence_length: int,
    rng: np.random.Generator,
    count: int = 3,
    max_attempts_per_rule: int = 5,
    rule_pool: list[str] = RULE_POOL,
) -> list[RotationSeriesDistractor]:
    """Generate `count` distinct, tagged wrong options for one record.

    Same shuffle-the-pool-and-retry-on-collision structure as
    `distractors.mirror_water.generate_distractors`, but cycles the pool
    up to `count` times rather than taking one shape per rule: certain
    `(step_degrees, direction, sequence_length)` combinations make two or
    more deterministic rules collapse onto the exact same rotation angle
    by pure arithmetic (e.g. `step_degrees=120` makes `skipped_a_step`
    coincide with `stale_repeat`, since 3 steps of 120 is a full circle) —
    figure-independent, so no retry of a *deterministic* rule ever escapes
    it. `wrong_step_size` is the only rule with real entropy (up to
    `len(ROTATION_STEPS) - 1` distinct wrong angles), so revisiting the
    pool lets it supply more than one distractor when the deterministic
    rules run short — found by generating a real 500-record batch, not
    assumed upfront (`step_degrees=120, sequence_length=3` was the first
    combination to hit it).

    Raises:
        RuntimeError: if fewer than `count` distinct distractors could be
            produced after cycling the whole rule pool `count` times.
    """
    seen = {_signature(answer)}
    results: list[RotationSeriesDistractor] = []

    for _ in range(count):
        if len(results) >= count:
            break
        pool = list(rule_pool)
        rng.shuffle(pool)
        for rule in pool:
            if len(results) >= count:
                break
            for _ in range(max_attempts_per_rule):
                candidate = _apply_rule(rule, original, panels, step_degrees, direction, sequence_length, rng)
                if candidate is None:
                    break
                key = _signature(candidate)
                if key in seen:
                    continue
                seen.add(key)
                results.append(RotationSeriesDistractor(shape=candidate, rule=rule))
                break

    if len(results) < count:
        raise RuntimeError(f"Could only generate {len(results)}/{count} distinct rotation_series distractors")
    return results[:count]
