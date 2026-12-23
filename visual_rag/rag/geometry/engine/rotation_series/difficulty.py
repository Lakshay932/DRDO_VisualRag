"""Difficulty tagging for rotation_series records.

Role in the pipeline: the rotation_series counterpart of
`engine/mirror_water/difficulty.py`. Derived from the rotation step size
(a smaller angle is harder to perceive per frame than a large one), the
sequence length (more panels to track is harder), the average subtlety of
the distractor rules used, and whether the figure is hand-designed or
procedurally generated -- not hand-labeled.
"""
from __future__ import annotations

from typing import Literal

from .geometry import RotationDirection

# 0 = obvious tell, 1 = very subtle. Smaller rotation steps are harder to
# perceive frame-to-frame than large, obvious ones.
STEP_SUBTLETY: dict[int, float] = {
    30: 0.8,
    45: 0.6,
    60: 0.4,
    90: 0.2,
    120: 0.1,
}
_DEFAULT_STEP_SUBTLETY = 0.5

RULE_SUBTLETY: dict[str, float] = {
    "stale_repeat": 0.1,  # unrotated -- the most obvious possible tell
    "wrong_direction": 0.5,
    "reflected_instead": 0.5,
    "wrong_step_size": 0.6,
    "skipped_a_step": 0.9,  # still the right direction/step, just miscounted
}
_DEFAULT_RULE_SUBTLETY = 0.5


_BASE = 0.3
STEP_WEIGHT = 2.0
SUBTLETY_WEIGHT = 2.0
# A 4-panel sequence needs tracking one more rotation than a 3-panel one.
SEQUENCE_LENGTH_4_BONUS = 0.6
# A procedurally-generated figure (engine/mirror_water/figures.py, reused
# here) is genuinely harder to mentally rotate than one of the 5 clean
# hand-designed shapes -- same reasoning mirror_water's difficulty v2 uses.
PROCEDURAL_FIGURE_BONUS = 0.8


def compute_difficulty(
    step_degrees: int,
    sequence_length: int,
    direction: RotationDirection,
    distractor_rules: list[str],
    figure_source: Literal["hand_designed", "procedural"] = "hand_designed",
) -> int:
    """Score a record's difficulty on a 1 (easiest) to 5 (hardest) scale.

    Args:
        direction: not currently a difficulty factor on its own (cw and
            ccw are equally hard to track) -- accepted for API symmetry
            with the rest of the record's params and in case a future
            pass finds a real asymmetry (e.g. reading-direction bias).
        figure_source: "hand_designed" (the default) or "procedural" --
            a flat bonus for the latter, same convention
            `engine.mirror_water.difficulty.compute_difficulty` uses.
    """
    del direction  # not currently a difficulty factor -- see docstring
    step_subtlety = STEP_SUBTLETY.get(step_degrees, _DEFAULT_STEP_SUBTLETY)
    rule_scores = [RULE_SUBTLETY.get(rule, _DEFAULT_RULE_SUBTLETY) for rule in distractor_rules]
    avg_rule_subtlety = sum(rule_scores) / len(rule_scores) if rule_scores else _DEFAULT_RULE_SUBTLETY

    raw = (
        _BASE
        + step_subtlety * STEP_WEIGHT
        + avg_rule_subtlety * SUBTLETY_WEIGHT
        + (SEQUENCE_LENGTH_4_BONUS if sequence_length >= 4 else 0.0)
        + (PROCEDURAL_FIGURE_BONUS if figure_source == "procedural" else 0.0)
    )
    return int(min(5, max(1, round(raw))))
