"""Difficulty tagging for mirror_water records.

Role in the pipeline: the mirror_water counterpart of
`engine/fold_punch/difficulty.py`. Derived from the mirror axis (a
diagonal reflection is harder to picture than a vertical/horizontal one),
the average subtlety of the distractor rules used, and
whether the figure is a hand-designed or procedurally-generated shape and
how far the mirror axis sits from the canvas center — not hand-labeled.
"""
from __future__ import annotations

from typing import Literal

from .geometry import MirrorAxis

# 0 = obvious tell, 1 = very subtle (looks nearly correct at a glance).
AXIS_SUBTLETY: dict[str, float] = {
    "vertical": 0.2,
    "horizontal": 0.2,
    "diagonal_main": 0.7,
    "diagonal_anti": 0.7,
}
RULE_SUBTLETY: dict[str, float] = {
    "identical_copy": 0.1,
    "rotated_180": 0.5,
    "wrong_axis": 0.6,
    "shifted_reflection": 0.8,
}
_DEFAULT_SUBTLETY = 0.5

# subtlety scores for the 4 rules in
# distractors.mirror_water.NEW_RULE_POOL_V2, folded into the same dict so
# compute_difficulty needs no changes for them -- old callers only ever
# pass the original 4 rule names (RULE_POOL is unchanged), so this
# addition is a no-op for them.
RULE_SUBTLETY.update(
    {
        "rotated_90": 0.3,  # a 90-degree turn is still a clearly obvious mismatch
        "scaled_reflection": 0.6,  # a ~12% size difference is a real but not obvious tell
        "glide_reflection": 0.85,  # still sits on the mirror line's own axis -- very subtle
        "partial_reflection": 0.9,  # same vertex count, only some positions wrong
    }
)


# These three weights were retuned (from 1.5/1.5/1.0) so difficulty
# actually spans the full 1-5 range once the richer
# rule pool (RULE_POOL_V2, up to 0.9 subtlety) and figure/axis bonuses
# below are in play -- the original weights, worked through by hand,
# cap out at raw=3.0 even at the most extreme axis+rule combination
# (diagonal axis, all-3-highest-subtlety rules), which is exactly the
# "difficulty only spans 2-3" ceiling observed in the first version.
AXIS_WEIGHT = 2.0
SUBTLETY_WEIGHT = 2.0
_BASE = 0.3
# a procedurally-generated figure (engine/mirror_water/figures.py)
# is genuinely harder to mentally reflect than one of the 5 clean
# hand-designed shapes -- irregular, no obvious symmetry to anchor on.
# Set high enough that difficulty=5 is actually reachable through a
# combination `scripts/generate_mirror_water_batch.py`'s real sampler can
# produce: diagonal axis + procedural figure + the 3 highest-subtlety
# rules reaches raw=4.6 (rounds to 5) -- diagonal axes never get an
# axis_offset (sample_axis_and_offset always passes 0.0 for them), so a
# diagonal+offset combination (which would also reach 5) is not something
# the real sampler ever draws, and doesn't count as the achievability bar.
PROCEDURAL_FIGURE_BONUS = 1.2
# an off-center mirror axis needs
# tracking distance from the line, not just direction -- scaled by how far
# off-center it is; 0 for every centered axis, so every earlier record
# scores identically to before. The max axis offset (0.15) times
# this weight contributes up to 0.6, on par with the procedural-figure
# bonus above -- worked through in the hand-computed test alongside the
# axis/rule extremes.
AXIS_OFFSET_WEIGHT = 4.0


def compute_difficulty(
    axis: MirrorAxis,
    distractor_rules: list[str],
    figure_source: Literal["hand_designed", "procedural"] = "hand_designed",
    axis_offset: float = 0.0,
) -> int:
    """Score a record's difficulty on a 1 (easiest) to 5 (hardest) scale.

    Combines mirror-axis subtlety (diagonal harder than vertical/
    horizontal), the average subtlety of the distractor rules actually
    used, and figure-source and axis-offset complexity
    into one raw score, then rounds and clamps into 1-5.

    Args:
        figure_source: "hand_designed" (the default, and every
            pre-existing caller's behavior) or "procedural" (figures from
            engine/mirror_water/figures.py) -- a flat bonus for the latter.
        axis_offset: how far the mirror line sits from the canvas center;
            0.0 (the default) is a centered axis, contributing no bonus.
    """
    axis_subtlety = AXIS_SUBTLETY.get(axis, _DEFAULT_SUBTLETY)
    rule_scores = [RULE_SUBTLETY.get(rule, _DEFAULT_SUBTLETY) for rule in distractor_rules]
    avg_rule_subtlety = sum(rule_scores) / len(rule_scores) if rule_scores else _DEFAULT_SUBTLETY

    raw = (
        _BASE
        + axis_subtlety * AXIS_WEIGHT
        + avg_rule_subtlety * SUBTLETY_WEIGHT
        + (PROCEDURAL_FIGURE_BONUS if figure_source == "procedural" else 0.0)
        + abs(axis_offset) * AXIS_OFFSET_WEIGHT
    )
    return int(min(5, max(1, round(raw))))
