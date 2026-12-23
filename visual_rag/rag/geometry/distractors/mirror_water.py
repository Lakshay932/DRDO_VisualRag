"""Distractor generator for mirror_water: exactly 3 wrong
options, each breaking one specific, tagged rule — same "every wrong
answer is wrong for a named, explainable reason" principle
`distractors/fold_punch.py` established.

Rule pool:
- rotated_180: rotate the original 180 degrees about its own centroid
  instead of reflecting it — the classic real mistake of confusing
  rotation with reflection.
- wrong_axis: reflect across a different mirror axis than the one shown.
- identical_copy: show the original figure unreflected ("forgot to
  mirror at all").
- shifted_reflection: the correctly reflected figure, shifted by a small
  offset (systematic mis-placement), same spirit as fold_punch's
  shifted_hole.

The "distractor pool v2" adds 4 more rules in
`NEW_RULE_POOL_V2` / `RULE_POOL_V2 = RULE_POOL + NEW_RULE_POOL_V2` — same
"keep the original pool untouched, opt into the bigger one explicitly"
pattern `distractors/fold_punch.py`'s `RULE_POOL_V2` established:
- rotated_90: rotate 90 degrees instead of reflecting — a distinct
  mistake from rotated_180, not just a smaller version of it.
- scaled_reflection: the correct reflection, scaled slightly smaller about
  its own centroid — "got the size wrong," a mistake category fold_punch's
  point-hole pool has no analogue for (holes don't have a size).
- glide_reflection: the correct reflection, shifted *along* the mirror
  line's own direction (not perpendicular, unlike `shifted_reflection`) —
  the textbook "confused a glide reflection with a pure reflection"
  mistake, subtler than a perpendicular shift since the figure still sits
  exactly on the mirror line's offset axis.
- partial_reflection: only some of the figure's vertices are reflected,
  the rest stay at their original position — same "half-flipped" subtlety
  fold_punch's `single_hole_wrong_side` targets, adapted to a polygon
  (retries with a different vertex subset if a candidate comes out
  self-intersecting).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.affinity import rotate, scale, translate
from shapely.geometry import Polygon

from engine.mirror_water.geometry import MIRROR_AXES, MirrorAxis, mirror_line_for_axis
from engine.fold_punch.geometry import reflect_polygon
from evaluate.dedup import PHASH_DUPLICATE_THRESHOLD, hamming_distance, perceptual_hash
from render.mirror_water import render_option_image

RULE_POOL = ["rotated_180", "wrong_axis", "identical_copy", "shifted_reflection"]

# 4 more rules, kept in a separate pool so RULE_POOL (and
# every existing caller relying on its default) is untouched -- see the
# module docstring for what each rule simulates.
NEW_RULE_POOL_V2 = ["rotated_90", "scaled_reflection", "glide_reflection", "partial_reflection"]
# shifted_reflection / glide_reflection draw the *correct* reflection, only
# moved ~10px: same shape and orientation as the answer, so students see two
# right answers (measured: 73-77% of them match the answer at >=0.95 aligned
# IoU). Kept as functions for old records; never sampled for new questions.
TRANSLATION_ONLY_RULES = ("shifted_reflection", "glide_reflection")
RULE_POOL_V2 = [r for r in RULE_POOL + NEW_RULE_POOL_V2 if r not in TRANSLATION_ONLY_RULES]

_SHIFT_MAGNITUDE = 0.05
# Retuned from 0.88 (found by a real user report: two rendered options
# "looked exactly the same"). Measured directly, not guessed: at 0.88 the
# scaled reflection's rendered perceptual hash sat a median distance of
# 8.5 from the real answer's (21% of draws landed within
# PHASH_DUPLICATE_THRESHOLD=3 -- i.e. visually indistinguishable), far
# closer than every other rule (16-57 median). 0.70 was the first factor
# tested where 0/200 real draws landed inside the threshold, with a
# minimum distance of 4 -- one full step outside "indistinguishable".
_SCALE_FACTOR = 0.70
_ROUND_NDIGITS = 6
# Defense-in-depth: after `_signature`'s exact-match check (which only
# catches byte-identical geometry), also render the candidate and reject
# it if it's *perceptually* indistinguishable from the answer or an
# already-accepted option -- the gap `_signature` structurally cannot
# close, since a distractor can be geometrically distinct yet render
# pixel-for-pixel the same (this is exactly how the old 0.88 scale factor
# slipped through). Same threshold and hash function
# `evaluate/dedup.py`'s cross-record duplicate check already uses, reused
# rather than inventing a second one.
_DISTINGUISHABILITY_THRESHOLD = PHASH_DUPLICATE_THRESHOLD


@dataclass
class MirrorWaterDistractor:
    """One generated wrong option: its polygon and the rule that broke it."""

    shape: Polygon
    rule: str


def _signature(shape: Polygon, ndigits: int = _ROUND_NDIGITS) -> tuple:
    """Canonical, order-independent vertex signature for equality checks
    (degenerate-candidate detection) — same convention as
    `distractors.fold_punch._shape_signature`."""
    return tuple(sorted((round(x, ndigits), round(y, ndigits)) for x, y in shape.exterior.coords[:-1]))


def _rotated_180(original: Polygon) -> Polygon:
    """Rotate 180 degrees about the original's own centroid instead of
    reflecting — visually plausible (same bounding box), geometrically a
    different transform entirely."""
    return rotate(original, 180, origin=original.centroid)


def _wrong_axis(original: Polygon, correct_axis: MirrorAxis, rng: np.random.Generator) -> Polygon:
    """Reflect across a mirror axis other than the correct one."""
    other_axes = [a for a in MIRROR_AXES if a != correct_axis]
    axis = other_axes[int(rng.integers(0, len(other_axes)))]
    return reflect_polygon(original, mirror_line_for_axis(axis))


def _identical_copy(original: Polygon) -> Polygon:
    """The original figure, unreflected — "forgot to mirror" at all."""
    return Polygon(original.exterior.coords)


def _shifted_reflection(answer: Polygon, rng: np.random.Generator, shift_mag: float = _SHIFT_MAGNITUDE) -> Polygon:
    """The correct reflection, shifted by a small random-direction offset
    — a systematic mis-placement, same spirit as fold_punch's
    shifted_hole."""
    angle = rng.uniform(0, 2 * np.pi)
    dx, dy = shift_mag * np.cos(angle), shift_mag * np.sin(angle)
    return translate(answer, dx, dy)


def _rotated_90(original: Polygon) -> Polygon:
    """Rotate 90 degrees (CCW) about the original's own centroid instead
    of reflecting — a distinct "confused which transform" mistake from
    `_rotated_180`, not just a smaller version of it."""
    return rotate(original, 90, origin=original.centroid)


def _scaled_reflection(answer: Polygon, scale_factor: float = _SCALE_FACTOR) -> Polygon:
    """The correct reflection, scaled down slightly about its own centroid
    — a "got the size wrong" mistake with no analogue in fold_punch's
    point-hole rule pool (holes have no size to get wrong)."""
    return scale(answer, xfact=scale_factor, yfact=scale_factor, origin=answer.centroid)


def _glide_reflection(
    answer: Polygon, correct_axis: MirrorAxis, rng: np.random.Generator, shift_mag: float = _SHIFT_MAGNITUDE
) -> Polygon:
    """The correct reflection, shifted *along* the mirror line's own
    direction (not perpendicular, unlike `_shifted_reflection`) — the
    textbook "glide reflection confused for a pure reflection" mistake."""
    (x1, y1), (x2, y2) = mirror_line_for_axis(correct_axis)
    length = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return translate(answer, sign * shift_mag * ux, sign * shift_mag * uy)


def _partial_reflection(
    original: Polygon, answer: Polygon, rng: np.random.Generator, max_attempts: int = 5
) -> Polygon | None:
    """Reflect only a random subset of the figure's vertices, leaving the
    rest at their original position — same "half-flipped" subtlety as
    fold_punch's `single_hole_wrong_side`. Retries with a different subset
    if a candidate comes out self-intersecting (mixing original and
    reflected vertices doesn't always stay simple); gives up (returns
    None, degenerate for this record) after `max_attempts`."""
    # Mix vertices in the answer's own location: the raw original sits across the
    # mirror, so mixing with it stretched the polygon over the line (55% of these
    # came out as slivers/blow-ups, flagged by evaluate/option_similarity.py).
    dx, dy = answer.centroid.x - original.centroid.x, answer.centroid.y - original.centroid.y
    orig_pts = [(x + dx, y + dy) for x, y in list(original.exterior.coords)[:-1]]
    ans_pts = list(answer.exterior.coords)[:-1]
    n = len(orig_pts)
    if n < 3:
        return None
    for _ in range(max_attempts):
        k = int(rng.integers(1, n))  # at least 1, at most n-1 vertices reflected
        reflect_idx = set(rng.choice(n, size=k, replace=False).tolist())
        candidate_pts = [ans_pts[i] if i in reflect_idx else orig_pts[i] for i in range(n)]
        candidate = Polygon(candidate_pts)
        if candidate.is_valid:
            return candidate
    return None


def _apply_rule(
    rule: str, original: Polygon, answer: Polygon, correct_axis: MirrorAxis, rng: np.random.Generator
) -> Polygon | None:
    if rule == "rotated_180":
        return _rotated_180(original)
    if rule == "wrong_axis":
        return _wrong_axis(original, correct_axis, rng)
    if rule == "identical_copy":
        return _identical_copy(original)
    if rule == "shifted_reflection":
        return _shifted_reflection(answer, rng)
    if rule == "rotated_90":
        return _rotated_90(original)
    if rule == "scaled_reflection":
        return _scaled_reflection(answer)
    if rule == "glide_reflection":
        return _glide_reflection(answer, correct_axis, rng)
    if rule == "partial_reflection":
        return _partial_reflection(original, answer, rng)
    raise ValueError(f"Unknown distractor rule: {rule}")


def generate_distractors(
    original: Polygon,
    answer: Polygon,
    correct_axis: MirrorAxis,
    rng: np.random.Generator,
    count: int = 3,
    max_attempts_per_rule: int = 5,
    rule_pool: list[str] = RULE_POOL,
    axis_offset: float = 0.0,
) -> list[MirrorWaterDistractor]:
    """Generate `count` distinct, tagged wrong options for one record.

    Same shuffle-the-pool-and-retry-on-collision structure as
    `distractors.fold_punch.generate_distractors`, plus a perceptual
    distinguishability gate `_signature`'s exact-match check structurally
    can't provide: a candidate is rejected (and retried, same as an exact
    collision) if it *renders* indistinguishably close to the answer or an
    already-accepted option, even when its geometry is technically
    distinct. Found necessary by a real report of two rendered options
    "looking exactly the same" — `scaled_reflection` at the old 0.88 scale
    factor produced geometrically-distinct-but-visually-identical
    candidates 21% of the time, and no exact-signature check could ever
    catch that.

    Args:
        rule_pool: defaults to `RULE_POOL` (the original 4 rules), so every
            pre-existing caller behaves exactly as before — pass
            `RULE_POOL_V2` to opt into the 4 additional rules.
        axis_offset: must match whatever `generate_from_polygon` produced
            this record's mirror line with, so the distinguishability
            check renders against the same line the real option images
            will use — defaults to 0.0 (centered axis), so every
            pre-existing caller is unaffected.

    Raises:
        RuntimeError: if fewer than `count` distinct, distinguishable
            distractors could be produced from the whole rule pool.
    """
    seen = {_signature(answer)}
    results: list[MirrorWaterDistractor] = []

    mirror_line = mirror_line_for_axis(correct_axis, axis_offset)
    accepted_hashes = [perceptual_hash(render_option_image(answer, mirror_line))]

    pool = list(rule_pool)
    rng.shuffle(pool)

    for rule in pool:
        if len(results) >= count:
            break
        for _ in range(max_attempts_per_rule):
            candidate = _apply_rule(rule, original, answer, correct_axis, rng)
            if candidate is None:
                break
            key = _signature(candidate)
            if key in seen:
                continue
            candidate_hash = perceptual_hash(render_option_image(candidate, mirror_line))
            if any(
                hamming_distance(candidate_hash, h) <= _DISTINGUISHABILITY_THRESHOLD
                for h in accepted_hashes
            ):
                continue
            seen.add(key)
            accepted_hashes.append(candidate_hash)
            results.append(MirrorWaterDistractor(shape=candidate, rule=rule))
            break

    if len(results) < count:
        raise RuntimeError(f"Could only generate {len(results)}/{count} distinct mirror_water distractors")
    return results[:count]
