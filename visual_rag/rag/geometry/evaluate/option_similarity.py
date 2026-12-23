"""Visual option evaluator: do any two options of a question look alike?

Works on the rendered option PNGs (what a student actually sees), so it catches
cases the coordinate-based checks in `quality.py` can't: a distractor that is the
correct figure merely moved a few pixels, two options differing by a sub-hole
shift, or a distractor that rendered as a sliver.

Checks, for every pair of options:
- near_identical: fewer than MIN_VISIBLE_DIFF_PX pixels differ in place.
- same_shape_moved (mirror_water / rotation_series only, where orientation is
  what's tested): after aligning centroids the figures overlap >= SAME_SHAPE_IOU.
  fold_punch is exempt: there a hole's position on the sheet is the point.
And for each mirror_water distractor:
- malformed: a sliver/fragment (little survives a 2px erosion, or a tiny fraction
  of the answer's area), or a figure far larger than the answer -- a reflection
  never changes size, so that option is an instant giveaway. partial_reflection
  produces both (it mixes original and reflected vertices across the mirror).

Thresholds come from measuring all 1,432 corpus questions and 600 fresh attempts:
legitimate distractor pairs sit below 0.86 aligned IoU once figures are properly
asymmetric (engine/mirror_water/figures.MIN_ASYMMETRY), real answers keep >=0.55
of their pixels after erosion, scaled distractors >=0.44 and >=0.43 of the area.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from PIL import Image
from scipy import ndimage

SAME_SHAPE_IOU = 0.90
MIN_VISIBLE_DIFF_PX = 30  # a hollow punch hole is ~60px of ink (radius 5); half of that is not a visible difference
MIN_SOLIDITY = 0.35
MIN_AREA_RATIO = 0.35
MAX_AREA_RATIO = 1.6  # every other mirror rule renders at ~1.0x (scaled_reflection ~0.5x)
_ORIENTATION_FAMILIES = ("mirror_water", "rotation_series")


def figure_mask(path: str) -> np.ndarray:
    """Pixels of the figure/holes only: no background, canvas/paper outline or red line."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    blue = (abs(r - 30) < 25) & (abs(g - 60) < 25) & (abs(b - 160) < 40)  # FIGURE_FILL (mirror/rotation)
    if blue.any():
        return blue
    dark = (r + g + b) < 200  # fold_punch: the hollow holes, plus the sheet outline...
    labels, n = ndimage.label(dark)
    if n == 0:
        return dark
    sizes = ndimage.sum(dark, labels, range(1, n + 1))
    return dark & (labels != int(np.argmax(sizes)) + 1)  # ...which is the one big connected ring


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def _aligned_iou(a: np.ndarray, b: np.ndarray) -> float:
    if not a.any() or not b.any():
        return 0.0
    (ay, ax), (by, bx) = ndimage.center_of_mass(a), ndimage.center_of_mass(b)
    moved = ndimage.shift(b.astype(np.uint8), (ay - by, ax - bx), order=0).astype(bool)
    return _iou(a, moved)


def _solidity(mask: np.ndarray) -> float:
    return float(ndimage.binary_erosion(mask, iterations=2).sum() / max(mask.sum(), 1))


def option_issues(option_paths: dict[str, str], correct_letter: str, family: str) -> list[str]:
    """Human-readable problems with this question's options; empty list = options are fine."""
    masks = {letter: figure_mask(path) for letter, path in option_paths.items()}
    issues = []
    for x, y in combinations(sorted(masks), 2):
        role = "correct answer" if correct_letter in (x, y) else "two distractors"
        diff = int((masks[x] ^ masks[y]).sum())
        if diff < MIN_VISIBLE_DIFF_PX:
            issues.append(f"{x}/{y} near_identical ({role}): only {diff}px differ")
        elif family in _ORIENTATION_FAMILIES:
            aligned = _aligned_iou(masks[x], masks[y])
            if aligned >= SAME_SHAPE_IOU:
                issues.append(f"{x}/{y} same_shape_moved ({role}): {aligned:.2f} overlap once aligned")
    if family == "mirror_water":
        answer_area = max(int(masks[correct_letter].sum()), 1)
        for letter, mask in masks.items():
            if letter == correct_letter:
                continue
            solidity, area_ratio = _solidity(mask), mask.sum() / answer_area
            if solidity < MIN_SOLIDITY or not MIN_AREA_RATIO <= area_ratio <= MAX_AREA_RATIO:
                issues.append(f"{letter} malformed: solidity {solidity:.2f}, {area_ratio:.2f}x the answer's area")
    return issues
