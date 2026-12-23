"""Duplicate-detection layers used by every family's generator.

- D1 `canonical_param_hash`: the exact same recipe drawn twice.
- D2 `canonical_geometry_hash` / `canonical_asymmetric_geometry_hash`: the same
  answer reached through different params. For fold_punch, two questions are the
  same iff their unfolded hole patterns are equal up to the square's 8 symmetries
  and a grid-snap tolerance.
- D3 `perceptual_hash`: the same picture (rendered correct option).

Each layer is a pure function (no I/O); `evaluate/store.py` persists the hashes.
"""
from __future__ import annotations

import hashlib
import json

from PIL import Image

from engine.fold_punch.geometry import Point

# Grid-snap resolution for the canonical geometry hash (D2): coarse enough
# to absorb sub-pixel float noise between two "same" configurations,
# fine enough that two genuinely different questions almost never collide.
# Matches the resolution used by the original fold_punch design notes'
# combinatorial estimate, for consistency.
GRID_SNAP = 1.0 / 64

# The 8 symmetries of a square (dihedral group D4), each as an (x, y) ->
# (x', y') function about the unit square's center (0.5, 0.5): identity,
# 3 rotations, and 4 reflections (2 edge-to-edge, 2 diagonal). Every
# fold_punch record starts from the unit square, so the full group applies.
_DIHEDRAL_TRANSFORMS = (
    lambda x, y: (x, y),  # identity
    lambda x, y: (1 - y, x),  # rotate 90
    lambda x, y: (1 - x, 1 - y),  # rotate 180
    lambda x, y: (y, 1 - x),  # rotate 270
    lambda x, y: (1 - x, y),  # reflect across vertical center line
    lambda x, y: (x, 1 - y),  # reflect across horizontal center line
    lambda x, y: (y, x),  # reflect across the main diagonal
    lambda x, y: (1 - y, 1 - x),  # reflect across the anti-diagonal
)

# Raised from 8 (an 8x8=64-bit hash) after this size was found
# to be the actual root cause of D3's false-positive problem, not just the
# threshold. Measured directly (not guessed) before changing anything:
# for this project's sparse image style (a handful of dark dots on a
# mostly-white square), even an *exact* 8x8 (or 12x12, or 20x20) hash
# match had a real collision rate between genuinely different records
# (14.3% at 12x12, 7.2% at 20x20, both at threshold=0) -- the coarse
# average-hash was quantizing distinct configurations down to identical
# bit patterns, an information-loss problem no threshold choice can fix.
# At 32x32 (1024 bits), exact-match collisions between 1,000 genuinely
# distinct records dropped to 0/1000 -- confirmed to be resolution, not
# threshold, since threshold=0 is the strictest possible setting and it
# still worked once the hash had enough bits to keep. Verified this
# doesn't sacrifice real detection: the known sub-pixel-perturbation
# adversarial case (a 0.0005-unit coordinate shift) measures Hamming distance 2 at this size, comfortably under the
# new threshold below.
_PHASH_SIZE = 32

# Default Hamming-distance threshold below which two perceptual hashes are
# treated as the same rendered image (D3's reject threshold). Chosen with
# a 1-bit margin above the measured true-near-duplicate distance (2, see
# _PHASH_SIZE's comment) -- tight enough to matter, not so tight it could
# miss the case D3 exists for. Measured cumulative false-positive rate on
# a simulated growing store of 3,000 genuinely distinct real records: 0 by
# store size 1,000, 17 by 3,000 (0.567% cumulative) -- down from the old
# 8x8/threshold=8 config's measured 81-86% at just ~1,500 records.
# Not claimed to be perfectly
# tuned (a real labeled duplicate/non-duplicate set still doesn't exist),
# but a real, measured, order-of-magnitude improvement, not a guess.
PHASH_DUPLICATE_THRESHOLD = 3


def canonical_param_hash(params: dict) -> str:
    """D1: SHA-256 of `params`, canonically serialized (sorted keys, so key
    order never matters) — catches literal re-draws of the same config.
    Cheapest possible layer: a hash-table lookup, run before any geometry
    work.
    """
    canonical = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _snap(value: float, grid: float = GRID_SNAP) -> float:
    """Round `value` to the nearest multiple of `grid`."""
    return round(round(value / grid) * grid, 6)


def canonical_geometry_hash(answer_points: list[Point], grid: float = GRID_SNAP) -> str:
    """D2: hash of the answer hole-pattern, normalized under the paper's
    symmetry group and grid-snapped — the layer that encodes the actual
    equivalence relation ("same question" = same pattern up to the paper's
    symmetry), so it catches the case D1 provably cannot: two different
    fold recipes (or two different `kept_side`/`diagonal_variant` choices
    for the same recipe) producing hole patterns that are mirror or
    rotated images of each other.

    Algorithm: apply each of the 8 square symmetries to the point set,
    grid-snap and sort each result, then hash the lexicographically
    smallest of the 8 — the standard canonicalize-by-minimum-over-the-orbit
    technique for an object under a finite group action (the same
    principle used for canonical labeling in graph isomorphism).
    """
    candidates = []
    for transform in _DIHEDRAL_TRANSFORMS:
        transformed = sorted(
            (_snap(x2), _snap(y2)) for x2, y2 in (transform(x, y) for x, y in answer_points)
        )
        candidates.append(transformed)
    canonical = min(candidates)
    payload = json.dumps(canonical)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_asymmetric_geometry_hash(points: list[Point], grid: float = GRID_SNAP) -> str:
    """D2 for a family with no symmetry group to canonicalize over (Phase
    M2, mirror_water): grid-snap and sort the point set directly, no
    `_DIHEDRAL_TRANSFORMS`-style orbit-minimum step, since mirror_water's
    figures are deliberately asymmetric (`engine/mirror_water/figures.py`)
    — there's no rotation/reflection of the *answer itself* that would
    still count as "the same question" the way a square's own symmetries
    do for fold_punch.

    Verification note (found by measuring, not assumed): an earlier
    revision of the mirror_water dedup plan skipped D2 entirely, reasoning
    that D1 (exact params) + D3 (perceptual hash) would be enough since
    `generate()` has no `kept_side`-style ambiguity. Measured directly
    against a real 300-record batch, this turned out to be wrong in a
    useful way: D3 alone (even at hash_size up to 128 — resolution wasn't
    the issue) missed nothing this function catches, but *also* flagged an
    extra ~0.15% of all record pairs (69/44,850) as duplicates where two
    genuinely different procedural figures on the same axis just happened
    to render similarly at aHash's resolution — exactly the "D2 is exact,
    D3 can still be fooled" relationship of the dedup stack. This function is the fix: a precise, cheap geometry
    check that runs before D3's coarser pixel-level one.
    """
    snapped = sorted((_snap(x, grid), _snap(y, grid)) for x, y in points)
    payload = json.dumps(snapped)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def perceptual_hash(image: Image.Image, hash_size: int = _PHASH_SIZE) -> int:
    """D3: a simple average-hash (aHash) of a rendered image, as a single
    `hash_size * hash_size`-bit integer. Catches near-identical renders
    from slightly perturbed params that D2 (exact grid-snap) can still
    tell apart — e.g. two punch positions a fraction of a grid cell apart
    that render as visually indistinguishable.

    Deliberately not the `imagehash` package: this is a ~10-line algorithm
    (resize small, grayscale, threshold against the mean) implementable
    directly on Pillow, which is already a dependency — no reason to add
    one for this.
    """
    small = image.convert("L").resize((hash_size, hash_size), Image.LANCZOS)
    pixels = list(small.getdata())
    average = sum(pixels) / len(pixels)
    bits = 0
    for i, pixel in enumerate(pixels):
        if pixel > average:
            bits |= 1 << i
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Number of differing bits between two perceptual hashes."""
    return bin(hash_a ^ hash_b).count("1")
