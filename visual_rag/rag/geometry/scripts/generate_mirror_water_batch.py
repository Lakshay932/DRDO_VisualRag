"""Generate a mirror_water batch — full `Record`s: real
reflection geometry, tagged distractors, rendered images, difficulty, and
text, with the same script interface as the other families' batch scripts.

Every record draws from the full upgraded space instead
of just the original 5 figures x 4 centered axes (a 20-combination
ceiling that guaranteed duplicates past a tiny batch size) — a mix of
hand-designed and procedurally-generated figures
(`engine.mirror_water.figures.generate_random_figure`), centered and
off-center vertical/horizontal axes, and the 8-rule `RULE_POOL_V2`
distractor pool instead of the original 4.

`--gated` runs each attempt through a real
dedup + quality gate before it's accepted, against its own persistent
store (`data/dedup_store_mirror_water.jsonl` — deliberately separate from
fold_punch's store; a phash collision across families isn't a real
duplicate). Three layers:
- D1: exact param re-draw (`canonical_param_hash`, shared with fold_punch).
- D2: grid-snapped answer-geometry hash
  (`canonical_asymmetric_geometry_hash`) — no symmetry-group step, unlike
  fold_punch's D2, since mirror_water's figures are deliberately
  asymmetric. Added after measuring (not assuming) that D1+D3 alone
  weren't enough — see that function's docstring in `evaluate/dedup.py`
  for the real 300-record measurement that found this.
- D3: perceptual hash of the rendered correct answer, same shared
  `evaluate/dedup.py` function and thresholds fold_punch's D3 uses.
Default (ungated) mode is unchanged — no dedup/quality check, same as
before this pass.

Usage:
    PYTHONPATH=. python scripts/generate_mirror_water_batch.py --count 50 --seed 0
    PYTHONPATH=. python scripts/generate_mirror_water_batch.py --count 300 --seed 0 --gated
"""
from __future__ import annotations

import argparse
import os
import sys
from uuid import uuid4

import numpy as np
from shapely.geometry import Polygon

import batch_common
from distractors.mirror_water import RULE_POOL_V2, generate_distractors
from engine.mirror_water.difficulty import compute_difficulty
from engine.mirror_water.figures import USABLE_FIGURE_IDS, generate_random_figure
from engine.mirror_water.geometry import (
    AXIS_OFFSET_RANGE,
    MIRROR_AXES,
    generate_from_polygon,
    make_figure_polygon,
    mirror_line_for_axis,
)
from evaluate.option_similarity import option_issues
from evaluate.quality import correct_answer_unique, mirror_water_solvability_check, options_pairwise_distinct, render_sanity
from render.mirror_water import render_option_image, render_question_image, save_png
from schemas.record import ExamStyle, Family, ImagePaths, Record, Source, Verification
from textgen.generator import assign_option_letters, build_question_text

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_OUTPUT = os.path.join(DEFAULT_DATA_DIR, "records", "mirror_water.jsonl")
# a separate store from fold_punch's `dedup_store.jsonl` --
# a param/geometry/pixel hash from one family colliding with the other's
# would not be a real duplicate, so the two must never cross-check.
MIRROR_WATER_STORE_FILENAME = "dedup_store_mirror_water.jsonl"
MAX_ATTEMPTS = 4

# how often a record draws a procedural figure instead of
# one of the 5 hand-designed ones.
PROCEDURAL_FIGURE_PROBABILITY = 0.5

DEFAULT_STEM = "A figure is shown next to a mirror line (dashed). Which option correctly shows its reflection?"
RULE_EXPLANATIONS: dict[str, str] = {
    "identical_copy": "This option shows the original figure, unreflected.",
    "rotated_180": "This option rotates the figure 180 degrees instead of reflecting it.",
    "wrong_axis": "This option reflects the figure across a different mirror line than the one shown.",
    "shifted_reflection": "This option shows the correct reflection shifted slightly out of position.",
    "rotated_90": "This option rotates the figure 90 degrees instead of reflecting it.",
    "scaled_reflection": "This option shows the correct reflection at the wrong size.",
    "glide_reflection": "This option shows the correct reflection shifted along the mirror line itself.",
    "partial_reflection": "This option only reflects part of the figure, leaving the rest unreflected.",
}
_DEFAULT_RULE_EXPLANATION = "This option applies an incorrect reflection."


def default_mirror_water_store_path(data_dir: str) -> str:
    return os.path.join(data_dir, MIRROR_WATER_STORE_FILENAME)


def _diversity_cell_key(record: dict) -> tuple:
    """mirror_water's own diversity-gate grouping — fold_punch's
    `(fold_count, punch_count, start_shape)` key has no meaning here, so
    `check_diversity_gate`'s `cell_key_fn` param takes this instead."""
    params = record["params"]
    return (params["figure_source"], params["axis"])


def sample_figure(rng: np.random.Generator) -> tuple[str, Polygon, str]:
    """Draw a figure: `PROCEDURAL_FIGURE_PROBABILITY` chance of a fresh
    procedural one, otherwise a uniform draw from the 5
    hand-designed `FIGURES`. Returns (figure_id, polygon, figure_source) —
    `figure_id` is `"procedural"` for the generated case (no fixed name to
    give it), `figure_source` feeds `compute_difficulty`."""
    if rng.random() < PROCEDURAL_FIGURE_PROBABILITY:
        return "procedural", generate_random_figure(rng), "procedural"
    figure_id = USABLE_FIGURE_IDS[int(rng.integers(0, len(USABLE_FIGURE_IDS)))]
    return figure_id, make_figure_polygon(figure_id), "hand_designed"


def sample_axis_and_offset(rng: np.random.Generator) -> tuple[str, float]:
    """Draw a mirror axis (uniform over `MIRROR_AXES`) and, for
    vertical/horizontal axes only, a random offset within
    `AXIS_OFFSET_RANGE` — diagonal axes always get
    offset 0.0 (see `mirror_line_for_axis`'s docstring for why)."""
    axis = MIRROR_AXES[int(rng.integers(0, len(MIRROR_AXES)))]
    if axis in ("vertical", "horizontal"):
        offset = float(rng.uniform(*AXIS_OFFSET_RANGE))
    else:
        offset = 0.0
    return axis, offset


def _build_attempt(rng: np.random.Generator, data_dir: str, given: dict | None = None) -> dict:
    """Build one candidate through rendered images and dedup-ready params,
    stopping short of the LLM text-gen call — same split the fold_punch
    gated batch scripts use, so the gated path only pays for an LLM call
    on a winner. `given`: explicit params to use instead of sampling."""
    if given is None:
        figure_id, original_polygon, figure_source = sample_figure(rng)
        axis, offset = sample_axis_and_offset(rng)
    else:
        figure_id, figure_source = given["figure_id"], given["figure_source"]
        original_polygon = Polygon(given["original_points"])
        axis, offset = given["axis"], given["axis_offset"]
    geometry = generate_from_polygon(original_polygon, axis, offset, figure_id=figure_id)
    mirror_line = mirror_line_for_axis(axis, offset)

    distractors = generate_distractors(
        geometry.original, geometry.answer, axis, rng, rule_pool=RULE_POOL_V2, axis_offset=offset
    )
    letters = assign_option_letters(rng)
    correct_letter, distractor_letters = letters[0], letters[1:]

    option_shapes_by_letter = {correct_letter: geometry.answer}
    distractor_rule_by_letter: dict[str, str] = {}
    for letter, distractor in zip(distractor_letters, distractors):
        option_shapes_by_letter[letter] = distractor.shape
        distractor_rule_by_letter[letter] = distractor.rule

    question_id = str(uuid4())
    image_dir = os.path.join(data_dir, "images", question_id)
    os.makedirs(image_dir, exist_ok=True)

    question_path = os.path.join(image_dir, "question.png")
    save_png(render_question_image(geometry.original, mirror_line), question_path)
    question_rel = os.path.join("images", question_id, "question.png")

    option_paths = {}
    option_dests = {}
    for letter, shape in option_shapes_by_letter.items():
        path = os.path.join(image_dir, f"{letter}.png")
        save_png(render_option_image(shape, mirror_line), path)
        option_paths[letter] = path
        option_dests[letter] = os.path.join("images", question_id, f"{letter}.png")

    realized_params = {
        "figure_id": figure_id,
        "figure_source": figure_source,
        "axis": axis,
        "axis_offset": offset,
        "original_points": [list(p) for p in original_polygon.exterior.coords[:-1]],
    }

    return {
        "figure_source": figure_source,
        "axis": axis,
        "offset": offset,
        "geometry": geometry,
        "correct_letter": correct_letter,
        "distractor_letters": distractor_letters,
        "option_shapes_by_letter": option_shapes_by_letter,
        "distractor_rule_by_letter": distractor_rule_by_letter,
        "question_id": question_id,
        "question_path": question_path,
        "question_rel": question_rel,
        "option_paths": option_paths,
        "option_dests": option_dests,
        "realized_params": realized_params,
    }


def _quality_ok(attempt: dict) -> bool:
    """Same shape of checks the fold_punch gated scripts run, using each
    option's full vertex-coordinate list as its "point set" (the
    mirror_water convention `distractors/mirror_water.py`'s own
    `_signature` helper already uses) rather than a single centroid."""
    option_points_by_letter = {
        letter: list(shape.exterior.coords)[:-1]
        for letter, shape in attempt["option_shapes_by_letter"].items()
    }
    correct_points = option_points_by_letter[attempt["correct_letter"]]
    distractor_points = [option_points_by_letter[letter] for letter in attempt["distractor_letters"]]
    realized = attempt["realized_params"]
    return (
        correct_answer_unique(correct_points, distractor_points)
        and options_pairwise_distinct(list(option_points_by_letter.values()))
        and render_sanity(attempt["question_path"])
        and all(render_sanity(p) for p in attempt["option_paths"].values())
        and not option_issues(attempt["option_paths"], attempt["correct_letter"], "mirror_water")
        and mirror_water_solvability_check(
            [tuple(p) for p in realized["original_points"]],
            realized["axis"],
            realized["axis_offset"],
            correct_points,
        )
    )


def _finalize_record(attempt: dict, llm_provider, exam_style: ExamStyle) -> Record:
    figure_id = attempt["realized_params"]["figure_id"]
    figure_source = attempt["figure_source"]
    axis = attempt["axis"]
    distractor_rules_in_order = [
        attempt["distractor_rule_by_letter"][letter] for letter in attempt["distractor_letters"]
    ]
    text = build_question_text(
        llm_provider,
        {"figure_id": figure_id, "axis": axis},
        attempt["correct_letter"],
        attempt["distractor_letters"],
        distractor_rules_in_order,
        default_stem=DEFAULT_STEM,
        rule_explanations=RULE_EXPLANATIONS,
        default_rule_explanation=_DEFAULT_RULE_EXPLANATION,
    )
    difficulty = compute_difficulty(
        axis, distractor_rules_in_order, figure_source=figure_source, axis_offset=attempt["offset"]
    )
    return Record(
        question_id=attempt["question_id"],
        family=Family.MIRROR_WATER,
        sub_type=f"{figure_id}_{axis}",
        difficulty=difficulty,
        params=attempt["realized_params"],
        image_paths=ImagePaths(question=attempt["question_rel"], options=attempt["option_dests"]),
        correct_option=attempt["correct_letter"],
        distractor_rules=distractor_rules_in_order,
        exam_style=exam_style,
        text=text,
        tags=["mirror_water", figure_source, figure_id, axis],
        embedding_text=f"{text.stem} {figure_id} {axis}",
        verification=Verification(vlm_model=None, vlm_answer=None, agree=None, verified_at=None),
        source=Source.SYNTHETIC,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a mirror_water batch")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--gated",
        action="store_true",
        help="Run every record through the dedup + quality gates against the persistent mirror_water store.",
    )
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if args.gated:
        batch_common.run_gated(
            sys.modules[__name__], "mirror_water", args, DEFAULT_DATA_DIR, default_mirror_water_store_path(DEFAULT_DATA_DIR),
            rejected_filename="mirror_water_rejected.jsonl", report_label="mirror_water",
            headline="Gated mirror_water batch", cell_key_fn=_diversity_cell_key,
        )
    else:
        batch_common.run_ungated(sys.modules[__name__], "mirror_water", args, DEFAULT_DATA_DIR)


if __name__ == "__main__":
    main()
