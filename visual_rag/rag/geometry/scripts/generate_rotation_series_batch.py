"""Generate a rotation_series batch — full `Record`s: real
rotation geometry, tagged distractors, rendered images, difficulty, and
text. Mirrors `scripts/generate_mirror_water_batch.py`'s structure.

Reuses `engine.mirror_water`'s figure library (hand-designed + procedural)
directly rather than building a third one — see
`engine/rotation_series/geometry.py`'s module docstring for why.

Phase R2 (this pass): `--gated` runs each attempt through a real dedup +
quality gate before it's accepted, against its own persistent store
(`data/dedup_store_rotation_series.jsonl` — deliberately separate from the
other two families' stores). Three layers, all reused as-is from
`evaluate/dedup.py`, no new dedup algorithm needed:
- D1: exact param re-draw (`canonical_param_hash`).
- D2: grid-snapped answer-geometry hash (`canonical_asymmetric_geometry_hash`)
  — reused directly from mirror_water's gated pipeline, not reimplemented. Applies
  unchanged here: hand-designed rotation_series params are fully discrete
  (figure name, step, direction, length), so D1 alone already catches every
  possible exact duplicate there; procedural figures are continuous-random
  and effectively never collide by chance. What D2 actually buys, same as
  it did for mirror_water, is a precise check that runs *before* D3's
  coarser pixel-level one, so two genuinely different procedural figures
  that happen to render similarly at aHash's resolution don't get wrongly
  rejected as duplicates.
- D3: perceptual hash of the rendered correct answer, same shared
  `evaluate/dedup.py` function and thresholds the other two families use.
Default (ungated) mode is unchanged.

Usage:
    PYTHONPATH=. python scripts/generate_rotation_series_batch.py --count 50 --seed 0
    PYTHONPATH=. python scripts/generate_rotation_series_batch.py --count 500 --seed 0 --gated
"""
from __future__ import annotations

import argparse
import os
import sys
from uuid import uuid4

import numpy as np
from shapely.geometry import Polygon

import batch_common
from distractors.rotation_series import generate_distractors
from engine.mirror_water.figures import USABLE_FIGURE_IDS, generate_random_figure
from engine.mirror_water.geometry import make_figure_polygon
from engine.rotation_series.difficulty import compute_difficulty
from engine.rotation_series.geometry import (
    ROTATION_DIRECTIONS,
    ROTATION_STEPS,
    SEQUENCE_LENGTHS,
    generate_from_polygon,
)
from evaluate.option_similarity import option_issues
from evaluate.quality import correct_answer_unique, options_pairwise_distinct, render_sanity, rotation_series_solvability_check
from render.rotation_series import render_option_image, render_question_image, save_png
from schemas.record import ExamStyle, Family, ImagePaths, Record, Source, Verification
from textgen.generator import assign_option_letters, build_question_text

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_OUTPUT = os.path.join(DEFAULT_DATA_DIR, "records", "rotation_series.jsonl")
# Phase R2: a separate store from the other two families' stores -- a
# param/geometry/pixel hash colliding across families isn't a real
# duplicate, so the stores must never cross-check.
ROTATION_SERIES_STORE_FILENAME = "dedup_store_rotation_series.jsonl"
MAX_ATTEMPTS = 4

# Same figure-source split mirror_water's batch generator uses.
PROCEDURAL_FIGURE_PROBABILITY = 0.5

DEFAULT_STEM = (
    "A figure rotates by a fixed angle in the same direction at each step. "
    "Which option correctly continues the sequence?"
)
RULE_EXPLANATIONS: dict[str, str] = {
    "wrong_direction": "This option continues the sequence rotating in the opposite direction.",
    "wrong_step_size": "This option rotates by a different angle than the one the sequence actually uses.",
    "reflected_instead": "This option reflects the last figure instead of rotating it further.",
    "stale_repeat": "This option repeats the last figure in the sequence without rotating it at all.",
    "skipped_a_step": "This option rotates one step too far, skipping ahead in the sequence.",
}
_DEFAULT_RULE_EXPLANATION = "This option applies an incorrect rotation."


def sample_figure(rng: np.random.Generator) -> tuple[str, Polygon, str]:
    """Draw a figure: `PROCEDURAL_FIGURE_PROBABILITY` chance of a fresh
    procedural one (reusing `engine.mirror_water.figures`), otherwise a
    uniform draw from the 5 hand-designed `FIGURES`."""
    if rng.random() < PROCEDURAL_FIGURE_PROBABILITY:
        return "procedural", generate_random_figure(rng), "procedural"
    figure_id = USABLE_FIGURE_IDS[int(rng.integers(0, len(USABLE_FIGURE_IDS)))]
    return figure_id, make_figure_polygon(figure_id), "hand_designed"


def sample_rotation_params(rng: np.random.Generator) -> tuple[int, str, int]:
    """Draw a rotation step size, direction, and sequence length —
    uniform, no invalid combinations exist for this family (unlike
    fold_punch's fold validity), so no rejection-sampling loop is needed."""
    step_degrees = ROTATION_STEPS[int(rng.integers(0, len(ROTATION_STEPS)))]
    direction = ROTATION_DIRECTIONS[int(rng.integers(0, len(ROTATION_DIRECTIONS)))]
    sequence_length = SEQUENCE_LENGTHS[int(rng.integers(0, len(SEQUENCE_LENGTHS)))]
    return step_degrees, direction, sequence_length


def default_rotation_series_store_path(data_dir: str) -> str:
    return os.path.join(data_dir, ROTATION_SERIES_STORE_FILENAME)


def _diversity_cell_key(record: dict) -> tuple:
    """rotation_series's own diversity-gate grouping (Phase R2) —
    fold_punch's `(fold_count, punch_count, start_shape)` key has no
    meaning here, so `check_diversity_gate`'s `cell_key_fn` param takes
    this instead."""
    params = record["params"]
    return (params["figure_source"], params["step_degrees"], params["direction"], params["sequence_length"])


def _build_attempt(rng: np.random.Generator, data_dir: str, given: dict | None = None) -> dict:
    """Build one candidate through rendered images and dedup-ready params,
    stopping short of the LLM text-gen call — same split the mirror_water
    gated batch script uses, so the gated path only pays for an LLM call
    on a winner. `given`: explicit params to use instead of sampling."""
    if given is None:
        figure_id, original_polygon, figure_source = sample_figure(rng)
        step_degrees, direction, sequence_length = sample_rotation_params(rng)
    else:
        figure_id, figure_source = given["figure_id"], given["figure_source"]
        original_polygon = Polygon(given["original_points"])
        step_degrees, direction, sequence_length = given["step_degrees"], given["direction"], given["sequence_length"]
    geometry = generate_from_polygon(original_polygon, step_degrees, direction, sequence_length, figure_id=figure_id)

    distractors = generate_distractors(
        geometry.original, geometry.panels, geometry.answer, step_degrees, direction, sequence_length, rng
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
    save_png(render_question_image(geometry.panels), question_path)
    question_rel = os.path.join("images", question_id, "question.png")

    option_paths = {}
    option_dests = {}
    for letter, shape in option_shapes_by_letter.items():
        path = os.path.join(image_dir, f"{letter}.png")
        save_png(render_option_image(shape), path)
        option_paths[letter] = path
        option_dests[letter] = os.path.join("images", question_id, f"{letter}.png")

    realized_params = {
        "figure_id": figure_id,
        "figure_source": figure_source,
        "step_degrees": step_degrees,
        "direction": direction,
        "sequence_length": sequence_length,
        "original_points": [list(p) for p in original_polygon.exterior.coords[:-1]],
    }

    return {
        "figure_source": figure_source,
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
    """Same shape of checks the mirror_water gated script runs, using each
    option's full vertex-coordinate list as its "point set"."""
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
        and not option_issues(attempt["option_paths"], attempt["correct_letter"], "rotation_series")
        and rotation_series_solvability_check(
            [tuple(p) for p in realized["original_points"]],
            realized["step_degrees"],
            realized["direction"],
            realized["sequence_length"],
            correct_points,
        )
    )


def _finalize_record(attempt: dict, llm_provider, exam_style: ExamStyle) -> Record:
    realized = attempt["realized_params"]
    figure_id = realized["figure_id"]
    figure_source = attempt["figure_source"]
    step_degrees = realized["step_degrees"]
    direction = realized["direction"]
    sequence_length = realized["sequence_length"]
    distractor_rules_in_order = [
        attempt["distractor_rule_by_letter"][letter] for letter in attempt["distractor_letters"]
    ]
    text = build_question_text(
        llm_provider,
        {"figure_id": figure_id, "step_degrees": step_degrees, "direction": direction},
        attempt["correct_letter"],
        attempt["distractor_letters"],
        distractor_rules_in_order,
        default_stem=DEFAULT_STEM,
        rule_explanations=RULE_EXPLANATIONS,
        default_rule_explanation=_DEFAULT_RULE_EXPLANATION,
    )
    difficulty = compute_difficulty(
        step_degrees, sequence_length, direction, distractor_rules_in_order, figure_source=figure_source
    )
    return Record(
        question_id=attempt["question_id"],
        family=Family.ROTATION_SERIES,
        sub_type=f"{step_degrees}deg_{direction}_{sequence_length}step",
        difficulty=difficulty,
        params=realized,
        image_paths=ImagePaths(question=attempt["question_rel"], options=attempt["option_dests"]),
        correct_option=attempt["correct_letter"],
        distractor_rules=distractor_rules_in_order,
        exam_style=exam_style,
        text=text,
        tags=["rotation_series", figure_source, figure_id, direction, f"{step_degrees}deg"],
        embedding_text=f"{text.stem} {figure_id} {step_degrees}deg {direction}",
        verification=Verification(vlm_model=None, vlm_answer=None, agree=None, verified_at=None),
        source=Source.SYNTHETIC,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a rotation_series batch")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--gated",
        action="store_true",
        help="Run every record through the Phase R2 dedup+quality gates against the persistent rotation_series store.",
    )
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if args.gated:
        batch_common.run_gated(
            sys.modules[__name__], "rotation_series", args, DEFAULT_DATA_DIR, default_rotation_series_store_path(DEFAULT_DATA_DIR),
            rejected_filename="rotation_series_rejected.jsonl", report_label="rotation_series",
            headline="Gated rotation_series batch", cell_key_fn=_diversity_cell_key,
        )
    else:
        batch_common.run_ungated(sys.modules[__name__], "rotation_series", args, DEFAULT_DATA_DIR)


if __name__ == "__main__":
    main()
