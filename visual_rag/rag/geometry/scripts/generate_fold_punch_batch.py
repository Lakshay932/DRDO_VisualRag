"""Generate a gated fold_punch batch in the exam style (Easy / Moderate / Difficult
on the 1-5 scale; see engine/fold_punch/sampler.py for the level recipes).

Each record: a square sheet folded in 2-4 stages (panels X, Y, ...; symmetrical
and asymmetrical folds), punched, and 4 options (A-D) of which exactly one is the
true unfolded hole pattern. Every record passes the D1/D2/D3 dedup gates, the
quality gate and the visual option evaluator.

Usage:
    PYTHONPATH=. python scripts/generate_fold_punch_batch.py --count 500 --seed 0 \
        --data-dir ../../../data --output ../../../data/records/fold_punch.jsonl
"""
from __future__ import annotations

import argparse
import os
import sys
from uuid import uuid4

import numpy as np

import batch_common
from distractors.fold_punch import generate_distractors
from engine.fold_punch.geometry import LEVEL_BAND, describe_params, difficulty_of, from_params
from engine.fold_punch.sampler import sample_question
from evaluate.option_similarity import option_issues
from evaluate.quality import correct_answer_unique, options_pairwise_distinct, render_sanity, solvability_check
from evaluate.store import default_store_path
from render.fold_punch import render_option_image, render_question_image, save_png
from schemas.record import ExamStyle, Family, ImagePaths, Record, Source, Verification
from textgen.generator import assign_option_letters, build_question_text

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_OUTPUT = os.path.join(DEFAULT_DATA_DIR, "records", "fold_punch.jsonl")
MAX_ATTEMPTS = 4


def _build_attempt(rng: np.random.Generator, data_dir: str, given: dict | None = None) -> dict:
    """Build one candidate through rendered images. `given`: explicit params
    (e.g. LLM-proposed, already validated by rag.generate) instead of sampling."""
    if given is not None:
        geometry = from_params(given)
        distractors = generate_distractors(geometry, rng)
    else:
        while True:  # a few answers (e.g. a fully symmetric pattern) can't get 3 clean distractors
            geometry = sample_question(int(rng.integers(1, 6)), rng)
            try:
                distractors = generate_distractors(geometry, rng)
                break
            except RuntimeError:
                continue
    letters = assign_option_letters(rng)
    correct_letter, distractor_letters = letters[0], letters[1:]
    option_points_by_letter = {correct_letter: geometry.answer_points}
    distractor_rule_by_letter = {}
    for letter, distractor in zip(distractor_letters, distractors):
        option_points_by_letter[letter] = distractor.points
        distractor_rule_by_letter[letter] = distractor.rule

    question_id = str(uuid4())
    image_dir = os.path.join(data_dir, "images", question_id)
    os.makedirs(image_dir, exist_ok=True)
    question_path = os.path.join(image_dir, "question.png")
    save_png(render_question_image(geometry), question_path)
    option_paths, option_dests = {}, {}
    for letter, points in option_points_by_letter.items():
        option_paths[letter] = os.path.join(image_dir, f"{letter}.png")
        save_png(render_option_image(points), option_paths[letter])
        option_dests[letter] = os.path.join("images", question_id, f"{letter}.png")

    return {
        "geometry": geometry,
        "correct_letter": correct_letter,
        "distractor_letters": distractor_letters,
        "option_points_by_letter": option_points_by_letter,
        "distractor_rule_by_letter": distractor_rule_by_letter,
        "question_id": question_id,
        "question_path": question_path,
        "question_rel": os.path.join("images", question_id, "question.png"),
        "option_paths": option_paths,
        "option_dests": option_dests,
        "realized_params": describe_params(geometry),
    }


def _quality_ok(attempt: dict) -> bool:
    options = attempt["option_points_by_letter"]
    correct = options[attempt["correct_letter"]]
    return (
        correct_answer_unique(correct, [options[letter] for letter in attempt["distractor_letters"]])
        and options_pairwise_distinct(list(options.values()))
        and render_sanity(attempt["question_path"])
        and all(render_sanity(p) for p in attempt["option_paths"].values())
        and not option_issues(attempt["option_paths"], attempt["correct_letter"], "fold_punch")
        and solvability_check(attempt["realized_params"], correct)
    )


def _finalize_record(attempt: dict, llm_provider, exam_style: ExamStyle) -> Record:
    geometry, params = attempt["geometry"], attempt["realized_params"]
    rules = [attempt["distractor_rule_by_letter"][letter] for letter in attempt["distractor_letters"]]
    text = build_question_text(llm_provider, params, attempt["correct_letter"], attempt["distractor_letters"], rules)
    level = difficulty_of(geometry)
    has_diagonal = any(f.axis.startswith("diagonal") for f in geometry.folds)
    sub_type = f"{LEVEL_BAND[level]}_{params['fold_count']}fold_{params['punch_count']}punch" + ("_diagonal" if has_diagonal else "")
    tags = ["fold_punch", LEVEL_BAND[level], "asymmetric" if params["asymmetric_folds"] else "symmetric",
            f"{params['fold_count']}_folds", f"{params['stage_count']}_stages", *sorted({f.axis for f in geometry.folds})]
    return Record(
        question_id=attempt["question_id"],
        family=Family.FOLD_PUNCH,
        sub_type=sub_type,
        difficulty=level,
        params=params,
        image_paths=ImagePaths(question=attempt["question_rel"], options=attempt["option_dests"]),
        correct_option=attempt["correct_letter"],
        distractor_rules=rules,
        exam_style=exam_style,
        text=text,
        tags=tags,
        embedding_text=f"{text.stem} {sub_type}",
        verification=Verification(vlm_model=None, vlm_answer=None, agree=None, verified_at=None),
        source=Source.SYNTHETIC,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a gated fold_punch batch")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="images/, records/, reports/ and the dedup store go here")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    os.makedirs(os.path.join(args.data_dir, "records"), exist_ok=True)
    batch_common.run_gated(
        sys.modules[__name__], "fold_punch", args, args.data_dir, default_store_path(args.data_dir),
        rejected_filename="fold_punch_rejected.jsonl", report_label="fold_punch", headline="Gated fold_punch batch",
    )


if __name__ == "__main__":
    main()
