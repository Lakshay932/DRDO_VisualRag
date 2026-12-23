"""The gated batch loop, dedup hashing and reporting shared by the three
generate_*_batch.py scripts (and by rag/generate.py's gate).

Each script supplies its own `_build_attempt`, `_quality_ok` and
`_finalize_record`; everything after "build one candidate" is identical across
families and lives here:
- D1 exact param re-draw (`canonical_param_hash`),
- D2 answer geometry (`canonical_geometry_hash` for fold_punch's hole pattern,
  which is symmetry-aware; `canonical_asymmetric_geometry_hash` for the
  deliberately asymmetric mirror_water/rotation_series figures),
- D3 perceptual hash of the rendered correct option,
then the quality gate, each against that family's own persistent store.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict

import numpy as np
from PIL import Image

from evaluate.dedup import (
    PHASH_DUPLICATE_THRESHOLD,
    canonical_asymmetric_geometry_hash,
    canonical_geometry_hash,
    canonical_param_hash,
    perceptual_hash,
)
from evaluate.report import build_scorecard, check_diversity_gate, write_report
from evaluate.store import DedupStore
from providers.factory import get_llm_provider
from schemas.record import ExamStyle


def answer_hashes(family: str, attempt: dict) -> tuple[str, str, int]:
    """(param_hash, geometry_hash, phash) of an attempt's correct answer."""
    param_hash = canonical_param_hash(attempt["realized_params"])
    if family == "fold_punch":
        geometry_hash = canonical_geometry_hash(attempt["geometry"].answer_points)
    else:
        correct = attempt["option_shapes_by_letter"][attempt["correct_letter"]]
        geometry_hash = canonical_asymmetric_geometry_hash(list(correct.exterior.coords)[:-1])
    phash = perceptual_hash(Image.open(attempt["option_paths"][attempt["correct_letter"]]))
    return param_hash, geometry_hash, phash


def is_duplicate(store: DedupStore, hashes: tuple[str, str, int]) -> bool:
    param_hash, geometry_hash, phash = hashes
    if store.has_param_hash(param_hash) or store.has_canonical_hash(geometry_hash):
        return True
    closest = store.closest_phash_distance(phash)
    return closest is not None and closest <= PHASH_DUPLICATE_THRESHOLD


def gated_batch(script, family: str, count: int, seed: int, data_dir: str, store: DedupStore,
                llm_provider, exam_style: ExamStyle = ExamStyle.GENERIC) -> tuple[list, list[dict]]:
    """Generate `count` records, each through the D1/D2/D3 dedup + quality gates
    with a shared retry budget of `script.MAX_ATTEMPTS` per record. Returns
    (verified_records, rejected_entries) — nothing silently dropped."""
    verified, rejected = [], []
    for i in range(count):
        rng = np.random.default_rng(seed + i)
        last_reason = "quality_gate_failed"
        last_attempt = None
        winner = None
        for _ in range(script.MAX_ATTEMPTS):
            attempt = script._build_attempt(rng, data_dir)
            last_attempt = attempt
            hashes = answer_hashes(family, attempt)
            if is_duplicate(store, hashes):
                last_reason = "duplicate"
                continue
            if not script._quality_ok(attempt):
                last_reason = "quality_gate_failed"
                continue
            winner = (attempt, hashes)
            break

        if winner is not None:
            attempt, hashes = winner
            verified.append(script._finalize_record(attempt, llm_provider, exam_style))
            store.record(attempt["question_id"], *hashes)
        else:
            rejected.append({
                "question_id": last_attempt["question_id"],
                "family": family,
                "params": last_attempt["realized_params"],
                "correct_letter": last_attempt["correct_letter"],
                "rejection_reason": last_reason,
                "image_dir": os.path.join("images", last_attempt["question_id"]),
            })
    return verified, rejected


def run_gated(script, family: str, args, data_dir: str, store_path: str, *, rejected_filename: str,
              report_label: str, headline: str, cell_key_fn=None) -> None:
    """Gated batch + append records/rejections + scorecard + diversity warning."""
    store = DedupStore(store_path)
    start = time.time()
    verified, rejected = gated_batch(script, family, args.count, args.seed, data_dir, store, get_llm_provider())
    elapsed = time.time() - start

    with open(args.output, "a") as f:
        for record in verified:
            f.write(record.model_dump_json() + "\n")
    with open(os.path.join(data_dir, "records", rejected_filename), "a") as f:
        for entry in rejected:
            f.write(json.dumps(entry, default=str) + "\n")

    difficulty_counts: dict[int, int] = defaultdict(int)
    subtype_difficulty_counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    rule_counts: dict[str, int] = defaultdict(int)
    verified_image_paths, verified_dicts = [], []
    for record in verified:
        difficulty_counts[record.difficulty] += 1
        subtype_difficulty_counts[record.sub_type][record.difficulty] += 1
        for rule in record.distractor_rules:
            rule_counts[rule] += 1
        verified_image_paths.append(os.path.join(data_dir, record.image_paths.options[record.correct_option]))
        verified_dicts.append(json.loads(record.model_dump_json()))

    rejected_duplicate = sum(1 for r in rejected if r["rejection_reason"] == "duplicate")
    rejected_quality = sum(1 for r in rejected if r["rejection_reason"] == "quality_gate_failed")
    scorecard = build_scorecard(
        attempted=args.count,
        verified=len(verified),
        flagged_vlm_disagreement=0,
        rejected_duplicate=rejected_duplicate,
        rejected_quality=rejected_quality,
        difficulty_counts=dict(difficulty_counts),
        subtype_difficulty_counts={k: dict(v) for k, v in subtype_difficulty_counts.items()},
        rule_counts=dict(rule_counts),
        elapsed_seconds=elapsed,
    )
    _, html_path = write_report(scorecard, os.path.join(data_dir, "reports"),
                                verified_image_paths=verified_image_paths, label=report_label)

    gate_kwargs = {"cell_key_fn": cell_key_fn} if cell_key_fn else {}
    gate_passed, gate_reasons = check_diversity_gate(verified_dicts, args.count, len(verified), **gate_kwargs)
    if not gate_passed:
        print(f"DIVERSITY GATE WARNING: {'; '.join(gate_reasons)}")
    print(
        f"{headline}: {len(verified)}/{args.count} verified "
        f"(duplicate={rejected_duplicate}, quality={rejected_quality}) -> {args.output}"
    )
    print(f"Scorecard: {html_path}")


def run_ungated(script, family: str, args, data_dir: str) -> None:
    """No dedup/quality gate: every built candidate is written."""
    llm_provider = get_llm_provider()
    rng = np.random.default_rng(args.seed)
    with open(args.output, "w") as f:
        for i in range(args.count):
            record = script._finalize_record(script._build_attempt(rng, data_dir), llm_provider, ExamStyle.GENERIC)
            f.write(record.model_dump_json() + "\n")
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{args.count}")
    print(f"Wrote {args.count} {family} records to {args.output}")
