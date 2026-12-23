"""Generate NEW, geometry-verified questions from retrieved examples.

The LLM only proposes `params` JSON (the same reproducible recipe every corpus record
stores). The geometry engine in rag/geometry validates it and computes the correct
answer; distractors, rendering, dedup + quality gates then run exactly as in the batch
scripts. The LLM never decides an answer and never draws anything.

Flow: examples' params -> LLM -> validate -> (re-prompt with errors) -> build + gate
      -> random-sampler fallback for whatever is still missing -> records -> ingest.
"""
import hashlib
import json
import math
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openai

GEOMETRY_DIR = Path(__file__).resolve().parent / "geometry"
sys.path[:0] = [str(GEOMETRY_DIR), str(GEOMETRY_DIR / "scripts")]

import generate_fold_punch_batch as fp_script  # noqa: E402
import generate_mirror_water_batch as mw_script  # noqa: E402
import generate_rotation_series_batch as rs_script  # noqa: E402
from batch_common import answer_hashes, is_duplicate  # noqa: E402
from engine.fold_punch.geometry import (  # noqa: E402
    AXES, MAX_HOLES, SIDES, Fold, InvalidFoldError, Layer, apply_fold, build,
    describe_params, outline, unit_square,
)
from engine.fold_punch.sampler import sample_punches, candidate_folds  # noqa: E402
from engine.mirror_water.figures import (  # noqa: E402
    MAX_VERTICES, MIN_AREA, MIN_ASYMMETRY, MIN_EDGE_LENGTH, MIN_VERTICES, USABLE_FIGURE_IDS, symmetry_scores,
)
from engine.mirror_water.geometry import AXIS_OFFSET_RANGE, FIGURES, MIRROR_AXES  # noqa: E402
from engine.rotation_series.geometry import ROTATION_DIRECTIONS, ROTATION_STEPS, SEQUENCE_LENGTHS  # noqa: E402
from evaluate.option_similarity import option_issues  # noqa: E402
from evaluate.store import DedupStore, default_store_path  # noqa: E402
from providers.factory import get_llm_provider  # noqa: E402
from schemas.record import ExamStyle  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

from rag import ask, user_repetition  # noqa: E402

# Same root the corpus images + dedup stores live in (and the API serves at /data), so
# new questions are deduped against the whole corpus and render in the UI immediately.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RECORDS_DIR = DATA_DIR / "records"
LLM_ROUNDS = 3  # first ask + 2 re-prompts carrying the validation/gate errors
DISTRACTOR_REDRAWS = 4  # same params, fresh distractors, when only the options failed the checks

FIGURE_BOX = (0.15, 0.40)  # envelope every hand-designed / procedural figure sits in

SCRIPTS = {"fold_punch": fp_script, "mirror_water": mw_script, "rotation_series": rs_script}
STORE_PATHS = {
    "fold_punch": default_store_path(str(DATA_DIR)),
    "mirror_water": mw_script.default_mirror_water_store_path(str(DATA_DIR)),
    "rotation_series": rs_script.default_rotation_series_store_path(str(DATA_DIR)),
}

FAMILY_SPECS = {
    "fold_punch": f"""fold_punch: a square sheet is folded in stages (one panel X, Y, ... per stage), punched, then unfolded.
Difficulty follows the exam pattern:
- easy (1-2): 2-3 SYMMETRICAL folds, one fold per stage, 2-3 punches (2 only rarely).
- moderate (3): 2 stages of 1-2 folds (2-3 folds in all), at least one ASYMMETRICAL fold, 2-3 punches.
- difficult (4-5): stage 1 has 2 folds, stage 2 has 1-2 folds, at least two ASYMMETRICAL folds, 3-4 punches.
params = {{
  "stages": [[fold, ...], [fold, ...], ...],  // 2-4 folds in all, 1-2 folds per stage
  "punch_count": 2-4  // the engine places the punches cleanly on the final folded paper
}}
fold = {{"axis": one of {list(AXES)}, "at": number, "fold_from": side}}
Rules:
- One coordinate frame throughout: the unfolded sheet is [0,1]x[0,1]; a folded flap simply lies on top of the paper
  at its mirrored position, so the folded paper is always a region inside [0,1]x[0,1].
- Crease: vertical x = at; horizontal y = at; diagonal_main y - x = at (parallel to bottom-left->top-right, at=0 is
  the square's diagonal); diagonal_anti x + y = at (parallel to top-left->bottom-right, at=1 is the other diagonal).
- fold_from = the side that is lifted and folded over: {"; ".join(f"{a}: {'|'.join(s)}" for a, s in SIDES.items())}.
  It must be no bigger than the part it lands on (it may not stick out past the paper).
- SYMMETRICAL fold: the crease is a symmetry line of the CURRENT paper, so the flap exactly covers the other side
  (square: x=0.5, y=0.5, y-x=0 or x+y=1; after folding the right half onto the left the paper is [0,0.5]x[0,1],
  whose middle lines are x=0.25 and y=0.5). ASYMMETRICAL fold: an off-centre crease (e.g. x=0.65 folding "right")
  or a corner fold (e.g. diagonal_anti at=1.5 folding "top_right"): only part of the paper gets doubled.
- You only choose the folds. Do not work out holes or simulate the geometry in detail: the engine checks every fold
  and, if one is invalid, replies with the paper's shape at that point and folds that would work there.
  Keep at most {MAX_HOLES} holes in total in mind: each punch makes one hole per paper layer under it.""",
    "mirror_water": f"""mirror_water: an asymmetric figure and a dashed mirror line; the answer is its reflection.
params = {{
  "figure_source": "hand_designed"|"procedural",
  "figure_id": one of {list(USABLE_FIGURE_IDS)} (hand_designed) or "procedural",
  "original_points": [[x, y], ...],  // procedural only: {MIN_VERTICES}-{MAX_VERTICES} vertices of a simple polygon (hand_designed: omit)
  "axis": one of {list(MIRROR_AXES)},
  "axis_offset": float in [{AXIS_OFFSET_RANGE[0]}, {AXIS_OFFSET_RANGE[1]}] for vertical/horizontal, 0 for diagonals
}}
Hand-designed figures x axes are mostly used already, so prefer NEW procedural figures.
Rules for procedural figures: every vertex inside [{FIGURE_BOX[0]},{FIGURE_BOX[1]}]^2, non-self-intersecting, area >= {MIN_AREA},
every edge >= {MIN_EDGE_LENGTH}, and clearly ASYMMETRIC: no mirror symmetry and no rotational symmetry about its own
centre (it must differ by >= {int(MIN_ASYMMETRY * 100)}% of its area from every flip/rotation of itself), otherwise options collide.""",
    "rotation_series": f"""rotation_series: 3-4 panels of an asymmetric figure rotating by a fixed step about its own centroid; the answer is the next panel.
params = {{
  "figure_source": "hand_designed"|"procedural",
  "figure_id": one of {list(USABLE_FIGURE_IDS)} (hand_designed) or "procedural",
  "original_points": [[x, y], ...],  // procedural only: {MIN_VERTICES}-{MAX_VERTICES} vertices (hand_designed: omit)
  "step_degrees": one of {list(ROTATION_STEPS)},
  "direction": one of {list(ROTATION_DIRECTIONS)},
  "sequence_length": one of {list(SEQUENCE_LENGTHS)}
}}
Prefer NEW procedural figures (hand-designed combinations are mostly used already). They follow the same rules as
mirror_water (inside [{FIGURE_BOX[0]},{FIGURE_BOX[1]}]^2, simple, clearly asymmetric: no mirror or rotational symmetry).""",
}

SYSTEM_PROMPT = """You design parameters for NEW geometric-reasoning exam questions. You do NOT \
write the question, draw anything, or choose the answer: a deterministic geometry engine takes \
your params, computes the correct answer, builds the wrong options, and renders the images.

Your only job is to output valid, varied params in the exact JSON schema of each family below.
- Study the example records' params to see realistic values, then choose DIFFERENT values: do not \
copy an example's params, and vary the new questions from each other too.
- Only use the families present in the examples.
- Invalid params are rejected by the engine and sent back to you with the error.
- Output ONLY a JSON object, no prose, no markdown fences:
{"questions": [{"family": "<family>", "params": {...}}, ...]}"""


def _round(obj, nd=3):
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, list):
        return [_round(x, nd) for x in obj]
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    return obj


RECENT_AVOID_LINES = 10  # newest past questions listed verbatim; the rest only via the coverage digest


def build_context(examples, count, history=()):
    """The user message: per-family schema + each example's real params + the ask, plus
    (when signed in) the user's previously generated questions, which must not be repeated."""
    families = [f for f, _ in Counter(e["family"] for e in examples).most_common()]
    specs = "\n\n".join(FAMILY_SPECS[f] for f in families)
    lines = [
        f"[{i}] family={e['family']} sub_type={e['sub_type']} difficulty={e['difficulty']}\n"
        f"    params: {json.dumps(_round(e['params']))}"
        for i, e in enumerate(examples, start=1)
    ]
    # The prompt stays the same size however long the history gets: the newest few verbatim,
    # plus a per-family coverage digest of everything. The gate still checks the FULL history.
    avoid = [user_repetition.summary(f, p) for f, p in history if f in families][:RECENT_AVOID_LINES]
    digest = [d for d in (user_repetition.coverage(f, history) for f in families) if d]
    avoid_block = ("\n\nThis user already generated questions; do NOT repeat them (no same folds, no same figure "
                   "with the same axis or rotation, no turned or flipped copy). Newest:\n- " + "\n- ".join(avoid)
                   + "\nCoverage of their whole history, steer to the least-used choices:\n- " + "\n- ".join(digest)
                   ) if avoid else ""
    return (f"Family schemas:\n{specs}\n\nExample records:\n" + "\n".join(lines) + avoid_block
            + f"\n\nPropose params for {count} new question(s), spread across these families: {families}.")


# ---- validation: LLM params -> normalized params the engine accepts (or ValueError) ----

def _num(v, name):
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
        raise ValueError(f"{name} must be a number, got {v!r}")
    return float(v)


def _point(p, name):
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        raise ValueError(f"{name} must be [x, y], got {p!r}")
    return (_num(p[0], name), _num(p[1], name))


def _choice(v, allowed, name):
    if v not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}, got {v!r}")
    return v


def _validate_figure(p):
    source = _choice(p.get("figure_source"), ("hand_designed", "procedural"), "figure_source")
    if source == "hand_designed":
        figure_id = _choice(p.get("figure_id"), USABLE_FIGURE_IDS, "figure_id")
        return figure_id, source, [list(pt) for pt in FIGURES[figure_id]]
    pts = [_point(pt, "original_points") for pt in p.get("original_points") or []]
    if not MIN_VERTICES <= len(pts) <= MAX_VERTICES:
        raise ValueError(f"original_points needs {MIN_VERTICES}-{MAX_VERTICES} vertices, got {len(pts)}")
    lo, hi = FIGURE_BOX
    if any(not (lo <= c <= hi) for pt in pts for c in pt):
        raise ValueError(f"every original_points coordinate must be within [{lo}, {hi}]")
    poly = Polygon(pts)
    if not poly.is_valid:
        raise ValueError("original_points polygon self-intersects")
    if poly.area < MIN_AREA:
        raise ValueError(f"figure area {poly.area:.4f} < {MIN_AREA}")
    edges = [math.dist(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    if min(edges) < MIN_EDGE_LENGTH:
        raise ValueError(f"an edge is {min(edges):.3f} long, must be >= {MIN_EDGE_LENGTH}")
    scores = symmetry_scores(poly)
    worst = min(scores, key=scores.get)
    if scores[worst] < MIN_ASYMMETRY:
        raise ValueError(f"figure is too symmetric: it differs from {worst} by only {scores[worst]:.0%} of its area "
                         f"(need >= {MIN_ASYMMETRY:.0%}); make it irregular - uneven vertex distances from the centre, "
                         f"uneven angles, e.g. one long spike or notch on one side only")
    return "procedural", source, [list(pt) for pt in pts]


def validate_mirror_water(p):
    figure_id, source, pts = _validate_figure(p)
    axis = _choice(p.get("axis"), MIRROR_AXES, "axis")
    offset = 0.0
    if axis in ("vertical", "horizontal"):
        offset = _num(p.get("axis_offset", 0.0), "axis_offset")
        if not AXIS_OFFSET_RANGE[0] <= offset <= AXIS_OFFSET_RANGE[1]:
            raise ValueError(f"axis_offset must be within {list(AXIS_OFFSET_RANGE)}, got {offset}")
    return {"figure_id": figure_id, "figure_source": source, "axis": axis,
            "axis_offset": offset, "original_points": pts}


def validate_rotation_series(p):
    figure_id, source, pts = _validate_figure(p)
    return {"figure_id": figure_id, "figure_source": source,
            "step_degrees": _choice(p.get("step_degrees"), ROTATION_STEPS, "step_degrees"),
            "direction": _choice(p.get("direction"), ROTATION_DIRECTIONS, "direction"),
            "sequence_length": _choice(p.get("sequence_length"), SEQUENCE_LENGTHS, "sequence_length"),
            "original_points": pts}


def validate_fold_punch(p):
    stages_in = p.get("stages")
    if not isinstance(stages_in, list) or not stages_in or not all(isinstance(st, list) and 1 <= len(st) <= 2 for st in stages_in):
        raise ValueError("stages must be a list of stages, each a list of 1-2 folds")
    stages = []
    for si, stage in enumerate(stages_in):
        folds = []
        for fi, f in enumerate(stage):
            name = f"stages[{si}][{fi}]"
            axis = _choice(f.get("axis") if isinstance(f, dict) else None, AXES, f"{name}.axis")
            folds.append(Fold(axis, _num(f.get("at"), f"{name}.at"),
                              _choice(f.get("fold_from"), SIDES[axis], f"{name}.fold_from")))
        stages.append(folds)
    n_folds = sum(len(st) for st in stages)
    if not 2 <= n_folds <= 4:
        raise ValueError(f"use 2-4 folds in all, got {n_folds}")
    points = [_point(pt, "punch_points") for pt in p.get("punch_points") or []]  # optional: explicit punches
    count = len(points) if points else p.get("punch_count")
    if count not in (2, 3, 4):
        raise ValueError(f"punch_count must be 2, 3 or 4, got {count!r}")
    layers = [Layer(unit_square(), np.eye(3))]
    for k, fold in enumerate(f for stage in stages for f in stage):
        try:
            layers, _ = apply_fold(layers, fold)
        except InvalidFoldError as exc:  # show the paper at that point and some folds that would work there
            options = candidate_folds(layers, True) + candidate_folds(layers, False)
            valid = [next(f.to_dict() for f in options if f.axis == axis) for axis in AXES if any(f.axis == axis for f in options)]
            raise ValueError(f"fold {k + 1}: {exc}; the paper before this fold is the polygon {_corners(layers)}; "
                             f"valid folds there include {valid}") from None
    if not points:  # the engine picks clean punch positions (deterministic for the same folds)
        seed = int(hashlib.sha256(json.dumps([[f.to_dict() for f in st] for st in stages]).encode()).hexdigest()[:8], 16)
        points = sample_punches(layers, count, np.random.default_rng(seed))
        if points is None:
            raise ValueError(f"there is no room for {count} clean punches on the final folded paper "
                             f"{_corners(layers)}: use fewer punches, or folds that leave a bigger final paper")
    try:
        geometry = build(stages, points)
    except ValueError as exc:
        raise ValueError(f"{exc}; the final folded paper is the polygon {_corners(layers)}") from None
    return describe_params(geometry)


def _corners(layers):
    return [[round(x, 3), round(y, 3)] for x, y in list(outline(layers).exterior.coords)[:-1]]


VALIDATORS = {"fold_punch": validate_fold_punch, "mirror_water": validate_mirror_water,
              "rotation_series": validate_rotation_series}


# ---- build + gate (same D1/D2/D3 dedup + quality checks as the batch scripts) ----

def _gate(family, attempt, store, seen=()):
    """Return None if the attempt is accepted (and recorded in the store), else the reason.
    `seen`: (family, params) this user generated before, plus this run's accepted ones."""
    hashes = answer_hashes(family, attempt)
    if is_duplicate(store, hashes):
        return ("duplicate of an existing question - change the figure (a new procedural shape is the surest way) "
                "or the axis/offset/step, not just a tiny value")
    repeat = user_repetition.repeat_reason(family, attempt["realized_params"], seen)
    if repeat:
        return f"repeat of this user's earlier question: it {repeat} - choose clearly different params"
    issues = option_issues(attempt["option_paths"], attempt["correct_letter"], family)
    if issues:
        return "options look alike: " + "; ".join(issues)
    if not SCRIPTS[family]._quality_ok(attempt):
        return "failed the quality gate (options not distinct or answer not unique)"
    store.record(attempt["question_id"], *hashes)
    return None


def _try_build(family, given, rng, store, seen=()):
    """Build + gate one candidate. Returns (attempt, None) or (None, reason); never leaves
    a rejected candidate's images behind in the shared image root. Option failures depend
    on the random distractor draw, not on the params, so those redraw distractors for the
    same params; a duplicate is decided by the params alone, so it returns at once."""
    for _ in range(DISTRACTOR_REDRAWS if given is not None else 1):
        try:
            attempt = SCRIPTS[family]._build_attempt(rng, str(DATA_DIR), given=given)
        except RuntimeError as exc:  # e.g. a tiny figure where no 3 distractors render distinctly
            reason = f"options look alike: {exc}"
            continue
        reason = _gate(family, attempt, store, seen)
        if not reason:
            return attempt, None
        shutil.rmtree(DATA_DIR / "images" / attempt["question_id"], ignore_errors=True)
        if reason.startswith(("duplicate", "repeat")):
            break
    return None, reason


def _parse_llm_json(text):
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise ValueError("no JSON object in the response")
    items = json.loads(match.group(0)).get("questions")
    if not isinstance(items, list):
        raise ValueError('response JSON has no "questions" list')
    return items


def _llm_round(messages, needed, usage):
    # ~200 tokens covers the largest params (a 7-vertex procedural figure or 4 folds), plus wrapper headroom.
    max_tokens = ask.max_tokens_for(300 + 250 * needed)
    completion = ask._get_client().chat.completions.create(
        model=ask.OPENROUTER_MODEL, messages=messages, max_tokens=max_tokens)
    usage["llm_calls"] += 1
    if completion.usage:
        usage["prompt_tokens"] += completion.usage.prompt_tokens or 0
        usage["completion_tokens"] += completion.usage.completion_tokens or 0
    choice = completion.choices[0]
    if choice.finish_reason == "length":
        raise ValueError(f"reply cut off at max_tokens={max_tokens} (the model ran out of room)")
    return choice.message.content


def generate(examples, count=3, seed=None, history=()):
    """examples: retrieved records, each with family/sub_type/difficulty/params.
    history: (family, params) of questions the signed-in user generated before; new
    questions must not repeat them (rag.user_repetition), nor each other.
    Returns {"records": [Record dict...], "log": [...], "prompt": {...}, "model": str, "usage": {...}}."""
    count = max(1, min(count, 10))
    families = sorted({e["family"] for e in examples} & set(SCRIPTS))
    if not families:
        return {"records": [], "log": ["no supported-family examples given"], "prompt": None, "model": None}
    rng = np.random.default_rng(seed)
    stores = {f: DedupStore(STORE_PATHS[f]) for f in families}
    accepted, log = [], []  # accepted: (family, attempt, origin)
    usage = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    started = time.time()

    seen = list(history)
    user_message = build_context(examples, count, history)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message}]
    llm_ready = bool(ask.OPENROUTER_API_KEY and ask.OPENROUTER_MODEL)
    if not llm_ready:
        log.append("LLM not configured (VISUAL_RAG_OPENROUTER_API_KEY / _MODEL) - using the random sampler only")

    for round_no in range(1, LLM_ROUNDS + 1 if llm_ready else 1):
        needed = count - len(accepted)
        if needed <= 0:
            break
        try:
            raw = _llm_round(messages, needed, usage)
        except (openai.APIError, ValueError) as exc:  # credits, rate limit, outage, cut-off: use the sampler
            log.append(f"round {round_no}: LLM call failed ({type(exc).__name__}: {str(exc)[:200]}) - stopping LLM rounds")
            break
        messages.append({"role": "assistant", "content": raw})
        errors = []
        try:
            items = _parse_llm_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            items, errors = [], [f"could not parse your output: {exc}"]
        for i, item in enumerate(items[:needed], start=1):
            family = item.get("family") if isinstance(item, dict) else None
            try:
                if family not in families:
                    raise ValueError(f"family must be one of {families}, got {family!r}")
                given = VALIDATORS[family](item.get("params") or {})
            except ValueError as exc:
                errors.append(f"question {i} ({family}): {exc}")
                continue
            attempt, reason = _try_build(family, given, rng, stores[family], seen)
            if reason:
                errors.append(f"question {i} ({family}): {reason}")
            else:
                accepted.append((family, attempt, "llm"))
                seen.append((family, attempt["realized_params"]))
        log.append(f"round {round_no}: {len(items)} proposed, {count - len(accepted)} still needed, errors: {errors}")
        still = count - len(accepted)
        if still > 0:
            messages.append({"role": "user", "content":
                             "These were rejected:\n- " + "\n- ".join(errors or ["(too few questions returned)"])
                             + f"\n\nPropose {still} more question(s) with corrected, different params. Same JSON format."})

    # Fallback: random sampler for anything the LLM couldn't fill (same retry budget as the scripts).
    for i in range(count - len(accepted)):
        family = families[i % len(families)]
        for _ in range(SCRIPTS[family].MAX_ATTEMPTS):
            attempt, reason = _try_build(family, None, rng, stores[family], seen)
            if attempt:
                accepted.append((family, attempt, "random_fallback"))
                seen.append((family, attempt["realized_params"]))
                break
        else:
            log.append(f"random fallback for {family} failed {SCRIPTS[family].MAX_ATTEMPTS} times ({reason})")

    llm_provider = get_llm_provider()
    records = []
    for family, attempt, origin in accepted:
        record = SCRIPTS[family]._finalize_record(attempt, llm_provider, ExamStyle.GENERIC)
        record.tags.append(f"params_{origin}")
        records.append(json.loads(record.model_dump_json()))
    usage["seconds"] = round(time.time() - started, 1)
    return {"records": records, "log": log, "model": ask.OPENROUTER_MODEL if llm_ready else None,
            "prompt": {"system": SYSTEM_PROMPT, "user": user_message}, "usage": usage}


def write_records(records):
    """Append to a per-run JSONL in data/records (the file `rag.ingest` takes)."""
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = RECORDS_DIR / f"llm_generated_{ts}.jsonl"
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


if __name__ == "__main__":
    import argparse

    from rag import retrieve
    from rag.ingest import ingest

    ap = argparse.ArgumentParser(description="Generate verified questions styled after a search")
    ap.add_argument("query")
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-ingest", action="store_true")
    args = ap.parse_args()
    examples = retrieve.search(args.query, top_k=args.top_k)
    result = generate(examples, count=args.count)
    print("\n".join(result["log"]))
    if result["records"]:
        path = write_records(result["records"])
        print(f"wrote {len(result['records'])} records -> {path}")
        for r in result["records"]:
            print(" ", r["question_id"], r["family"], r["sub_type"], r["tags"][-1])
        if not args.no_ingest:
            ingest(path)
