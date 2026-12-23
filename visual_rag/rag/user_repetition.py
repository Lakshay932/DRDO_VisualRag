"""Per-user repetition evaluator: a user's new generated questions must not repeat the
questions that same user generated before.

The global D1/D2/D3 gate already blocks exact duplicates across the whole bank. This
check is stricter, because an examiner who keeps generating would otherwise get
near-repeats: the same folds with the punches moved, an old item turned or flipped,
or the same figure reflected in the same axis at a slightly different offset.
It compares structure (params and answer geometry), not embeddings: SigLIP gives
distinct mirror / rotation items cosine 1.0, so an embedding threshold cannot tell a
repeat from a new question.

`repeat_reason(family, params, history)` returns None, or the reason the candidate
repeats one of `history` (a list of (family, params) the user generated before)."""
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "geometry"))
from engine.fold_punch.geometry import AXES, from_params  # noqa: E402
from engine.mirror_water.geometry import MIRROR_AXES  # noqa: E402
from engine.rotation_series.geometry import ROTATION_DIRECTIONS, ROTATION_STEPS  # noqa: E402
from evaluate.dedup import _DIHEDRAL_TRANSFORMS  # noqa: E402

HOLE_TOL = 0.06    # fold: answer holes this close (sheet = 1 x 1) count as the same hole
SHAPE_TOL = 0.03   # mirror / rotation: figure vertices this close count as the same figure
FOLD_AT_NDIGITS = 2


def _close_sets(a, b, tol):
    """Same number of points and every point of each set has a partner in the other within tol."""
    if len(a) != len(b):
        return False
    near = lambda p, pts: any(abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol for q in pts)  # noqa: E731
    return all(near(p, b) for p in a) and all(near(q, a) for q in b)


def _centred(points):
    cx = sum(x for x, _ in points) / len(points)
    cy = sum(y for _, y in points) / len(points)
    return [(x - cx, y - cy) for x, y in points]


def _folds(params):
    return [(f["axis"], round(f["at"], FOLD_AT_NDIGITS), f["fold_from"]) for stage in params["stages"] for f in stage]


@lru_cache(maxsize=20000)
def _answer_points(params_json):
    return tuple(map(tuple, from_params(json.loads(params_json)).answer_points))


def _holes(params):
    return _answer_points(json.dumps(params, sort_keys=True))


def _fold_reason(new, old):
    if _folds(new) == _folds(old):
        return "uses exactly the same folds as one you generated before (only the punches differ)"
    a = _holes(new)
    if old.get("hole_count", len(a)) != len(a):  # different hole count can never match: skip the simulation
        return None
    b = _holes(old)
    if any(_close_sets([t(*p) for p in a], b, HOLE_TOL) for t in _DIHEDRAL_TRANSFORMS):
        return "unfolds to the same hole pattern as one you generated before (or that pattern turned / flipped)"
    return None


def _mirror_reason(new, old):
    if new["axis"] == old["axis"] and _close_sets(_centred(new["original_points"]), _centred(old["original_points"]), SHAPE_TOL):
        return f"reflects the same figure in the same {new['axis']} axis as one you generated before (only the offset differs)"
    return None


def _rotation_reason(new, old):
    if (new["step_degrees"], new["direction"]) == (old["step_degrees"], old["direction"]) and \
            _close_sets(_centred(new["original_points"]), _centred(old["original_points"]), SHAPE_TOL):
        return (f"rotates the same figure by the same {new['step_degrees']} degrees {new['direction']} "
                "as one you generated before")
    return None


_CHECKS = {"fold_punch": _fold_reason, "mirror_water": _mirror_reason, "rotation_series": _rotation_reason}


def repeat_reason(family, params, history):
    check = _CHECKS.get(family)
    for old_family, old_params in history:
        if old_family != family:
            continue
        reason = check(params, old_params) if check else ("same params as one you generated before"
                                                          if params == old_params else None)
        if reason:
            return reason
    return None


def niche(family, params):
    """Coarse cell a question falls in (MAP-Elites style), used to steer the LLM to cells
    this user has not filled yet without listing every past question."""
    if family == "fold_punch":
        folds = _folds(params)
        return f"{len(folds)} folds ({'+'.join(sorted(a for a, _, _ in folds))}), {len(params['punch_points'])} punches"
    if family == "mirror_water":
        return f"figure {params.get('figure_id')}, {params['axis']} axis"
    if family == "rotation_series":
        return f"figure {params.get('figure_id')}, {params['step_degrees']} deg {params['direction']}"
    return family


def _choices(family, params):
    """(field, value) pairs whose least-used values are suggested to the LLM."""
    if family == "fold_punch":
        return [("fold axis", a) for a, _, _ in _folds(params)] + [("folds", len(_folds(params)))]
    if family == "mirror_water":
        return [("axis", params["axis"])]
    if family == "rotation_series":
        return [("step", params["step_degrees"]), ("direction", params["direction"])]
    return []


_ALL_CHOICES = {
    "fold_punch": [("fold axis", a) for a in AXES] + [("folds", n) for n in (2, 3, 4)],
    "mirror_water": [("axis", a) for a in MIRROR_AXES],
    "rotation_series": [("step", s) for s in ROTATION_STEPS] + [("direction", d) for d in ROTATION_DIRECTIONS],
}


def coverage(family, history, top=6):
    """Constant-size digest of ALL of a user's past questions in one family: the most-filled
    niches (steer away) and the least-used choices (steer towards). Grows with nothing but
    the family's option space, so the prompt stays small however long the history is."""
    past = [p for f, p in history if f == family]
    if not past:
        return ""
    cells = Counter(niche(family, p) for p in past).most_common(top)
    used = Counter(c for p in past for c in _choices(family, p))
    rare = sorted(_ALL_CHOICES.get(family, []), key=lambda c: used[c])[:4]
    return (f"{family}: {len(past)} past questions. Most-used niches (avoid): "
            + "; ".join(f"{c} x{n}" for c, n in cells)
            + (". Least-used choices (prefer): " + "; ".join(f"{k}={v} (used {used[(k, v)]}x)" for k, v in rare)
               if rare else ""))


def summary(family, params):
    """One short line per past question, for the LLM's 'do not repeat' list."""
    if family == "fold_punch":
        return f"fold_punch folds={_folds(params)}"
    if family == "mirror_water":
        return f"mirror_water figure={params.get('figure_id')} axis={params['axis']} points={params['original_points']}"
    if family == "rotation_series":
        return (f"rotation_series figure={params.get('figure_id')} step={params['step_degrees']} "
                f"{params['direction']} points={params['original_points']}")
    return f"{family} {params}"


if __name__ == "__main__":  # self-check
    fold = {"stages": [[{"axis": "vertical", "at": 0.5, "fold_from": "left"}],
                       [{"axis": "horizontal", "at": 0.5, "fold_from": "top"}]], "punch_points": [[0.7, 0.3]]}
    moved_punch = {**fold, "punch_points": [[0.8, 0.2]]}
    turned = {"stages": [[{"axis": "horizontal", "at": 0.5, "fold_from": "bottom"}],
                         [{"axis": "vertical", "at": 0.5, "fold_from": "left"}]], "punch_points": [[0.7, 0.7]]}
    other = {"stages": [[{"axis": "vertical", "at": 0.5, "fold_from": "left"}],
                        [{"axis": "horizontal", "at": 0.75, "fold_from": "top"}]], "punch_points": [[0.6, 0.3]]}
    hist = [("fold_punch", fold)]
    assert "same folds" in repeat_reason("fold_punch", moved_punch, hist)
    assert "hole pattern" in repeat_reason("fold_punch", turned, hist), repeat_reason("fold_punch", turned, hist)
    assert repeat_reason("fold_punch", other, hist) is None
    tri = [[0.1, 0.1], [0.4, 0.1], [0.1, 0.3]]
    mw = {"axis": "vertical", "axis_offset": 0.0, "original_points": tri}
    shifted = {"axis": "vertical", "axis_offset": 0.1, "original_points": [[x + 0.2, y + 0.1] for x, y in tri]}
    assert repeat_reason("mirror_water", shifted, [("mirror_water", mw)])
    assert repeat_reason("mirror_water", {**shifted, "axis": "horizontal"}, [("mirror_water", mw)]) is None
    rs = {"step_degrees": 45, "direction": "cw", "sequence_length": 4, "original_points": tri}
    assert repeat_reason("rotation_series", {**rs, "sequence_length": 5}, [("rotation_series", rs)])
    assert repeat_reason("rotation_series", {**rs, "direction": "ccw"}, [("rotation_series", rs)]) is None
    assert repeat_reason("fold_punch", fold, [("mirror_water", mw)]) is None
    assert "fold_punch: 1 past" in coverage("fold_punch", hist) and coverage("mirror_water", hist) == ""
    assert "axis=horizontal (used 0x)" in coverage("mirror_water", [("mirror_water", mw)])
    print("user_repetition self-check passed")
