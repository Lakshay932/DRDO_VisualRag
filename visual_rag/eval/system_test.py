"""End-to-end system test + evaluation of the running Visual RAG system.

Needs Postgres and the API (`uvicorn rag.api:app --port 8000`) running. Writes
data/evaluation/system_test.json and prints a summary. `--skip-llm` skips the
three live /generate calls (each takes 1-3 minutes on the free model and adds
the generated questions to the corpus, like any /generate call). `--user U
--password P` adds the sign-in and per-user history checks.
"""
import argparse
import importlib.metadata as md
import itertools
import json
import platform
import random
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import psycopg
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "rag" / "geometry")]
from engine.fold_punch.geometry import SIDES, crease_value, from_params, reflect_point, stages_from_params  # noqa: E402
from engine.mirror_water.geometry import mirror_line_for_axis  # noqa: E402
from engine.mirror_water.geometry import reconstruct_geometry_from_points as mw_rebuild  # noqa: E402
from engine.rotation_series.geometry import reconstruct_geometry_from_points as rs_rebuild  # noqa: E402
from evaluate.dedup import canonical_asymmetric_geometry_hash, canonical_geometry_hash  # noqa: E402
from render import fold_punch as fp_render, mirror_water as mw_render, rotation_series as rs_render  # noqa: E402

from rag.dedup import check_duplicate  # noqa: E402
from rag.option_audit import audit  # noqa: E402
from rag.retrieve import DSN  # noqa: E402

API = "http://127.0.0.1:8000"
IMAGES = ROOT.parent / "data"
CORPUS = ROOT / "data" / "corpus.jsonl"
OUT = ROOT / "data" / "evaluation" / "system_test.json"


def timed(fn, *a, **kw):
    t = time.time()
    out = fn(*a, **kw)
    return out, round(time.time() - t, 3)


def environment():
    with psycopg.connect(DSN) as conn:
        pg = conn.execute("SHOW server_version").fetchone()[0]
        vec = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        fams = dict(conn.execute("SELECT family, count(*) FROM questions GROUP BY 1 ORDER BY 1").fetchall())
        missing = conn.execute("SELECT count(*) FROM questions WHERE text_vec IS NULL OR image_vec IS NULL").fetchone()[0]
        subtypes = conn.execute("SELECT count(DISTINCT sub_type) FROM questions").fetchone()[0]
    pkgs = {p: md.version(p) for p in ("fastapi", "uvicorn", "psycopg", "pgvector", "sentence-transformers", "open_clip_torch",
                                         "torch", "shapely", "numpy", "scipy", "pillow", "openai", "streamlit", "pydantic")}
    return {"python": platform.python_version(), "os": f"{platform.system()} {platform.release()} {platform.machine()}",
            "postgres": pg, "pgvector": vec, "rows_by_family": fams, "rows_total": sum(fams.values()),
            "distinct_sub_types": subtypes, "rows_missing_a_vector": missing, "packages": pkgs}


RENDER_TOLERANCE_PX = 5  # coordinates are stored rounded, so an edge pixel can rasterise differently


def _pixel_diff(image, path):
    a = np.asarray(image.convert("RGB")).astype(int)
    return int((np.abs(a - np.asarray(Image.open(path).convert("RGB")).astype(int)).sum(-1) > 0).sum())


def answer_rederivation(corpus):
    """Rebuild every record's answer from its stored params and re-render it. The
    keyed correct option must match the re-render (exactly, or within a few edge
    pixels of rasterisation noise) and be the closest of the four options; anything
    else would mean an answer key that drifted from its geometry."""
    result = {}
    for family in ("fold_punch", "mirror_water", "rotation_series"):
        exact = near = 0
        wrong = []
        for r in (r for r in corpus if r["family"] == family):
            p = r["params"]
            if family == "fold_punch":
                image = fp_render.render_option_image(from_params(p).answer_points)
            elif family == "mirror_water":
                g = mw_rebuild(p["original_points"], p["axis"], p["axis_offset"])
                image = mw_render.render_option_image(g.answer, mirror_line_for_axis(p["axis"], p["axis_offset"]))
            else:
                g = rs_rebuild(p["original_points"], p["step_degrees"], p["direction"], p["sequence_length"])
                image = rs_render.render_option_image(g.answer)
            diffs = {letter: _pixel_diff(image, IMAGES / path) for letter, path in r["image_paths"]["options"].items()}
            key = r["correct_option"]
            if diffs[key] == 0:
                exact += 1
            elif diffs[key] <= RENDER_TOLERANCE_PX and min(diffs, key=diffs.get) == key:
                near += 1
            else:
                wrong.append({"id": r["question_id"], "diffs": diffs})
        result[family] = {"checked": exact + near + len(wrong), "pixel_identical": exact,
                          "within_edge_noise": near, "wrong_key": len(wrong), "wrong_examples": wrong[:5]}
    return result


def fold_brute_force(corpus):
    """Independent check of the fold engine: enumerate every combination of mirror
    images of each punch and keep those that fold back onto the punch."""
    def forward(q, folds):
        for f in folds:
            if (crease_value(f.axis, q) > f.at) == (f.fold_from == SIDES[f.axis][1]):
                q = reflect_point(q, f.line())
        return q

    checked = mismatched = 0
    for r in (r for r in corpus if r["family"] == "fold_punch"):
        folds = [f for st in stages_from_params(r["params"]) for f in st]
        expect = set()
        for pt in r["params"]["punch_points"]:
            for combo in itertools.product((0, 1), repeat=len(folds)):
                q = tuple(pt)
                for f, c in zip(reversed(folds), reversed(combo)):
                    if c:
                        q = reflect_point(q, f.line())
                if 0 < q[0] < 1 and 0 < q[1] < 1 and np.allclose(forward(q, folds), pt, atol=1e-7):
                    expect.add((round(q[0], 6), round(q[1], 6)))
        checked += 1
        mismatched += expect != set(map(tuple, from_params(r["params"]).answer_points))
    return {"checked": checked, "mismatched": mismatched}


def dedup_checks(corpus):
    hashes = Counter()
    for r in corpus:
        p = r["params"]
        if r["family"] == "fold_punch":
            hashes[("fold_punch", canonical_geometry_hash(from_params(p).answer_points))] += 1
        elif r["family"] == "mirror_water":
            g = mw_rebuild(p["original_points"], p["axis"], p["axis_offset"])
            hashes[("mirror_water", canonical_asymmetric_geometry_hash(list(g.answer.exterior.coords)[:-1]))] += 1
    rng = random.Random(0)
    sample = rng.sample(corpus, 20)
    copies_flagged = sum(check_duplicate({**r, "question_id": str(uuid.uuid4())})["is_duplicate"] for r in sample)
    originals_flagged = sum(check_duplicate(r)["is_duplicate"] for r in sample)
    return {"answer_geometry_collisions": sum(n - 1 for n in hashes.values() if n > 1),
            "copy_with_new_id_flagged": f"{copies_flagged}/20", "original_record_flagged_against_others": f"{originals_flagged}/20"}


def auth_checks(user, password):
    """Sign-in, the per-user history endpoint and the do-not-repeat prompt block."""
    out = {"wrong_password": requests.post(f"{API}/login", json={"username": user, "password": password + "x"}).status_code,
           "history_without_token": requests.get(f"{API}/my/generated").status_code}
    r = requests.post(f"{API}/login", json={"username": user, "password": password})
    out["login"] = r.status_code
    headers = {"Authorization": f"Bearer {r.json()['token']}"}
    hist = requests.get(f"{API}/my/generated", headers=headers)
    out["history"] = {"status": hist.status_code, "questions": len(hist.json()["questions"])}
    if hist.json()["questions"]:
        ids = [hist.json()["questions"][0]["question_id"]]
        prompt = requests.post(f"{API}/generate/prompt", json={"question_ids": ids, "count": 1}, headers=headers).json()["user"]
        out["prompt_has_do_not_repeat_list"] = "Do NOT repeat them" in prompt
    requests.post(f"{API}/logout", headers=headers)
    out["history_after_logout"] = requests.get(f"{API}/my/generated", headers=headers).status_code
    return out


def api_checks(skip_llm):
    out = {}
    (r, out["health_s"]) = timed(requests.get, f"{API}/health")
    out["health"] = r.json()
    for page in ("index.html", "search.html"):
        out[f"page_{page}"] = requests.get(f"{API}/{page}").status_code
    searches = {}
    for q, filters in [("easy 2 symmetrical folds then 3 punches", {"family": "fold_punch"}),
                       ("arrow reflected across a horizontal mirror line", None),
                       ("45 degree clockwise rotation series", {"family": "rotation_series", "difficulty": 3})]:
        (r, s) = timed(requests.post, f"{API}/search", json={"query": q, "filters": filters, "top_k": 5})
        res = r.json()["results"]
        searches[q] = {"seconds": s, "top5": [f"{x['family']}/{x['sub_type']}" for x in res],
                       "filters_respected": all((not filters) or all(x[k] == v for k, v in filters.items()) for x in res)}
    out["search"] = searches
    ids = [x["question_id"] for x in requests.post(f"{API}/search", json={"query": "moderate folds", "top_k": 6}).json()["results"]]
    for kind in ("paper", "answer_key"):
        (r, s) = timed(requests.post, f"{API}/export/{kind}", json={"question_ids": ids})
        out[f"export_{kind}"] = {"status": r.status_code, "is_pdf": r.content[:4] == b"%PDF", "bytes": len(r.content), "seconds": s}
    (r, s) = timed(requests.post, f"{API}/generate/prompt", json={"question_ids": ids, "count": 2})
    out["generate_prompt"] = {"status": r.status_code, "chars": len(r.json().get("user", "")), "seconds": s}
    if skip_llm:
        return out
    (r, s) = timed(requests.post, f"{API}/ask", json={"query": "How do these fold punch questions differ?", "top_k": 5})
    out["ask"] = {"status": r.status_code, "seconds": s, "model": r.json().get("model"), "answer_chars": len(r.json().get("answer", ""))}
    runs = []
    for family, query in [("fold_punch", "moderate folds with one off-centre fold"),
                          ("mirror_water", "procedural figure reflected across a vertical mirror line"),
                          ("rotation_series", "procedural rotating cw in steps of 30 degrees")]:
        ids = [x["question_id"] for x in requests.post(f"{API}/search", json={"query": query, "filters": {"family": family},
                                                                            "top_k": 6}).json()["results"]]
        (r, s) = timed(requests.post, f"{API}/generate", json={"question_ids": ids, "count": 3}, timeout=1800)
        d = r.json()
        runs.append({"family": family, "requested": 3, "seconds": s, "generated": len(d["generated"]),
                     "not_ingested": len(d["not_ingested"]), "origin": dict(Counter(g["origin"] for g in d["generated"])),
                     "llm_rounds": sum(line.startswith("round") for line in d["log"]), "usage": d.get("usage"), "log": d["log"]})
    out["generate"] = runs
    return out


def batch_smoke(tmp):
    shutil.rmtree(tmp, ignore_errors=True)  # fresh dedup store, or a re-run sees its own earlier questions as duplicates
    runs = {}
    for script, extra in [("generate_fold_punch_batch", ["--data-dir", tmp]), ("generate_mirror_water_batch", ["--gated"]),
                          ("generate_rotation_series_batch", ["--gated"])]:
        t = time.time()
        p = subprocess.run([sys.executable, f"scripts/{script}.py", "--count", "20", "--seed", "11",
                            "--output", f"{tmp}/{script}.jsonl", *extra],
                           cwd=ROOT / "rag" / "geometry", env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"},
                           capture_output=True, text=True)
        lines = [ln for ln in p.stdout.splitlines() if "verified" in ln or "Wrote" in ln]
        runs[script] = {"exit_code": p.returncode, "seconds": round(time.time() - t, 1), "summary": lines[-1] if lines else p.stderr[-300:]}
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--user", help="examiner account for the sign-in / history checks")
    ap.add_argument("--password")
    args = ap.parse_args()
    corpus = [json.loads(line) for line in open(CORPUS)]
    report = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    steps = [("environment", environment), ("answer_rederivation", lambda: answer_rederivation(corpus)),
             ("fold_brute_force", lambda: fold_brute_force(corpus)), ("dedup", lambda: dedup_checks(corpus)),
             ("option_audit", lambda: {k: v for k, v in audit([CORPUS]).items() if k != "flagged"}),
             ("api", lambda: api_checks(args.skip_llm)),
             *([("auth", lambda: auth_checks(args.user, args.password))] if args.user else []),
             ("batch_smoke", lambda: batch_smoke(str(ROOT / "rag" / "geometry" / "data")))]
    for name, fn in steps:
        print(f"== {name} ...", flush=True)
        report[name], report[f"{name}_seconds"] = timed(fn)
        print(json.dumps(report[name], indent=1, default=str)[:1500], flush=True)
    OUT.write_text(json.dumps(report, indent=1, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
