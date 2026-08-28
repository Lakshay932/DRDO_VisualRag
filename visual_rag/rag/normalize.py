"""Phase 1: construct real embedding_text from params + tags + difficulty.

Reads the raw per-family JSONLs (repo root data/records/), writes
visual_rag/data/corpus.jsonl with a genuinely descriptive embedding_text
per record, keeping the stub in stub_text_original for traceability.
"""
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORDS_DIR = REPO_ROOT / "data" / "records"
IMAGES_ROOT = REPO_ROOT / "data"  # image_paths in the JSONL are already "images/<uuid>/..."
OUT_DIR = Path(__file__).resolve().parents[1] / "data"
CORPUS_PATH = OUT_DIR / "corpus.jsonl"
MISSING_PATH = OUT_DIR / "missing_images.txt"


def _fold_punch(p):
    base = (f"paper folding and punching, {p['fold_count']} folds "
            f"{' '.join(p['axis_sequence'])}, {p['punch_count']} punches, "
            f"{p['start_shape']} sheet")
    shapes = p.get("punch_shapes")
    if shapes:
        kinds = sorted({s["kind"] for s in shapes if "kind" in s})
        if kinds:
            base += f", punch shapes {' '.join(kinds)}"
    return base


def _mirror_water(p):
    offset_bucket = "centered" if abs(p.get("axis_offset", 0)) < 0.03 else "offset"
    return (f"mirror water image, {p['figure_id']} figure, "
            f"{p['axis']} axis reflection, {offset_bucket} axis")


def _rotation_series(p):
    return (f"rotation series, {p['figure_id']} figure, {p['sequence_length']} "
            f"steps of {p['step_degrees']} degrees {p['direction']}")


def _generic(p):
    parts = [f"{k} {v}" for k, v in p.items()
             if isinstance(v, (str, int, float))]
    return ", ".join(parts)


TEMPLATES = {
    "fold_punch": _fold_punch,
    "mirror_water": _mirror_water,
    "rotation_series": _rotation_series,
}


def text_for(rec):
    fn = TEMPLATES.get(rec["family"])
    if fn is None:
        log.warning("No template for family %r — using generic fallback. "
                    "Add one to TEMPLATES for better retrieval.", rec["family"])
        fn = _generic
    base = fn(rec["params"])
    return f"{base}, difficulty {rec['difficulty']}, {' '.join(rec['tags'])}"


def check_images(rec, missing):
    ip = rec["image_paths"]
    paths = [ip["question"]] + list(ip["options"].values())
    ok = True
    for rel in paths:
        if not (IMAGES_ROOT / rel).exists():
            missing.append(f"{rec['question_id']}: {rel}")
            ok = False
    return ok


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    n = 0
    with open(CORPUS_PATH, "w") as out:
        for jsonl_file in sorted(RECORDS_DIR.glob("*.jsonl")):
            for line in open(jsonl_file):
                rec = json.loads(line)
                check_images(rec, missing)
                rec["stub_text_original"] = rec["embedding_text"]
                rec["embedding_text"] = text_for(rec)
                out.write(json.dumps(rec) + "\n")
                n += 1

    MISSING_PATH.write_text("\n".join(missing) + ("\n" if missing else ""))
    log.info("Wrote %d records to %s", n, CORPUS_PATH)
    log.info("%d missing image paths logged to %s", len(missing), MISSING_PATH)


if __name__ == "__main__":
    main()
