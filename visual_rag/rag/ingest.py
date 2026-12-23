"""Phase 8: one-command incremental ingestion of a new JSONL into the live system.

python -m rag.ingest data/records/new_family.jsonl [--skip-dedup] [--force-reembed]

Idempotent: re-running on an already-ingested file adds nothing (added: 0).
"""
import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from rag.normalize import text_for
from rag.dedup import IMAGES_ROOT, check_duplicate
from rag.retrieve import DSN, encode_image, encode_text

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

RAG_DATA = Path(__file__).resolve().parents[1] / "data"
CORPUS_PATH = RAG_DATA / "corpus.jsonl"
REPORTS_DIR = RAG_DATA / "ingest_reports"

UPSERT_SQL = """
INSERT INTO questions (
    question_id, family, sub_type, difficulty, exam_style, tags,
    correct_option, stem, explanation, embedding_text, image_dir,
    params, created_at, text_vec, image_vec
) VALUES (
    %(question_id)s, %(family)s, %(sub_type)s, %(difficulty)s, %(exam_style)s, %(tags)s,
    %(correct_option)s, %(stem)s, %(explanation)s, %(embedding_text)s, %(image_dir)s,
    %(params)s, %(created_at)s, %(text_vec)s, %(image_vec)s
)
ON CONFLICT (question_id) DO UPDATE SET
    family = EXCLUDED.family, sub_type = EXCLUDED.sub_type, difficulty = EXCLUDED.difficulty,
    exam_style = EXCLUDED.exam_style, tags = EXCLUDED.tags, correct_option = EXCLUDED.correct_option,
    stem = EXCLUDED.stem, explanation = EXCLUDED.explanation, embedding_text = EXCLUDED.embedding_text,
    image_dir = EXCLUDED.image_dir, params = EXCLUDED.params, created_at = EXCLUDED.created_at,
    text_vec = EXCLUDED.text_vec, image_vec = EXCLUDED.image_vec;
"""


def record_row(rec, text_vec, image_vec):
    """A corpus record as an UPSERT_SQL parameter row (shared with db/load.py)."""
    return {
        "question_id": rec["question_id"],
        "family": rec["family"],
        "sub_type": rec["sub_type"],
        "difficulty": rec["difficulty"],
        "exam_style": rec["exam_style"],
        "tags": rec["tags"],
        "correct_option": rec["correct_option"],
        "stem": rec["text"]["stem"],
        "explanation": rec["text"]["explanation"],
        "embedding_text": rec["embedding_text"],
        "image_dir": str(Path(rec["image_paths"]["question"]).parent),
        "params": json.dumps(rec["params"]),
        "created_at": rec["created_at"],
        "text_vec": text_vec,
        "image_vec": image_vec,
    }


def _embed_one(rec, text):
    tvec, ivec = encode_text(text), None
    rel_image_path = rec.get("image_paths", {}).get("question")
    image_path = IMAGES_ROOT / rel_image_path if rel_image_path else None
    if image_path and image_path.exists():
        from PIL import Image
        ivec = encode_image(Image.open(image_path).convert("RGB"))
    return tvec, ivec



def _relative(path):
    """Path relative to the repo root when it lies inside it, so reports carry no machine-specific prefix."""
    path = Path(path).resolve()
    root = Path(__file__).resolve().parents[2]
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)

def ingest(jsonl_path, skip_dedup=False, force_reembed=False):
    records = [json.loads(l) for l in open(jsonl_path)]
    ids = [r["question_id"] for r in records]

    conn = psycopg.connect(DSN)
    register_vector(conn)
    existing = {str(r[0]) for r in conn.execute(
        "SELECT question_id FROM questions WHERE question_id = ANY(%(ids)s)",
        {"ids": ids}).fetchall()}

    added, skipped, flagged = [], [], []
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dup_path = REPORTS_DIR / f"{ts}_duplicates.jsonl"
    dup_records = []

    corpus_ids_seen = set()
    if CORPUS_PATH.exists():
        with open(CORPUS_PATH) as f:
            for line in f:
                corpus_ids_seen.add(json.loads(line)["question_id"])

    new_corpus_lines = []
    for rec in records:
        qid = rec["question_id"]
        if qid in existing and not force_reembed:
            skipped.append(qid)
            continue

        stub = rec["embedding_text"]
        rec = dict(rec)
        rec["stub_text_original"] = stub
        rec["embedding_text"] = text_for(rec)

        if not skip_dedup:
            dup = check_duplicate(rec)
            if dup["is_duplicate"]:
                flagged.append(qid)
                dup_records.append({**rec, "colliding_ids": dup["colliding_ids"]})
                continue

        tvec, ivec = _embed_one(rec, rec["embedding_text"])
        with conn.cursor() as cur:
            cur.execute(UPSERT_SQL, record_row(rec, tvec, ivec))
        conn.commit()
        added.append(qid)

        if qid not in corpus_ids_seen:
            new_corpus_lines.append(json.dumps(rec))
            corpus_ids_seen.add(qid)

    conn.close()

    if new_corpus_lines:
        with open(CORPUS_PATH, "a") as f:
            for line in new_corpus_lines:
                f.write(line + "\n")

    if dup_records:
        with open(dup_path, "w") as f:
            for r in dup_records:
                f.write(json.dumps(r) + "\n")

    report = {
        "timestamp": ts,
        "source_file": _relative(jsonl_path),
        "added": len(added),
        "skipped": len(skipped),
        "flagged": len(flagged),
        "added_ids": added,
        "skipped_ids": skipped,
        "flagged_ids": flagged,
        "duplicates_report": str(dup_path) if dup_records else None,
    }
    report_path = REPORTS_DIR / f"{ts}.json"
    report_path.write_text(json.dumps(report, indent=2))

    log.info("added: %d, skipped: %d, flagged: %d", len(added), len(skipped), len(flagged))
    log.info("report written to %s", report_path)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl_path")
    ap.add_argument("--skip-dedup", action="store_true")
    ap.add_argument("--force-reembed", action="store_true")
    args = ap.parse_args()
    ingest(args.jsonl_path, skip_dedup=args.skip_dedup, force_reembed=args.force_reembed)


if __name__ == "__main__":
    main()
