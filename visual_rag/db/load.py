"""Phase 3: load corpus.jsonl + embedding parquets into Postgres."""
import json
import logging
import os
from pathlib import Path

import pandas as pd
import psycopg
from pgvector.psycopg import register_vector

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

RAG_DATA = Path(__file__).resolve().parents[1] / "data"
CORPUS_PATH = RAG_DATA / "corpus.jsonl"
TEXT_PARQUET = RAG_DATA / "embeddings" / "text_dense.parquet"
IMAGE_PARQUET = RAG_DATA / "embeddings" / "image_dense.parquet"
DSN = os.environ.get("VISUAL_RAG_DSN", "dbname=visual_rag")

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
    family = EXCLUDED.family,
    sub_type = EXCLUDED.sub_type,
    difficulty = EXCLUDED.difficulty,
    exam_style = EXCLUDED.exam_style,
    tags = EXCLUDED.tags,
    correct_option = EXCLUDED.correct_option,
    stem = EXCLUDED.stem,
    explanation = EXCLUDED.explanation,
    embedding_text = EXCLUDED.embedding_text,
    image_dir = EXCLUDED.image_dir,
    params = EXCLUDED.params,
    created_at = EXCLUDED.created_at,
    text_vec = EXCLUDED.text_vec,
    image_vec = EXCLUDED.image_vec;
"""


def main():
    records = {json.loads(l)["question_id"]: json.loads(l) for l in open(CORPUS_PATH)}
    text_vecs = {row.question_id: row.vector for row in pd.read_parquet(TEXT_PARQUET).itertuples()}
    image_vecs = {}
    if IMAGE_PARQUET.exists():
        image_vecs = {row.question_id: row.vector for row in pd.read_parquet(IMAGE_PARQUET).itertuples()}

    conn = psycopg.connect(DSN)
    register_vector(conn)

    rows = []
    for qid, rec in records.items():
        rows.append({
            "question_id": qid,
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
            "text_vec": text_vecs.get(qid),
            "image_vec": image_vecs.get(qid),
        })

    with conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, rows)
    conn.commit()
    conn.close()
    log.info("Upserted %d rows into questions", len(rows))


if __name__ == "__main__":
    main()
