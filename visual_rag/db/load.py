"""Phase 3: load corpus.jsonl + embedding parquets into Postgres."""
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import psycopg
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.ingest import UPSERT_SQL, record_row  # noqa: E402
from rag.retrieve import DSN  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

RAG_DATA = Path(__file__).resolve().parents[1] / "data"
CORPUS_PATH = RAG_DATA / "corpus.jsonl"
TEXT_PARQUET = RAG_DATA / "embeddings" / "text_dense.parquet"
IMAGE_PARQUET = RAG_DATA / "embeddings" / "image_dense.parquet"


def main():
    records = {json.loads(l)["question_id"]: json.loads(l) for l in open(CORPUS_PATH)}
    text_vecs = {row.question_id: row.vector for row in pd.read_parquet(TEXT_PARQUET).itertuples()}
    image_vecs = {}
    if IMAGE_PARQUET.exists():
        image_vecs = {row.question_id: row.vector for row in pd.read_parquet(IMAGE_PARQUET).itertuples()}

    conn = psycopg.connect(DSN)
    register_vector(conn)
    rows = [record_row(rec, text_vecs.get(qid), image_vecs.get(qid)) for qid, rec in records.items()]
    with conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, rows)
    conn.commit()
    conn.close()
    log.info("Upserted %d rows into questions", len(rows))


if __name__ == "__main__":
    main()
