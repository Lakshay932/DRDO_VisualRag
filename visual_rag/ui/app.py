"""Visual RAG inspection UI. One tab per phase; each checks its own prerequisites.

Covers Phase 0-3 (DB foundation, normalization, embedding, DB load). Phase 4
(hybrid retrieval) has no UI tab yet. Later phases (API, dedup, eval, ingest)
add their own tabs on top of this file.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DB_DSN = os.environ.get("VISUAL_RAG_DSN", "dbname=visual_rag")
REPO_ROOT = Path(__file__).resolve().parents[2]
RAG_DATA = Path(__file__).resolve().parents[1] / "data"
CORPUS_PATH = RAG_DATA / "corpus.jsonl"
TEXT_PARQUET = RAG_DATA / "embeddings" / "text_dense.parquet"
IMAGE_PARQUET = RAG_DATA / "embeddings" / "image_dense.parquet"

st.set_page_config(page_title="Visual RAG Inspector", layout="wide")


@st.cache_data
def load_corpus():
    return [json.loads(line) for line in open(CORPUS_PATH)]


@st.cache_data
def load_embeddings():
    tdf = pd.read_parquet(TEXT_PARQUET)
    idf = pd.read_parquet(IMAGE_PARQUET)
    return (dict(zip(tdf.question_id, tdf.vector)),
            dict(zip(idf.question_id, idf.vector)))


def top_k_neighbors(qid, vectors, k=10):
    if qid not in vectors:
        return []
    mat = np.array(list(vectors.values()))
    ids = list(vectors.keys())
    q = np.array(vectors[qid])
    sims = mat @ q / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q) + 1e-9)
    order = np.argsort(-sims)
    out = [(ids[i], float(sims[i])) for i in order if ids[i] != qid][:k]
    return out


def get_conn():
    return psycopg.connect(DB_DSN)


def tab_db_status():
    st.header("DB Status")
    try:
        with get_conn() as conn:
            ver = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname='vector'"
            ).fetchone()
            st.success(f"Connected. pgvector version: {ver[0] if ver else 'NOT INSTALLED'}")

            cols = conn.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name='questions' ORDER BY ordinal_position"
            ).fetchall()
            st.subheader("questions table columns")
            st.table(cols)

            count = conn.execute("SELECT count(*) FROM questions").fetchone()[0]
            st.metric("Row count", count)
    except Exception as e:
        st.error(f"DB connection failed: {e}")


def tab_corpus_browser():
    st.header("Corpus Browser")
    if not CORPUS_PATH.exists():
        st.warning("Complete Phase 1 first (run `rag/normalize.py`).")
        return
    corpus = load_corpus()
    families = sorted({r["family"] for r in corpus})
    fam = st.selectbox("Family", families)
    fam_recs = [r for r in corpus if r["family"] == fam]
    idx = st.slider("Record index", 0, len(fam_recs) - 1, 0)
    rec = fam_recs[idx]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Stub embedding_text (original)")
        st.code(rec["stub_text_original"])
    with col2:
        st.subheader("Constructed embedding_text (Phase 1)")
        st.code(rec["embedding_text"])

    st.subheader("Images")
    img_cols = st.columns(5)
    ip = rec["image_paths"]
    img_cols[0].image(str(REPO_ROOT / "data" / ip["question"]), caption="question")
    for i, (label, rel) in enumerate(sorted(ip["options"].items()), start=1):
        img_cols[i].image(str(REPO_ROOT / "data" / rel), caption=label)

    st.subheader("params / tags")
    st.json({"params": rec["params"], "tags": rec["tags"], "difficulty": rec["difficulty"]})


def tab_similarity_explorer():
    st.header("Similarity Explorer")
    if not (TEXT_PARQUET.exists() and IMAGE_PARQUET.exists()):
        st.warning("Complete Phase 2 first (run `rag/embed.py`).")
        return
    corpus = load_corpus()
    by_id = {r["question_id"]: r for r in corpus}
    text_vecs, image_vecs = load_embeddings()

    families = sorted({r["family"] for r in corpus})
    fam = st.selectbox("Family", families, key="sim_family")
    fam_recs = [r for r in corpus if r["family"] == fam]
    idx = st.slider("Record index", 0, len(fam_recs) - 1, 0, key="sim_idx")
    rec = fam_recs[idx]
    qid = rec["question_id"]

    st.subheader("Query record")
    st.image(str(REPO_ROOT / "data" / rec["image_paths"]["question"]), width=150)
    st.code(rec["embedding_text"])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top-10 by text cosine")
        for nid, sim in top_k_neighbors(qid, text_vecs, k=10):
            nrec = by_id[nid]
            st.image(str(REPO_ROOT / "data" / nrec["image_paths"]["question"]), width=80,
                      caption=f"{sim:.3f}  {nrec['sub_type']}")
    with col2:
        st.subheader("Top-10 by image cosine")
        for nid, sim in top_k_neighbors(qid, image_vecs, k=10):
            nrec = by_id[nid]
            st.image(str(REPO_ROOT / "data" / nrec["image_paths"]["question"]), width=80,
                      caption=f"{sim:.3f}  {nrec['sub_type']}")


def tab_db_browser():
    st.header("DB Browser")
    try:
        with get_conn() as conn:
            count = conn.execute("SELECT count(*) FROM questions").fetchone()[0]
            if count == 0:
                st.warning("Complete Phase 3 first (run `db/load.py`).")
                return

            fam_counts = conn.execute(
                "SELECT family, count(*) FROM questions GROUP BY family ORDER BY family").fetchall()
            st.subheader("Counts by family")
            st.bar_chart(pd.DataFrame(fam_counts, columns=["family", "count"]).set_index("family"))

            sub_counts = conn.execute(
                "SELECT sub_type, count(*) FROM questions GROUP BY sub_type ORDER BY count(*) DESC LIMIT 20"
            ).fetchall()
            st.subheader("Counts by sub_type (top 20)")
            st.bar_chart(pd.DataFrame(sub_counts, columns=["sub_type", "count"]).set_index("sub_type"))

            diff_counts = conn.execute(
                "SELECT difficulty, count(*) FROM questions GROUP BY difficulty ORDER BY difficulty").fetchall()
            st.subheader("Counts by difficulty")
            st.bar_chart(pd.DataFrame(diff_counts, columns=["difficulty", "count"]).set_index("difficulty"))

            st.subheader("Sample rows")
            rows = conn.execute(
                "SELECT question_id, family, sub_type, difficulty, embedding_text "
                "FROM questions ORDER BY random() LIMIT 10").fetchall()
            st.dataframe(pd.DataFrame(rows, columns=["question_id", "family", "sub_type", "difficulty", "embedding_text"]))

            st.subheader("FTS smoke query")
            q = st.text_input("plainto_tsquery term", "vertical fold")
            if q:
                hits = conn.execute(
                    "SELECT question_id, family, sub_type FROM questions "
                    "WHERE fts @@ plainto_tsquery('english', %s) LIMIT 10", (q,)).fetchall()
                st.dataframe(pd.DataFrame(hits, columns=["question_id", "family", "sub_type"]))
    except Exception as e:
        st.error(f"DB query failed: {e}")

tabs = st.tabs(["DB Status", "Corpus Browser", "Similarity Explorer", "DB Browser"])
with tabs[0]:
    tab_db_status()
with tabs[1]:
    tab_corpus_browser()
with tabs[2]:
    tab_similarity_explorer()
with tabs[3]:
    tab_db_browser()
