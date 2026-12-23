"""Visual RAG inspection UI. One tab per phase; each checks its own prerequisites."""
import json
import os
import sys
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")  # before the settings below are read

DB_DSN = os.environ.get("VISUAL_RAG_DSN", "dbname=visual_rag")
API_URL = os.environ.get("VISUAL_RAG_API_URL", "http://localhost:8000")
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


def _api_search(query, filters, top_k, rerank):
    payload = json.dumps({"query": query, "filters": filters or None,
                           "top_k": top_k, "rerank": rerank}).encode()
    req = urllib.request.Request(f"{API_URL}/search", data=payload,
                                  headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)["results"]


def tab_search_playground():
    st.header("Search Playground")
    if not TEXT_PARQUET.exists():
        st.warning("Complete Phase 4 first (run `rag/embed.py` then `db/load.py`).")
        return

    query = st.text_input("Query", "45 degree clockwise rotation series")
    col_a, col_b, col_c = st.columns(3)
    family = col_a.selectbox("family filter", ["(none)", "fold_punch", "mirror_water", "rotation_series"])
    difficulty = col_b.selectbox("difficulty filter", ["(none)", 1, 2, 3, 4, 5])
    rerank = col_c.checkbox("rerank", value=True)
    use_api = st.checkbox("Call live API (Phase 5) instead of retrieve.py directly", value=False)

    if st.button("Search") and query:
        filters = {}
        if family != "(none)":
            filters["family"] = family
        if difficulty != "(none)":
            filters["difficulty"] = difficulty

        try:
            if use_api:
                results = _api_search(query, filters, 10, rerank)
            else:
                from rag.retrieve import search
                results = search(query, filters=filters or None, top_k=10, rerank=rerank)
        except urllib.error.URLError as e:
            st.error(f"API not reachable at {API_URL}: {e}")
            return

        for r in results:
            c1, c2 = st.columns([1, 4])
            img_path = r.get("question_image_path") or str(REPO_ROOT / "data" / r["image_dir"] / "question.png")
            c1.image(img_path, width=120)
            c2.write(f"**{r['family']} / {r['sub_type']}**  (difficulty {r['difficulty']})")
            c2.code(r["embedding_text"])
            c2.json(r["scores"])


def tab_api_console():
    st.header("API Console")
    st.caption(f"Target: {API_URL}  (start with `uvicorn rag.api:app`)")
    try:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=5) as resp:
            st.success(json.load(resp))
    except urllib.error.URLError as e:
        st.error(f"API not reachable: {e}")
        return
    st.markdown(f"[Swagger UI]({API_URL}/docs)")


def tab_dedup_tester():
    st.header("Dedup Tester")
    if not CORPUS_PATH.exists():
        st.warning("Complete Phase 1 first (run `rag/normalize.py`).")
        return
    corpus = load_corpus()
    by_id = {r["question_id"]: r for r in corpus}
    families = sorted({r["family"] for r in corpus})
    fam = st.selectbox("Family", families, key="dedup_family")
    fam_recs = [r for r in corpus if r["family"] == fam]
    idx = st.slider("Candidate record index", 0, len(fam_recs) - 1, 0, key="dedup_idx")
    candidate = fam_recs[idx]
    st.image(str(REPO_ROOT / "data" / candidate["image_paths"]["question"]), width=150)
    st.caption(f"{candidate['sub_type']}  (question_id excluded from its own neighbor search)")

    if st.button("Check for duplicates"):
        from rag.dedup import check_duplicate
        result = check_duplicate(candidate)
        if result["is_duplicate"]:
            st.error(f"DUPLICATE — colliding with {result['colliding_ids']}")
        else:
            st.success("No duplicate found")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Text matches (same sub_type)")
            for qid, sim in result["text_matches"]:
                nrec = by_id.get(qid)
                if nrec:
                    st.image(str(REPO_ROOT / "data" / nrec["image_paths"]["question"]), width=80,
                              caption=f"{sim:.4f}  {'COLLIDE' if qid in result['colliding_ids'] else ''}")
        with col2:
            st.subheader("Image matches (same sub_type)")
            for qid, sim in result["image_matches"]:
                nrec = by_id.get(qid)
                if nrec:
                    st.image(str(REPO_ROOT / "data" / nrec["image_paths"]["question"]), width=80,
                              caption=f"{sim:.4f}  {'COLLIDE' if qid in result['colliding_ids'] else ''}")


def tab_eval_dashboard():
    st.header("Eval Dashboard")
    eval_dir = Path(__file__).resolve().parents[1] / "eval"
    queries_path = eval_dir / "labeled_queries.jsonl"
    if not queries_path.exists():
        st.warning("Complete Phase 7 first (add `eval/labeled_queries.jsonl`).")
        return

    if st.button("Run evaluation"):
        sys.path.insert(0, str(eval_dir.parent))
        from eval.run_eval import evaluate

        with st.spinner("Running with rerank..."):
            with_rerank = evaluate(rerank=True)
        with st.spinner("Running without rerank..."):
            without_rerank = evaluate(rerank=False)

        col1, col2 = st.columns(2)
        col1.metric("Recall@5 (rerank on)", f"{with_rerank['recall_at_k']:.3f}")
        col1.metric("MRR (rerank on)", f"{with_rerank['mrr']:.3f}")
        col2.metric("Recall@5 (rerank off)", f"{without_rerank['recall_at_k']:.3f}")
        col2.metric("MRR (rerank off)", f"{without_rerank['mrr']:.3f}")

        st.subheader("Per-query hit/miss (rerank on)")
        st.dataframe(pd.DataFrame(with_rerank["per_query"]))


def tab_ingest_reports():
    st.header("Ingest Reports")
    reports_dir = RAG_DATA / "ingest_reports"
    if not reports_dir.exists() or not list(reports_dir.glob("*.json")):
        st.warning("No ingest runs yet — run `python -m rag.ingest <jsonl>` first.")
        return

    report_files = sorted(reports_dir.glob("*.json"), reverse=True)
    rows = []
    for rf in report_files:
        r = json.loads(rf.read_text())
        rows.append({"timestamp": r["timestamp"], "source": Path(r["source_file"]).name,
                      "added": r["added"], "skipped": r["skipped"], "flagged": r["flagged"]})
    st.dataframe(pd.DataFrame(rows))

    labels = [rf.stem for rf in report_files]
    pick = st.selectbox("Drill into a run", labels)
    r = json.loads((reports_dir / f"{pick}.json").read_text())
    st.json(r)

    if r.get("duplicates_report"):
        dup_path = Path(r["duplicates_report"])
        if dup_path.exists():
            st.subheader("Flagged duplicates")
            for line in dup_path.read_text().splitlines():
                d = json.loads(line)
                c1, c2 = st.columns([1, 4])
                img_path = REPO_ROOT / "data" / d["image_paths"]["question"]
                if img_path.exists():
                    c1.image(str(img_path), width=100)
                c2.write(f"candidate {d['question_id']} collides with {d['colliding_ids']}")


tabs = st.tabs(["DB Status", "Corpus Browser", "Similarity Explorer", "DB Browser",
                "Search Playground", "API Console", "Dedup Tester", "Eval Dashboard",
                "Ingest Reports"])
with tabs[0]:
    tab_db_status()
with tabs[1]:
    tab_corpus_browser()
with tabs[2]:
    tab_similarity_explorer()
with tabs[3]:
    tab_db_browser()
with tabs[4]:
    tab_search_playground()
with tabs[5]:
    tab_api_console()
with tabs[6]:
    tab_dedup_tester()
with tabs[7]:
    tab_eval_dashboard()
with tabs[8]:
    tab_ingest_reports()
