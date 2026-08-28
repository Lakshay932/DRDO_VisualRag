"""Phase 4: hybrid retrieval — dense text + sparse FTS + optional dense image, RRF-fused, reranked."""
import logging
import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

DSN = os.environ.get("VISUAL_RAG_DSN", "dbname=visual_rag")
TEXT_MODEL_NAME = "BAAI/bge-m3"
IMAGE_MODEL_NAME = "ViT-B-16-SigLIP"
IMAGE_PRETRAINED = "webli"
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
RRF_K = 60

_text_model = None
_image_model = None
_image_preprocess = None
_reranker = None


def _get_text_model():
    global _text_model
    if _text_model is None:
        from sentence_transformers import SentenceTransformer
        _text_model = SentenceTransformer(TEXT_MODEL_NAME)
    return _text_model


def _get_image_model():
    global _image_model, _image_preprocess
    if _image_model is None:
        import open_clip
        _image_model, _, _image_preprocess = open_clip.create_model_and_transforms(
            IMAGE_MODEL_NAME, pretrained=IMAGE_PRETRAINED)
        _image_model.eval()
    return _image_model, _image_preprocess


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANKER_NAME)
    return _reranker


def _filter_clause(filters):
    if not filters:
        return "", {}
    clauses, params = [], {}
    for i, (k, v) in enumerate(filters.items()):
        if k not in ("family", "sub_type", "difficulty"):
            raise ValueError(f"unsupported filter key: {k}")
        key = f"f{i}"
        clauses.append(f"{k} = %({key})s")
        params[key] = v
    return " AND " + " AND ".join(clauses), params


def _dense_text_leg(conn, qvec, filters, limit=50):
    where, params = _filter_clause(filters)
    params["qvec"] = qvec
    rows = conn.execute(
        f"SELECT question_id, text_vec <=> %(qvec)s::vector AS dist FROM questions "
        f"WHERE text_vec IS NOT NULL{where} ORDER BY dist LIMIT {limit}",
        params).fetchall()
    return [(str(qid), rank + 1, dist) for rank, (qid, dist) in enumerate(rows)]


def _sparse_leg(conn, query, filters, limit=50):
    where, params = _filter_clause(filters)
    params["q"] = query
    rows = conn.execute(
        f"SELECT question_id, ts_rank_cd(fts, plainto_tsquery('english', %(q)s)) AS rank "
        f"FROM questions WHERE fts @@ plainto_tsquery('english', %(q)s){where} "
        f"ORDER BY rank DESC LIMIT {limit}",
        params).fetchall()
    return [(str(qid), rank + 1, score) for rank, (qid, score) in enumerate(rows)]


def _dense_image_leg(conn, ivec, filters, limit=50):
    where, params = _filter_clause(filters)
    params["ivec"] = ivec
    rows = conn.execute(
        f"SELECT question_id, image_vec <=> %(ivec)s::vector AS dist FROM questions "
        f"WHERE image_vec IS NOT NULL{where} ORDER BY dist LIMIT {limit}",
        params).fetchall()
    return [(str(qid), rank + 1, dist) for rank, (qid, dist) in enumerate(rows)]


def _rrf_fuse(*legs):
    scores = {}
    ranks = {}
    for leg_name, leg_results in legs:
        for qid, rank, _ in leg_results:
            scores[qid] = scores.get(qid, 0.0) + 1.0 / (RRF_K + rank)
            ranks.setdefault(qid, {})[leg_name] = rank
    return scores, ranks


def search(query, image=None, filters=None, top_k=10, rerank=True):
    conn = psycopg.connect(DSN)
    register_vector(conn)

    qvec = _get_text_model().encode([query], normalize_embeddings=True)[0].tolist()
    legs = [
        ("dense_text", _dense_text_leg(conn, qvec, filters)),
        ("sparse", _sparse_leg(conn, query, filters)),
    ]
    if image is not None:
        import torch
        from PIL import Image
        model, preprocess = _get_image_model()
        img = image if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
        with torch.no_grad():
            feat = model.encode_image(preprocess(img).unsqueeze(0))
            feat = feat / feat.norm(dim=-1, keepdim=True)
        legs.append(("dense_image", _dense_image_leg(conn, feat[0].tolist(), filters)))

    rrf_scores, per_leg_ranks = _rrf_fuse(*legs)
    fused = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:20]
    candidate_ids = [qid for qid, _ in fused]

    if not candidate_ids:
        conn.close()
        return []

    rows = conn.execute(
        "SELECT question_id, family, sub_type, difficulty, embedding_text, "
        "correct_option, image_dir FROM questions WHERE question_id = ANY(%(ids)s)",
        {"ids": candidate_ids}).fetchall()
    conn.close()
    by_id = {str(r[0]): r for r in rows}

    results = []
    for qid, rrf_score in fused:
        if qid not in by_id:
            continue
        _, family, sub_type, difficulty, embedding_text, correct_option, image_dir = by_id[qid]
        results.append({
            "question_id": qid,
            "family": family,
            "sub_type": sub_type,
            "difficulty": difficulty,
            "embedding_text": embedding_text,
            "correct_option": correct_option,
            "image_dir": image_dir,
            "scores": {
                "dense_text_rank": per_leg_ranks.get(qid, {}).get("dense_text"),
                "sparse_rank": per_leg_ranks.get(qid, {}).get("sparse"),
                "dense_image_rank": per_leg_ranks.get(qid, {}).get("dense_image"),
                "rrf": rrf_score,
            },
        })

    if rerank and results:
        ce = _get_reranker()
        pairs = [(query, r["embedding_text"]) for r in results]
        rerank_scores = ce.predict(pairs)
        for r, s in zip(results, rerank_scores):
            r["scores"]["rerank"] = float(s)
        results.sort(key=lambda r: r["scores"]["rerank"], reverse=True)

    return results[:top_k]


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "vertical fold four punches"
    for r in search(q, top_k=5):
        print(r["question_id"], r["family"], r["sub_type"], r["scores"])
