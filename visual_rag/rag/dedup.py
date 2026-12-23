"""Phase 6: pre-insert near-duplicate gate for newly generated questions.

Embedding cosine alone is not sufficient here: SigLIP at 224x224 renders several
mirror_water/rotation_series sub_types as *exactly* cosine-1.0 for genuinely distinct
records (small axis_offset/point differences don't survive downsampling). A high
embedding threshold is a necessary filter (cheap, catches the obvious cases and any
family/sub_type where geometry does show up in the embedding) but is confirmed
insufficient on its own — so an embedding hit is only called a duplicate if the
candidate's ground-truth params also match the matched record's params, which we
already have in the JSONB column and don't need a threshold for.
"""
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from rag.normalize import text_for
from rag.retrieve import DSN, encode_image, encode_text

IMAGES_ROOT = Path(__file__).resolve().parents[2] / "data"
TEXT_THRESHOLD = 0.999
IMAGE_THRESHOLD = 0.995
PARAMS_TOL = 1e-4


def _params_close(a, b, tol=PARAMS_TOL):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_params_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_params_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < tol
    return a == b


def _nearest_within_subtype(conn, column, vec, sub_type, exclude_id=None, limit=5):
    where = "sub_type = %(sub_type)s"
    params = {"sub_type": sub_type, "vec": vec}
    if exclude_id is not None:
        where += " AND question_id != %(exclude_id)s"
        params["exclude_id"] = exclude_id
    rows = conn.execute(
        f"SELECT question_id, params, 1 - ({column} <=> %(vec)s::vector) AS cos_sim FROM questions "
        f"WHERE {column} IS NOT NULL AND {where} "
        f"ORDER BY {column} <=> %(vec)s::vector LIMIT {limit}",
        params).fetchall()
    return [(str(qid), rec_params, float(sim)) for qid, rec_params, sim in rows]


def check_duplicate(candidate, text_threshold=TEXT_THRESHOLD, image_threshold=IMAGE_THRESHOLD):
    """candidate: dict with family, sub_type, params, tags, difficulty, and optionally
    embedding_text (else constructed) and image_paths.question (a resolvable path)."""
    text = candidate.get("embedding_text") or text_for(candidate)
    tvec = encode_text(text)

    conn = psycopg.connect(DSN)
    register_vector(conn)
    exclude_id = candidate.get("question_id")
    text_matches = _nearest_within_subtype(conn, "text_vec", tvec, candidate["sub_type"], exclude_id)

    image_matches = []
    rel_image_path = candidate.get("image_paths", {}).get("question")
    image_path = IMAGES_ROOT / rel_image_path if rel_image_path else None
    if image_path and image_path.exists():
        from PIL import Image
        ivec = encode_image(Image.open(image_path).convert("RGB"))
        image_matches = _nearest_within_subtype(conn, "image_vec", ivec, candidate["sub_type"], exclude_id)
    conn.close()

    colliding = set()
    for qid, rec_params, sim in text_matches:
        if sim >= text_threshold and _params_close(candidate["params"], rec_params):
            colliding.add(qid)
    for qid, rec_params, sim in image_matches:
        if sim >= image_threshold and _params_close(candidate["params"], rec_params):
            colliding.add(qid)

    return {
        "is_duplicate": bool(colliding),
        "colliding_ids": sorted(colliding),
        "text_matches": [(qid, sim) for qid, _, sim in text_matches],
        "image_matches": [(qid, sim) for qid, _, sim in image_matches],
    }
