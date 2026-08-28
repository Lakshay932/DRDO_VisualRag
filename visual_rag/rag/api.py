"""Phase 5: FastAPI wrapper around rag.retrieve.search."""
import base64
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import psycopg
from fastapi import FastAPI
from pydantic import BaseModel

from rag import retrieve

REPO_ROOT = Path(__file__).resolve().parents[2]
DSN = os.environ.get("VISUAL_RAG_DSN", "dbname=visual_rag")

_state = {"models_loaded": False}


@asynccontextmanager
async def lifespan(app: FastAPI):
    retrieve._get_text_model()
    retrieve._get_reranker()
    _state["models_loaded"] = True
    yield


app = FastAPI(title="Visual RAG API", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str
    image_b64: Optional[str] = None
    filters: Optional[dict] = None
    top_k: int = 10
    rerank: bool = True


@app.get("/health")
def health():
    try:
        conn = psycopg.connect(DSN)
        conn.execute("SELECT 1")
        conn.close()
        db_ok = True
    except Exception:
        db_ok = False
    return {"db_ok": db_ok, "models_loaded": _state["models_loaded"]}


@app.post("/search")
def search(req: SearchRequest):
    image = None
    if req.image_b64:
        from PIL import Image
        image = Image.open(io.BytesIO(base64.b64decode(req.image_b64)))

    results = retrieve.search(req.query, image=image, filters=req.filters,
                               top_k=req.top_k, rerank=req.rerank)
    for r in results:
        r["question_image_path"] = str(REPO_ROOT / "data" / r["image_dir"] / "question.png")
    return {"results": results}
