"""FastAPI app: search, ask, generate and PDF export endpoints, plus the web UI (ui/web) at /."""
import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import psycopg
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag import ask, generate, pdf_export, retrieve, users
from rag.ingest import ingest

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().parents[1] / "ui" / "web"
DSN = retrieve.DSN

_state = {"models_loaded": False}


@asynccontextmanager
async def lifespan(app: FastAPI):
    users.ensure_schema()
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


class AskRequest(BaseModel):
    query: str
    filters: Optional[dict] = None
    top_k: int = 5


class ExportRequest(BaseModel):
    question_ids: list[str]


class LoginRequest(BaseModel):
    username: str
    password: str


class GenerateRequest(BaseModel):
    question_ids: list[str]
    count: int = 3


def _with_image_paths(results):
    for r in results:
        r["question_image_path"] = str(REPO_ROOT / "data" / r["image_dir"] / "question.png")
    return results


def _fetch_by_ids(question_ids):
    """Fetch full rows for exactly these ids, in the given order (the order they
    were shown in the UI — not whatever order Postgres returns)."""
    conn = psycopg.connect(DSN)
    rows = conn.execute(
        "SELECT question_id, family, sub_type, difficulty, embedding_text, "
        "correct_option, image_dir, params FROM questions WHERE question_id = ANY(%(ids)s)",
        {"ids": question_ids}).fetchall()
    conn.close()
    by_id = {str(r[0]): r for r in rows}
    missing = [qid for qid in question_ids if qid not in by_id]
    if missing:
        raise HTTPException(404, f"question_id(s) not found: {missing}")
    results = []
    for qid in question_ids:
        _, family, sub_type, difficulty, embedding_text, correct_option, image_dir, params = by_id[qid]
        results.append({"question_id": qid, "family": family, "sub_type": sub_type,
                         "difficulty": difficulty, "embedding_text": embedding_text,
                         "correct_option": correct_option, "image_dir": image_dir, "params": params})
    return results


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


def _token(authorization):
    return (authorization or "").removeprefix("Bearer ").strip()


def _signed_in(authorization):
    username = users.user_for(_token(authorization))
    if not username:
        raise HTTPException(status_code=401, detail="sign in first")
    return username


@app.post("/login")
def login(req: LoginRequest):
    session = users.login(req.username.strip(), req.password)
    if not session:
        raise HTTPException(status_code=401, detail="wrong username or password")
    return session


@app.post("/logout")
def logout(authorization: Optional[str] = Header(None)):
    users.logout(_token(authorization))
    return {"ok": True}


@app.get("/my/generated")
def my_generated(authorization: Optional[str] = Header(None)):
    """The signed-in user's previously generated questions, newest first."""
    rows = users.history(_signed_in(authorization))
    by_id = {r["question_id"]: r for r in _fetch_by_ids([qid for qid, *_ in rows])}
    out = []
    for qid, origin, created_at, *_ in rows:
        if qid in by_id:
            out.append({**by_id[qid], "origin": origin, "generated_at": created_at.isoformat()})
    return {"questions": out}


@app.post("/search")
def search(req: SearchRequest):
    image = None
    if req.image_b64:
        from PIL import Image
        image = Image.open(io.BytesIO(base64.b64decode(req.image_b64)))

    results = retrieve.search(req.query, image=image, filters=req.filters,
                               top_k=req.top_k, rerank=req.rerank)
    return {"results": _with_image_paths(results)}


@app.post("/ask")
def ask_endpoint(req: AskRequest):
    result = ask.answer(req.query, top_k=req.top_k, filters=req.filters)
    _with_image_paths(result["sources"])
    return result


@app.post("/generate/prompt")
def generate_prompt(req: GenerateRequest, authorization: Optional[str] = Header(None)):
    """The exact system + user messages /generate will send for these examples, so the
    UI can preview the LLM context before the user clicks generate."""
    examples = _fetch_by_ids(req.question_ids)
    return {"system": generate.SYSTEM_PROMPT, "user": generate.build_context(examples, req.count, _history(authorization))}


def _history(authorization):
    """(family, params) of the signed-in user's earlier questions; () when not signed in."""
    username = users.user_for(_token(authorization))
    return [(family, params) for _, _, _, family, params in users.history(username)] if username else []


@app.post("/generate")
def generate_endpoint(req: GenerateRequest, authorization: Optional[str] = Header(None)):
    """LLM proposes params from the examples -> geometry engine builds + verifies real
    questions -> ingested into the DB, so they're searchable and exportable like any
    other record (via /export/paper and /export/answer_key)."""
    examples = _fetch_by_ids(req.question_ids)
    result = generate.generate(examples, count=req.count, history=_history(authorization))
    origin = {r["question_id"]: r["tags"][-1].removeprefix("params_") for r in result["records"]}
    added = set()
    if result["records"]:
        added = set(ingest(generate.write_records(result["records"]))["added_ids"])
    generated = _fetch_by_ids([qid for qid in origin if qid in added])
    username = users.user_for(_token(authorization))
    if username:
        users.record_generations(username, [(r["question_id"], origin[r["question_id"]]) for r in generated])
    for r in generated:
        r["origin"] = origin[r["question_id"]]
    return {"generated": generated, "not_ingested": [qid for qid in origin if qid not in added],
            "log": result["log"], "model": result["model"], "prompt": result["prompt"], "based_on": examples,
            "usage": result["usage"]}


@app.post("/export/paper")
def export_paper(req: ExportRequest):
    results = _fetch_by_ids(req.question_ids)
    pdf_bytes = pdf_export.build_candidate_paper(results, str(REPO_ROOT / "data"))
    return Response(content=pdf_bytes, media_type="application/pdf",
                     headers={"Content-Disposition": 'attachment; filename="candidate_paper.pdf"'})


@app.post("/export/answer_key")
def export_answer_key(req: ExportRequest):
    results = _fetch_by_ids(req.question_ids)
    pdf_bytes = pdf_export.build_answer_key(results)
    return Response(content=pdf_bytes, media_type="application/pdf",
                     headers={"Content-Disposition": 'attachment; filename="answer_key.pdf"'})


@app.middleware("http")
async def no_cache_web_ui(request, call_next):
    """The UI (index.html/search.html/app.js) is under active development — browsers
    heuristically cache static files with no Cache-Control header, which serves stale
    JS/HTML after every edit. /data (question images) is immutable, so it's excluded
    and keeps the default caching."""
    response = await call_next(request)
    if not request.url.path.startswith("/data/"):
        response.headers["Cache-Control"] = "no-store"
    return response


# Static assets, mounted after the routes above so /search and /health still resolve first.
# Only the question images are public: data/records holds every answer key.
app.mount("/data/images", StaticFiles(directory=str(REPO_ROOT / "data" / "images")), name="images")
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
