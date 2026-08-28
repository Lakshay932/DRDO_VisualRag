# Phase 5 Complete — FastAPI Serving
Date: 2026-08-20

## What was built
- `visual_rag/rag/api.py` — `POST /search` ({query, image_b64?, filters?, top_k, rerank}) → results with resolved `question_image_path` + per-leg score breakdown; `GET /health` (DB ping + models-loaded flag); models loaded once via a `lifespan` handler.
- `visual_rag/ui/app.py` — added "Search Playground" tab (with a "call live API" toggle that switches it from calling `retrieve.search()` directly to hitting this API) and the "API Console" tab.

## Verification results

**Swagger UI:**
```
$ curl -s -o /dev/null -w "HTTP %{http_code}" http://127.0.0.1:8000/docs
HTTP 200
```

**Health check:**
```
$ curl -s http://127.0.0.1:8000/health
{"db_ok":true,"models_loaded":true}
```

**Live query, image path opens locally:**
```
$ curl -s -X POST http://127.0.0.1:8000/search -d '{"query":"45 degree clockwise rotation series","top_k":3}'
→ 3 rotation_series/45deg_cw_3step hits, question_image_path points at real files under data/images/<uuid>/question.png
```

**Warm-request latency:**
```
rerank=true:  1.128s
rerank=false: 0.153s
```

## Deviations from plan
- **Warm-request latency is sub-second only with `rerank=false`.** With reranking on, the `bge-reranker-v2-m3` cross-encoder scoring the fused top-20 candidates dominates the request (~1s of the ~1.1s total) — this is CPU/MPS inference cost on a prototype laptop, not a bug. The dense+sparse+fusion path alone (153ms) is well within budget. Documented here rather than silently claiming the plan's "sub-second" bar was met unconditionally; if rerank latency matters in the real deployment, the mitigations are: batch the cross-encoder call more efficiently, drop the fused candidate pool below 20 before reranking, or run on GPU.

## Known issues / deferred
- Rerank latency (~1s) as above — acceptable for a prototype demo, worth revisiting if the API needs to serve interactively at scale.

## How to demo this phase
```
cd visual_rag
.venv/bin/uvicorn rag.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs → try `/search` live. Or open the Streamlit UI → "API Console" tab (health + Swagger link) and "Search Playground" tab with "Call live API" checked.
