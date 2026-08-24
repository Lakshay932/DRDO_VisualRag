# Visual RAG

A retrieval system over synthetically generated geometric-reasoning questions
(paper-folding-and-punching, mirror/water reflection, rotation sequences), built as an
8-phase pipeline. **This repo currently covers Phases 0–2 only** — Postgres+pgvector
foundation, embedding-text normalization, and the embedding pipeline. Later phases
(DB load, hybrid retrieval, API, dedup gate, eval harness, incremental ingest) are not
pushed yet.

See [`RAG_BUILD_PHASES_FINAL.md`](RAG_BUILD_PHASES_FINAL.md) for the full 8-phase plan,
and `visual_rag/reports/PHASE_{0,1,2}_COMPLETE.md` for what was actually built and
verified in each phase pushed here (real commands + output, deviations, known issues).

## What's in this snapshot

| Phase | Produces | Code |
|---|---|---|
| 0 — Postgres + pgvector foundation | `questions` table, extension enabled | `visual_rag/db/schema.sql`, `docker-compose.yml` |
| 1 — Normalization | `visual_rag/data/corpus.jsonl` (1,432 records, real `embedding_text` built from `params`+`tags`, replacing near-identical stub text) | `visual_rag/rag/normalize.py` |
| 2 — Embedding pipeline | `visual_rag/data/embeddings/{text,image}_dense.parquet` (bge-m3 text, SigLIP image, cached by `question_id`) | `visual_rag/rag/embed.py` |

`visual_rag/ui/app.py` is a Streamlit inspector with the 3 tabs these phases unlock:
DB Status, Corpus Browser, Similarity Explorer.

## Setup

```bash
cd visual_rag
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Postgres 16 + pgvector, either:
```bash
# Docker
cd db && docker compose up -d
psql -h localhost -U visual_rag -d visual_rag -f schema.sql
# or a local install with pgvector built/installed, then:
psql -d visual_rag -f db/schema.sql
```

## Run what's here

```bash
cd visual_rag
.venv/bin/python3 rag/normalize.py   # Phase 1: raw records -> data/corpus.jsonl
.venv/bin/python3 rag/embed.py       # Phase 2: corpus.jsonl -> data/embeddings/*.parquet
.venv/bin/streamlit run ui/app.py    # inspect both, tabs 1-3
```

`rag/normalize.py` reads raw per-family JSONLs from `data/records/` and images from
`data/images/` at the repo root one level above `visual_rag/` — those raw inputs aren't
included in this repo; `data/corpus.jsonl` (the Phase 1 output) is included directly so
Phase 2 and the UI are runnable without them.

## Data

Three families, 1,432 records total: `fold_punch` (500), `mirror_water` (457),
`rotation_series` (475) — each a 4-option multiple-choice question with a question
image and 4 option images. 234 distinct `sub_type` values across the three families.
See the "Grounded in the actual data" section at the top of `RAG_BUILD_PHASES_FINAL.md`
for the full schema.
