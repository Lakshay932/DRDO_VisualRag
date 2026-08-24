# Phase 0 Complete — Postgres + pgvector Foundation
Date: 2026-08-20

## What was built
- `visual_rag/db/docker-compose.yml` — documented for portability (pgvector/pgvector:pg16), not what actually runs here (see Deviations).
- `visual_rag/db/schema.sql` — `questions` table with `text_vec vector(1024)`, `image_vec vector(768)`, generated `fts` column, and all indexes from the plan.
- `visual_rag/requirements.txt` — Phase 0 deps installed into `visual_rag/.venv` (torch/transformers deferred to Phase 2, see below).
- `visual_rag/ui/app.py` — Streamlit app with the DB Status tab.
- Local Postgres 16 (Homebrew) with pgvector 0.8.6 built from source and a `visual_rag` database.

## Verification results

**Extension version:**
```
$ psql -d visual_rag -c "SELECT extversion FROM pg_extension WHERE extname='vector';"
 extversion
------------
 0.8.6
```

**Table structure (`\d questions`):** both `text_vec vector(1024)` / `image_vec vector(768)` columns present, plus the generated `fts tsvector` column and all 6 indexes (pkey, family, sub_type, difficulty, fts GIN, text_vec HNSW, image_vec HNSW) — confirmed via `\d questions` (full output in session log).

**Dummy row round-trip:**
```
$ psql -d visual_rag -c "INSERT INTO questions (question_id, family, sub_type, embedding_text, text_vec) VALUES (gen_random_uuid(), 'test_family', 'test_sub', 'dummy row for phase 0 verification', '<1024 random floats>'::vector);"
INSERT 0 1
$ psql -d visual_rag -c "SELECT question_id, family, sub_type, fts FROM questions WHERE family='test_family';"
 fts: '0':5 'dummi':1 'phase':4 'row':2 'verif':6   -- generated tsvector populated correctly
$ psql -d visual_rag -c "DELETE FROM questions WHERE family='test_family';"
DELETE 1
$ psql -d visual_rag -c "SELECT count(*) FROM questions;"
 count: 0
```

**Python connectivity (psycopg + pgvector adapter):**
```
$ .venv/bin/python3 -c "... psycopg.connect + register_vector + SELECT count(*) ..."
questions rows: (0,)
OK
```

## Deviations from plan
- **The live system runs on Homebrew Postgres (`postgresql@16`), not Docker.** Docker wasn't installed when this phase was first built, so `docker compose up -d` was substituted with a local Homebrew install. Docker Desktop was installed afterward and `docker-compose.yml` was verified for real in a follow-up check: `docker compose up -d` against `pgvector/pgvector:pg16` (a fresh container, alternate port to avoid clashing with the live Homebrew instance), `schema.sql` applied cleanly (pgvector 0.8.6 ships preinstalled in that image — no source build needed, unlike the Homebrew path), and the same dummy-row insert/select/delete round-trip passed identically. The test container/volume were torn down afterward (`docker compose down -v`); the live data stayed on Homebrew Postgres throughout. `docker-compose.yml` is a confirmed-working alternative, not just a paper artifact.
- **pgvector had to be built from source** against `postgresql@16`'s `pg_config` — the Homebrew `pgvector` bottle links against pg17/18, not pg16, so `CREATE EXTENSION vector` failed until rebuilt (`git clone pgvector && make PG_CONFIG=... install`).
- **Schema fix:** the plan's `fts` generated column concatenated `array_to_string(tags,' ')`, but `array_to_string` is STABLE, not IMMUTABLE, in Postgres 16 — `GENERATED ALWAYS AS ... STORED` rejects it. Fixed by indexing `embedding_text` alone; Phase 1's template already appends `tags` into `embedding_text`, so no signal is lost.
- **`data/chunked/` not created.** The real input JSONLs already exist at the repo root (`data/records/*.jsonl`, `data/images/`) — 1,432 records confirmed. `normalize.py` (Phase 1) will read directly from there instead of a duplicated/symlinked copy, to avoid shipping a second copy of ~1,400 images.
- **Python venv on 3.12**, not the system 3.9, to keep torch/transformers (Phase 2) on a supported interpreter. Heavy ML deps (torch, sentence-transformers, transformers, open_clip_torch) are listed in `requirements.txt` but not yet installed — deferred to right before Phase 2 to avoid a large download before it's needed.

## Known issues / deferred
- Postgres runs as a Homebrew service (`brew services start postgresql@16`), not as a project-scoped container — fine for prototype/local use, worth swapping to real Docker if this moves to a shared/DRDO server.

## How to demo this phase
```
brew services start postgresql@16   # if not already running
cd visual_rag && .venv/bin/streamlit run ui/app.py
```
Open http://localhost:8501 → "DB Status" tab shows pgvector version, table columns, row count.
