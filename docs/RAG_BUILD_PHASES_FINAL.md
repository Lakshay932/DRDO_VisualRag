# Visual RAG — Phase-Wise Build Plan (Final, v3)

**Supersedes:** RAG_BUILD_PHASES.md (Qdrant) and RAG_BUILD_PHASES_PGVECTOR.md (v2).

**Grounded in the actual data (verified against the uploaded files):**
- 3 JSONL files, one per family: `fold_punch.jsonl` (500), `mirror_water.jsonl` (457), `rotation_series.jsonl` (475) — **1,432 records, 234 distinct sub_types**.
- All three families share an **identical 16-key top-level schema** — no schema reconciliation needed.
- **100% of records have stub `embedding_text`** (e.g. `"Stub question stem. arrow 45deg cw"`). Constructing real embedding text from `params` + `tags` is therefore a hard prerequisite for the text-retrieval leg, not an optional cleanup.
- Family-specific `params` available for text construction:
  - `fold_punch`: fold_count, axis_sequence, fold_steps, punch_count, punch_points, punch_shapes, start_shape
  - `mirror_water`: axis, axis_offset, figure_id, figure_source, original_points
  - `rotation_series`: direction, figure_id, figure_source, original_points, sequence_length, step_degrees

**Constraints:** self-hosted only (DRDO), PostgreSQL + pgvector for storage, prototype scale.

---

## Folder Structure (simple — 4 top-level dirs)

```
visual_rag/
├── data/
│   ├── chunked/             # INPUT: fold_punch.jsonl, mirror_water.jsonl, rotation_series.jsonl + images/
│   ├── corpus.jsonl         # Phase 1 output
│   └── embeddings/          # Phase 2 output: text_dense.parquet, image_dense.parquet
├── db/
│   ├── docker-compose.yml   # pgvector/pgvector:pg16
│   ├── schema.sql
│   └── load.py              # Phase 3
├── rag/
│   ├── normalize.py         # Phase 1
│   ├── embed.py             # Phase 2
│   ├── retrieve.py          # Phase 4
│   ├── dedup.py             # Phase 6
│   ├── api.py               # Phase 5
│   └── ingest.py            # Phase 8: one-command incremental ingestion
└── eval/
    ├── labeled_queries.jsonl
    └── run_eval.py          # Phase 7
├── ui/
│   └── app.py               # Streamlit inspection UI — one tab unlocks per phase
└── reports/
    ├── PHASE_0_COMPLETE.md  # one report written at the end of every phase
    ├── PHASE_1_COMPLETE.md
    └── ...
```

Each phase produces one visible artifact. Scope each Claude Code session to one phase.

---

## Two Project-Wide Conventions (apply to every phase)

### 1. Phase Completion Report — `reports/PHASE_N_COMPLETE.md`

The last task of every phase (every Claude Code session) is writing this file. Fixed template:

```markdown
# Phase N Complete — <phase name>
Date: <date>

## What was built
- <files created/modified, one line each>

## Verification results
- <each "Done when" item, with the ACTUAL command run and its ACTUAL output pasted>

## Deviations from plan
- <anything done differently than this doc specifies, and why — or "None">

## Known issues / deferred
- <anything left imperfect, or "None">

## How to demo this phase
- <the exact commands/URL to show someone this phase working, in under 2 minutes>
```

Why: (a) each report is the guide-presentation script for that phase, ready-made; (b) pasting *actual* command output forces the verification to really be run, not assumed; (c) the "Deviations" section keeps this plan doc honest as the source of truth.

### 2. Incremental Inspection UI — `ui/app.py` (Streamlit, fully local)

One Streamlit app, one tab per phase, each tab unlocked as its phase completes. `pip install streamlit`, run with `streamlit run ui/app.py`, opens at `http://localhost:8501`. No external calls — fits the self-hosted constraint.

Tabs and when they unlock:

| Tab | Unlocks after | What you see |
|---|---|---|
| **DB Status** | Phase 0 | Connection check, extension version, table/column listing, row counts (0 initially) |
| **Corpus Browser** | Phase 1 | Pick any record: constructed `embedding_text` vs original stub side-by-side, question + option images rendered, params/tags shown |
| **Similarity Explorer** | Phase 2 | Pick a record → its top-10 nearest neighbors by text cosine and by image cosine (straight from the parquets), with images — the Phase 2 sanity check as a visual |
| **DB Browser** | Phase 3 | Counts by family/sub_type/difficulty (bar charts), sample rows, run the FTS smoke query from a text box |
| **Search Playground** | Phase 4 | Query box + optional filters → ranked results with images and the per-leg score breakdown (dense rank, sparse rank, RRF, rerank) per hit — this is the tab that matters most for the guide demo |
| **API Console** | Phase 5 | Health status; playground switches from calling `retrieve.py` directly to calling the live API (plus Swagger at `/docs` remains) |
| **Dedup Tester** | Phase 6 | Paste/select a candidate record → collision verdict, colliding question_ids shown with their images side-by-side |
| **Eval Dashboard** | Phase 7 | Recall@5 / MRR table, rerank on/off comparison, per-query hit/miss list |
| **Ingest Reports** | Phase 8 | List of ingest runs with added/skipped/flagged counts; drill into a run's duplicate report |

Build rule per phase: **the tab is part of the phase's "Done when"** — a phase isn't complete until its tab works. Tabs check for their prerequisites (file/DB state) and show a friendly "complete Phase N first" message instead of crashing, so the app is always runnable from Phase 0 onward.

Phase 0 addition to deps: `streamlit`.

---

## Phase 0 — Postgres + pgvector Foundation

**Goal:** Database up, extension enabled, schema created, deps installed. No data.

**Work:**
- `db/docker-compose.yml` using `pgvector/pgvector:pg16`, volume-mounted data dir, localhost-only port.
- `db/schema.sql`:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE questions (
    question_id     UUID PRIMARY KEY,
    family          TEXT NOT NULL,          -- fold_punch | mirror_water | rotation_series
    sub_type        TEXT NOT NULL,
    difficulty      INT,
    exam_style      TEXT,
    tags            TEXT[],
    correct_option  TEXT,
    stem            TEXT,
    explanation     TEXT,
    embedding_text  TEXT,                   -- the CONSTRUCTED text (Phase 1), not the stub
    image_dir       TEXT,
    params          JSONB,
    created_at      TIMESTAMPTZ,

    text_vec        vector(1024),           -- bge-m3
    image_vec       vector(768),            -- SigLIP (adjust to checkpoint dim)

    fts             tsvector GENERATED ALWAYS AS (
                        to_tsvector('english',
                            coalesce(embedding_text,'') || ' ' ||
                            coalesce(array_to_string(tags,' '),''))
                    ) STORED
);

CREATE INDEX ON questions USING GIN (fts);
CREATE INDEX ON questions USING hnsw (text_vec vector_cosine_ops);
CREATE INDEX ON questions USING hnsw (image_vec vector_cosine_ops);
CREATE INDEX ON questions (family);
CREATE INDEX ON questions (sub_type);
CREATE INDEX ON questions (difficulty);
```

- Python deps: `psycopg[binary]`, `pgvector`, `sentence-transformers`, `transformers` (SigLIP) or `open_clip_torch`, `fastapi`, `uvicorn`, `pandas`, `pyarrow`.

**Done when (verify by hand):**
- `docker compose up -d` succeeds; `psql -c "SELECT extversion FROM pg_extension WHERE extname='vector';"` prints a version.
- `\d questions` shows both vector columns and the generated `fts` column.
- Insert/select/delete one dummy row with a random 1024-dim vector from a scratch script.

---

## Phase 1 — Normalization: Construct Real Embedding Text

**Goal:** `data/corpus.jsonl` — 1,432 records with genuinely descriptive `embedding_text` built from `params` + `tags` + `difficulty`, and verified image paths.

This is the highest-leverage phase in the plan. The current stub text is near-identical across records; embedding it would give a text index where everything is everything's neighbor.

**Work — `rag/normalize.py`:**
- One script, with per-family templates in a **registry dict** (not if/elif) so new families are one-function additions:

```python
def _fold_punch(p):
    return (f"paper folding and punching, {p['fold_count']} folds "
            f"{' '.join(p['axis_sequence'])}, {p['punch_count']} punches, "
            f"{p['start_shape']} sheet")

def _mirror_water(p):
    return f"mirror water image, {p['figure_id']} figure, {p['axis']} axis reflection"

def _rotation_series(p):
    return (f"rotation series, {p['figure_id']} figure, {p['sequence_length']} "
            f"steps of {p['step_degrees']} degrees {p['direction']}")

def _generic(p):
    # Fallback for families with no template yet: flatten scalar params.
    parts = [f"{k} {v}" for k, v in p.items()
             if isinstance(v, (str, int, float))]
    return ", ".join(parts)

TEMPLATES = {
    "fold_punch": _fold_punch,
    "mirror_water": _mirror_water,
    "rotation_series": _rotation_series,
}

def text_for(rec):
    fn = TEMPLATES.get(rec["family"])
    if fn is None:
        log.warning("No template for family %r — using generic fallback. "
                    "Add one to TEMPLATES for better retrieval.", rec["family"])
        fn = _generic
    base = fn(rec["params"])
    return f"{base}, difficulty {rec['difficulty']}, {' '.join(rec['tags'])}"
```

- The `_generic` fallback means a brand-new family JSONL ingests immediately (tags + scalar params still give usable retrieval text); the warning tells you to write a proper template when convenient. New family = add one function + one dict entry, nothing else changes.

- Enrich where params allow (e.g. fold_punch `punch_shapes`, mirror_water `axis_offset` bucketed to "centered/offset") — but keep it deterministic. No LLM in this step; determinism = reproducibility = easy to defend to the guide.
- Verify every `image_paths.question` and all option images exist on disk; log missing ones to `data/missing_images.txt` rather than crashing.
- Keep the original stub text in a `stub_text_original` field for traceability.

**Done when:**
- `wc -l data/corpus.jsonl` == 1432.
- Spot-check with Python one record per family: constructed text reads like a sensible description, distinct across sub_types.
- Uniqueness check: `python -c "..."` counting distinct `embedding_text` values — should be in the hundreds (≈ sub_type count or higher), not single digits.
- `data/missing_images.txt` is empty or explained.

---

## Phase 2 — Embedding Pipeline (cached)

**Goal:** `data/embeddings/text_dense.parquet` + `image_dense.parquet`, one row per question, skip-if-cached.

**Work — `rag/embed.py`:**
- Text: `bge-m3` over constructed `embedding_text`, batched.
- Image: SigLIP over **question.png only** (options serve answer-comparison logic later, not retrieval).
- Cache keyed by `question_id`; re-runs embed only new records.

**Done when:**
- Both parquets have 1,432 rows (minus any missing-image records for the image file).
- Similarity sanity check in a scratch script: two same-`sub_type` records have clearly higher cosine (text and image) than cross-family pairs. If text similarities look flat/uniform, the Phase 1 templates are too coarse — enrich before proceeding.

---

## Phase 3 — Load into Postgres

**Goal:** All records as rows with vectors, metadata, auto-populated `fts`.

**Work — `db/load.py`:**
- Read corpus + parquets, batch `INSERT ... ON CONFLICT (question_id) DO UPDATE` via psycopg + pgvector adapter.
- `params` stored verbatim as JSONB.

**Done when:**
- `SELECT count(*) FROM questions;` == 1432.
- `SELECT family, count(*) FROM questions GROUP BY family;` matches 500/457/475.
- Nearest-neighbor query on an arbitrary row returns same/similar sub_type rows.
- `SELECT question_id FROM questions WHERE fts @@ plainto_tsquery('english','vertical fold');` returns rows.
- A combined filter+vector query (`WHERE family='rotation_series' AND difficulty=3 ORDER BY text_vec <=> :v LIMIT 5`) runs in ms.

---

## Phase 4 — Hybrid Retrieval

**Goal:** `rag/retrieve.py` — `search(query, image=None, filters=None, top_k=10)` returning ranked results with per-leg scores.

**Work:**
- Dense leg: bge-m3 embed query → `ORDER BY text_vec <=> :qvec LIMIT 50`.
- Sparse leg: `ts_rank_cd(fts, plainto_tsquery(:q))` → LIMIT 50.
- Optional image leg: SigLIP embed query image → `ORDER BY image_vec <=> :ivec LIMIT 50`.
- RRF fusion in one SQL CTE (dense ∪ sparse ∪ image legs, `SUM(1.0/(60+rank))`), filters applied inside each leg's WHERE.
- Rerank fused top-20 with `bge-reranker-v2-m3` → final top-k.
- Return per-stage scores (dense rank, sparse rank, RRF, rerank) for eval later.

**Done when:**
- 5 hand-written queries spanning all three families ("two vertical folds four punches", "arrow water reflection", "45 degree clockwise rotation series", …) each return topically correct top-5 — right family, plausible sub_types.
- A `difficulty` filter is respected end-to-end.
- A tags-only term (something absent from constructed prose but present in tags) still retrieves — proves the sparse leg contributes.

---

## Phase 5 — FastAPI Serving

**Goal:** `rag/api.py` — HTTP wrapper.

**Work:**
- `POST /search`: `{query, image_b64?, filters?, top_k}` → results with resolved image paths + score breakdown.
- `GET /health`: DB ping + models-loaded flags.
- Models loaded once via lifespan handler; psycopg connection pool.

**Done when:**
- Swagger UI at `/docs` runs a live query; a returned image path opens locally.
- Warm-request latency sub-second.

---

## Phase 6 — Dedup Gate

**Goal:** `rag/dedup.py` — pre-insert near-duplicate detection for newly generated questions (serves the UPGRADE_PHASES dedup objective; same table, no new infra).

**Work:**
- Embed candidate (text + image), nearest-neighbor **within same sub_type** on both vectors, flag if either cosine crosses threshold (start 0.92 text; image threshold tuned empirically — geometric renders cluster tight, expect it higher, possibly 0.97+).
- Return colliding `question_id`s so the generator can log what it duplicated.

**Done when:**
- A known near-duplicate pair (same sub_type, nearly identical params) → flagged.
- Two genuinely distinct same-sub_type records → not flagged. Tune thresholds until both hold.

---

## Phase 7 — Evaluation Harness

**Goal:** `eval/run_eval.py` printing Recall@5 and MRR; plugs into the wider EVALUATION.md framework.

**Work:**
- `eval/labeled_queries.jsonl`: 20–30 queries with known-relevant `question_id`s, spread across the three families and a range of sub_types.
- Metrics against Phase 4 pipeline, with `--no-rerank` toggle to measure whether the reranker earns its latency.

**Done when:**
- Metrics table prints; toggling rerank changes numbers (harness is sensitive, not green-by-default).
- Re-run after any threshold/template/model change as the standing regression check.

---

## Phase 8 — Incremental Ingestion (`rag/ingest.py`)

**Goal:** One command that takes any new JSONL (new batch of an existing family, or a brand-new family) and safely folds it into the live system — no manual re-runs of Phases 1–3, no full rebuild.

**Work:**
- `python -m rag.ingest data/chunked/new_family.jsonl [--skip-dedup]` runs the whole chain per record:
  1. **Normalize** (Phase 1 code, via the TEMPLATES registry — unknown families hit `_generic` with a warning, never crash).
  2. **Diff against DB**: `SELECT question_id FROM questions WHERE question_id = ANY(:ids)` — records already present are skipped unless `--force-reembed`.
  3. **Embed only the new records** (Phase 2 cache is already keyed by `question_id`, so this is free).
  4. **Dedup gate** (Phase 6): new records that collide with existing ones are written to `data/ingest_reports/<timestamp>_duplicates.jsonl` instead of inserted (override with `--skip-dedup`).
  5. **Upsert** (Phase 3 code, `ON CONFLICT DO UPDATE`) — the generated `fts` column repopulates itself, HNSW indexes absorb inserts incrementally, no reindex step.
  6. **Report**: print `added / skipped-existing / flagged-duplicate` counts and write the same to `data/ingest_reports/<timestamp>.json`.
- Idempotent by construction: running the same file twice adds nothing the second time.

**Done when:**
- Re-ingest one of the three existing JSONLs → report shows `added: 0, skipped: N`.
- Ingest a hand-made 3-record JSONL with a fake new family (`"family": "cube_dice"`) → generic-template warning fires, 3 rows appear in DB, `SELECT DISTINCT family` now shows 4 families, and a `/search` query with `filters={"family": "cube_dice"}` returns them.
- Ingest a copy of an existing record with a new UUID → dedup gate flags it into the duplicates report, row count unchanged.

---

## Scalability Notes (what grows for free vs. what to watch)

**Grows for free — no code changes:**
- **New families**: `family` is plain TEXT, `params` is JSONB, templates are a registry with a fallback. Schema never changes.
- **Row count**: pgvector HNSW indexes handle inserts incrementally and stay performant well past 1M rows — 1.4k → 100k is a non-event. The GIN index on `fts` likewise.
- **Filters on new param shapes**: JSONB means `params->>'anything'` is queryable without migration; add a partial/expression index only if a specific filter gets hot.

**Watch as the corpus grows (none block you now):**
- **~50k+ rows**: batch-embed on GPU and raise `LIMIT 50` per retrieval leg to ~100 before RRF, so fusion has enough candidates.
- **~250k+ rows**: consider `maintenance_work_mem` bump for HNSW builds, and move embedding from on-demand script to a small queue (Prefect fits, already in your stack).
- **Reranker latency**: cross-encoding top-20 is constant-time regardless of corpus size — the rerank stage never becomes the bottleneck, only the candidate-fetch legs do, and those are index-backed.
- **Eval set**: extend `eval/labeled_queries.jsonl` with a few queries per new family as it lands — the Phase 7 harness then doubles as your regression check that new data didn't degrade retrieval for old families.

---

## Sequencing Notes

0. **Every phase ends the same way**: write `reports/PHASE_N_COMPLETE.md` (with real command output pasted) and make that phase's UI tab work in `ui/app.py`. A phase without its report and tab is not done.

1. **Phase 1 is the make-or-break phase.** With a confirmed 100% stub rate, the constructed embedding text IS the text-retrieval signal. Everything downstream inherits its quality. Budget iteration time here — the Phase 2 similarity sanity check is the feedback loop.
2. Phases 0→3 strictly sequential. Phase 6 needs only Phase 3 and can run parallel to 4/5.
3. When the generation engine later produces real (non-stub) stems/explanations, re-run Phase 1→3 with `embedding_text` switching to real stem + constructed params text combined — the pipeline shape doesn't change, only the template function.
4. One Docker Postgres + local Python is the entire deployment footprint — the simplest honest "production-grade" at 1.4k records, and the easiest to present.
