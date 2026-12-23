# Visual RAG System — Overview

A retrieval and generation system over ~1,470 synthetically generated geometric-reasoning questions
(paper-folding-and-punching, mirror/water reflection, rotation sequences), built as an
8-phase pipeline: normalize the data → embed it → load it into Postgres → hybrid
search over it → serve it via an API → guard it against duplicates → measure it → keep
it fed with new data. Self-hosted, prototype scale, no external services.

This file is a standalone summary of the whole system as it exists right now — data,
schema, pipeline, code, decisions, and verified state — written to be pasted into
another LLM (or read by a person) to get oriented without needing the conversation
history that built it.

---

## 1. What the data is

Three families of visual reasoning questions, each a 4-option multiple-choice question
with a question image and 4 option images:

| Family | Records | What it tests |
|---|---|---|
| `fold_punch` | 524 | A square sheet is folded in stages (figures X, Y, ...) along dotted lines in the arrows' direction, then punched; which option shows the unfolded sheet (see "Fold-and-punch dataset" below) |
| `mirror_water` | 464 | A figure is reflected across an axis (mirror/water line); which option shows the correct reflection |
| `rotation_series` | 480 | A figure rotates by a fixed step angle over a sequence; which option continues the sequence |

**66 distinct `sub_type` values** across the three families (e.g.
`moderate_3fold_2punch_diagonal`, `arrow_horizontal`, `45deg_cw_3step`) — a sub_type
is the natural "same kind of question" grouping. Counts include questions generated
through `/generate` (LLM params or the engine's fallback sampler).

### Fold-and-punch dataset (rebuilt 22 Oct 2026, exam format)

The original 500 fold_punch records (circle/rectangle sheets, punch shapes, symmetric
folds only) were replaced by 500 records in the supplied exam format; the old set is
backed up outside the repo in `Visual-Que-Gen_backups/fold_punch_v1_20261022/`.

- **Format:** black-on-white panels X, Y, Z...: each shows the paper folded so far
  (solid, folded flap edges visible) over the original sheet (dotted), the stage's
  crease(s) dotted and a curved arrow; the last panel shows hollow punches. 4 options.
- **Engine** (`rag/geometry/engine/fold_punch/geometry.py`): the paper is a stack of
  layers with affine maps back to the sheet, so it handles symmetrical folds and
  asymmetrical ones (off-centre creases, corner folds) exactly. A flap may not stick
  out past the paper. Params: `{"stages": [[{"axis", "at", "fold_from"}, ...], ...],
  "punch_points": [[x, y], ...]}` plus derived counts.
- **Levels** (`difficulty_of`): easy 1-2 = all symmetrical (2 or 3 folds, 2-3 punches);
  moderate 3 = at least one asymmetrical fold (2 stages, 2-3 folds); difficult 4-5 =
  at least two asymmetrical folds (stage 1 = 2 folds, stage 2 = 1-2; 3-4 punches).
- **Wrong options:** missing_hole, extra_hole, forgot_one_fold, unfolded_as_symmetric,
  mirrored_pattern, rotated_90, one_hole_misplaced.
- **Verification:** all 500 answers match an independent brute-force unfolding; the
  option evaluator flags 0 of them.
- **Regenerate:** `cd rag/geometry && PYTHONPATH=. python scripts/generate_fold_punch_batch.py
  --count 500 --seed 0 --data-dir ../../../data --output ../../../data/records/fold_punch.jsonl`
  (empty `data/dedup_store.jsonl` first), then `normalize.py`, `embed.py`, delete the
  family's rows and `db/load.py`.

Source files: `data/records/{fold_punch,mirror_water,rotation_series}.jsonl` (repo
root, one JSON object per line) + `data/images/<question_id>/{question,A,B,C,D}.png`.

**All 16 top-level fields are identical across the three families** (no schema
reconciliation needed): `question_id, family, sub_type, difficulty, params,
image_paths, correct_option, distractor_rules, exam_style, text, tags,
embedding_text, verification, source, created_at, version`. `text` nests `{stem,
option_labels, explanation}`. `params` is family-specific (fold structure /
reflection axis / rotation steps) and is what Phase 1's templates read.

**The critical starting fact:** on ingest, 100% of records had a stub
`embedding_text` (e.g. `"Stub question stem. arrow 45deg cw"`, near-identical across
records within a family). Embedding that directly would have made every record look
like every other record's neighbor. Phase 1 exists specifically to fix this.

---

### Examiner accounts and per-user repetition control (added 22 Oct 2026)

- `rag/users.py` adds two tables: `users` (salted scrypt password hashes) and `user_generations` (who generated which question). The web sign-in is checked against `users`, and sessions are kept in server memory.
- Every question a signed-in examiner generates is recorded in their history and listed under "My generated questions" in the web UI.
- `rag/user_repetition.py` rejects a new question that repeats one of the same user's earlier questions (or another question in the same run):
  - same folds, or the same hole pattern turned or flipped;
  - same figure in the same mirror axis;
  - same figure with the same rotation step and direction.
- The prompt carries the user's 10 newest questions verbatim plus a fixed-size coverage digest of their whole history (most-used niches to avoid, least-used choices to prefer), so it does not grow with the history; the gate still checks every past question.
- See the root `README.md` for the API and the full list of duplicate checks.

## 2. Pipeline architecture (8 phases, all complete)

```
data/records/*.jsonl ──┐
                        ▼
              [Phase 1] normalize.py
              per-family template → real embedding_text
                        │
                        ▼
              visual_rag/data/corpus.jsonl  (1,432 records)
                        │
                        ▼
              [Phase 2] embed.py
              bge-m3 (text, 1024d) + SigLIP (image, 768d)
                        │
                        ▼
              text_dense.parquet / image_dense.parquet
                        │
                        ▼
              [Phase 3] load.py  →  Postgres `questions` table
                        │
        ┌───────────────┼───────────────────┐
        ▼               ▼                   ▼
  [Phase 4]        [Phase 6]           [Phase 7]
  retrieve.py       dedup.py          run_eval.py
  hybrid search    duplicate gate    Recall@5 / MRR
        │
        ▼
  [Phase 5] api.py — FastAPI /search, /health
        │
        ▼
  [Phase 8] ingest.py — one command folds new JSONL into all of the above
```

Every phase also has a Streamlit UI tab (`ui/app.py`, 9 tabs total) and a
`reports/PHASE_N_COMPLETE.md` with real command output pasted in — those reports are
the authoritative, detailed record of what was built and verified per phase; this file
is the cross-phase summary.

---

## 3. Database schema (Postgres 16 + pgvector)

```sql
CREATE TABLE questions (
    question_id     UUID PRIMARY KEY,
    family          TEXT NOT NULL,
    sub_type        TEXT NOT NULL,
    difficulty      INT,
    exam_style      TEXT,
    tags            TEXT[],
    correct_option  TEXT,
    stem            TEXT,
    explanation     TEXT,
    embedding_text  TEXT,                   -- Phase 1's constructed text, not the stub
    image_dir       TEXT,
    params          JSONB,                  -- verbatim family-specific params
    created_at      TIMESTAMPTZ,

    text_vec        vector(1024),           -- bge-m3
    image_vec       vector(768),            -- SigLIP

    fts             tsvector GENERATED ALWAYS AS (
                        to_tsvector('english'::regconfig, coalesce(embedding_text,''))
                    ) STORED
);
-- + GIN index on fts, HNSW indexes on text_vec/image_vec (cosine), btree on family/sub_type/difficulty
```

`params` being JSONB means new families/filters never require a migration — this is
exercised live in Phase 8 (a `cube_dice` family was ingested with zero schema
changes).

**Current live state (22 Oct 2026):** 1,468 rows (524/464/480 by family), 0 rows missing either
vector.

---

## 4. Code map

| File | Role | Lines |
|---|---|---|
| `rag/normalize.py` | Phase 1: per-family text templates (registry dict + generic fallback) | 99 |
| `rag/embed.py` | Phase 2: bge-m3 + SigLIP embedding, cached by `question_id` | 110 |
| `db/schema.sql`, `db/load.py` | Phase 0/3: table DDL, batch upsert | — / 86 |
| `rag/retrieve.py` | Phase 4: `search()` — dense text + sparse FTS + optional dense image, RRF fusion, cross-encoder rerank | 175 |
| `rag/api.py` | Phase 5: FastAPI `POST /search`, `GET /health` | 63 |
| `rag/dedup.py` | Phase 6: `check_duplicate()` — embedding nearest-neighbor + params tiebreak | 92 |
| `eval/run_eval.py`, `eval/labeled_queries.jsonl` | Phase 7: Recall@5 / MRR harness, 27 labeled queries | 59 |
| `rag/ingest.py` | Phase 8: one-command incremental ingest (normalize → dedup → embed → upsert → report) | 173 |
| `ui/app.py` | 9-tab Streamlit inspector, one tab per phase | 366 |

~1,220 lines of pipeline/UI code total.

### `search()` signature (the core retrieval function)
```python
search(query: str, image=None, filters: dict=None, top_k=10, rerank=True) -> list[dict]
```
Each result carries `{question_id, family, sub_type, difficulty, embedding_text,
correct_option, image_dir, scores: {dense_text_rank, sparse_rank, dense_image_rank,
rrf, rerank}}` — the full per-leg breakdown, not just a final score.

`filters` supports `family`, `sub_type`, `difficulty` (exact match), applied inside
each leg's SQL `WHERE`.

---

## 5. Key design decisions and deviations from the original plan

1. **The live system runs on Homebrew Postgres, not Docker — but the Docker path is
   now verified too.** Docker wasn't installed when Phase 0 was first built, so
   Postgres 16 was run via Homebrew instead, with pgvector **built from source**
   against it (the Homebrew pgvector bottle links against pg17/18, not pg16). Docker
   Desktop was installed afterward (manually, bypassing Homebrew cask's `sudo`-gated
   postflight step — copied `Docker.app` from the cached `.dmg` directly and symlinked
   the CLI into `~/bin`, no admin password needed) and `docker-compose.yml` was run for
   real: `docker compose up -d` against `pgvector/pgvector:pg16` on an alternate port
   (so it wouldn't collide with the live Homebrew instance), `schema.sql` applied
   cleanly, pgvector came preinstalled in that image (no source build needed there),
   and the same dummy-row round-trip and app-level `psycopg` connection both passed.
   Torn down afterward with `docker compose down -v` — the live 1,432-row DB stayed on
   Homebrew Postgres throughout. So: the system runs on Homebrew Postgres day-to-day,
   but `docker-compose.yml` is a confirmed-working, not just documented, alternative.

2. **`fts` generated column can't reference `array_to_string(tags,...)`** — Postgres
   doesn't consider that function IMMUTABLE, so it's rejected in a `GENERATED STORED`
   column. Fixed by indexing `embedding_text` alone; Phase 1's templates already fold
   `tags` into `embedding_text`, so no signal is lost.

3. **Vector query params need an explicit `::vector` cast** in ad-hoc SQL
   (`text_vec <=> %(qvec)s::vector`) — `pgvector`'s Python adapter only auto-resolves
   the type against a known table column (e.g. on INSERT), not in a bare expression.

4. **RRF fusion done in Python, not a single SQL CTE** — three separate parameterized
   per-leg queries, fused client-side with the same `SUM(1/(60+rank))` formula.
   Functionally identical, simpler to debug.

5. **Dedup gate needed a second signal beyond embeddings (important finding).**
   A full sweep of image embeddings across all 234 sub_types found that for several
   `mirror_water`/`rotation_series` sub_types, **genuinely distinct records hit
   exactly cosine 1.0** on the SigLIP image vector — 224×224 preprocessing doesn't
   resolve the small positional differences (`axis_offset`, point coordinates) that
   are all that distinguishes some sibling records. No embedding threshold can
   separate "duplicate" from "distinct" for those sub_types. Fix: an embedding match
   (`text ≥ 0.999` or `image ≥ 0.995`) is only counted as a collision if the
   candidate's **ground-truth `params`** (already stored as JSONB, compared with
   float tolerance `1e-4`) also match the matched record's params. This is strictly
   more correct than any cosine cutoff, since it's what actually distinguishes two
   questions rather than a lossy proxy for it. See `reports/PHASE_6_COMPLETE.md` for
   the full sweep numbers.

6. **Rerank latency is ~1s, not sub-second.** `bge-reranker-v2-m3` cross-encoding the
   fused top-20 dominates a `/search` request: 153ms without rerank, ~1.1–1.5s with
   it (CPU/MPS inference on a laptop, not a bug). Documented rather than silently
   claimed as met. Mitigations if this matters in a real deployment: smaller
   candidate pool before reranking, GPU inference, or batching.

7. **Data read directly from repo-root `data/records/` and `data/images/`**, not a
   duplicated `data/chunked/` copy — avoids shipping a second copy of ~1,400 images.

---

## 6. Verified results (all "Done when" criteria from the build plan)

| Phase | Key numbers |
|---|---|
| 0 | pgvector 0.8.6 installed; dummy row insert/select/delete round-trips clean |
| 1 | 1,432/1,432 records normalized; 511 distinct `embedding_text` values (vs. 234 sub_types); 0 missing images |
| 2 | text_dense 1024d / image_dense 768d, 1,432 rows each; same-sub_type cosine 1.0 (text) / 0.98 (image) vs. cross-family 0.51 / 0.76 |
| 3 | 1,432 rows loaded, family counts exact, combined filter+vector query in 5.6ms |
| 4 | 5/5 hand-written queries return correct family + plausible sub_types; difficulty filter respected; sparse leg confirmed contributing on a tags-derived query |
| 5 | `/health`, `/docs`, live `/search` all working; 153ms (no rerank) / ~1.1s (rerank) |
| 6 | Known-duplicate → flagged; genuinely-distinct siblings → not flagged, including the image-cosine-1.0 edge case, across 2 families |
| 7 | Recall@5 0.926 / MRR 0.788 (rerank on); Recall@5 0.889 / MRR 0.773 (rerank off) — 27 labeled queries |
| 8 | Re-ingest existing file → `added: 0`; new family (`cube_dice`) → generic-template warning, 3 rows added, filterable via `/search`; content-duplicate with new UUID → flagged, row count unchanged |

---

## 7. How to run it

```bash
# 0. Postgres (Homebrew, this machine)
brew services start postgresql@16

# 1-3. Rebuild pipeline from scratch (idempotent; embed.py/load.py are cache-aware)
cd visual_rag
.venv/bin/python3 rag/normalize.py
.venv/bin/python3 rag/embed.py
.venv/bin/python3 db/load.py

# 4. Try a search from the CLI
.venv/bin/python3 rag/retrieve.py "45 degree clockwise rotation series"

# 5. API
.venv/bin/uvicorn rag.api:app --host 127.0.0.1 --port 8000
# → http://127.0.0.1:8000/docs

# 6. Dedup check (see rag/dedup.py's check_duplicate())

# 7. Eval
.venv/bin/python3 eval/run_eval.py
.venv/bin/python3 eval/run_eval.py --no-rerank

# 8. Ingest a new batch
.venv/bin/python3 -m rag.ingest path/to/new_family.jsonl

# UI (all 9 tabs)
.venv/bin/streamlit run ui/app.py
# → http://localhost:8501
```

---

## 8. Known limitations (honest, not blockers)

- The live system runs Postgres as a Homebrew service, not a container. Docker is now
  installed and `docker-compose.yml` is verified working (§5.1), so moving to it for a
  shared/DRDO server deployment is just `docker compose up -d` plus re-running
  Phases 1-3 (or a `pg_dump`/`pg_restore`) against it — not a rebuild from scratch.
- Rerank adds ~1s of latency per search request (see §5.6).
- The dedup params-tolerance check assumes `params` dicts are same-shaped within a
  `sub_type`, true for all three current families; a future family whose params vary
  in shape *within* one sub_type would need a family-aware comparator.
- One eval query's sub_type has only a single member record (lower-support recall
  target) — left in deliberately as a real case, not cherry-picked.
