# Visual RAG — Retrieval and Geometry-Verified Generation of Non-Verbal Reasoning Questions

A prototype question-bank system for **non-verbal visual reasoning** items: paper folding and punching, mirror / water images, and rotation series. It was built as a proof of concept for institutional test creation, with the candidate-assessment batteries of the Defence Institute of Psychological Research (DIPR), DRDO in mind.

- **Search** the bank in plain English with hybrid retrieval: dense text + keyword + image vectors, fused with Reciprocal Rank Fusion and reranked by a cross-encoder.
- **Generate** new, verified questions from any search result. An LLM proposes only the *parameters* (folds, mirror axis, rotation step). A deterministic geometry engine computes the answer, draws the figures and the mistake-modelling wrong options, and runs every quality gate. **No answer is ever written by the LLM.**
- **Control duplicates and repetition** at seven points, including a per-examiner check that stops a user's new questions from repeating their earlier ones.
- **Export** candidate papers and answer keys as PDFs; ask grounded questions about the bank; inspect every pipeline stage in an engineering dashboard.

![Hybrid search results](docs/screenshots/search_results.png)

---

## Contents

- [Key results](#key-results)
- [How it works](#how-it-works)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Using the system](#using-the-system)
- [API reference](#api-reference)
- [Duplicate and repetition control](#duplicate-and-repetition-control)
- [Testing and evaluation](#testing-and-evaluation)
- [Data](#data)
- [Reports](#reports)
- [Security notes and known limitations](#security-notes-and-known-limitations)
- [Deployment notes](#deployment-notes)
- [Project history](#project-history)

---

## Key results

Measured on 22 Oct 2026 against the running system (`eval/system_test.py`, `rag/evaluate.py`, `eval/run_eval.py`):

| What | Result |
|---|---|
| Answer keys re-derived from stored geometry | **1,466 / 1,466 confirmed, 0 wrong** |
| Fold answers vs an independent brute-force solver | **522 / 522 match** |
| Retrieval on 27 labelled queries | **Recall@5 0.926 · MRR@10 0.857 · NDCG@10 0.975** |
| Filter correctness | 0 violations in 300 filtered results |
| Search latency (mean) | 59 ms without rerank · 532 ms with rerank |
| Duplicate detection | copies under a new ID flagged 20/20 · originals 0/20 · 0 answer-geometry collisions |
| Visual option audit, new fold set | 0 flagged items |
| Website walkthrough (browser automation) | 18 / 18 checks pass, no JavaScript errors, no failed requests |
| Generators (smoke test) | 20 / 20 verified for each family |

---

## How it works

```mermaid
flowchart LR
  subgraph Ingress
    UI[Web UI<br/>sign-in · search · ask · generate · export] --> API[FastAPI :8000]
    ST[Streamlit inspector :8501]
  end
  subgraph Retrieval
    ENC[bge-m3 · SigLIP] --> LEGS[dense text · sparse FTS · dense image] --> RRF[RRF fusion] --> RR[cross-encoder rerank]
  end
  subgraph Generation
    CTX[context: schemas + example params<br/>+ user's recent items + coverage digest] --> LLM[LLM via OpenRouter<br/>proposes params only] --> GEO[geometry engine<br/>answer · distractors · figures]
  end
  subgraph Verification
    G[D1/D2/D3 duplicate hashes · per-user repetition<br/>option evaluator · quality + solvability]
  end
  DB[(PostgreSQL 16 + pgvector<br/>questions · users · user_generations)]
  API --> Retrieval --> Generation --> Verification
  Verification -- accepted --> DB
  Verification -. reason + valid alternatives, up to 3 rounds .-> LLM
  DB --> LEGS
```

1. **Index.** Each raw record carries a placeholder stem. It gets a real description from per-family templates, built from its parameters. The description and question image are embedded (bge-m3 1024-d, SigLIP 768-d) and loaded into one PostgreSQL table with HNSW (vector), GIN (full-text) and B-tree (filter) indexes.
2. **Search.**
   - Each retrieval leg is a parameterised SQL query with the user's filters in its `WHERE` clause.
   - The ranked lists are fused by RRF (`Σ 1/(60+rank)`), and the top 20 are reranked by `bge-reranker-v2-m3`.
   - Every result carries its per-leg ranks and scores, so the ordering is explainable.
3. **Generate.**
   - The selected results' parameters, plus each family's JSON schema, go to the LLM.
   - Its JSON reply is validated. For fold questions the paper is folded stage by stage, and an impossible fold is rejected with the paper's shape and folds that would work there.
   - The family's geometry engine then builds the question.
   - Rejected proposals go back to the LLM with the exact reason, for up to 3 rounds. A deterministic sampler fills any slot still empty.
4. **Verify and store.** Accepted questions pass every gate, are ingested immediately (searchable and exportable), and are recorded in the signed-in examiner's history.

A full description with every diagram is in the [final project report](visual_rag/reports/Visual_RAG_Final_Report.pdf). These include the architecture, the Level 0/1/2 data-flow diagrams, the sequence, activity and state diagrams, and the ER diagram.

---

## Repository structure

```
Visual-Que-Gen/
├── README.md                     ← this file
├── .gitignore
├── .github/workflows/ci.yml      ← lint + repetition-evaluator self-check on every push
├── data/                         ← the question bank (shared by every component)
│   ├── records/                  ← source records, one JSONL per family / generation run
│   ├── images/<question_id>/     ← question.png + A.png … D.png for every question
│   ├── dedup_store*.jsonl        ← D1/D2/D3 hashes of every accepted question, per family
│   └── reports/                  ← batch scorecards (HTML + JSON + contact sheet)
├── docs/
│   ├── RAG_BUILD_PHASES_FINAL.md ← the original 8-phase build plan
│   ├── design_reference/         ← UI design mock-ups the web app was built from
│   └── screenshots/              ← images used in this README
└── visual_rag/                   ← the application
    ├── .env.example              ← configuration template (copy to .env)
    ├── requirements.txt          ← pinned Python dependencies
    ├── SYSTEM_OVERVIEW.md        ← standalone technical summary of the system
    ├── db/                       ← database schema, loader, Docker Compose
    ├── rag/                      ← retrieval, generation, ingest, API (Python package)
    │   └── geometry/             ← geometry engines, distractors, renderers, quality gates
    ├── ui/                       ← web app (HTML) and Streamlit inspector
    ├── eval/                     ← evaluation harness, system test, end-to-end tests
    ├── data/                     ← derived data: corpus, embeddings, evaluation outputs
    └── reports/                  ← final report + phase-wise report (PDF)
```

### What each file does

**Database — `visual_rag/db/`**

| File | Purpose |
|---|---|
| `schema.sql` | `questions` table (metadata, JSONB params, 1024-d text and 768-d image vectors, generated full-text column, HNSW/GIN/B-tree indexes) plus `users` and `user_generations`. |
| `load.py` | Bulk-loads `corpus.jsonl` and the cached embeddings into PostgreSQL (idempotent upsert). |
| `docker-compose.yml` | Optional PostgreSQL 16 + pgvector container for local or server use. |

**Retrieval, generation and serving — `visual_rag/rag/`**

| File | Purpose |
|---|---|
| `__init__.py` | Package marker; loads `visual_rag/.env` before any module reads its settings. |
| `normalize.py` | Turns raw records into searchable descriptions using per-family templates (generic fallback for new families); writes `data/corpus.jsonl`. |
| `embed.py` | Embeds descriptions (bge-m3) and question images (SigLIP) into Parquet caches keyed by `question_id`; only new records are embedded. |
| `retrieve.py` | Hybrid search: model loading, `encode_text` / `encode_image`, dense and sparse SQL legs, RRF fusion, cross-encoder rerank. |
| `api.py` | FastAPI app: search, ask, generate, export, sign-in and history endpoints; serves the web UI and question images. |
| `ask.py` | Grounded answers: retrieves records, then asks the LLM to answer only from them, with citations. |
| `generate.py` | LLM-proposed, geometry-built generation: context builder, per-family validators, gates, self-correction loop, fallback sampler. |
| `user_repetition.py` | Per-user repetition evaluator (same folds, same hole pattern turned / flipped, same figure + axis, same figure + rotation step). Run it for a self-check. |
| `users.py` | Examiner accounts (salted scrypt hashes), sessions and generation history. CLI: `python -m rag.users add / list`. |
| `ingest.py` | One-command incremental ingest of a new JSONL: normalise → duplicate gate → embed → upsert → report. |
| `dedup.py` | Ingest-time duplicate gate: nearest neighbours in the same sub-type must also match on params. |
| `pdf_export.py` | Renders a candidate paper (one question per page) and a separate answer key as PDFs. |
| `option_audit.py` | Runs the visual option evaluator over the whole bank; writes `data/evaluation/option_audit.json`. |
| `evaluate.py` | Retrieval evaluation: hit rate, MRR, NDCG, precision, recall at k = 1, 5, 10; filter correctness; leg contribution; latency. |

**Geometry pipeline — `visual_rag/rag/geometry/`**

| Path | Purpose |
|---|---|
| `engine/fold_punch/geometry.py` | Layered-paper fold engine: each layer is a polygon plus an affine map to the sheet; validates folds, punches through every layer, computes the answer and the 1–5 difficulty. |
| `engine/fold_punch/sampler.py` | Random fold questions for a target level (Easy 1–2, Moderate 3, Difficult 4–5) and punch placement. |
| `engine/mirror_water/` | Mirror / water reflection engine, figure library and procedural figures, difficulty scoring. |
| `engine/rotation_series/` | Rotation-sequence engine and difficulty scoring. |
| `distractors/` | Wrong options that model real student mistakes, one module per family. |
| `render/` | Exam-format image renderers. Fold questions: figures X, Y, Z with dotted creases, curved arrows and hollow punches. |
| `evaluate/dedup.py` | D1 parameter hash, D2 answer-geometry hash (normalised over the square's 8 symmetries), D3 perceptual hash. |
| `evaluate/store.py` | Persistent dedup store (the `data/dedup_store*.jsonl` files). |
| `evaluate/option_similarity.py` | Pixel-level option evaluator: near-identical, same shape merely moved, or malformed options. |
| `evaluate/quality.py` | Quality gates: unique answer, distinct options, image sanity, solvability (answer re-derived from params). |
| `evaluate/report.py` | Batch scorecards (funnel, difficulty × sub-type heatmap, distractor-rule usage). |
| `scripts/generate_*_batch.py` | Gated batch generators, one per family (also used by `rag/generate.py` to build each question). |
| `scripts/batch_common.py` | The gated loop, dedup hashing and reporting shared by the batch scripts and the generator. |
| `schemas/record.py` | The `Record` Pydantic model every component reads or writes. |
| `textgen/`, `providers/` | Question stems, option labels and explanations (template-based stub provider). |

**User interfaces — `visual_rag/ui/`**

| File | Purpose |
|---|---|
| `web/index.html` | Sign-in page (checks credentials against the server). |
| `web/search.html` | Search console, result detail, grounded Ask, generation, "My generated questions", PDF export. |
| `app.py` | Streamlit inspector with 9 tabs: DB status, corpus browser, similarity explorer, DB browser, search playground, API console, dedup tester, eval dashboard, ingest reports. |

**Evaluation and tests — `visual_rag/eval/`**

| File | Purpose |
|---|---|
| `labeled_queries.jsonl` | 27 natural-language queries (9 per family); relevance is recomputed from the live corpus. |
| `run_eval.py` | Quick Recall@5 / MRR, with `--no-rerank` for comparison. |
| `system_test.py` | End-to-end system test against the running API (see [Testing](#testing-and-evaluation)). |
| `test_user_generation.py` | End-to-end test of examiner history and the repetition evaluator (uses the live LLM). |

**Derived data — `visual_rag/data/`**

| Path | Purpose |
|---|---|
| `corpus.jsonl` | Every record with its constructed description (the text that is embedded and searched). |
| `embeddings/*.parquet` | Cached text and image vectors; `db/load.py` uses them, so a fresh setup needs no re-embedding. |
| `evaluation/*.json` | Latest outputs of the retrieval evaluation, option audit, system test, user test and website walkthrough. |
| `ingest_reports/*.json` | One report per ingest run (added, skipped, flagged IDs). |
| `missing_images.txt` | Image-path check from normalisation (empty = every image exists). |

---

## Quick start

For a full step-by-step installation on macOS, Linux or Windows, with every command and fixes for common errors, see the **[local setup guide](docs/LOCAL_SETUP.md)**.

### Prerequisites

- **Python 3.12** (3.11+ works).
- **PostgreSQL 16 with pgvector** (0.8.x), either through Docker or a local install.
- **About 10 GB free disk.** On first run the three models download from Hugging Face (~7.7 GB): bge-m3, SigLIP ViT-B-16, bge-reranker-v2-m3.
- **16 GB RAM** recommended. The models run on CPU or Apple MPS; no GPU is required.
- **Optional:** an [OpenRouter](https://openrouter.ai) API key, for Ask and LLM-assisted generation.

### 1. Database

```bash
# Option A — Docker
docker compose -f visual_rag/db/docker-compose.yml up -d
# then set VISUAL_RAG_DSN in visual_rag/.env (see step 3)

# Option B — local PostgreSQL 16 with pgvector installed
createdb visual_rag
```

Then create the tables:

```bash
psql "<your DSN>" -f visual_rag/db/schema.sql      # e.g. psql -d visual_rag -f ...
```

### 2. Python environment

```bash
cd visual_rag
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 3. Configuration

```bash
cp .env.example .env      # then fill in the values — see "Configuration" below
```

### 4. Build the index

The embeddings are cached in `data/embeddings/`, so loading takes seconds:

```bash
.venv/bin/python rag/normalize.py     # data/records → data/corpus.jsonl
.venv/bin/python rag/embed.py         # embeds only records not yet cached
.venv/bin/python db/load.py           # upserts corpus + vectors into PostgreSQL
```

### 5. Create examiner accounts

```bash
.venv/bin/python -m rag.users add examiner1 'examiner1pass' "Examiner 1"
.venv/bin/python -m rag.users add examiner2 'examiner2pass' "Examiner 2"
.venv/bin/python -m rag.users list
```

**Default demo credentials** (created by the commands above):

| Username | Password |
|---|---|
| `examiner1` | `examiner1pass` |
| `examiner2` | `examiner2pass` |

Change a password at any time with `python -m rag.users add <username> '<new_password>' "<Display Name>"`.

### 6. Run

```bash
.venv/bin/uvicorn rag.api:app --host 127.0.0.1 --port 8000   # web app + API
.venv/bin/streamlit run ui/app.py                              # engineering inspector (optional)
```

| Page | URL |
|---|---|
| Web application | http://127.0.0.1:8000/index.html |
| Interactive API docs | http://127.0.0.1:8000/docs |
| Inspector | http://127.0.0.1:8501 |

---

## Configuration

All settings live in `visual_rag/.env` (template: [`visual_rag/.env.example`](visual_rag/.env.example)). The real `.env` is git-ignored.

| Variable | Default | Used for |
|---|---|---|
| `VISUAL_RAG_OPENROUTER_API_KEY` | – | `/ask` and `/generate`. Without it, search and export still work, `/ask` explains that no LLM is configured, and `/generate` uses only the deterministic sampler. |
| `VISUAL_RAG_OPENROUTER_MODEL` | – | Any OpenRouter model id. The evaluation used `nvidia/nemotron-3-ultra-550b-a55b:free`. Because the LLM only proposes parameters, a small or local model works. |
| `VISUAL_RAG_DSN` | `dbname=visual_rag` | libpq connection string for PostgreSQL. |
| `VISUAL_RAG_API_URL` | `http://localhost:8000` | Where the Streamlit inspector reaches the API. |

---

## Using the system

<table>
<tr><td width="50%"><img src="docs/screenshots/login.png" alt="Sign-in"></td><td width="50%"><img src="docs/screenshots/result_detail.png" alt="Result detail"></td></tr>
<tr><td>Sign in with an examiner account.</td><td>Open a result: question figures, options, description and score breakdown.</td></tr>
<tr><td><img src="docs/screenshots/generate.png" alt="Generate"></td><td><img src="docs/screenshots/my_generated.png" alt="My generated questions"></td></tr>
<tr><td>Generate questions from the current results; each passes every check before it appears.</td><td>"My generated questions": your history, newest first, with answer reveal and PDF export.</td></tr>
</table>

1. **Sign in, then search.** Type a query such as *"moderate folds with one off-centre fold"*. Optionally pick a family and difficulty, and turn reranking on or off.
2. **Inspect** a result's figures, options and per-technique scores.
3. **Export:** "Turn these results into a paper" downloads a candidate-paper PDF and a separate answer-key PDF.
4. **Ask** a question about the results. The answer cites the records it used.
5. **Generate:**
   - Choose how many questions you want; "View context before generating" shows the exact prompt.
   - New questions appear with their checks log and are added to the bank.
   - They also appear in **My generated questions**, which the repetition check uses for your next generation.

### Generating a batch without the LLM

```bash
cd visual_rag/rag/geometry
PYTHONPATH=. python scripts/generate_fold_punch_batch.py --count 500 --seed 0 \
    --data-dir ../../../data --output ../../../data/records/fold_punch_new.jsonl
cd ../.. && .venv/bin/python -m rag.ingest ../data/records/fold_punch_new.jsonl
```

<img src="docs/screenshots/fold_levels.png" alt="Fold-and-punch levels" width="420">

---

## API reference

All request bodies are JSON. Full schemas are at `/docs`.

| Method and path | Sign-in | Body | Returns |
|---|---|---|---|
| `GET /health` | – | – | `{db_ok, models_loaded}` |
| `POST /login` | – | `{username, password}` | `{token, username, display_name}` · 401 on wrong credentials |
| `POST /logout` | token | – | `{ok}` |
| `GET /my/generated` | **required** | – | the user's generated questions, newest first |
| `POST /search` | – | `{query, filters?, top_k=10, rerank=true, image_b64?}` | ranked results with per-leg ranks, RRF and rerank scores |
| `POST /ask` | – | `{query, filters?, top_k=5}` | `{answer, sources, model}` |
| `POST /generate/prompt` | optional | `{question_ids, count}` | the exact system + user messages `/generate` will send |
| `POST /generate` | optional* | `{question_ids, count}` | new questions, checks log, LLM usage (calls, tokens, seconds) |
| `POST /export/paper` | – | `{question_ids}` | candidate-paper PDF |
| `POST /export/answer_key` | – | `{question_ids}` | answer-key PDF |

\* With a token (`Authorization: Bearer <token>`), generation is checked against and recorded in that user's history. The web UI always sends it.

Filters: `family` (`fold_punch` · `mirror_water` · `rotation_series`), `sub_type`, `difficulty` (1–5).

---

## Duplicate and repetition control

| # | Check | Catches |
|---|---|---|
| 1 | Prompt rule | The LLM is told to choose new values, not copy the examples. |
| 2 | D1 parameter hash | The exact same recipe. |
| 3 | D2 answer-geometry hash | The same answer from a different recipe, including turned or flipped copies (fold: 8 symmetries of the square, 1/64 grid). |
| 4 | D3 perceptual hash (32×32, Hamming ≤ 3) | The same picture. |
| 5 | Per-user repetition evaluator | A near-repeat of the user's own earlier questions: same folds with moved punches, same hole pattern turned or flipped, same figure + axis, same figure + rotation step. The history is also listed in the prompt. |
| 6 | Feedback | Every rejection reason goes back to the LLM; accepted hashes are recorded at once, so a repeat later in the same reply is caught. |
| 7 | Ingest gate | Nearest neighbours in the same sub-type must *also* match on params. Embeddings alone are not enough: distinct mirror and rotation items can reach cosine 1.0. |

---

## Testing and evaluation

Run these from `visual_rag/`, with PostgreSQL and the API running:

```bash
.venv/bin/python eval/system_test.py --user examiner1 --password '<pw>'   # full system test
.venv/bin/python eval/system_test.py --skip-llm --user examiner1 --password '<pw>'   # without live LLM calls
.venv/bin/python -m rag.evaluate                     # retrieval metrics → data/evaluation/retrieval_eval.json
.venv/bin/python eval/run_eval.py [--no-rerank]      # quick Recall@5 / MRR
.venv/bin/python -m rag.option_audit                 # visual option audit over the whole bank
.venv/bin/python -m rag.user_repetition              # repetition evaluator self-check (no DB needed)
.venv/bin/python eval/test_user_generation.py examiner1 '<pw>' examiner2 '<pw>'   # per-user history test (live LLM)
```

`system_test.py` checks:
- the environment;
- re-derivation of **every** stored answer key (pixel comparison);
- an independent brute-force fold solver;
- duplicate detection;
- the option audit;
- every API endpoint, including sign-in and history;
- live generation;
- generator smoke tests on a fresh store.

Results are written to `data/evaluation/system_test.json`.

Live `/generate` calls add questions to the bank, exactly as the website does.

CI (`.github/workflows/ci.yml`) runs `pyflakes` over the codebase and the repetition-evaluator self-check on every push. The full system test needs PostgreSQL, the models and the running API, so it is run locally.

---

## Data

| Family | Questions* | What the candidate does | Key parameters |
|---|---|---|---|
| `fold_punch` | 524 | A square sheet is folded in stages (figures X, Y, Z) and punched; choose how it looks unfolded. | fold stages (axis, position, side), punch points |
| `mirror_water` | 464 | Choose the correct reflection of a figure in a mirror or water line. | figure, axis, axis offset |
| `rotation_series` | 480 | A figure rotates by a fixed step; choose the next frame. | figure, step angle, direction, sequence length |

\* At the time of writing (1,468 in total, 66 sub-types). The bank grows as questions are generated.

- **Each question:** one question image, four option images, its parameters (sufficient to re-derive the answer), the correct option, the distractor rules, a difficulty from 1 to 5, and tags.
- **Fold difficulty:** Easy = levels 1–2 (symmetrical folds), Moderate = level 3 (≥ 1 asymmetrical fold), Difficult = levels 4–5 (≥ 2 asymmetrical folds, more overlap).
- **Correct option:** placed on a random letter for every question, so A–D are balanced.

---

## Reports

| Report | Contents |
|---|---|
| [`visual_rag/reports/Visual_RAG_Final_Report.pdf`](visual_rag/reports/Visual_RAG_Final_Report.pdf) | 60-page project report for DRDO / DIPR: problem, solution, environment, data engineering, methodology with all diagrams, tech stack, implementation, persistence and telemetry, testing and cost, conclusion and future work. |
| [`visual_rag/reports/Visual_RAG_Phase_Report.pdf`](visual_rag/reports/Visual_RAG_Phase_Report.pdf) | Phase-wise completion report, Phases 0–15: what was built, verification output, deviations and how to demo each phase. |
| [`visual_rag/SYSTEM_OVERVIEW.md`](visual_rag/SYSTEM_OVERVIEW.md) | Standalone technical summary of the data, schema, pipeline and design decisions. |

---

## Security notes and known limitations

- **Sign-in protects history and per-user generation only.** `/search`, `/ask`, `/export/*` and `/generate` are open to anyone who can reach the server, and search results include the correct option. Before exposing the server beyond a trusted network, require a session token on every endpoint and put the app behind HTTPS.
- **Answer records are not served publicly.** Only `data/images` is published as static files; `data/records` (the answer keys) is not.
- **Sessions are kept in server memory,** so restarting the API signs everyone out. Passwords are stored only as salted scrypt hashes.
- **Development database password:** the `db/docker-compose.yml` password is for local use only, and the port is bound to `127.0.0.1`. Change it for any shared deployment.
- **Free LLM models** often run out of tokens while reasoning. Generation then uses the deterministic fallback; correctness never depends on the model.
- **Legacy items:** 383 mirror and rotation items from before the option evaluator have an option that looks too similar to the answer. They can be regenerated with the same gated pipeline.
- **Retrieval relevance is metadata-based** (same sub-type), not judged by exam setters.

---

## Deployment notes

The system has three parts with very different hosting needs:

| Part | Needs | Fits |
|---|---|---|
| Web UI (`ui/web`) | static HTML | any static host, including Vercel |
| API (`rag/api.py`) | Python with ~7.7 GB of model weights, 16 GB RAM, a long-running process | a VM or container host (e.g. Render, Railway, Fly.io, AWS / GCP, an on-premise server) |
| Database | PostgreSQL 16 + pgvector | managed Postgres with pgvector (e.g. Neon, Supabase) or self-hosted |

Serverless functions (such as Vercel's) cannot hold the embedding and reranking models. A Vercel deployment would therefore host the web UI only, pointing at an API hosted elsewhere. Within DRDO, the whole stack can run on-premise with a locally hosted LLM, since every other model is already local.

---

## Project history

| Phase | Work |
|---|---|
| 0–3 | PostgreSQL + pgvector foundation; normalisation; embeddings; database load |
| 4–5 | Hybrid retrieval; FastAPI serving |
| 6–8 | Ingest-time duplicate gate; evaluation harness; incremental ingest |
| 9 | Extended retrieval evaluation |
| 10 | Web application, grounded Ask, PDF export |
| 11 | Geometry-verified LLM generation |
| 12 | Behaviour-preserving refactor |
| 13 | Exam-format fold-and-punch dataset |
| 14 | Examiner accounts and per-user repetition control |
| 15 | Cleanup, system test, final evaluation |

Details of each phase, with verification output, are in the [phase-wise report](visual_rag/reports/Visual_RAG_Phase_Report.pdf).
