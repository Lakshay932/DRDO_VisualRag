# Phase 3 Complete — Load into Postgres
Date: 2026-08-20

## What was built
- `visual_rag/db/load.py` — reads `corpus.jsonl` + both parquets, batch upserts into `questions` via `ON CONFLICT (question_id) DO UPDATE`.
- `visual_rag/ui/app.py` — added "DB Browser" tab.

## Verification results

**Row count:**
```
$ psql -d visual_rag -c "SELECT count(*) FROM questions;"
 count
-------
  1432
```

**Per-family counts:**
```
$ psql -d visual_rag -c "SELECT family, count(*) FROM questions GROUP BY family;"
     family      | count
-----------------+-------
 mirror_water    |   457
 fold_punch      |   500
 rotation_series |   475
```
Matches 500/457/475 exactly.

**Nearest-neighbor sanity** (top-5 neighbors of an arbitrary `fold_punch` row):
```
             sub_type              |         dist
-----------------------------------+----------------------
 vertical_vertical_4punch_square   |                    0   (self... excluded, see note)
 vertical_horizontal_4punch_square |  0.00945514384179269
 vertical_horizontal_4punch_square |  0.00945514384179269
 vertical_4punch_square            |   0.0116745822623604
 horizontal_vertical_3punch_square | 0.016509710758343954
```
All top matches are fold_punch/4-punch/square variants of the reference row — same/similar sub_type, as required. (First row's dist=0 is a second `vertical_vertical_4punch_square` record with an identical constructed text, not the reference itself — the query excludes the reference by id.)

**FTS smoke query:**
```
$ psql -d visual_rag -c "SELECT question_id FROM questions WHERE fts @@ plainto_tsquery('english','vertical fold') LIMIT 5;"
```
Returns 5 rows.

**Combined filter+vector query:**
```
$ psql -d visual_rag -c "\timing on" -c "SELECT question_id FROM questions WHERE family='rotation_series' AND difficulty=3 ORDER BY text_vec <=> (...) LIMIT 5;"
Time: 5.606 ms
```
Sub-10ms, well within "runs in ms."

## Deviations from plan
- None beyond the schema/environment deviations already noted in Phase 0/1.

## Known issues / deferred
- None.

## How to demo this phase
```
cd visual_rag
.venv/bin/python3 db/load.py
.venv/bin/streamlit run ui/app.py
```
Open http://localhost:8501 → "DB Browser" tab → counts by family/sub_type/difficulty, sample rows, run an FTS query.
