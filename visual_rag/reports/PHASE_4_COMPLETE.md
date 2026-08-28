# Phase 4 Complete — Hybrid Retrieval
Date: 2026-08-20

## What was built
- `visual_rag/rag/retrieve.py` — `search(query, image=None, filters=None, top_k=10, rerank=True)`. Dense text leg (bge-m3, `text_vec <=> qvec`), sparse leg (`ts_rank_cd` over `fts`), optional dense image leg (SigLIP), RRF-fused (`SUM(1/(60+rank))`), reranked with `bge-reranker-v2-m3` on the fused top-20. Returns per-leg rank + RRF + rerank score per hit.

## Verification results

**5 hand-written queries spanning all three families** (top-5 each, family/sub_type shown):
```
"two vertical folds four punches"      → all fold_punch, 4punch_* sub_types
"arrow water reflection"               → all mirror_water, arrow_horizontal
"45 degree clockwise rotation series"  → all rotation_series, 45deg_cw_3step (exact match)
"vertical vertical punch square"       → all fold_punch, vertical_* square/shapes sub_types
"circle sheet with star punches"       → all fold_punch, *_shapes sub_types
```
Every query returns the correct family with plausible sub_types in all top-5.

**Difficulty filter respected end-to-end:**
```
search('rotation series', filters={'family':'rotation_series','difficulty':3}, top_k=5)
→ all 5 results: difficulty=3, rotation_series, 45deg_cw_3step
```

**Sparse leg contributes** (query = `hand_designed`, a tag term, `rerank=False` to isolate legs):
```
mirror_water hook_diagonal_anti {dense_text_rank: 9,  sparse_rank: 8,  rrf: 0.029}
mirror_water hook_vertical      {dense_text_rank: 7,  sparse_rank: 16, rrf: 0.028}
...
```
`sparse_rank` is populated (not None) on every hit — the FTS leg is contributing to the fusion, not just the dense leg.

## Deviations from plan
- **RRF fusion done in Python**, not as a single SQL CTE — each leg's SQL query returns ranked `(question_id, rank)` pairs, and `_rrf_fuse` combines them client-side. Functionally identical to the CTE approach (same `SUM(1/(60+rank))` formula), simpler to read and debug, and the three legs already had to be separate parameterized queries (dense/sparse/image use different tables of NULL-able columns).
- **Vector params require an explicit `::vector` cast** in ad-hoc similarity expressions (`text_vec <=> %(qvec)s::vector`) — psycopg/pgvector's `register_vector` only auto-resolves the type when the parameter binds to a known column (e.g. an INSERT), not in a bare expression; without the cast Postgres defaulted the Python list to `double precision[]` and the `<=>` operator lookup failed. Fixed in `retrieve.py` and `dedup.py`.
- `bge-reranker-v2-m3` loaded via `sentence_transformers.CrossEncoder` (it's a standard cross-encoder checkpoint), not a separate `FlagEmbedding` dependency — one fewer package.

## Known issues / deferred
- None.

## How to demo this phase
```
cd visual_rag
.venv/bin/python3 rag/retrieve.py "45 degree clockwise rotation series"
```
Or via the UI once Phase 5's Search Playground tab is live (query box + score breakdown per hit).
