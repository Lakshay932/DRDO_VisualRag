# Phase 2 Complete — Embedding Pipeline (cached)
Date: 2026-08-20

## What was built
- `visual_rag/rag/embed.py` — text embeds `embedding_text` with `BAAI/bge-m3` (1024-dim), image embeds `question.png` with `ViT-B-16-SigLIP`/webli via open_clip (768-dim). Both cached by `question_id`, skip-if-cached.
- `visual_rag/data/embeddings/text_dense.parquet`, `image_dense.parquet` — 1,432 rows each.
- `visual_rag/ui/app.py` — added "Similarity Explorer" tab.

## Verification results

**Row counts and dims:**
```
text rows 1432 dim 1024
image rows 1432 dim 768
```
Matches the schema's `text_vec vector(1024)` / `image_vec vector(768)` exactly — no dimension mismatch to reconcile at load time.

**Similarity sanity check** (two records of the same `sub_type` `fold_punch/vertical_vertical_4punch_square` vs. a cross-family pair):
```
text  same-subtype cos: 1.000
text  cross-family cos: 0.514
image same-subtype cos: 0.984
image cross-family cos: 0.760
```
Both legs show a clear gap between same-sub_type and cross-family similarity — the embeddings carry real signal, not noise. (Text similarity is exactly 1.0 here because these two records share every param that feeds the `fold_punch` template — same fold_count/axes/punch_count/shape/difficulty/tags — so the constructed text is byte-identical; distinct sub_types produced 511 distinct texts in Phase 1, so this isn't a global collapse.)

## Deviations from plan
- Ran as a background process (~2.5 min: 1 min text batch-encoding, ~1.5 min image encoding) rather than foreground, since `bge-m3` downloads ~2.2GB of weights on first use.
- SigLIP checkpoint pinned to `ViT-B-16-SigLIP` (`webli` pretrained tag) via `open_clip_torch`, per the plan's "adjust to checkpoint dim" note.

## Known issues / deferred
- None.

## How to demo this phase
```
cd visual_rag
.venv/bin/python3 rag/embed.py     # no-op if parquets already current (cached by question_id)
.venv/bin/streamlit run ui/app.py
```
Open http://localhost:8501 → "Similarity Explorer" tab → pick a record, see its top-10 text and image neighbors.
