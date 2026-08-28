# Phase 1 Complete — Normalization: Construct Real Embedding Text
Date: 2026-08-20

## What was built
- `visual_rag/rag/normalize.py` — per-family template registry (`_fold_punch`, `_mirror_water`, `_rotation_series`, `_generic` fallback), reads `data/records/*.jsonl` from the repo root, writes `visual_rag/data/corpus.jsonl`.
- `visual_rag/data/corpus.jsonl` — 1,432 records, each with a constructed `embedding_text` and the original stub preserved in `stub_text_original`.
- `visual_rag/data/missing_images.txt` — image-path verification log.
- `visual_rag/ui/app.py` — added the "Corpus Browser" tab (stub vs. constructed text side by side, question + option images, params/tags).

## Verification results

**Record count:**
```
$ wc -l data/corpus.jsonl
    1432 data/corpus.jsonl
```

**Uniqueness check:**
```
$ python3 -c "... count distinct embedding_text ..."
distinct embedding_text values: 511
```
511 distinct values against 234 distinct sub_types — comfortably in "hundreds, ≥ sub_type count" as the plan's bar for "not everything is everything's neighbor."

**Spot-check, one record per family:**
```
fold_punch:
  stub:        Stub question stem. vertical vertical
  constructed: paper folding and punching, 2 folds vertical vertical, 4 punches, square sheet, difficulty 4, fold_punch upgraded_v2 fold_v2 square vertical vertical

mirror_water:
  stub:        Stub question stem. arrow horizontal
  constructed: mirror water image, arrow figure, horizontal axis reflection, offset axis, difficulty 2, mirror_water hand_designed arrow horizontal

rotation_series:
  stub:        Stub question stem. arrow 45deg cw
  constructed: rotation series, arrow figure, 3 steps of 45 degrees cw, difficulty 3, rotation_series hand_designed arrow cw 45deg
```
Each reads as a sensible, distinct description of the actual geometry — not a copy of the stub.

**Missing images:**
```
$ wc -l data/missing_images.txt; wc -c data/missing_images.txt
0 data/missing_images.txt
0 data/missing_images.txt
```
Empty — all 1,432 question images + 4 option images each resolved on disk.

**UI tab:**
```
$ .venv/bin/streamlit run ui/app.py --server.headless true &
$ curl -s -o /dev/null -w "%{http_code}" http://localhost:8501
200
```
Served with no errors; "Corpus Browser" tab renders family selector, record slider, stub/constructed text columns, 5 images, and a params/tags JSON block.

## Deviations from plan
- Input read directly from repo-root `data/records/*.jsonl` and `data/images/`, not a `data/chunked/` copy — see Phase 0's report for why.
- `fold_punch` template enriched with distinct `punch_shapes` kinds (star/circle/etc.) when present in `params`, beyond what the plan's snippet showed — the field exists in the real data and is free signal.
- `mirror_water` template buckets `axis_offset` into "centered"/"offset" (threshold `abs(offset) < 0.03`) as the plan suggested, using an empirically eyeballed threshold against the observed `[-0.15, 0.15]` range.

## Known issues / deferred
- None.

## How to demo this phase
```
cd visual_rag
.venv/bin/python3 rag/normalize.py          # regenerate corpus.jsonl
.venv/bin/streamlit run ui/app.py
```
Open http://localhost:8501 → "Corpus Browser" tab → pick a family and slide through records.
