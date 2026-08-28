"""Phase 2: embed corpus.jsonl into text_dense.parquet + image_dense.parquet.

Cached by question_id — re-runs only embed records missing from the parquet.
Text: bge-m3 over embedding_text. Image: SigLIP over question.png only.
"""
import json
import logging
from pathlib import Path

import pandas as pd
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGES_ROOT = REPO_ROOT / "data"
RAG_DATA = Path(__file__).resolve().parents[1] / "data"
CORPUS_PATH = RAG_DATA / "corpus.jsonl"
TEXT_PARQUET = RAG_DATA / "embeddings" / "text_dense.parquet"
IMAGE_PARQUET = RAG_DATA / "embeddings" / "image_dense.parquet"

TEXT_MODEL_NAME = "BAAI/bge-m3"
IMAGE_MODEL_NAME = "ViT-B-16-SigLIP"
IMAGE_PRETRAINED = "webli"


def load_corpus():
    return [json.loads(line) for line in open(CORPUS_PATH)]


def load_cached_ids(parquet_path):
    if parquet_path.exists():
        return set(pd.read_parquet(parquet_path, columns=["question_id"])["question_id"])
    return set()


def embed_text(records):
    cached_ids = load_cached_ids(TEXT_PARQUET)
    todo = [r for r in records if r["question_id"] not in cached_ids]
    if not todo:
        log.info("Text: nothing new to embed (%d cached).", len(cached_ids))
        return
    from sentence_transformers import SentenceTransformer

    log.info("Text: embedding %d new records with %s", len(todo), TEXT_MODEL_NAME)
    model = SentenceTransformer(TEXT_MODEL_NAME)
    vecs = model.encode([r["embedding_text"] for r in todo], batch_size=32,
                         show_progress_bar=True, normalize_embeddings=True)
    new_df = pd.DataFrame({
        "question_id": [r["question_id"] for r in todo],
        "vector": [v.tolist() for v in vecs],
    })
    if TEXT_PARQUET.exists():
        old_df = pd.read_parquet(TEXT_PARQUET)
        new_df = pd.concat([old_df, new_df], ignore_index=True)
    TEXT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    new_df.to_parquet(TEXT_PARQUET)
    log.info("Text: wrote %d total rows to %s", len(new_df), TEXT_PARQUET)


def embed_images(records):
    cached_ids = load_cached_ids(IMAGE_PARQUET)
    todo = []
    for r in records:
        if r["question_id"] in cached_ids:
            continue
        path = IMAGES_ROOT / r["image_paths"]["question"]
        if not path.exists():
            continue
        todo.append((r["question_id"], path))
    if not todo:
        log.info("Image: nothing new to embed (%d cached).", len(cached_ids))
        return
    import torch
    import open_clip

    log.info("Image: embedding %d new records with %s/%s", len(todo), IMAGE_MODEL_NAME, IMAGE_PRETRAINED)
    model, _, preprocess = open_clip.create_model_and_transforms(IMAGE_MODEL_NAME, pretrained=IMAGE_PRETRAINED)
    model.eval()

    ids, vectors = [], []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            imgs = torch.stack([preprocess(Image.open(p).convert("RGB")) for _, p in batch])
            feats = model.encode_image(imgs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            ids.extend(qid for qid, _ in batch)
            vectors.extend(feats.numpy().tolist())
            log.info("Image: %d/%d", min(i + batch_size, len(todo)), len(todo))

    new_df = pd.DataFrame({"question_id": ids, "vector": vectors})
    if IMAGE_PARQUET.exists():
        old_df = pd.read_parquet(IMAGE_PARQUET)
        new_df = pd.concat([old_df, new_df], ignore_index=True)
    IMAGE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    new_df.to_parquet(IMAGE_PARQUET)
    log.info("Image: wrote %d total rows to %s", len(new_df), IMAGE_PARQUET)


def main():
    records = load_corpus()
    embed_text(records)
    embed_images(records)


if __name__ == "__main__":
    main()
