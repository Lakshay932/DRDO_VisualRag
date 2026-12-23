"""Visual RAG: normalisation, embedding, hybrid retrieval, generation, ingest and the FastAPI app."""
from pathlib import Path

from dotenv import load_dotenv

# Load visual_rag/.env before any submodule reads its settings at import time
# (rag.retrieve reads VISUAL_RAG_DSN when it is imported).
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
