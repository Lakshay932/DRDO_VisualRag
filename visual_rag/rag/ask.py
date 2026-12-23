"""Retrieval-augmented answers: rag.retrieve.search() finds real questions, an LLM
(via OpenRouter) explains/answers using only that retrieved context. The LLM never
invents a new question or geometry — it only talks about what was actually retrieved.
"""
import os

from rag import retrieve  # importing the rag package loads visual_rag/.env

OPENROUTER_API_KEY = os.environ.get("VISUAL_RAG_OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.environ.get("VISUAL_RAG_OPENROUTER_MODEL", "")

_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
    return _client


def max_tokens_for(paid_cap):
    """Free (":free") models cost nothing and are often reasoning models whose thinking
    counts toward max_tokens, so give them room. Paid models keep `paid_cap`, since
    OpenRouter checks credit against max_tokens before running the call."""
    return 8000 if OPENROUTER_MODEL.endswith(":free") else paid_cap


SYSTEM_PROMPT = """You explain geometric-reasoning exam questions (paper folding \
and punching, mirror/water reflection, rotation sequences) using ONLY the numbered \
context records given to you.

Rules:
- Answer using only the provided records. Never invent a question, a family, a \
sub_type, or a geometric fact that isn't in the context.
- Cite the records you use by their number, like [1] or [2].
- Plain prose only — no markdown (no **bold**, no bullet/numbered lists, no \
headers). This renders in a plain text box, not a markdown viewer.
- If the context doesn't actually answer the user's question, say so plainly \
instead of guessing.
- Be concise."""


def _build_context(results):
    """Each record's text plus a pointer to its visual assets (1 question image +
    4 option images). The image paths are reference metadata, not visible to a text
    LLM. (Generating new questions uses a params-based context instead: rag.generate.)"""
    lines = []
    for i, r in enumerate(results, start=1):
        lines.append(
            f"[{i}] family={r['family']} sub_type={r['sub_type']} "
            f"difficulty={r['difficulty']}\n"
            f"    text: {r['embedding_text']}\n"
            f"    images: question.png + 4 options (A/B/C/D).png at {r['image_dir']}/"
        )
    return "\n".join(lines)


def answer(query, top_k=5, filters=None, rerank=True):
    """Retrieve real questions for `query`, then ask the LLM to answer grounded in them.

    Returns {"answer": str, "sources": [...], "model": str}. If no API key is
    configured, returns an explanatory `answer` instead of raising, so the caller
    (the UI) can show it directly.
    """
    results = retrieve.search(query, filters=filters, top_k=top_k, rerank=rerank)

    if not OPENROUTER_API_KEY or not OPENROUTER_MODEL:
        missing = "VISUAL_RAG_OPENROUTER_API_KEY" if not OPENROUTER_API_KEY else "VISUAL_RAG_OPENROUTER_MODEL"
        return {
            "answer": f"LLM not configured — set {missing} in visual_rag/.env. "
                      "Retrieval itself still works; see `sources` below.",
            "sources": results,
            "model": None,
        }
    if not results:
        return {"answer": "No matching questions were found for that query.", "sources": [], "model": OPENROUTER_MODEL}

    context = _build_context(results)
    completion = _get_client().chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context records:\n{context}\n\nQuestion: {query}"},
        ],
        max_tokens=max_tokens_for(500),
    )
    return {
        "answer": completion.choices[0].message.content,
        "sources": results,
        "model": OPENROUTER_MODEL,
    }


if __name__ == "__main__":
    import json
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "what kinds of rotation series questions do you have?"
    print(json.dumps(answer(q, top_k=5), indent=2, default=str))
