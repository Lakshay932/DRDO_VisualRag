"""Phase 7: Recall@5 / MRR against rag.retrieve.search."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.evaluate import load_queries
from rag.retrieve import search


def evaluate(rerank=True, top_k=5):
    queries = load_queries()
    recalls, rrs = [], []
    per_query = []
    for q in queries:
        results = search(q["query"], filters={"family": q["family"]}, top_k=top_k, rerank=rerank)
        result_ids = [r["question_id"] for r in results]
        relevant = set(q["relevant_ids"])
        hit = any(rid in relevant for rid in result_ids)
        recalls.append(1.0 if hit else 0.0)
        rr = 0.0
        for rank, rid in enumerate(result_ids, start=1):
            if rid in relevant:
                rr = 1.0 / rank
                break
        rrs.append(rr)
        per_query.append({"query": q["query"], "family": q["family"], "hit": hit, "rr": rr})
    return {
        "recall_at_k": sum(recalls) / len(recalls),
        "mrr": sum(rrs) / len(rrs),
        "n_queries": len(queries),
        "per_query": per_query,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    metrics = evaluate(rerank=not args.no_rerank, top_k=args.top_k)
    print(f"Recall@{args.top_k}: {metrics['recall_at_k']:.3f}")
    print(f"MRR: {metrics['mrr']:.3f}")
    print(f"n_queries: {metrics['n_queries']}")
    print()
    for pq in metrics["per_query"]:
        mark = "HIT " if pq["hit"] else "MISS"
        print(f"  [{mark}] rr={pq['rr']:.2f}  ({pq['family']})  {pq['query']}")


if __name__ == "__main__":
    main()
