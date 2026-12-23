"""End-to-end evaluation of the Phase 4/5 hybrid retrieval pipeline (rag.retrieve.search).

Ground truth is METADATA-based, not human-judged: eval/labeled_queries.jsonl has 27
natural-language queries (9 per family, distinct sub_types), each with `relevant_ids` =
every corpus record sharing that exact sub_type (built in Phase 7). Relevance here means
"same sub_type as the query was written for" — a proxy for human judgment, not a
substitute for it.

Two relevance passes are run:
  - unfiltered: the query alone, no family/difficulty filter — what a real user gets.
    This is the primary result. It also produces family_acc/subtype_acc, which would be
    trivially 1.0 under a family filter and so are only meaningful unfiltered.
  - family-filtered: same queries with filters={"family": ...} — shows in-family ranking
    quality once the family is already known, and doubles as part of the filter-
    correctness check.

Usage: .venv/bin/python3 rag/evaluate.py
"""
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.retrieve import search

REPO_ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = REPO_ROOT / "eval" / "labeled_queries.jsonl"
CORPUS_PATH = REPO_ROOT / "data" / "corpus.jsonl"
OUT_PATH = REPO_ROOT / "data" / "evaluation" / "retrieval_eval.json"

K_VALUES = (1, 5, 10)
MAX_K = max(K_VALUES)


def load_queries():
    """Labelled queries with `relevant_ids` recomputed from the current corpus (every record
    sharing the query's family + sub_type), so newly generated questions count too."""
    by_sub = {}
    for r in (json.loads(l) for l in open(CORPUS_PATH)):
        by_sub.setdefault((r["family"], r["sub_type"]), []).append(r["question_id"])
    queries = [json.loads(l) for l in open(QUERIES_PATH)]
    for q in queries:
        q["relevant_ids"] = by_sub.get((q["family"], q["sub_type"]), [])
    return queries


def load_corpus_index():
    return {r["question_id"]: r for r in (json.loads(l) for l in open(CORPUS_PATH))}


def dcg(grades):
    return sum(g / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg_at_k(grades, k):
    idcg = dcg(sorted(grades, reverse=True)[:k])
    return dcg(grades[:k]) / idcg if idcg else 0.0


def evaluate_relevance(queries, filter_by_family, rerank=True):
    """One relevance pass over all queries. Returns (per_query, aggregate)."""
    per_query = []
    for q in queries:
        filters = {"family": q["family"]} if filter_by_family else None
        results = search(q["query"], filters=filters, top_k=MAX_K, rerank=rerank)
        relevant = set(q["relevant_ids"])
        ids = [r["question_id"] for r in results]
        families = [r["family"] for r in results]
        sub_types = [r["sub_type"] for r in results]
        # graded relevance for NDCG: 2 = exact sub_type match, 1 = same family, 0 = other
        grades = [2 if rid in relevant else (1 if fam == q["family"] else 0)
                  for rid, fam in zip(ids, families)]

        first_rel_rank = next((i + 1 for i, rid in enumerate(ids) if rid in relevant), None)

        entry = {
            "query": q["query"], "family": q["family"], "sub_type": q["sub_type"],
            "n_relevant": len(relevant), "n_returned": len(ids),
            "top5": [{"question_id": r["question_id"], "family": r["family"],
                      "sub_type": r["sub_type"], "scores": r["scores"]} for r in results[:5]],
        }
        for k in K_VALUES:
            topk_ids, topk_fam, topk_st = ids[:k], families[:k], sub_types[:k]
            hits = sum(1 for rid in topk_ids if rid in relevant)
            entry[f"hit_rate@{k}"] = 1.0 if hits > 0 else 0.0
            entry[f"precision@{k}"] = hits / k
            entry[f"recall@{k}"] = hits / len(relevant) if relevant else 0.0
            entry[f"ndcg@{k}"] = ndcg_at_k(grades, k)
            entry[f"family_acc@{k}"] = sum(1 for fam in topk_fam if fam == q["family"]) / k
            entry[f"subtype_acc@{k}"] = sum(1 for st in topk_st if st == q["sub_type"]) / k
            entry[f"mrr@{k}"] = (1.0 / first_rel_rank) if (first_rel_rank and first_rel_rank <= k) else 0.0
        per_query.append(entry)

    aggregate = {}
    metric_keys = [k for k in per_query[0] if "@" in k]
    for mk in metric_keys:
        aggregate[mk] = statistics.mean(pq[mk] for pq in per_query)
    return per_query, aggregate


def evaluate_leg_contribution(per_query_unfiltered):
    """Fraction of final (unfiltered, reranked) top-10 hits each leg contributed to."""
    total, dense_hits, sparse_hits, image_hits = 0, 0, 0, 0
    for pq in per_query_unfiltered:
        for r in pq["top5"]:
            total += 1
            s = r["scores"]
            dense_hits += s.get("dense_text_rank") is not None
            sparse_hits += s.get("sparse_rank") is not None
            image_hits += s.get("dense_image_rank") is not None
    return {
        "n_results_inspected": total,
        "dense_text_leg_share": dense_hits / total if total else 0.0,
        "sparse_leg_share": sparse_hits / total if total else 0.0,
        "dense_image_leg_share": image_hits / total if total else 0.0,
        "note": "image leg is never populated here — eval queries are text-only, no image passed to search().",
    }


def evaluate_latency(queries, rerank):
    # warm up (model load) once, untimed
    search(queries[0]["query"], top_k=MAX_K, rerank=rerank)
    times = []
    for q in queries:
        t0 = time.perf_counter()
        search(q["query"], top_k=MAX_K, rerank=rerank)
        times.append(time.perf_counter() - t0)
    times.sort()
    n = len(times)
    return {
        "n_queries": n,
        "mean_s": statistics.mean(times),
        "p50_s": times[n // 2],
        "p95_s": times[min(n - 1, int(n * 0.95))],
        "min_s": times[0],
        "max_s": times[-1],
    }


def evaluate_filter_correctness(queries, corpus_by_id):
    violations = []
    checked = 0

    # family filter, all 27 queries
    for q in queries:
        results = search(q["query"], filters={"family": q["family"]}, top_k=MAX_K, rerank=False)
        for r in results:
            checked += 1
            if r["family"] != q["family"]:
                violations.append({"query": q["query"], "expected_family": q["family"],
                                    "got_family": r["family"], "question_id": r["question_id"]})

    # family + difficulty filter, one sample query per family
    seen_fam = set()
    for q in queries:
        if q["family"] in seen_fam:
            continue
        seen_fam.add(q["family"])
        rid0 = q["relevant_ids"][0]
        difficulty = corpus_by_id[rid0]["difficulty"]
        results = search(q["query"], filters={"family": q["family"], "difficulty": difficulty},
                          top_k=MAX_K, rerank=False)
        for r in results:
            checked += 1
            if r["family"] != q["family"] or r["difficulty"] != difficulty:
                violations.append({"query": q["query"], "expected_family": q["family"],
                                    "expected_difficulty": difficulty, "got_family": r["family"],
                                    "got_difficulty": r["difficulty"], "question_id": r["question_id"]})

    return {"n_checked": checked, "n_violations": len(violations), "violations": violations,
            "correct": len(violations) == 0}


def main():
    queries = load_queries()
    corpus_by_id = load_corpus_index()

    print(f"Loaded {len(queries)} labeled queries. Running unfiltered relevance pass (rerank=True)...")
    per_query_unfiltered, agg_unfiltered = evaluate_relevance(queries, filter_by_family=False, rerank=True)

    print("Running family-filtered relevance pass (rerank=True)...")
    per_query_filtered, agg_filtered = evaluate_relevance(queries, filter_by_family=True, rerank=True)

    print("Measuring leg contribution (unfiltered top-5)...")
    leg_contribution = evaluate_leg_contribution(per_query_unfiltered)

    print("Checking filter correctness...")
    filter_correctness = evaluate_filter_correctness(queries, corpus_by_id)

    print("Measuring latency (rerank=True)...")
    latency_rerank = evaluate_latency(queries, rerank=True)
    print("Measuring latency (rerank=False)...")
    latency_norerank = evaluate_latency(queries, rerank=False)

    report = {
        "n_queries": len(queries),
        "methodology": (
            "Ground truth is metadata-based (not human-judged): relevant_ids for each "
            "query = every corpus record sharing the query's exact sub_type. NDCG uses "
            "graded relevance 2=exact sub_type match, 1=same family, 0=other."
        ),
        "unfiltered": {"aggregate": agg_unfiltered, "per_query": per_query_unfiltered},
        "family_filtered": {"aggregate": agg_filtered, "per_query": per_query_filtered},
        "leg_contribution": leg_contribution,
        "filter_correctness": filter_correctness,
        "latency": {"rerank_true": latency_rerank, "rerank_false": latency_norerank},
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nWrote raw results to {OUT_PATH}")

    print("\n=== Unfiltered relevance (rerank=True) ===")
    for k in K_VALUES:
        print(f"  hit_rate@{k}={agg_unfiltered[f'hit_rate@{k}']:.3f}  "
              f"precision@{k}={agg_unfiltered[f'precision@{k}']:.3f}  "
              f"recall@{k}={agg_unfiltered[f'recall@{k}']:.3f}  "
              f"mrr@{k}={agg_unfiltered[f'mrr@{k}']:.3f}  "
              f"ndcg@{k}={agg_unfiltered[f'ndcg@{k}']:.3f}  "
              f"family_acc@{k}={agg_unfiltered[f'family_acc@{k}']:.3f}  "
              f"subtype_acc@{k}={agg_unfiltered[f'subtype_acc@{k}']:.3f}")
    print(f"\nFilter correctness: {filter_correctness['n_checked']} checked, "
          f"{filter_correctness['n_violations']} violations")
    print(f"Latency rerank=True : mean={latency_rerank['mean_s']*1000:.0f}ms "
          f"p50={latency_rerank['p50_s']*1000:.0f}ms p95={latency_rerank['p95_s']*1000:.0f}ms")
    print(f"Latency rerank=False: mean={latency_norerank['mean_s']*1000:.0f}ms "
          f"p50={latency_norerank['p50_s']*1000:.0f}ms p95={latency_norerank['p95_s']*1000:.0f}ms")


if __name__ == "__main__":
    main()
