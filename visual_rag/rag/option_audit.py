"""Audit existing questions with the visual option evaluator (rag/geometry/evaluate/option_similarity.py).

python -m rag.option_audit                         # the whole corpus
python -m rag.option_audit ../data/records/llm_generated_*.jsonl

Writes data/evaluation/option_audit.json: per-family counts plus every flagged question
with its issues and distractor rules. Read-only: nothing is deleted or re-ingested.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "geometry"))
from evaluate.option_similarity import option_issues  # noqa: E402

RAG_DATA = Path(__file__).resolve().parents[1] / "data"
IMAGES_ROOT = Path(__file__).resolve().parents[2] / "data"
REPORT_PATH = RAG_DATA / "evaluation" / "option_audit.json"


def audit(paths, images_root=IMAGES_ROOT):
    flagged, totals, kinds = [], Counter(), Counter()
    for path in paths:
        for line in open(path):
            rec = json.loads(line)
            fam = rec["family"]
            totals[fam] += 1
            opts = {letter: str(Path(images_root) / p) for letter, p in rec["image_paths"]["options"].items()}
            issues = option_issues(opts, rec["correct_option"], fam)
            if issues:
                flagged.append({"question_id": rec["question_id"], "family": fam, "sub_type": rec["sub_type"],
                                "figure_id": rec["params"].get("figure_id"), "correct": rec["correct_option"],
                                "distractor_rules": rec["distractor_rules"], "issues": issues})
                kinds.update({(fam, i.split(" ")[1].rstrip(":")) for i in issues})
    by_family = {f: {"questions": n, "flagged": sum(1 for x in flagged if x["family"] == f)} for f, n in totals.items()}
    return {"sources": [str(p) for p in paths], "by_family": by_family,
            "issue_counts": {f"{f}/{k}": n for (f, k), n in sorted(kinds.items())}, "flagged": flagged}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", default=[str(RAG_DATA / "corpus.jsonl")])
    ap.add_argument("--images-root", default=str(IMAGES_ROOT), help="dir the records' image paths are relative to")
    args = ap.parse_args()
    report = audit(args.paths, args.images_root)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    for fam, c in report["by_family"].items():
        print(f"{fam:16s} {c['flagged']:4d} / {c['questions']:4d} flagged ({c['flagged'] / c['questions']:.1%})")
    for k, n in report["issue_counts"].items():
        print(f"  {k}: {n} questions")
    print(f"report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
