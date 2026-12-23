"""End-to-end check of per-user generation history and the repetition evaluator.

Needs the API running. Signs in as two examiners, generates twice as the first one and
checks: the history lists every question, nothing in run 2 repeats run 1 (or another
run-2 question), the prompt carries the do-not-repeat list, and the second examiner's
history is separate. Adds the generated questions to the bank, like any /generate call.

    python eval/test_user_generation.py examiner1 <password> examiner2 <password> [family] [count]
"""
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag.user_repetition import repeat_reason  # noqa: E402

API = "http://127.0.0.1:8000"
OUT = ROOT / "data" / "evaluation" / "user_repetition_test.json"
QUERIES = {"fold_punch": "moderate folds with one off-centre fold", "mirror_water": "procedural figure reflected across a vertical mirror line",
           "rotation_series": "procedural rotating cw in steps of 30 degrees"}


def login(user, password):
    r = requests.post(f"{API}/login", json={"username": user, "password": password})
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['token']}"}


def forced_repeat(old_params):
    """Push a deliberate repeat (the user's own folds, other punches) through the real
    generation gate and return the gate's reason - it must be a repeat rejection."""
    import numpy as np
    from rag import generate
    from evaluate.store import DedupStore
    for punch_count in (2, 3, 4):  # same folds; the engine places a different set of punches
        if punch_count == old_params["punch_count"]:
            continue
        try:
            given = generate.VALIDATORS["fold_punch"]({"stages": old_params["stages"], "punch_count": punch_count})
        except ValueError:
            continue
        store = DedupStore(generate.STORE_PATHS["fold_punch"])
        attempt, reason = generate._try_build("fold_punch", given, np.random.default_rng(0), store,
                                              [("fold_punch", old_params)])
        if reason and not reason.startswith("duplicate"):
            return reason
    return None


def main():
    u1, p1, u2, p2 = sys.argv[1:5]
    family = sys.argv[5] if len(sys.argv) > 5 else "fold_punch"
    count = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    h1, h2 = login(u1, p1), login(u2, p2)
    before = len(requests.get(f"{API}/my/generated", headers=h1).json()["questions"])
    other_before = len(requests.get(f"{API}/my/generated", headers=h2).json()["questions"])
    ids = [x["question_id"] for x in requests.post(f"{API}/search", json={
        "query": QUERIES[family], "filters": {"family": family}, "top_k": 6}).json()["results"]]

    runs = []
    for _ in range(2):
        d = requests.post(f"{API}/generate", json={"question_ids": ids, "count": count}, headers=h1, timeout=1800).json()
        runs.append(d)
        print(f"run {len(runs)}: {len(d['generated'])} generated, origins {[g['origin'] for g in d['generated']]}")
        print("   " + "\n   ".join(d["log"]))
    prompt = requests.post(f"{API}/generate/prompt", json={"question_ids": ids, "count": count}, headers=h1).json()["user"]

    hist = requests.get(f"{API}/my/generated", headers=h1).json()["questions"]
    run1 = [(g["family"], g["params"]) for g in runs[0]["generated"]]
    run2 = [(g["family"], g["params"]) for g in runs[1]["generated"]]
    repeats = [repeat_reason(f, p, run1 + run2[:i]) for i, (f, p) in enumerate(run2)]
    repeat_rejections = sum(line.count("repeat of this user's earlier question") for d in runs for line in d["log"])
    result = {
        "user": u1, "family": family, "count_per_run": count,
        "generated_per_run": [len(d["generated"]) for d in runs],
        "history_before": before, "history_after": len(hist),
        "history_newest_first": [h["generated_at"] for h in hist] == sorted((h["generated_at"] for h in hist), reverse=True),
        "run2_repeats_of_earlier": sum(r is not None for r in repeats),
        "repeat_rejections_sent_back_to_llm": repeat_rejections,
        "prompt_has_do_not_repeat_list": "Do NOT repeat them" in prompt,
        "other_user_history_unchanged": len(requests.get(f"{API}/my/generated", headers=h2).json()["questions"]) == other_before,
        "logs": [d["log"] for d in runs], "usage": [d.get("usage") for d in runs],
    }
    if family == "fold_punch":
        result["forced_repeat_reason"] = forced_repeat(runs[0]["generated"][0]["params"])
        assert (result["forced_repeat_reason"] or "").startswith("repeat of this user's earlier question"), result["forced_repeat_reason"]
    assert result["history_after"] == before + sum(result["generated_per_run"]), result
    assert result["run2_repeats_of_earlier"] == 0, repeats
    assert result["prompt_has_do_not_repeat_list"] and result["other_user_history_unchanged"] and result["history_newest_first"]
    OUT.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("logs",)}, indent=1))
    print("user generation test passed ->", OUT)


if __name__ == "__main__":
    main()
