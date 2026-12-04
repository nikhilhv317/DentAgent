"""
Preference pairs for DPO on the SOAP/report adapter.

    python ml/data/build_dpo.py --policy soap-v3          # -> ml/data/processed/dpo_soap.jsonl

Two sources, both with no human labelling cost:

  checker    Fresh synthetic cases (ml/lora/make_data.py, a seed the SFT data never
             used). For each, K drafts are SAMPLED (temperature > 0) from the policy
             adapter and from the base model. Every draft is run through the app's
             own checks: grounding (invented findings), citations and safety
             (allergies/conditions missing, negated or prescribed against). A draft
             that fails is a REJECTED answer; the CHOSEN answer is a passing policy
             sample (on-policy) or, if none passed, the checker-verified reference.
             The model is thus trained directly against the failures the evals measure.
  clinician  Drafts a clinician EDITED before approving (db.feedback_pairs):
             rejected = the draft, chosen = what the clinician signed off.

Row: {"messages": [system, user], "chosen": str, "rejected": str, "source", "task", "why"}.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "processed")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml", "lora"))


def check(task: str, case: dict, text: str) -> list[str]:
    """Problems the app's checkers find in one sampled draft ([] = passes)."""
    from agents import clinical_assistant, report_agent
    from agents.safety import safety_check
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        data = json.loads(t)
    except ValueError:
        return ["invalid JSON"]
    p = case["patient"]
    if task == "soap":
        if not all(k in data for k in ("subjective", "objective", "assessment", "plan")):
            return ["missing SOAP section"]
        plan = data["plan"] if isinstance(data["plan"], list) else [str(data["plan"])]
        soap = {**data, "plan": plan}
        issues = [i["claim"] for i in clinical_assistant.ground_soap(p, case["complaint"], case["findings"], soap,
                                                                     case["from_exam"], require_citations=True)]
        body = "\n".join(str(soap[k]) for k in ("subjective", "objective", "assessment")) + "\n" + "; ".join(plan)
    else:
        summary = str(data.get("summary", ""))
        if not summary:
            return ["empty summary"]
        issues = [i["claim"] for i in report_agent.ground_report(p, case["imaging"], case["clinical"], summary,
                                                                 exam_given=case["exam_given"], require_citations=True)]
        body = summary
    return issues + safety_check(p, body)


def checker_pairs(policy: list[str], n_cases: int, k: int, k_base: int, temperature: float, seed: int,
                  report_share: float) -> list[dict]:
    import make_data
    import serving
    rng = random.Random(seed)
    out, stats = [], {"cases": 0, "policy_fail": 0, "policy_n": 0, "base_fail": 0, "base_n": 0}
    for i in range(n_cases):
        is_report = rng.random() < report_share
        ex = (make_data.report_example if is_report else make_data.soap_example)(rng, 100000 + i)
        if not ex["ok"]:
            continue
        task = "report" if is_report else "soap"
        prompt = ex["messages"][:2]
        reference = ex["messages"][2]["content"]
        samples = []
        for names, n, tag in ((policy, k, "policy"), ([], k_base, "base")):
            if n <= 0:
                continue
            for text in serving.peft_generate(names, prompt, temperature=temperature, num_return_sequences=n,
                                              max_new_tokens=600):
                issues = check(task, ex["case"], text)
                samples.append((tag, text.strip(), issues))
                stats[f"{tag}_n"] += 1
                stats[f"{tag}_fail"] += bool(issues)
        passing = [s for s in samples if s[0] == "policy" and not s[2]]
        chosen = passing[0][1] if passing else reference
        rejected = []
        for tag, text, issues in samples:
            if issues and text not in {r[0] for r in rejected}:
                rejected.append((text, issues, tag))
        for text, issues, tag in rejected[:2]:
            out.append({"messages": prompt, "chosen": chosen, "rejected": text, "source": f"checker-{tag}",
                        "task": task, "why": issues[:4]})
        stats["cases"] += 1
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{n_cases} cases, {len(out)} pairs, {stats}", flush=True)
    print("sampling stats:", stats)
    return out


def clinician_pairs() -> tuple[list[dict], list[int]]:
    import db
    rows, ids = [], []
    for f in db.list_feedback(decision="edited", unused_only=True):
        if not f.get("final") or f["final"].strip() == f["draft"].strip():
            continue
        rows.append({"messages": [{"role": "system", "content": f["system"]}, {"role": "user", "content": f["prompt"]}],
                     "chosen": f["final"], "rejected": f["draft"], "source": "clinician",
                     "task": "soap" if f["task"] == "soap_note" else "report", "why": ["clinician edit"]})
        ids.append(f["id"])
    return rows, ids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="soap", help="adapter spec to sample from (serving.resolve)")
    ap.add_argument("--n-cases", type=int, default=240)
    ap.add_argument("--k", type=int, default=3, help="policy samples per case")
    ap.add_argument("--k-base", type=int, default=2, help="base-model samples per case")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--report-share", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--out", default=os.path.join(OUT, "dpo_soap.jsonl"))
    ap.add_argument("--no-checker", action="store_true", help="clinician pairs only")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import serving
    rows = [] if a.no_checker else checker_pairs(serving.resolve(a.policy), a.n_cases, a.k, a.k_base,
                                                 a.temperature, a.seed, a.report_share)
    clin, ids = clinician_pairs()
    rows += clin
    random.Random(a.seed).shuffle(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"{len(rows)} pairs -> {a.out}: {dict(Counter(r['source'] for r in rows))}")
    with open(a.out + ".feedback_ids", "w") as f:      # retrain_llm.py marks these used on promotion
        json.dump(ids, f)
    return rows, ids


if __name__ == "__main__":
    main()
