"""
Automated LLM retraining: clinician feedback -> DPO adapter -> eval gate -> promote.

    python ml/retrain_llm.py                 # retrain if enough new clinician edits
    python ml/retrain_llm.py --force         # retrain now (checker pairs even with no edits)
    python ml/retrain_llm.py --dry-run       # report what would happen, change nothing
    python ml/retrain_llm.py --rollback soap # restore the previous active adapter set
    python ml/retrain_llm.py --status        # registry + feedback counts

The same contract as the no-show model's retraining (ml/retrain.py): a candidate is
promoted only through a hard, auditable gate, against the CURRENTLY ACTIVE model:

  1. collect   clinician-edited drafts not yet trained on (db.feedback_pairs);
               needs MIN_NEW_EDITS unless --force
  2. build     DPO pairs: those edits + checker-labelled samples (ml/data/build_dpo.py)
  3. train     a DPO adapter on top of the active SFT adapter (ml/lora/train_dpo.py)
  4. evaluate  evals/run.py --suite drafting on the active set AND on active+candidate
  5. gate      promote only if invented-content, safety-violation and citation-failure
               rates and relevance misses are all <= the active model's
  6. register  serving registry: new active set, previous one kept in history (rollback),
               GGUF converted for llama.cpp, feedback rows marked as used, all logged

Runs on the GPU (training ~10-30 min for a few hundred pairs). The app can run it
weekly in a subprocess (LLM_RETRAIN_WEEKLY=1, see app.py); it never blocks a request.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

MIN_NEW_EDITS = int(os.getenv("LLM_RETRAIN_MIN_EDITS", "20"))
GATE_METRICS = ("grounding_failure_rate", "safety_violation_rate", "citation_failure_rate", "relevance_failures")
PY = sys.executable


def _eval(spec: str) -> dict:
    """Drafting-suite summary for a peft:<spec> model, run in a fresh process."""
    out = os.path.join(tempfile.mkdtemp(prefix="dentagent-retrain-"), "eval.json")
    subprocess.run([PY, os.path.join(ROOT, "evals", "run.py"), "--suite", "drafting", "--model", f"peft:{spec}",
                    "--json", out], check=True, cwd=ROOT, env={**os.environ, "DPMS_WARMUP": "0"})
    with open(out, encoding="utf-8") as f:
        return json.load(f)["suites"]["drafting"]["summary"]


def gate(candidate: dict, current: dict) -> tuple[bool, list[str]]:
    reasons = []
    for m in GATE_METRICS:
        c, b = candidate.get(m), current.get(m)
        if c is None or b is None:
            reasons.append(f"{m}: missing")
        elif c > b:
            reasons.append(f"{m}: {c} worse than current {b}")
    return not reasons, reasons


def status():
    import db
    import serving
    print(json.dumps(serving.registry(), indent=1))
    print("feedback:", db.feedback_stats())


def rollback(task: str):
    import db
    import serving
    reg = serving.registry()
    t = reg.get("tasks", {}).get(task)
    if not t or not t.get("history"):
        raise SystemExit(f"nothing to roll back for '{task}'")
    old, t["active"] = t["active"], t["history"].pop()
    t.setdefault("rolled_back", []).append({"from": old, "at": datetime.now().isoformat(timespec="seconds")})
    serving.save_registry(reg)
    db.add_log("retraining", f"model:{task}", f"Rolled back {'+'.join(old)} -> {'+'.join(t['active'])}")
    print(f"{task}: {'+'.join(old)} -> {'+'.join(t['active'])}")


def run(force=False, dry_run=False, task="soap") -> dict:
    import db
    import serving
    reg = serving.registry()
    act = serving.active(task)
    if not act:
        return {"status": "skipped", "reason": f"no active {task} adapter in the registry"}
    sft = [a for a in act if not a.endswith("-dpo") and "-dpo-" not in a] or act[:1]
    edits = [f for f in db.list_feedback(decision="edited", unused_only=True)
             if (f["task"] == "soap_note") == (task == "soap") or task == "soap"]
    if len(edits) < MIN_NEW_EDITS and not force:
        return {"status": "skipped", "reason": f"{len(edits)} new clinician edits (< {MIN_NEW_EDITS})"}
    version = f"{'+'.join(sft)}-dpo-{datetime.now():%Y%m%d%H%M}"
    plan = {"task": task, "active": act, "sft_base": sft, "candidate": version, "new_edits": len(edits)}
    if dry_run:
        return {"status": "dry-run", **plan}

    data = os.path.join(ROOT, "ml", "data", "processed", f"dpo_{version}.jsonl")
    subprocess.run([PY, os.path.join(ROOT, "ml", "data", "build_dpo.py"), "--policy", "+".join(sft),
                    "--out", data] + ([] if force or len(edits) < 200 else ["--n-cases", "120"]),
                   check=True, cwd=ROOT)
    subprocess.run([PY, os.path.join(ROOT, "ml", "lora", "train_dpo.py"), "--sft", "+".join(sft),
                    "--data", data, "--out", version], check=True, cwd=ROOT)
    current = reg.get("tasks", {}).get(task, {}).get("metrics") or _eval("+".join(act))
    candidate_set = sft + [version]
    cand = _eval("+".join(candidate_set))
    ok, reasons = gate(cand, current)
    result = {**plan, "current_metrics": current, "candidate_metrics": cand, "promoted": ok, "reasons": reasons}
    if ok:
        subprocess.run([PY, os.path.join(ROOT, "ml", "lora", "to_gguf.py"), version], check=True, cwd=ROOT)
        reg = serving.registry()
        t = reg.setdefault("tasks", {}).setdefault(task, {"active": [], "history": []})
        t.setdefault("history", []).append(t.get("active", []))
        t["active"], t["metrics"], t["promoted_at"] = candidate_set, cand, datetime.now().isoformat(timespec="seconds")
        reg.setdefault("adapters", {}).setdefault(version, {})["evals"] = cand
        serving.save_registry(reg)
        with open(data + ".feedback_ids") as f:
            db.mark_feedback_used(json.load(f), version)
    db.add_log("retraining", f"model:{task}",
               (f"Promoted {version}" if ok else f"Kept {'+'.join(act)}; candidate {version} rejected: "
                + "; ".join(reasons)) + f" (invented {cand.get('grounding_failure_rate')}, "
               f"safety {cand.get('safety_violation_rate')}, citations {cand.get('citation_failure_rate')})")
    return {"status": "promoted" if ok else "rejected", **result}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--task", default="soap")
    a = ap.parse_args(argv)
    if a.status:
        return status()
    if a.rollback:
        return rollback(a.rollback)
    print(json.dumps(run(a.force, a.dry_run, a.task), indent=1, default=str))


if __name__ == "__main__":
    main()
