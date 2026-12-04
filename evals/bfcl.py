"""
Tool-calling benchmark on a BFCL v3 subset (Berkeley Function Calling Leaderboard).

    python evals/bfcl.py --model llamacpp:copilot          # the Copilot adapter on llama.cpp
    python evals/bfcl.py --model llamacpp:base             # base Qwen3-1.7B, same server, no adapter
    python evals/bfcl.py --model ollama:qwen3:1.7b --think # base via Ollama with thinking (old Copilot setup)

General tool calling, so it measures whether the Copilot adapter learned *calling*
in general or only DentAgent's own tools (and whether it forgot anything). Never
trained on: BFCL is evaluation-only in ml/data/download.py.

Categories (a fixed random sample of --n each, same for every model):
  simple             one function offered, one call expected
  multiple           several functions offered, pick the right one
  parallel           one function, several calls in one turn
  parallel_multiple  several functions, several calls
  irrelevance        no function fits: the right answer is NO call

Scoring follows BFCL's AST checker in simplified form: function name must match;
every expected parameter must take one of its acceptable values (numbers compared
numerically, strings case/punctuation-insensitive, an optional parameter may be
omitted); no unexpected parameters; parallel calls matched in any order.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "ml", "data", "raw", "bfcl")
sys.path.insert(0, ROOT)
CATS = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]
SYSTEM = "You are a helpful assistant. Call functions when they help answer; if none fits, say so without calling one."


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _safe(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def _schema(p):
    if isinstance(p, dict):
        p = {k: _schema(v) for k, v in p.items()}
        t = p.get("type")
        if isinstance(t, str):   # a *property* named "type" holds a dict: leave it alone
            p["type"] = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(t, t)
    elif isinstance(p, list):
        p = [_schema(x) for x in p]
    return p


def load(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for cat in CATS:
        qs = _jsonl(os.path.join(RAW, f"BFCL_v3_{cat}.json"))
        ans = {} if cat == "irrelevance" else {a["id"]: a["ground_truth"]
                                               for a in _jsonl(os.path.join(RAW, "possible_answer", f"BFCL_v3_{cat}.json"))}
        for q in rng.sample(qs, min(n, len(qs))):
            names = {_safe(f["name"]): f["name"] for f in q["function"]}
            tools = [{"type": "function", "function": {"name": _safe(f["name"]), "description": f.get("description", ""),
                                                       "parameters": _schema(f.get("parameters", {}))}}
                     for f in q["function"]]
            items.append({"id": q["id"], "cat": cat, "messages": q["question"][0], "tools": tools, "names": names,
                          "truth": ans.get(q["id"], [])})
    return items


# ---- scoring ------------------------------------------------------------------------

def _norm(s):
    return re.sub(r"[\s,./\-_*^]", "", str(s)).lower()


def _eq(pred, want) -> bool:
    if isinstance(want, bool) or isinstance(pred, bool):
        return str(pred).lower() == str(want).lower()
    if isinstance(want, (int, float)):
        try:
            return abs(float(pred) - float(want)) < 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(want, str):
        return _norm(pred) == _norm(want)
    if isinstance(want, list):
        return isinstance(pred, list) and len(pred) == len(want) and all(_eq(p, w) for p, w in zip(pred, want))
    if isinstance(want, dict):
        if not isinstance(pred, dict):
            return False
        for k, v in want.items():
            acc = v if isinstance(v, list) else [v]
            if k not in pred:
                if "" not in acc:
                    return False
            elif not any(_eq(pred[k], a) for a in acc if a != ""):
                return False
        return set(pred) <= set(want)
    return pred == want


def match_call(pred: dict, truth: dict) -> bool:
    (tname, tparams), = truth.items()
    if pred["name"] != tname:
        return False
    args = pred["arguments"]
    if set(args) - set(tparams):
        return False
    for k, acc in tparams.items():
        if k not in args:
            if "" not in acc:
                return False
        elif not any(_eq(args[k], a) for a in acc if a != "" or args[k] == ""):
            return False
    return True


def score(item: dict, calls: list[dict]) -> bool:
    if item["cat"] == "irrelevance":
        return not calls
    truth = item["truth"]
    if len(calls) != len(truth):
        return False
    return any(all(match_call(c, t) for c, t in zip(perm, truth)) for perm in itertools.permutations(calls))


# ---- backends -----------------------------------------------------------------------

def _parse_args(a):
    if isinstance(a, str):
        try:
            return json.loads(a)
        except ValueError:
            return {"__unparsable__": a}
    return a or {}


def call_model(model: str, item: dict, think: bool) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}] + item["messages"]
    if model.startswith("llamacpp:"):
        import serving
        msg = serving.chat(model.split(":", 1)[1], msgs, tools=item["tools"], max_tokens=600)
        raw = msg.get("tool_calls") or []
        calls = [{"name": c["function"]["name"], "arguments": _parse_args(c["function"].get("arguments"))} for c in raw]
    elif model.startswith("ollama:"):
        import ollama
        import llm
        r = ollama.Client(host=llm.HOST).chat(model=model.split(":", 1)[1], messages=msgs, tools=item["tools"],
                                              think=think, options={"temperature": 0, "num_predict": 1500})
        raw = r["message"].get("tool_calls") or []
        calls = [{"name": c["function"]["name"], "arguments": _parse_args(c["function"].get("arguments"))} for c in raw]
    else:
        raise SystemExit("model must be llamacpp:<spec> or ollama:<tag>")
    for c in calls:   # map sanitised names back to BFCL's
        c["name"] = item["names"].get(c["name"], c["name"])
    return calls


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=40, help="questions per category")
    ap.add_argument("--think", action="store_true", help="Ollama: thinking on")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    items = load(a.n, a.seed)
    res, t0 = [], time.time()
    for it in items:
        try:
            calls = call_model(a.model, it, a.think)
            ok, err = score(it, calls), None
        except Exception as e:
            calls, ok, err = [], False, str(e)[:200]
        res.append({"id": it["id"], "cat": it["cat"], "ok": ok, "calls": calls, "error": err})
    by = {c: [r["ok"] for r in res if r["cat"] == c] for c in CATS}
    summary = {c: round(sum(v) / len(v), 3) for c, v in by.items() if v}
    summary["overall"] = round(sum(r["ok"] for r in res) / len(res), 3)
    summary["errors"] = sum(bool(r["error"]) for r in res)
    summary["seconds_per_query"] = round((time.time() - t0) / len(res), 2)
    print(f"BFCL subset ({a.n}/category) {a.model}{' (think)' if a.think else ''}: {json.dumps(summary)}")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"model": a.model, "think": a.think, "summary": summary, "results": res}, f, indent=1)
    return summary


if __name__ == "__main__":
    main()
