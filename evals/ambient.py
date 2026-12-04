"""
Ambient-scribe eval: doctor-patient conversation -> clinical note (ACI-Bench, held out).

    python evals/ambient.py --model peft:soap-v3       # the SOAP adapter (trained on 34 ACI-Bench train/valid notes)
    python evals/ambient.py --model peft:base          # base model, same prompt

Uses ACI-Bench clinicalnlp_taskB_test1 (never trained on), the conversations whose
dialogue + reference note fit in ~1,900 tokens. Metrics against the reference note:
ROUGE-1 / ROUGE-2 / ROUGE-L F1 (word level, lower-cased) and section coverage (share
of the reference's section headings, e.g. HISTORY OF PRESENT ILLNESS, that the
generated note also has). A small, honest signal for the ambient-scribe direction,
not a clinical-quality measure.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml", "data"))
ACI = os.path.join(ROOT, "ml", "data", "raw", "acibench", "aci-bench-main", "data", "challenge_data")
HEADINGS = ["CHIEF COMPLAINT", "HISTORY OF PRESENT ILLNESS", "REVIEW OF SYSTEMS", "PHYSICAL EXAM", "RESULTS",
            "ASSESSMENT AND PLAN", "PAST MEDICAL HISTORY", "MEDICATIONS", "ALLERGIES", "INSTRUCTIONS"]


def _words(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def _ngrams(w, n):
    from collections import Counter
    return Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))


def rouge_n(pred, ref, n):
    p, r = _ngrams(_words(pred), n), _ngrams(_words(ref), n)
    overlap = sum((p & r).values())
    if not p or not r or not overlap:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred, ref):
    a, b = _words(pred), _words(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:                                   # LCS, O(len(a)*len(b)) with one row
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    prec, rec = lcs / len(a), lcs / len(b)
    return 2 * prec * rec / (prec + rec)


def sections(ref, pred):
    want = [h for h in HEADINGS if h in ref.upper()]
    return sum(h in pred.upper() for h in want) / len(want) if want else 1.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="peft:<spec> or llamacpp:<spec>")
    ap.add_argument("--max-tokens", type=int, default=1900)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import pandas as pd
    from transformers import AutoTokenizer
    from build_soap_sft import AMBIENT_SYS
    import serving
    tok = AutoTokenizer.from_pretrained(serving.BASE_HF)
    d = pd.read_csv(os.path.join(ACI, "clinicalnlp_taskB_test1.csv"))
    rows = [r for _, r in d.iterrows()
            if len(tok(r.dialogue)["input_ids"]) + len(tok(r.note)["input_ids"]) <= a.max_tokens]
    backend, _, spec = a.model.partition(":")
    out, t0 = [], time.time()
    for r in rows:
        msgs = [{"role": "system", "content": AMBIENT_SYS},
                {"role": "user", "content": f"Conversation:\n{r.dialogue}\n\nWrite the note."}]
        if backend == "llamacpp":
            m = [dict(x) for x in msgs]; m[-1]["content"] += " /no_think"
            note = serving.chat(spec, m, max_tokens=900).get("content") or ""
        else:
            note = serving.peft_generate(serving.resolve(spec), msgs, max_new_tokens=900)[0]
        out.append({"id": r.encounter_id, "rouge1": rouge_n(note, r.note, 1), "rouge2": rouge_n(note, r.note, 2),
                    "rougeL": rouge_l(note, r.note), "sections": sections(r.note, note), "note": note})
    n = len(out)
    summary = {k: round(sum(o[k] for o in out) / n, 3) for k in ("rouge1", "rouge2", "rougeL", "sections")}
    summary.update({"n": n, "seconds_per_note": round((time.time() - t0) / n, 1)})
    print(f"ambient (ACI-Bench test1, {n} conversations) {a.model}: {json.dumps(summary)}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"model": a.model, "summary": summary, "results": out}, f, indent=1)
    return summary


if __name__ == "__main__":
    main()
