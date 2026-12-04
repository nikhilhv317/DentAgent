"""
Dental knowledge check: MedMCQA "Dental" questions from the VALIDATION split (the SOAP
adapter trained only on the train split).

    python evals/dental_mcq.py --model llamacpp:soap-v3
    python evals/dental_mcq.py --model llamacpp:base

The model answers with the option letter first (the format the adapter learned; the
base model is told to do the same). Accuracy = first A-D letter in the reply matches.
Chance is 25%.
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="llamacpp:<spec>")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    import pandas as pd
    from build_soap_sft import DENTAL_SYS
    import serving
    d = pd.read_parquet(os.path.join(ROOT, "ml", "data", "raw", "medmcqa", "data",
                                     "validation-00000-of-00001.parquet"))
    d = d[(d.subject_name == "Dental") & (d.choice_type == "single")].sample(frac=1, random_state=7).head(a.n)
    spec = a.model.split(":", 1)[1]
    hits, rows, t0 = 0, [], time.time()
    for _, r in d.iterrows():
        q = f"{r.question.strip()}\nA. {r.opa}\nB. {r.opb}\nC. {r.opc}\nD. {r.opd}"
        msgs = [{"role": "system", "content": DENTAL_SYS + " Start your reply with the option letter."},
                {"role": "user", "content": q + " /no_think"}]
        reply = serving.chat(spec, msgs, max_tokens=24).get("content") or ""
        m = re.search(r"\b([ABCD])\b", reply)
        ok = bool(m) and m.group(1) == "ABCD"[int(r.cop)]
        hits += ok
        rows.append({"id": r.id, "ok": ok, "reply": reply[:80]})
    summary = {"n": len(rows), "accuracy": round(hits / len(rows), 3),
               "seconds_per_question": round((time.time() - t0) / len(rows), 2)}
    print(f"dental MCQ (MedMCQA validation, {len(rows)}) {a.model}: {json.dumps(summary)}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"model": a.model, "summary": summary, "results": rows}, f, indent=1)


if __name__ == "__main__":
    main()
