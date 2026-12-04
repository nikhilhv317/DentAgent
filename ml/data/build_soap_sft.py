"""
Training set for the SOAP/report LoRA adapter, v3: the grounded notes plus open data.

    python ml/data/build_soap_sft.py        # -> ml/data/processed/soap_{train,val}.jsonl

  grounded   ml/lora/data/train.jsonl (make_data.py v2): the app's exact SOAP and report
             prompts with cited, checker-verified targets. The core task, kept at ~60%.
  medmcqa    dental questions WITH explanations (MedMCQA "Dental" subject): dental
             knowledge for the Assessment/Plan, written as a short reasoned answer.
  mtsamples  clinical reports -> their one-line description (MTSamples): concise
             summarising of real clinical text, the Report agent's job.
  acibench   doctor-patient conversation -> clinical note (ACI-Bench train+valid,
             only those that fit in 2,048 tokens): seeds the ambient-scribe task.
  replay     general chat turns with no tool (Glaive): keeps general instruction
             following from degrading.

Rows: {"messages": [...], "source": ..., "no_think": true}. The trainer appends
" /no_think" to the last user turn for these rows, matching how the app calls the
model (llm._hf_complete). ACI-Bench test conversations are NOT used here; they are
the held-out ambient eval (evals/ambient.py).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(HERE, "raw")
OUT = os.path.join(HERE, "processed")
ACI = os.path.join(RAW, "acibench", "aci-bench-main", "data", "challenge_data")

DENTAL_SYS = ("You are a dental clinical assistant. Answer the question with the correct option, then a brief "
              "explanation a clinician would accept. Be accurate and concise.")
SUMMARY_SYS = ("You summarise clinical reports. Write one or two sentences stating the procedure or diagnosis and "
               "the key finding. Use only facts in the report.")
AMBIENT_SYS = ("You are a clinical scribe. Write the clinical note for this doctor-patient conversation, with "
               "sections such as CHIEF COMPLAINT, HISTORY OF PRESENT ILLNESS, PHYSICAL EXAM, RESULTS, "
               "ASSESSMENT AND PLAN. Use only what was said; do not invent findings.")


def grounded(rng, n):
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "ml", "lora", "data", "train.jsonl"), encoding="utf-8")]
    rng.shuffle(rows)
    return [{"messages": r["messages"], "source": "grounded", "no_think": True} for r in rows[:n]]


def medmcqa(rng, n):
    import pandas as pd
    d = pd.read_parquet(os.path.join(RAW, "medmcqa", "data", "train-00000-of-00001.parquet"))
    d = d[(d.subject_name == "Dental") & d.exp.notna() & (d.choice_type == "single")]
    d = d[d.exp.str.len().between(60, 1200)]
    out = []
    for _, r in d.sample(frac=1, random_state=rng.randint(0, 10**6)).iterrows():
        opts = [r.opa, r.opb, r.opc, r.opd]
        letter = "ABCD"[int(r.cop)]
        exp = re.sub(r"\s+", " ", str(r.exp)).strip()
        q = f"{r.question.strip()}\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}"
        out.append({"messages": [{"role": "system", "content": DENTAL_SYS}, {"role": "user", "content": q},
                                 {"role": "assistant", "content": f"{letter}. {opts[int(r.cop)]}. {exp}"}],
                    "source": "medmcqa", "no_think": True})
        if len(out) >= n:
            break
    return out


def mtsamples(rng, n):
    import pandas as pd
    d = pd.read_csv(os.path.join(RAW, "mtsamples", "mtsamples.csv")).dropna(subset=["transcription", "description"])
    d["spec"] = d.medical_specialty.str.strip()
    d = d[d.transcription.str.len().between(300, 2500) & d.description.str.len().between(40, 400)]
    dental = d[d.spec.isin(["Dentistry", "ENT - Otolaryngology"])]
    other = d[~d.index.isin(dental.index)].sample(frac=1, random_state=rng.randint(0, 10**6))
    out = []
    for _, r in list(dental.iterrows()) + list(other.iterrows()):
        report = re.sub(r",(?=[A-Z ]+:)", "\n", r.transcription).replace(":,", ":").strip()
        out.append({"messages": [{"role": "system", "content": SUMMARY_SYS},
                                 {"role": "user", "content": f"Report:\n{report}\n\nSummarise it."},
                                 {"role": "assistant", "content": r.description.strip()}],
                    "source": "mtsamples", "no_think": True})
        if len(out) >= n:
            break
    return out


def acibench(tok, max_tokens=1900):
    import pandas as pd
    out = []
    for f in ("train.csv", "valid.csv"):
        for _, r in pd.read_csv(os.path.join(ACI, f)).iterrows():
            if len(tok(r.dialogue)["input_ids"]) + len(tok(r.note)["input_ids"]) > max_tokens:
                continue
            out.append({"messages": [{"role": "system", "content": AMBIENT_SYS},
                                     {"role": "user", "content": f"Conversation:\n{r.dialogue}\n\nWrite the note."},
                                     {"role": "assistant", "content": r.note.strip()}],
                        "source": "acibench", "no_think": True})
    return out


def replay(rng, n):
    rows = json.load(open(os.path.join(RAW, "glaive", "glaive-function-calling-v2.json"), encoding="utf-8"))
    rng.shuffle(rows)
    out = []
    for ex in rows:
        if "<functioncall>" in ex["chat"] or "following functions" in ex["system"]:
            continue
        parts = re.split(r"\n*(USER|ASSISTANT):\s*", ex["chat"])
        pairs = list(zip(parts[1::2], parts[2::2]))
        if len(pairs) < 2 or pairs[0][0] != "USER" or pairs[1][0] != "ASSISTANT":
            continue
        u, a = pairs[0][1].replace("<|endoftext|>", "").strip(), pairs[1][1].replace("<|endoftext|>", "").strip()
        if 20 < len(a) < 1500:
            out.append({"messages": [{"role": "system", "content": "You are a helpful assistant."},
                                     {"role": "user", "content": u}, {"role": "assistant", "content": a}],
                        "source": "replay", "no_think": True})
        if len(out) >= n:
            break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grounded", type=int, default=1900)
    ap.add_argument("--medmcqa", type=int, default=600)
    ap.add_argument("--mtsamples", type=int, default=300)
    ap.add_argument("--replay", type=int, default=250)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.getenv("LORA_BASE", "Qwen/Qwen3-1.7B"))
    rng = random.Random(a.seed)
    parts = {"grounded": grounded(rng, a.grounded), "medmcqa": medmcqa(rng, a.medmcqa),
             "mtsamples": mtsamples(rng, a.mtsamples), "acibench": acibench(tok), "replay": replay(rng, a.replay)}
    for k, v in parts.items():
        print(f"{k:9} {len(v)}")
    rows = [r for v in parts.values() for r in v]
    rng.shuffle(rows)
    # validation: the grounded task's own held-out file, plus a slice of each open source
    val = [{"messages": json.loads(line)["messages"], "source": "grounded", "no_think": True}
           for line in open(os.path.join(ROOT, "ml", "lora", "data", "val.jsonl"), encoding="utf-8")]
    extra = [r for r in rows if r["source"] != "grounded"][:60]
    train = [r for r in rows if r not in extra]
    os.makedirs(OUT, exist_ok=True)
    for split, part in (("train", train), ("val", val + extra)):
        with open(os.path.join(OUT, f"soap_{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("train", len(train), "val", len(val) + len(extra))


if __name__ == "__main__":
    main()
