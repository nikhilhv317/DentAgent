"""
Train one task-specific LoRA adapter on Qwen3 (multi-adapter setup, roadmap step 3).

    python ml/lora/train_adapter.py --task copilot      # tool calling  -> ml/lora/out/adapters/copilot-v1
    python ml/lora/train_adapter.py --task soap         # SOAP/report   -> ml/lora/out/adapters/soap-v3

One frozen base model, one small adapter per task, switched per request at serve time
(PeftModel.load_adapter / set_adapter, or llama.cpp --lora). Separate adapters keep the
tasks from interfering: tool calling and grounded note-writing pull the model in
different directions.

What this trainer does beyond ml/lora/train.py (the v1/v2 SOAP trainer):
  - tool definitions are rendered into the prompt with the chat template's tools=,
    and the loss covers EVERY assistant turn (tool calls and final answers) but
    never the system prompt, the user turns or the tool results;
  - every assistant turn starts with an empty <think></think> block, exactly what
    the model sees at serve time with thinking off (Qwen's template only adds it
    to the final turn, which would make training and serving disagree);
  - examples longer than --max-len are dropped, not truncated (truncation would
    cut answers in half and teach unfinished tool calls);
  - logits are computed only at answer positions (logits_to_keep): with a 151k-word
    vocabulary, full logits for 2,048 tokens alone would need ~1.2 GB;
  - options: --rslora (stable at higher rank), --dora, --neftune (embedding noise,
    helps small instruction sets), --qlora (4-bit base via bitsandbytes).
Free the GPU first (`ollama stop qwen3:1.7b`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASE = os.getenv("LORA_BASE", "Qwen/Qwen3-1.7B")
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DATA = os.path.join(ROOT, "ml", "data", "processed")
DEFAULTS = {"copilot": dict(out="copilot-v1", rank=32, max_len=2048, epochs=1.0),
            "soap": dict(out="soap-v3", rank=16, max_len=2048, epochs=1.5)}

ASSIST = "<|im_start|>assistant\n"
THINK = "<think>\n\n</think>\n\n"
END = "<|im_end|>"


def render(tok, row: dict) -> str:
    msgs = [dict(m) for m in row["messages"]]
    if row.get("no_think"):   # SOAP rows: match llm._hf_complete / Ollama's qwen3 template
        for m in reversed(msgs):
            if m["role"] == "user":
                m["content"] = m["content"] + " /no_think"
                break
    text = tok.apply_chat_template(msgs, tools=row.get("tools") or None, tokenize=False, enable_thinking=False)
    return re.sub(re.escape(ASSIST) + r"(?!<think>)", ASSIST + THINK, text)


def encode(tok, row: dict, max_len: int):
    """input_ids and labels (-100 everywhere except assistant answers), or None if too long."""
    text = render(tok, row)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        return None
    spans, i = [], 0
    while True:
        s = text.find(ASSIST + THINK, i)
        if s < 0:
            break
        a = s + len(ASSIST + THINK)
        e = text.find(END, a)
        e = len(text) if e < 0 else e + len(END)
        spans.append((a, e)); i = e
    labels = [-100] * len(ids)
    for k, (cs, ce) in enumerate(offs):
        if any(a <= cs < e for a, e in spans):
            labels[k] = ids[k]
    if all(x == -100 for x in labels):
        return None
    return ids, labels


def load(path, limit=0):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return rows[:limit] if limit else rows


def train(a):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed); random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    kw = {"dtype": torch.bfloat16, "device_map": {"": "cuda"}}
    if a.qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(BASE, **kw)
    if a.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha or 2 * a.rank, lora_dropout=a.dropout,
                                             target_modules=TARGETS, task_type="CAUSAL_LM",
                                             use_rslora=a.rslora, use_dora=a.dora))
    model.print_trainable_parameters()

    def prep(rows):
        out, dropped = [], 0
        for r in rows:
            e = encode(tok, r, a.max_len)
            if e is None:
                dropped += 1
            else:
                out.append((e[0], e[1], r.get("source", "")))
        return out, dropped

    train_set, d1 = prep(load(a.train, a.limit))
    val_set, d2 = prep(load(a.val))
    from collections import Counter
    print(f"train {len(train_set)} (dropped {d1} over {a.max_len} tokens) / val {len(val_set)} (dropped {d2}); "
          f"mean {sum(len(i) for i, _, _ in train_set) / len(train_set):.0f} tokens; "
          f"answer tokens {sum(sum(x != -100 for x in l) for _, l, _ in train_set)}; "
          f"sources {dict(Counter(s for *_, s in train_set))}", flush=True)

    if a.neftune:   # NEFTune: uniform noise on input embeddings during training only
        emb = model.get_input_embeddings()

        def noisy(module, inputs, output):
            if module.training:
                L, d = output.shape[-2], output.shape[-1]
                return output + torch.zeros_like(output).uniform_(-1, 1) * (a.neftune / math.sqrt(L * d))
            return output
        emb.register_forward_hook(noisy)

    def loss_of(ids, labels):
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor(labels[1:], device="cuda")
        keep = (y != -100).nonzero().squeeze(-1)              # position t predicts token t+1
        logits = model(input_ids=x, logits_to_keep=keep).logits[0]
        return torch.nn.functional.cross_entropy(logits.float(), y[keep])

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(train_set) * a.epochs / a.accum)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))

    def val_loss():
        model.eval(); tot = 0.0
        with torch.no_grad():
            for ids, labels, _ in val_set:
                tot += loss_of(ids, labels).item()
        model.train()
        return tot / max(1, len(val_set))

    v0 = val_loss()
    print(f"val loss before training: {v0:.4f}", flush=True)
    model.train()
    step, t0, running, log = 0, time.time(), [], [{"step": 0, "val_loss": v0}]
    for epoch in range(math.ceil(a.epochs)):
        order = list(range(len(train_set)))
        random.shuffle(order)
        if epoch + 1 > a.epochs:
            order = order[:int(len(order) * (a.epochs - epoch))]
        for i, idx in enumerate(order):
            ids, labels, _ = train_set[idx]
            loss = loss_of(ids, labels)
            (loss / a.accum).backward()
            running.append(loss.item())
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1:
                    el = time.time() - t0
                    print(f"step {step}/{total}  loss {sum(running) / len(running):.4f}  lr {sched.get_last_lr()[0]:.2e}"
                          f"  {el / 60:.1f} min, ~{el / step * (total - step) / 60:.0f} min left", flush=True)
                    log.append({"step": step, "loss": sum(running) / len(running)}); running = []
                if a.eval_every and step % a.eval_every == 0:
                    v = val_loss(); print(f"  val loss {v:.4f}", flush=True); log.append({"step": step, "val_loss": v})
    v = val_loss()
    print(f"val loss after training: {v:.4f}", flush=True)
    out = os.path.join(HERE, "out", "adapters", a.out)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    with open(os.path.join(out, "train_log.json"), "w") as f:
        json.dump({"task": a.task, "args": vars(a), "base": BASE, "train_examples": len(train_set),
                   "val_loss_before": v0, "val_loss_after": v, "minutes": round((time.time() - t0) / 60, 1),
                   "log": log}, f, indent=1)
    print("saved adapter to", out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(DEFAULTS), required=True)
    ap.add_argument("--train"); ap.add_argument("--val"); ap.add_argument("--out")
    ap.add_argument("--epochs", type=float); ap.add_argument("--rank", type=int); ap.add_argument("--max-len", type=int)
    ap.add_argument("--alpha", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--rslora", action="store_true"); ap.add_argument("--dora", action="store_true")
    ap.add_argument("--neftune", type=float, default=5.0, help="noise alpha; 0 disables")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    d = DEFAULTS[a.task]
    a.train = a.train or os.path.join(DATA, f"{a.task}_train.jsonl")
    a.val = a.val or os.path.join(DATA, f"{a.task}_val.jsonl")
    a.out = a.out or d["out"]
    a.epochs = a.epochs or d["epochs"]
    a.rank = a.rank or d["rank"]
    a.max_len = a.max_len or d["max_len"]
    train(a)


if __name__ == "__main__":
    main()
