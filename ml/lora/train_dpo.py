"""
DPO (Direct Preference Optimisation) on top of a task's SFT adapter.

    python ml/lora/train_dpo.py --sft soap-v3 --data ml/data/processed/dpo_soap.jsonl --out soap-v3-dpo

Setup: the SFT adapter is merged into the base weights IN MEMORY, a fresh LoRA is
added on top and trained; the reference model is that same network with the new
adapter switched off, i.e. exactly the SFT model. The result is a second, small
adapter served together with the SFT one (llama.cpp applies both; serving.py spec
"soap-v3+soap-v3-dpo"), since base + dSFT + dDPO is just a sum of weight deltas.

Loss per pair (chosen c, rejected r, prompt x; log-probs summed over answer tokens):
    dpo  = -log sigmoid( beta * [ (log pi(c|x) - log ref(c|x)) - (log pi(r|x) - log ref(r|x)) ] )
    loss = dpo + nll_weight * NLL(c|x) / |c|        (keeps the chosen answers likely; RPO-style)
Reference log-probs are computed once up front. Reported: reward accuracy (how often
the policy prefers chosen over rejected, by implicit reward) and margin, train and val.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from train_adapter import TARGETS, encode  # noqa: E402

BASE = os.getenv("LORA_BASE", "Qwen/Qwen3-1.7B")


def pair_tensors(tok, row, max_len):
    """(ids, labels) for prompt+chosen and prompt+rejected, rendered like SFT rows."""
    out = []
    for key in ("chosen", "rejected"):
        e = encode(tok, {"messages": row["messages"] + [{"role": "assistant", "content": row[key]}],
                         "no_think": True}, max_len)
        if e is None:
            return None
        out.append(e)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, help="SFT adapter name(s), '+'-joined (merged into the base)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll-weight", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=5e-6 * 10)     # LoRA tolerates a higher LR than full DPO
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--val-share", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import serving

    torch.manual_seed(a.seed); random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": "cuda"})
    for name in a.sft.split("+"):                      # fold the SFT adapter(s) into the weights
        model = PeftModel.from_pretrained(model, serving.adapter_dir(name)).merge_and_unload()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    rows = [json.loads(line) for line in open(a.data, encoding="utf-8")]
    pairs = [(r, t) for r in rows if (t := pair_tensors(tok, r, a.max_len)) is not None]
    random.shuffle(pairs)
    n_val = max(10, int(len(pairs) * a.val_share))
    val, train = pairs[:n_val], pairs[n_val:]
    print(f"{len(train)} train / {len(val)} val pairs (dropped {len(rows) - len(pairs)} too long)", flush=True)

    def logp(ids, labels):
        """Sum of log-probs of the answer tokens, and the answer length."""
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor(labels[1:], device="cuda")
        keep = (y != -100).nonzero().squeeze(-1)
        logits = model(input_ids=x, logits_to_keep=keep).logits[0].float()
        lp = torch.log_softmax(logits, -1).gather(1, y[keep].unsqueeze(1)).squeeze(1)
        return lp.sum(), len(keep)

    # reference = the SFT model = this network with the DPO adapter disabled
    model.eval()
    ref = {}
    with torch.no_grad(), model.disable_adapter():
        for i, (_, ((ci, cl), (ri, rl))) in enumerate(train + val):
            ref[i] = (logp(ci, cl)[0].item(), logp(ri, rl)[0].item())
    print("reference log-probs computed", flush=True)

    def step_stats(i, item, grad=True):
        _, ((ci, cl), (ri, rl)) = item
        pc, nc = logp(ci, cl)
        pr, _ = logp(ri, rl)
        rc, rr = ref[i]
        margin = a.beta * ((pc - rc) - (pr - rr))
        loss = -torch.nn.functional.logsigmoid(margin) + a.nll_weight * (-pc / max(1, nc))
        return loss, margin.item()

    def evaluate():
        model.eval(); acc = m = 0.0
        with torch.no_grad():
            for j, item in enumerate(val):
                _, mg = step_stats(len(train) + j, item)
                acc += mg > 0; m += mg
        model.train()
        return acc / len(val), m / len(val)

    acc0, m0 = evaluate()
    print(f"val before: reward accuracy {acc0:.2f}, margin {m0:.3f}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(train) * a.epochs / a.accum)
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
                                              max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
    model.train()
    t0, step, log, run_l, run_a = time.time(), 0, [{"step": 0, "val_acc": acc0, "val_margin": m0}], [], []
    for epoch in range(math.ceil(a.epochs)):
        order = list(range(len(train)))
        random.shuffle(order)
        if epoch + 1 > a.epochs:
            order = order[:int(len(order) * (a.epochs - epoch))]
        for k, i in enumerate(order):
            loss, mg = step_stats(i, train[i])
            (loss / a.accum).backward()
            run_l.append(loss.item()); run_a.append(mg > 0)
            if (k + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == 1:
                    print(f"step {step}/{total} loss {sum(run_l) / len(run_l):.4f} reward acc "
                          f"{sum(run_a) / len(run_a):.2f}  {(time.time() - t0) / 60:.1f} min", flush=True)
                    log.append({"step": step, "loss": sum(run_l) / len(run_l), "acc": sum(run_a) / len(run_a)})
                    run_l, run_a = [], []
    acc1, m1 = evaluate()
    print(f"val after: reward accuracy {acc1:.2f}, margin {m1:.3f}", flush=True)
    out = serving.adapter_dir(a.out)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    with open(os.path.join(out, "train_log.json"), "w") as f:
        json.dump({"type": "dpo", "sft": a.sft, "args": vars(a), "pairs_train": len(train), "pairs_val": len(val),
                   "val_before": {"reward_acc": acc0, "margin": m0}, "val_after": {"reward_acc": acc1, "margin": m1},
                   "minutes": round((time.time() - t0) / 60, 1), "log": log}, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
