"""
Serving for the fine-tuned adapters: one base model, one LoRA adapter set per task.

    registry   ml/lora/out/registry.json — which adapters are ACTIVE for each task
               (soap, copilot), with their eval results and history; ml/retrain_llm.py
               promotes and rolls back by editing it.
    llama.cpp  one llama-server process (CPU build in .tools/llama.cpp): the quantized
               base GGUF with every registered adapter loaded but not applied
               (--lora-init-without-apply). Each request applies only its task's
               adapters ("lora": [{"id", "scale"}]), so one ~1.3 GB process serves
               all tasks on a machine without a GPU. SOAP/report calls also send a
               JSON schema, so the output is grammar-constrained and always parses;
               the Copilot uses the OpenAI-compatible endpoint with native tool calls.
    peft       the same adapters through transformers (GPU if present), for
               training-time evals and machines without llama.cpp.

Model strings understood by llm.py / copilot.py (a "spec" after the colon):
    llamacpp:<task>          the task's ACTIVE adapters, e.g. llamacpp:soap, llamacpp:copilot
    llamacpp:<a>+<b>         named adapters applied together, e.g. llamacpp:soap-v3+soap-v3-dpo
    llamacpp:base            the base model, no adapter
    peft:<spec>              the same, through transformers
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
ADAPTERS = os.path.join(ROOT, "ml", "lora", "out", "adapters")
REGISTRY = os.path.join(ROOT, "ml", "lora", "out", "registry.json")
LLAMA_SERVER = os.getenv("LLAMA_SERVER", os.path.join(ROOT, ".tools", "llama.cpp", "bin",
                                                      "llama-server.exe" if os.name == "nt" else "llama-server"))
BASE_GGUF = os.getenv("LLAMA_GGUF", os.path.join(ROOT, ".tools", "models", "qwen3-1.7b-Q4_K_M.gguf"))
BASE_HF = os.getenv("LORA_BASE", "Qwen/Qwen3-1.7B")
PORT = int(os.getenv("LLAMA_PORT", "8089"))
CTX = int(os.getenv("LLAMA_CTX", "8192"))
TASK_OF = {"soap_note": "soap", "report_summary": "soap", "copilot": "copilot"}


class ServingUnavailable(Exception):
    pass


# ---- registry -----------------------------------------------------------------------

def registry() -> dict:
    try:
        with open(REGISTRY, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"tasks": {}, "adapters": {}}


def save_registry(reg: dict):
    os.makedirs(os.path.dirname(REGISTRY), exist_ok=True)
    tmp = REGISTRY + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1)
    os.replace(tmp, REGISTRY)


def active(task: str) -> list[str]:
    return list(registry().get("tasks", {}).get(task, {}).get("active", []))


def resolve(spec: str) -> list[str]:
    """Adapter names for a spec: a task name (its active set), 'base' (none) or 'a+b'."""
    if spec in ("base", ""):
        return []
    if spec in registry().get("tasks", {}):
        return active(spec)
    return [n for n in spec.split("+") if n]


def adapter_dir(name: str) -> str:
    return os.path.join(ADAPTERS, name)


def adapter_gguf(name: str) -> str:
    return os.path.join(ADAPTERS, f"{name}.gguf")


def llamacpp_ready(spec: str | None = None) -> bool:
    if not (os.path.isfile(LLAMA_SERVER) and os.path.isfile(BASE_GGUF)):
        return False
    names = resolve(spec or "base")
    return (spec in (None, "base") or bool(names)) and all(os.path.isfile(adapter_gguf(a)) for a in names)


# ---- llama.cpp server ---------------------------------------------------------------

class _Server:
    def __init__(self):
        self.proc = None
        self.ids: dict[str, int] = {}          # adapter name -> llama-server adapter id
        self.lock = threading.Lock()
        self.loaded: tuple = ()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{PORT}"

    def _get(self, path, timeout=5):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read() or b"null")

    def healthy(self) -> bool:
        try:
            return self._get("/health", 2).get("status") == "ok"
        except Exception:
            return False

    def ensure(self) -> str:
        """Start (or restart, when the registered adapters changed) and wait until ready."""
        reg = registry()
        # every registered adapter is loaded (unapplied); requests pick theirs
        names = tuple(sorted(a for a in reg.get("adapters", {}) if os.path.isfile(adapter_gguf(a))))
        with self.lock:
            if self.proc and self.proc.poll() is None and names == self.loaded and self.healthy():
                return self.url
            self.stop()
            if not os.path.isfile(LLAMA_SERVER) or not os.path.isfile(BASE_GGUF):
                raise ServingUnavailable(f"llama.cpp not set up ({LLAMA_SERVER}, {BASE_GGUF}); see ml/lora/to_gguf.py")
            cmd = [LLAMA_SERVER, "-m", BASE_GGUF, "--host", "127.0.0.1", "--port", str(PORT), "-c", str(CTX),
                   "-np", "2", "--jinja", "--reasoning-format", "deepseek", "--no-webui"]
            if names:
                cmd += ["--lora", ",".join(adapter_gguf(a) for a in names), "--lora-init-without-apply"]
            log = open(os.path.join(ROOT, ".tools", "llama-server.log"), "ab")
            flags = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            deadline = time.time() + 120
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise ServingUnavailable("llama-server exited; see .tools/llama-server.log")
                if self.healthy():
                    break
                time.sleep(0.5)
            else:
                self.stop()
                raise ServingUnavailable("llama-server did not become ready in 120 s")
            self.ids = {}
            for ad in self._get("/lora-adapters") or []:
                base = os.path.splitext(os.path.basename(ad["path"]))[0]
                self.ids[base] = ad["id"]
            self.loaded = names
            return self.url

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


_server = _Server()
atexit.register(_server.stop)


def ensure() -> str:
    return _server.ensure()


def lora_for(spec: str) -> list[dict]:
    """Per-request adapter scales: the spec's adapters on, every other one off."""
    on = set(resolve(spec))
    missing = on - set(_server.ids)
    if missing:
        raise ServingUnavailable(f"adapters not loaded in llama-server: {sorted(missing)} (convert with ml/lora/to_gguf.py)")
    return [{"id": i, "scale": 1.0 if name in on else 0.0} for name, i in _server.ids.items()]


def chat(task: str, messages: list, tools=None, schema=None, max_tokens=900, temperature=0.0) -> dict:
    """One /v1/chat/completions call with the task's adapters applied. Returns the message dict."""
    ensure()
    body = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "lora": lora_for(task), "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}
    req = urllib.request.Request(_server.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ServingUnavailable(f"llama-server {e.code}: {e.read()[:300]!r}") from e
    msg = out["choices"][0]["message"]
    msg["_usage"] = out.get("usage", {})
    return msg


def complete_json(task: str, system: str, user: str, schema: dict | None, span=None) -> dict:
    """A drafting call (SOAP/report) through llama.cpp: rendered as in training
    (thinking off, " /no_think" on the user turn), output constrained to the schema."""
    msg = chat(task, [{"role": "system", "content": system}, {"role": "user", "content": user + " /no_think"}],
               schema=schema)
    if span is not None:
        u = msg.get("_usage", {})
        span.set_attribute("prompt_eval_count", int(u.get("prompt_tokens", 0)))
        span.set_attribute("eval_count", int(u.get("completion_tokens", 0)))
    try:
        return json.loads(msg.get("content") or "")
    except ValueError as e:
        raise ServingUnavailable(f"invalid JSON from llama.cpp: {e}") from e


# ---- transformers / PEFT ------------------------------------------------------------

_peft = {"model": None, "tok": None, "loaded": set()}
_peft_lock = threading.Lock()


def _peft_model():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if _peft["model"] is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        base = AutoModelForCausalLM.from_pretrained(BASE_HF, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                    device_map={"": device})
        _peft["tok"] = AutoTokenizer.from_pretrained(BASE_HF)
        _peft["model"] = base
    return _peft["model"], _peft["tok"]


def _set_adapters(names: list[str]):
    from peft import PeftModel
    model, _ = _peft_model()
    for n in names:
        if n in _peft["loaded"]:
            continue
        if not isinstance(model, PeftModel):
            model = PeftModel.from_pretrained(model, adapter_dir(n), adapter_name=n)
            _peft["model"] = model
        else:
            model.load_adapter(adapter_dir(n), adapter_name=n)
        _peft["loaded"].add(n)
    if isinstance(model, PeftModel):
        if names:
            model.base_model.set_adapter(names)       # several adapters at once (SFT + DPO)
        return model
    return model


def peft_generate(names: list[str], messages: list, no_think_suffix=True, max_new_tokens=900,
                  temperature=0.0, num_return_sequences=1, tools=None) -> list[str]:
    import torch
    with _peft_lock:
        model, tok = _peft_model()
        model = _set_adapters(names)
        msgs = [dict(m) for m in messages]
        if no_think_suffix:
            msgs[-1]["content"] += " /no_think"
        prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        ctx = model.disable_adapter() if (not names and hasattr(model, "disable_adapter")) else _nullctx()
        with torch.no_grad(), ctx:
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                 temperature=temperature if temperature > 0 else None, top_p=0.95 if temperature > 0 else None,
                                 num_return_sequences=num_return_sequences, pad_token_id=tok.eos_token_id)
        n = ids["input_ids"].shape[1]
        return [tok.decode(o[n:], skip_special_tokens=True) for o in out]


class _nullctx:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def peft_complete_json(spec: str, system: str, user: str, span=None) -> dict:
    text = peft_generate(resolve(spec), [{"role": "system", "content": system}, {"role": "user", "content": user}])[0]
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(t)
    except ValueError as e:
        raise ServingUnavailable(f"invalid JSON from adapter: {e}") from e


if __name__ == "__main__":     # python serving.py  -> start the server in the foreground for a quick check
    print("starting", ensure(), "adapters", _server.ids)
    print(json.dumps(chat(sys.argv[1] if len(sys.argv) > 1 else "base",
                          [{"role": "user", "content": "Say hello in five words."}]), indent=1)[:500])
    _server.stop()
