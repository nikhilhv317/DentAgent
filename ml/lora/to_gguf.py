"""
Convert trained LoRA adapters to GGUF for llama.cpp serving, and register them.

    python ml/lora/to_gguf.py soap-v3 copilot-v1          # adapters/<name>/ -> adapters/<name>.gguf
    python ml/lora/to_gguf.py soap-v3 --activate soap     # also make it the active adapter set for a task
    python ml/lora/to_gguf.py --base-gguf                 # (re)build the quantized base models

Uses llama.cpp's own converters (.tools/llama.cpp/src/*/convert_*_to_gguf.py, version
pinned with the binary). Adapters stay in f16: they are small (~70 MB for r=16) and
are applied on top of the quantized base at load time.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import serving  # noqa: E402

LLAMA = os.path.join(ROOT, ".tools", "llama.cpp")


def _src() -> str:
    found = glob.glob(os.path.join(LLAMA, "src", "*", "convert_lora_to_gguf.py"))
    if not found:
        raise SystemExit("llama.cpp converters not found under .tools/llama.cpp/src (see README, Serving)")
    return os.path.dirname(found[0])


def base_snapshot() -> str:
    snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/*/"))
    if not snaps:
        raise SystemExit("Qwen3-1.7B not in the Hugging Face cache")
    return snaps[0]


def _run(args):
    src = _src()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.join(src, "gguf-py"), src])}
    subprocess.run([sys.executable] + args, check=True, env=env)


def convert(name: str) -> str:
    out = serving.adapter_gguf(name)
    _run([os.path.join(_src(), "convert_lora_to_gguf.py"), serving.adapter_dir(name), "--base", base_snapshot(),
          "--outtype", "f16", "--outfile", out])
    return out


def base_gguf():
    models = os.path.join(ROOT, ".tools", "models")
    os.makedirs(models, exist_ok=True)
    f16 = os.path.join(models, "qwen3-1.7b-f16.gguf")
    _run([os.path.join(_src(), "convert_hf_to_gguf.py"), base_snapshot(), "--outtype", "f16", "--outfile", f16])
    q = os.path.join(LLAMA, "bin", "llama-quantize.exe" if os.name == "nt" else "llama-quantize")
    for kind in ("Q4_K_M", "Q8_0"):
        subprocess.run([q, f16, os.path.join(models, f"qwen3-1.7b-{kind}.gguf"), kind], check=True)


def register(names: list[str], task: str | None):
    reg = serving.registry()
    reg.setdefault("adapters", {})
    for n in names:
        reg["adapters"].setdefault(n, {})["gguf"] = os.path.relpath(serving.adapter_gguf(n), ROOT)
    if task:
        t = reg.setdefault("tasks", {}).setdefault(task, {"active": [], "history": []})
        if t.get("active"):
            t.setdefault("history", []).append(t["active"])
        t["active"] = names
    serving.save_registry(reg)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--activate", help="task to make these the active adapters for (soap, copilot)")
    ap.add_argument("--base-gguf", action="store_true")
    a = ap.parse_args(argv)
    if a.base_gguf:
        base_gguf()
    for n in a.names:
        print("converted", convert(n))
    if a.names:
        register(a.names, a.activate)


if __name__ == "__main__":
    main()
