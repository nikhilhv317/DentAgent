#!/usr/bin/env bash
# One-shot GPU queue for the December 2026 adapter round (see docs/ADAPTERS.md).
# Waits for the Copilot adapter, then: SOAP v3 SFT -> DPO pairs -> DPO adapter.
# Each adapter is converted to GGUF for llama.cpp as soon as it exists. Stops on the first error.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/d/medrag_transfer/.venv/Scripts/python.exe
export HF_HUB_OFFLINE=1 EMBED_ON_CPU=1 DPMS_WARMUP=0
LOG=ml/lora/out/gpu_queue.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "waiting for copilot-v1"
until [ -f ml/lora/out/adapters/copilot-v1/adapter_model.safetensors ]; do sleep 15; done
sleep 20
say "convert copilot-v1 -> GGUF"
$PY ml/lora/to_gguf.py copilot-v1 >> "$LOG" 2>&1
say "train soap-v3 (SFT, open-data mix)"
ollama stop qwen3:1.7b >/dev/null 2>&1 || true
$PY ml/lora/train_adapter.py --task soap --eval-every 100 > ml/lora/out/train_soap-v3.log 2>&1
say "convert soap-v3 -> GGUF"
$PY ml/lora/to_gguf.py soap-v3 >> "$LOG" 2>&1
say "build DPO pairs (sampling soap-v3 and base, checker-labelled)"
$PY ml/data/build_dpo.py --policy soap-v3 --n-cases 240 --out ml/data/processed/dpo_soap.jsonl > ml/lora/out/build_dpo.log 2>&1
say "train soap-v3-dpo"
$PY ml/lora/train_dpo.py --sft soap-v3 --data ml/data/processed/dpo_soap.jsonl --out soap-v3-dpo > ml/lora/out/train_soap-v3-dpo.log 2>&1
say "convert soap-v3-dpo -> GGUF"
$PY ml/lora/to_gguf.py soap-v3-dpo >> "$LOG" 2>&1
say "GPU QUEUE DONE"
