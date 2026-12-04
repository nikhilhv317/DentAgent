"""
Download the open datasets used to extend the LoRA training (research use).

    python ml/data/download.py            # -> ml/data/raw/<name>/...  (gitignored)

All are public, no login needed. Licences (from each dataset card):
  hermes     NousResearch/hermes-function-calling-v1     Apache-2.0  tool calling (Hermes <tool_call> format)
  glaive     glaiveai/glaive-function-calling-v2         Apache-2.0  tool calling, incl. no-call turns
  toolace    Team-ACE/ToolACE                            Apache-2.0  tool calling, multi-turn
  bfcl       gorilla-llm/Berkeley-Function-Calling-Leaderboard  Apache-2.0  tool-calling EVAL only (never trained on)
  medmcqa    openlifescienceai/medmcqa                   Apache-2.0  dental subject: Q + explanation
  mtsamples  harishnair04/mtsamples                      Apache-2.0 (as listed on the mirror)  clinical reports, incl. Dentistry
  acibench   github.com/wyim/aci-bench                   CC BY 4.0   doctor-patient dialogue -> clinical note

Skipped on purpose: xLAM-60k (gated, needs an account) and MIMIC-IV-Note
(credentialed PhysioNet access).
"""
from __future__ import annotations

import os
import urllib.request
import zipfile

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")   # the Xet CDN failed on this network before

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")

HF = {
    "hermes": ("NousResearch/hermes-function-calling-v1", ["func-calling-singleturn.json", "func-calling.json"]),
    "glaive": ("glaiveai/glaive-function-calling-v2", ["glaive-function-calling-v2.json"]),
    "toolace": ("Team-ACE/ToolACE", ["data.json"]),
    "medmcqa": ("openlifescienceai/medmcqa", ["data/train-00000-of-00001.parquet",
                                              "data/validation-00000-of-00001.parquet"]),
    "mtsamples": ("harishnair04/mtsamples", ["mtsamples.csv"]),
    "bfcl": ("gorilla-llm/Berkeley-Function-Calling-Leaderboard",
             [f"{p}BFCL_v3_{k}.json" for p in ("", "possible_answer/")
              for k in ("simple", "multiple", "parallel", "parallel_multiple")] + ["BFCL_v3_irrelevance.json"]),
}
ACI_ZIP = "https://github.com/wyim/aci-bench/archive/refs/heads/main.zip"


def main():
    from huggingface_hub import hf_hub_download
    os.makedirs(RAW, exist_ok=True)
    for name, (repo, files) in HF.items():
        for f in files:
            for attempt in range(4):
                try:
                    p = hf_hub_download(repo, f, repo_type="dataset", local_dir=os.path.join(RAW, name))
                    print(f"{name:10} {f:55} {os.path.getsize(p) / 1e6:7.1f} MB")
                    break
                except Exception as e:   # flaky network: retry, then report
                    if attempt == 3:
                        print(f"{name:10} {f:55} FAILED: {e}")
    dest = os.path.join(RAW, "acibench")
    if not os.path.isdir(dest):
        zpath = os.path.join(RAW, "aci-bench.zip")
        urllib.request.urlretrieve(ACI_ZIP, zpath)
        with zipfile.ZipFile(zpath) as z:   # data files only; nothing in it is executed
            members = [m for m in z.namelist() if m.endswith((".csv", ".json", ".md", "LICENSE"))]
            z.extractall(dest, members=members)
        os.remove(zpath)
    n = sum(len(fs) for _, _, fs in os.walk(dest))
    print(f"acibench   {n} data files from {ACI_ZIP}")


if __name__ == "__main__":
    main()
