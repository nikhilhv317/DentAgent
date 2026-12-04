"""Adapter registry, spec resolution, the LLM retraining gate and rollback, the BFCL scorer
and the multi-turn label masking — all without a GPU or a model."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def registry(tmp_path, monkeypatch):
    import serving
    monkeypatch.setattr(serving, "REGISTRY", str(tmp_path / "registry.json"))
    serving.save_registry({"tasks": {"soap": {"active": ["soap-v3", "soap-v3-dpo"], "history": [["soap-v2"]]},
                                     "copilot": {"active": ["copilot-v1"], "history": []}},
                           "adapters": {"soap-v2": {}, "soap-v3": {}, "soap-v3-dpo": {}, "copilot-v1": {}}})
    return serving


def test_spec_resolution(registry):
    assert registry.resolve("soap") == ["soap-v3", "soap-v3-dpo"]
    assert registry.resolve("base") == []
    assert registry.resolve("soap-v2+soap-v3") == ["soap-v2", "soap-v3"]


def test_lora_scales_only_apply_the_tasks_adapters(registry, monkeypatch):
    monkeypatch.setattr(registry._server, "ids", {"copilot-v1": 0, "soap-v2": 1, "soap-v3": 2, "soap-v3-dpo": 3})
    on = {d["id"] for d in registry.lora_for("soap") if d["scale"] == 1.0}
    assert on == {2, 3}
    assert all(d["scale"] == 0.0 for d in registry.lora_for("base"))
    with pytest.raises(registry.ServingUnavailable):
        registry.lora_for("soap-v9")                       # not loaded -> clear error, not silent base model


def test_retrain_gate_and_rollback(registry):
    sys.path.insert(0, os.path.join(ROOT, "ml"))
    import retrain_llm
    cur = {"grounding_failure_rate": 0.0, "safety_violation_rate": 0.0, "citation_failure_rate": 0.0,
           "relevance_failures": 0}
    ok, _ = retrain_llm.gate(dict(cur), cur)
    assert ok
    ok, reasons = retrain_llm.gate({**cur, "safety_violation_rate": 0.0625}, cur)
    assert not ok and "safety_violation_rate" in reasons[0]
    retrain_llm.rollback("soap")
    assert registry.active("soap") == ["soap-v2"]


def test_bfcl_scorer():
    sys.path.insert(0, os.path.join(ROOT, "evals"))
    import bfcl
    item = {"cat": "parallel", "truth": [{"play": {"artist": ["Taylor Swift"], "duration": [20]}},
                                         {"play": {"artist": ["Maroon 5"], "duration": [15]}}]}
    calls = [{"name": "play", "arguments": {"artist": "maroon 5", "duration": 15}},
             {"name": "play", "arguments": {"artist": "Taylor Swift", "duration": 20.0}}]
    assert bfcl.score(item, calls)                                   # any order, case/number-insensitive
    assert not bfcl.score(item, calls[:1])
    assert not bfcl.score({**item, "truth": item["truth"][:1]},
                          [{"name": "play", "arguments": {"artist": "Taylor Swift", "duration": 20, "x": 1}}])
    assert bfcl.score({"cat": "irrelevance", "truth": []}, [])


def test_multi_turn_labels_cover_only_assistant_turns():
    tok = pytest.importorskip("transformers").AutoTokenizer
    try:
        tok = tok.from_pretrained("Qwen/Qwen3-1.7B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")
    sys.path.insert(0, os.path.join(ROOT, "ml", "lora"))
    from train_adapter import encode
    row = {"tools": [{"type": "function", "function": {"name": "lookup_patient", "description": "x",
                                                         "parameters": {"type": "object", "properties": {}}}}],
           "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "Who is X?"},
                        {"role": "assistant", "content": "", "tool_calls": [
                            {"type": "function", "function": {"name": "lookup_patient", "arguments": {}}}]},
                        {"role": "tool", "content": "TOOL-RESULT-TEXT"},
                        {"role": "assistant", "content": "FINAL-ANSWER"}]}
    ids, labels = encode(tok, row, 2048)
    learned = tok.decode([i for i, l in zip(ids, labels) if l != -100])
    assert "lookup_patient" in learned and "FINAL-ANSWER" in learned
    assert "TOOL-RESULT-TEXT" not in learned and "Who is X?" not in learned and "sys" not in learned.split()
