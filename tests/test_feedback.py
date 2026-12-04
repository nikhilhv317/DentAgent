"""Clinician feedback on AI drafts: stored with its prompt, outcome recorded, encrypted."""
import json

import db
import llm


def _fake_llm(monkeypatch, payload):
    monkeypatch.setattr(llm, "complete_json", lambda system, user, schema=None, task=None: dict(payload))


def test_soap_draft_is_stored_and_edit_recorded(monkeypatch):
    from agents import clinical_assistant
    _fake_llm(monkeypatch, {"subjective": "Patient reports pain lower right molar [C].", "objective":
                            "No examination findings recorded today.", "assessment": "Pain reported [C].",
                            "plan": ["Clinical examination"]})
    r = clinical_assistant.draft(1, "pain lower right molar", "", propose_actions=False)
    assert r["draft_id"]
    row = next(f for f in db.list_feedback() if f["id"] == r["draft_id"])
    assert row["task"] == "soap_note" and row["decision"] is None
    assert "pain lower right molar" in row["prompt"] and json.loads(row["draft"])["plan"] == ["Clinical examination"]

    edited = {**r["soap"], "plan": ["Clinical examination", "Periapical radiograph"]}
    assert db.resolve_feedback(clinical_assistant.soap_json(edited), decided_by="drsmile",
                               feedback_id=r["draft_id"]) == "edited"
    # a decided row is never overwritten
    assert db.resolve_feedback("x", "rejected", feedback_id=r["draft_id"])
    row = next(f for f in db.list_feedback() if f["id"] == r["draft_id"])
    assert row["decision"] == "edited" and row["decided_by"] == "drsmile"

    raw = db.connect().execute("SELECT prompt, draft, final FROM feedback_pairs WHERE id=?",
                               (r["draft_id"],)).fetchone()
    assert all(str(v).startswith(db.ENC_PREFIX) for v in raw)    # patient data encrypted at rest


def test_report_signoff_records_approved_or_edited(monkeypatch):
    from agents import report_agent
    _fake_llm(monkeypatch, {"summary": "Allergies: Penicillin [R]. No imaging findings [I]."})
    a = report_agent.generate(1, "", clinical_from_exam=False)
    report_agent.finalize(a["report_id"], decided_by="drsmile")           # signed off unchanged
    b = report_agent.generate(1, "", clinical_from_exam=False)
    db.update_report(b["report_id"], ai_summary="Allergies: Penicillin [R]. Review in 6 months.")
    report_agent.finalize(b["report_id"], decided_by="drsmile")           # edited before sign-off
    by_ref = {f["ref_id"]: f for f in db.list_feedback() if f["ref_type"] == "report"}
    assert by_ref[str(a["report_id"])]["decision"] == "approved"
    assert by_ref[str(b["report_id"])]["decision"] == "edited"
    assert "Review in 6 months" in json.loads(by_ref[str(b["report_id"])]["final"])["summary"]
