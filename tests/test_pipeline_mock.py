"""End-to-end run with the offline mock provider: exercises every recovery path and the validator."""
import json
from pathlib import Path

from triage.config import DEFAULTS
from triage.pipeline import run_pipeline
from triage.validation import run_validation

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline_with_mock(tmp_path, schema):
    tickets = json.loads((ROOT / "tickets.json").read_text())
    tickets.append({"ticket_id": "EMPTY", "customer_message": "   \n ", "expected_category": "other", "expected_urgency": "low"})
    (tmp_path / "tickets.json").write_text(json.dumps(tickets))
    (tmp_path / "schema.json").write_text(json.dumps(schema))

    settings = {**DEFAULTS, "provider": "mock", "mock_fault_injection": {
        "noisy_output": ["T3"], "invalid_label_then_fix": ["T6"], "always_unparsable": ["T5"]}}
    out = tmp_path / "out"
    manifest = run_pipeline(tmp_path / "tickets.json", tmp_path / "schema.json", out, settings, log=lambda *_: None)

    assert manifest["validation"]["passed"], manifest["validation"]["checks"]
    preds = {p["ticket_id"]: p for p in json.loads((out / "classification_predictions.json").read_text())}
    assert preds["T3"]["recovery"] == "extracted_json"
    assert preds["T6"]["recovery"] == "strict_retry" and len(preds["T6"]["attempts"]) == 2
    assert preds["T5"]["status"] == "failed" and len(preds["T5"]["attempts"]) == 2
    assert preds["EMPTY"]["failure_kind"] == "empty_input"

    results = {r["ticket_id"]: r for r in json.loads((out / "triage_results.json").read_text())}
    assert results["T5"]["route"] == "human_review" and results["T5"]["customer_reply"] is None
    assert results["T1"]["route"] == "auto_triage" and results["T1"]["customer_reply"]

    calls = [json.loads(line) for line in (out / "llm_calls.jsonl").read_text().splitlines()]
    assert not any(c["stage"] == "reply_generation" and c["ticket_id"] in ("T5", "EMPTY") for c in calls)
    assert all(c["prompt_hash"].startswith("sha256:") for c in calls)


def test_validator_catches_tampering(tmp_path, schema):
    settings = {**DEFAULTS, "provider": "mock"}
    out = tmp_path / "out"
    run_pipeline(ROOT / "tickets.json", ROOT / "label_schema.json", out, settings, log=lambda *_: None)
    results = json.loads((out / "triage_results.json").read_text())
    results[0]["customer_reply"] = None  # auto_triage ticket without reply
    (out / "triage_results.json").write_text(json.dumps(results))
    passed, _ = run_validation(out, ROOT / "tickets.json", ROOT / "label_schema.json", 0.65)
    assert not passed
