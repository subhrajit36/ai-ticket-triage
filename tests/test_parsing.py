import json

from triage.parsing import extract_first_json_object, parse_classification

VALID = {"category": "billing", "urgency": "high", "confidence": 0.9,
         "reasoning_summary": "Missing withdrawal.", "needs_human_review": False}


def test_direct_json(schema):
    out = parse_classification(json.dumps(VALID), schema)
    assert out.ok and out.method == "direct" and out.prediction.category == "billing"


def test_fenced_json_is_extracted(schema):
    raw = f"Sure! Here you go:\n```json\n{json.dumps(VALID)}\n```\nThanks"
    out = parse_classification(raw, schema)
    assert out.ok and out.method == "extracted_json"


def test_extraction_handles_braces_inside_strings():
    text = 'noise {"a": "has } brace", "b": {"c": 1}} trailing {'
    assert json.loads(extract_first_json_object(text)) == {"a": "has } brace", "b": {"c": 1}}


def test_labels_are_canonicalised(schema):
    out = parse_classification(json.dumps({**VALID, "category": " Billing ", "urgency": "HIGH"}), schema)
    assert out.ok and out.prediction.category == "billing" and out.prediction.urgency == "high"


def test_unknown_category_rejected(schema):
    out = parse_classification(json.dumps({**VALID, "category": "payments"}), schema)
    assert not out.ok and out.failure_kind == "validation_error" and "payments" in out.error


def test_unknown_urgency_rejected(schema):
    out = parse_classification(json.dumps({**VALID, "urgency": "critical"}), schema)
    assert not out.ok and out.failure_kind == "validation_error"


def test_confidence_out_of_range_rejected(schema):
    for bad in (1.5, -0.1, "0.9", True, None):
        out = parse_classification(json.dumps({**VALID, "confidence": bad}), schema)
        assert not out.ok, bad


def test_missing_field_rejected(schema):
    data = dict(VALID)
    del data["needs_human_review"]
    assert parse_classification(json.dumps(data), schema).failure_kind == "validation_error"


def test_garbage_and_empty_are_parse_errors(schema):
    for raw in ("I cannot help with that.", "", None, "[1, 2]"):
        out = parse_classification(raw, schema)
        assert not out.ok and out.failure_kind == "parse_error"
