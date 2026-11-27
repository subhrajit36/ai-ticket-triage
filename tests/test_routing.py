import json

from triage.parsing import ParseOutcome, parse_classification
from triage.routing import AUTO_TRIAGE, HUMAN_REVIEW, route_ticket


def _outcome(schema, confidence, flag=False):
    return parse_classification(json.dumps({"category": "billing", "urgency": "low", "confidence": confidence,
                                            "reasoning_summary": "x", "needs_human_review": flag}), schema)


def test_below_threshold_goes_to_human(schema):
    d = route_ticket("T", _outcome(schema, 0.64))
    assert d.route == HUMAN_REVIEW and d.routing_reason.startswith("low_confidence")


def test_exact_threshold_is_auto(schema):
    assert route_ticket("T", _outcome(schema, 0.65)).route == AUTO_TRIAGE


def test_model_flag_does_not_decide_route(schema):
    d = route_ticket("T", _outcome(schema, 0.95, flag=True))
    assert d.route == AUTO_TRIAGE and "model suggested review" in d.routing_reason
    assert route_ticket("T", _outcome(schema, 0.3, flag=False)).route == HUMAN_REVIEW


def test_invalid_output_goes_to_human_with_reason():
    d = route_ticket("T", ParseOutcome.failure("parse_error", "no JSON object found"))
    assert d.route == HUMAN_REVIEW and d.confidence == 0.0 and "parse_error" in d.routing_reason


def test_custom_threshold(schema):
    assert route_ticket("T", _outcome(schema, 0.8), threshold=0.9).route == HUMAN_REVIEW
