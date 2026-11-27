from triage.evaluation import build_comparison, compute_metrics, confusion_summary

TICKETS = [
    {"ticket_id": "A", "expected_category": "billing", "expected_urgency": "high"},
    {"ticket_id": "B", "expected_category": "billing", "expected_urgency": "low"},
    {"ticket_id": "C", "expected_category": "verification", "expected_urgency": "medium"},
    {"ticket_id": "D", "expected_category": "other", "expected_urgency": "low"},
]
RESULTS = {
    "A": {"predicted_category": "billing", "predicted_urgency": "high", "route": "auto_triage", "confidence": 0.9},
    "B": {"predicted_category": "technical_issue", "predicted_urgency": "low", "route": "auto_triage", "confidence": 0.8},
    "C": {"predicted_category": "billing", "predicted_urgency": "medium", "route": "human_review", "confidence": 0.5},
    "D": {"predicted_category": None, "predicted_urgency": None, "route": "human_review", "confidence": 0.0,
          "failure_kind": "parse_error"},
}


def test_metrics():
    m = compute_metrics(build_comparison(TICKETS, RESULTS))
    assert m["category_accuracy"] == 0.25          # only A correct; failed D counts as wrong
    assert m["urgency_accuracy"] == 0.75           # A, B, C
    assert m["joint_accuracy"] == 0.25
    assert m["human_review_count"] == 2 and m["auto_triage_count"] == 2
    assert m["parse_failures"] == 1 and m["parse_or_validation_failures"] == 1
    assert m["auto_triage_category_accuracy"] == 0.5


def test_unlabelled_tickets_are_excluded():
    tickets = [{"ticket_id": "A"}, TICKETS[1]]
    m = compute_metrics(build_comparison(tickets, RESULTS))
    assert m["category_accuracy"] == 0.0 and m["total_tickets"] == 2


def test_confusion_summary():
    c = confusion_summary(build_comparison(TICKETS, RESULTS), ["billing", "verification", "technical_issue", "other"])
    assert c["matrix"]["billing"]["technical_issue"] == 1
    assert c["matrix"]["other"]["<no_prediction>"] == 1
    assert c["total_errors"] == 3
    assert {"expected": "verification", "predicted": "billing", "count": 1} in c["most_confused_pairs"]
