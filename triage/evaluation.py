"""
- Pure metric functions, so validate.py can recompute them from prediction_comparison.json and compare.
- Failed predictions count as WRONG (never dropped), so parse failures cannot inflate accuracy.
- Tickets without expected_* labels are reported with match=None and excluded from that accuracy.
- Confusion summary: expected x predicted matrix for categories + most-confused pairs.
"""
from collections import Counter

from .routing import AUTO_TRIAGE, HUMAN_REVIEW

NO_PREDICTION = "<no_prediction>"


def _match(expected, predicted):
    return None if expected is None else expected == predicted


def build_comparison(tickets: list[dict], results: dict[str, dict]) -> list[dict]:
    rows = []
    for t in tickets:
        r = results[t["ticket_id"]]
        exp_c, exp_u = t.get("expected_category"), t.get("expected_urgency")
        rows.append({
            "ticket_id": t["ticket_id"],
            "expected_category": exp_c,
            "predicted_category": r["predicted_category"],
            "category_match": _match(exp_c, r["predicted_category"]),
            "expected_urgency": exp_u,
            "predicted_urgency": r["predicted_urgency"],
            "urgency_match": _match(exp_u, r["predicted_urgency"]),
            "route": r["route"],
            "confidence": r["confidence"],
            "failure_kind": r.get("failure_kind"),
        })
    return rows


def _accuracy(rows: list[dict], key: str):
    labelled = [r[key] for r in rows if r[key] is not None]
    return round(sum(labelled) / len(labelled), 4) if labelled else None


def compute_metrics(comparison: list[dict]) -> dict:
    auto = [r for r in comparison if r["route"] == AUTO_TRIAGE]
    joint = [{"j": None if r["category_match"] is None or r["urgency_match"] is None
              else r["category_match"] and r["urgency_match"]} for r in comparison]
    kinds = Counter(r["failure_kind"] for r in comparison if r["failure_kind"])
    return {
        "total_tickets": len(comparison),
        "category_accuracy": _accuracy(comparison, "category_match"),
        "urgency_accuracy": _accuracy(comparison, "urgency_match"),
        "joint_accuracy": _accuracy(joint, "j"),
        "auto_triage_count": len(auto),
        "human_review_count": sum(r["route"] == HUMAN_REVIEW for r in comparison),
        "auto_triage_category_accuracy": _accuracy(auto, "category_match"),
        "auto_triage_urgency_accuracy": _accuracy(auto, "urgency_match"),
        "parse_failures": kinds.get("parse_error", 0),
        "validation_failures": kinds.get("validation_error", 0),
        "llm_errors": kinds.get("llm_error", 0),
        "empty_inputs": kinds.get("empty_input", 0),
        "parse_or_validation_failures": kinds.get("parse_error", 0) + kinds.get("validation_error", 0),
    }


def confusion_summary(comparison: list[dict], categories: list[str]) -> dict:
    rows = [r for r in comparison if r["expected_category"] is not None]
    columns = list(categories) + [NO_PREDICTION]
    matrix = {c: {p: 0 for p in columns} for c in categories}
    pairs = Counter()
    for r in rows:
        exp, pred = r["expected_category"], r["predicted_category"] or NO_PREDICTION
        row = matrix.setdefault(exp, {p: 0 for p in columns})  # expected label outside schema
        row[pred] = row.get(pred, 0) + 1
        if exp != pred:
            pairs[(exp, pred)] += 1
    per_label = {}
    for label, row in matrix.items():
        support = sum(row.values())
        if support:
            per_label[label] = {"support": support, "correct": row.get(label, 0),
                                "recall": round(row.get(label, 0) / support, 4)}
    return {
        "description": "rows = expected category, columns = predicted category",
        "labels": columns,
        "matrix": matrix,
        "most_confused_pairs": [{"expected": e, "predicted": p, "count": n}
                                for (e, p), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))],
        "per_label": per_label,
        "total_labelled": len(rows),
        "total_errors": sum(pairs.values()),
    }
