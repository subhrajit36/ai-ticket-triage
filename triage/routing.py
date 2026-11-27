"""
- Deterministic routing; the model's needs_human_review flag is recorded but never decides the route.
- Rule: invalid/unparsable output -> human_review; confidence < threshold -> human_review; else auto_triage.
- Split into two pure steps that map 1:1 to the CONFIDENCE_CHECKED and ROUTED stages.
"""
from dataclasses import asdict, dataclass

from .parsing import ParseOutcome

AUTO_TRIAGE = "auto_triage"
HUMAN_REVIEW = "human_review"
DEFAULT_THRESHOLD = 0.65


@dataclass(frozen=True)
class ConfidenceCheck:
    passed: bool
    confidence: float
    reason: str


@dataclass(frozen=True)
class RoutingDecision:
    ticket_id: str
    route: str
    confidence: float
    routing_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def check_confidence(outcome: ParseOutcome, threshold: float = DEFAULT_THRESHOLD) -> ConfidenceCheck:
    if not outcome.ok:
        return ConfidenceCheck(False, 0.0, f"{outcome.failure_kind}: {outcome.error}")
    conf = outcome.prediction.confidence
    if conf < threshold:
        return ConfidenceCheck(False, conf, f"low_confidence: {conf} < threshold {threshold}")
    reason = f"confidence {conf} >= threshold {threshold}"
    if outcome.prediction.needs_human_review:
        reason += " (model suggested review; deterministic threshold rule applied)"
    return ConfidenceCheck(True, conf, reason)


def route(ticket_id: str, check: ConfidenceCheck) -> RoutingDecision:
    return RoutingDecision(
        ticket_id=ticket_id,
        route=AUTO_TRIAGE if check.passed else HUMAN_REVIEW,
        confidence=check.confidence,
        routing_reason=check.reason,
    )


def route_ticket(ticket_id: str, outcome: ParseOutcome, threshold: float = DEFAULT_THRESHOLD) -> RoutingDecision:
    return route(ticket_id, check_confidence(outcome, threshold))
