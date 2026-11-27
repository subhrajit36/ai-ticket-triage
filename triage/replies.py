"""
- Reply generation for auto_triage tickets: LLM draft -> rule checks in code -> one retry -> safe template fallback.
- Checks: 2-4 sentences, no numbers absent from the ticket (invented facts), no promise/guarantee phrases, no label leakage.
- Internal notes for human_review tickets are built deterministically in code (no LLM call, no customer reply).
"""
import re

from .parsing import ParseOutcome
from .prompts import REPLY_SYSTEM_PROMPT, reply_retry_user_prompt, reply_user_prompt
from .routing import RoutingDecision

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_PROMISE_PATTERNS = [
    (re.compile(r"\b(?:we|i)(?:'ve| have)\s+(?:already\s+)?(?:refunded|credited|reversed|reset|closed|deleted|fixed|"
                r"resolved|processed|unlocked|verified|approved)\b", re.I), "claims an action was already taken"),
    (re.compile(r"\bguarantee", re.I), "makes a guarantee"),
    (re.compile(r"\bwithin\s+(?:\d+|an?|one|two|three|24|48)\s*(?:minutes?|hours?|days?|business days?|weeks?)\b", re.I),
     "promises a specific timeline"),
    (re.compile(r"\b(?:will be|has been|have been)\s+(?:refunded|credited|reversed|fixed|resolved|unlocked|restored)\b", re.I),
     "promises a specific outcome"),
]
_INTERNAL_TERMS = re.compile(r"\b(?:confidence|auto_triage|human_review|triage)\b", re.I)


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(text.strip()) if re.search(r"\w", s)]


def clean_reply(text: str | None) -> str:
    text = (text or "").strip().strip('"').strip()
    return re.sub(r"\s+", " ", text)


def check_reply(reply: str, ticket_text: str, schema: dict) -> list[str]:
    """Return a list of rule violations (empty list = reply is acceptable)."""
    if not reply:
        return ["reply is empty"]
    issues = []
    n = len(split_sentences(reply))
    if not 2 <= n <= 4:
        issues.append(f"has {n} sentences (must be 2-4)")
    invented = sorted(set(_NUMBER.findall(reply)) - set(_NUMBER.findall(ticket_text)))
    if invented:
        issues.append(f"mentions numbers not present in the ticket: {invented}")
    for pattern, label in _PROMISE_PATTERNS:
        if pattern.search(reply):
            issues.append(label)
    leaked = [lbl for lbl in schema["categories"] + schema["urgency_levels"] if "_" in lbl and lbl in reply]
    if leaked or _INTERNAL_TERMS.search(reply):
        issues.append("mentions internal labels or terms")
    if re.search(r"\[[^\]]+\]", reply):
        issues.append("contains a placeholder")
    return issues


def fallback_reply(urgency: str, urgency_levels: list[str]) -> str:
    sentences = ["Thank you for contacting us, and we're sorry for the trouble you're experiencing.",
                 "Our support team will review the details you shared."]
    if urgency == urgency_levels[-1]:
        sentences.append("We have marked your request as a priority.")
    sentences.append("If you have any additional details, such as screenshots or error messages, please reply to this message.")
    return " ".join(sentences)


def generate_reply(llm, ticket: dict, outcome: ParseOutcome, schema: dict, max_attempts: int = 2) -> tuple[str, dict]:
    """Returns (reply, meta). meta.source is 'llm', 'llm_retry' or 'fallback_template'."""
    pred = outcome.prediction
    base_prompt = reply_user_prompt(ticket["cleaned_text"], pred.category, pred.urgency, schema["urgency_levels"])
    user_prompt = base_prompt
    attempts = []
    for attempt in range(1, max_attempts + 1):
        text, error, artifact = llm.call(stage="reply_generation", ticket_id=ticket["ticket_id"], attempt=attempt,
                                         system=REPLY_SYSTEM_PROMPT, user=user_prompt)
        reply = clean_reply(text)
        issues = [f"llm_error: {error}"] if error else check_reply(reply, ticket["cleaned_text"], schema)
        attempts.append({"attempt": attempt, "raw_output_artifact": artifact, "issues": issues})
        if not issues:
            return reply, {"source": "llm" if attempt == 1 else "llm_retry", "attempts": attempts}
        if error:
            break  # provider already retried internally; a re-prompt will not help
        user_prompt = reply_retry_user_prompt(base_prompt, issues)
    return fallback_reply(pred.urgency, schema["urgency_levels"]), {"source": "fallback_template", "attempts": attempts}


def build_internal_note(decision: RoutingDecision, outcome: ParseOutcome) -> str:
    parts = [f"Escalated to human review. Reason: {decision.routing_reason}."]
    if outcome.ok:
        p = outcome.prediction
        parts.append(f"Model's tentative labels: category={p.category}, urgency={p.urgency}, confidence={p.confidence}.")
        parts.append(f"Model reasoning: {p.reasoning_summary}")
        if p.needs_human_review:
            parts.append("The model also flagged this ticket for review.")
    else:
        parts.append("No valid structured classification was obtained; labels must be assigned manually.")
    parts.append("No customer reply was generated; an agent should review the ticket and respond.")
    return " ".join(parts)
