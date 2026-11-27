"""
- Turns raw model text into a validated ClassificationOutput, or a ParseOutcome describing the failure.
- Recovery step 1: if json.loads fails, strip code fences and extract the FIRST balanced {...} object from noisy text.
- Recovery step 2 (strict re-prompt) lives in pipeline.classify_ticket; this module stays pure (no I/O, no LLM).
- failure_kind is one of: llm_error, parse_error, validation_error, empty_input.
"""
import json
from dataclasses import dataclass

from pydantic import ValidationError

from .schemas import ClassificationOutput


@dataclass
class ParseOutcome:
    ok: bool
    prediction: ClassificationOutput | None = None
    method: str | None = None  # "direct" | "extracted_json"
    failure_kind: str | None = None
    error: str | None = None

    @classmethod
    def failure(cls, kind: str, error: str) -> "ParseOutcome":
        return cls(ok=False, failure_kind=kind, error=error)


def extract_first_json_object(text: str) -> str | None:
    """Return the first balanced {...} substring (string-aware), or None."""
    start = text.find("{")
    while start != -1:
        depth, in_str, escape = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find("{", start + 1)  # unbalanced from here; try the next "{"
    return None


def format_validation_error(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "<root>"
        msg = e["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts)


def parse_classification(raw: str | None, schema: dict) -> ParseOutcome:
    if raw is None or not raw.strip():
        return ParseOutcome.failure("parse_error", "empty model response")

    method = "direct"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        candidate = extract_first_json_object(raw)
        if candidate is None:
            return ParseOutcome.failure("parse_error", "no JSON object found in model output")
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as e:
            return ParseOutcome.failure("parse_error", f"extracted text is not valid JSON: {e.msg}")
        method = "extracted_json"

    if not isinstance(data, dict):
        return ParseOutcome.failure("parse_error", f"expected a JSON object, got {type(data).__name__}")

    try:
        prediction = ClassificationOutput.model_validate(data, context=schema)
    except ValidationError as e:
        return ParseOutcome.failure("validation_error", format_validation_error(e))
    return ParseOutcome(ok=True, prediction=prediction, method=method)
