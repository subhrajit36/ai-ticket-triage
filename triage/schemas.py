"""
- Pydantic model that validates the classification JSON against label_schema.json (passed as validation context).
- Unknown category/urgency values are REJECTED (never silently mapped to "other"); case/whitespace is canonicalised.
- confidence must be a real number in [0, 1] (booleans, NaN, inf are rejected).
- Also builds the JSON Schema sent to Gemini so the model is constrained to the allowed labels at generation time.
"""
import math

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

MAX_REASONING_CHARS = 400


def _canonical_label(value, allowed: list[str], field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    lookup = {a.lower(): a for a in allowed}
    key = value.strip().lower()
    if key not in lookup:
        raise ValueError(f"'{value}' is not an allowed {field}; allowed: {allowed}")
    return lookup[key]


class ClassificationOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    category: str
    urgency: str
    confidence: float
    reasoning_summary: str
    needs_human_review: bool

    @field_validator("category", mode="before")
    @classmethod
    def _check_category(cls, v, info: ValidationInfo):
        return _canonical_label(v, info.context["categories"], "category")

    @field_validator("urgency", mode="before")
    @classmethod
    def _check_urgency(cls, v, info: ValidationInfo):
        return _canonical_label(v, info.context["urgency_levels"], "urgency")

    @field_validator("confidence", mode="before")
    @classmethod
    def _check_confidence(cls, v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("confidence must be a number")
        if math.isnan(v) or not 0.0 <= v <= 1.0:
            raise ValueError(f"confidence must be between 0 and 1, got {v}")
        return float(v)

    @field_validator("reasoning_summary", mode="before")
    @classmethod
    def _check_reasoning(cls, v):
        if not isinstance(v, str) or not v.strip():
            raise ValueError("reasoning_summary must be a non-empty string")
        return v.strip()[:MAX_REASONING_CHARS]

    @field_validator("needs_human_review", mode="before")
    @classmethod
    def _check_flag(cls, v):
        if not isinstance(v, bool):
            raise ValueError("needs_human_review must be true or false")
        return v


def classification_json_schema(schema: dict) -> dict:
    """JSON Schema for Gemini structured output (enums come from label_schema.json)."""
    return {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": schema["categories"]},
            "urgency": {"type": "string", "enum": schema["urgency_levels"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reasoning_summary": {"type": "string"},
            "needs_human_review": {"type": "boolean"},
        },
        "required": ["category", "urgency", "confidence", "reasoning_summary", "needs_human_review"],
        "propertyOrdering": ["category", "urgency", "confidence", "reasoning_summary", "needs_human_review"],
    }
