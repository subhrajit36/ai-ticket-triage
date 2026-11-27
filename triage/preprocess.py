"""
- Deterministic text cleanup: Unicode NFKC, control chars removed, repeated punctuation collapsed, whitespace collapsed.
- Casing is preserved (it can carry signal for the model).
- Same input always gives the same output, and cleaning is idempotent: clean(clean(x)) == clean(x).
"""
import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEAT_EXCLAIM_QUESTION = re.compile(r"([!?])[!?]+")  # "!!!" -> "!", "?!?!" -> "?"
_REPEAT_OTHER_PUNCT = re.compile(r"([,;:])\1+")  # ",," -> ","
_LONG_ELLIPSIS = re.compile(r"\.{4,}")  # "......" -> "..."
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL.sub(" ", text)
    text = _REPEAT_EXCLAIM_QUESTION.sub(r"\1", text)
    text = _REPEAT_OTHER_PUNCT.sub(r"\1", text)
    text = _LONG_ELLIPSIS.sub("...", text)
    return _WHITESPACE.sub(" ", text).strip()


def preprocess_ticket(ticket: dict) -> dict:
    original = ticket["customer_message"]
    cleaned = clean_text(original)
    return {
        "ticket_id": ticket["ticket_id"],
        "original_text": original,
        "cleaned_text": cleaned,
        "char_count": len(cleaned),
        "word_count": len(cleaned.split()),
    }
