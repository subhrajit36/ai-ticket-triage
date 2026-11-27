"""
- Load + validate the input files (tickets.json, label_schema.json); bad inputs fail fast with InputError.
- Atomic JSON writes (temp file + os.replace) so a crash never leaves a half-written artifact.
- JSONL append helper for the LLM call log.
"""
import json
import os
import tempfile
from pathlib import Path


class InputError(ValueError):
    """Raised for missing/malformed input files - the only errors allowed to stop a run."""


def read_json(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise InputError(f"file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise InputError(f"invalid JSON in {path}: {e}") from e


def _label_list(schema: dict, key: str, path: Path) -> list[str]:
    values = schema.get(key)
    if not isinstance(values, list) or not values:
        raise InputError(f"{path}: '{key}' must be a non-empty list")
    if not all(isinstance(v, str) and v.strip() for v in values):
        raise InputError(f"{path}: every entry in '{key}' must be a non-empty string")
    cleaned = [v.strip() for v in values]
    if len({v.lower() for v in cleaned}) != len(cleaned):
        raise InputError(f"{path}: '{key}' contains duplicates")
    return cleaned


def load_schema(path: str | Path) -> dict:
    path = Path(path)
    data = read_json(path)
    if not isinstance(data, dict):
        raise InputError(f"{path}: expected a JSON object")
    return {
        "categories": _label_list(data, "categories", path),
        "urgency_levels": _label_list(data, "urgency_levels", path),  # assumed least -> most urgent
    }


def load_tickets(path: str | Path) -> list[dict]:
    path = Path(path)
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise InputError(f"{path}: expected a non-empty JSON list of tickets")
    seen: set[str] = set()
    for i, t in enumerate(data):
        if not isinstance(t, dict):
            raise InputError(f"{path}: ticket #{i} is not an object")
        tid = t.get("ticket_id")
        if not isinstance(tid, str) or not tid.strip():
            raise InputError(f"{path}: ticket #{i} has a missing/empty 'ticket_id'")
        if tid in seen:
            raise InputError(f"{path}: duplicate ticket_id '{tid}'")
        if not isinstance(t.get("customer_message"), str):
            raise InputError(f"{path}: ticket '{tid}' has a missing/non-string 'customer_message'")
        seen.add(tid)
    return data


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
