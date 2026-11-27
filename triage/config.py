"""
- Settings precedence: CLI flags > config.json > DEFAULTS below.
- Validates the few values that would break a run (threshold range, provider name, attempt counts).
"""
import json
from pathlib import Path

from .llm_client import ConfigError

DEFAULTS = {
    "provider": "gemini",
    "model": "gemini-3.1-flash-lite",
    "temperature": 0.0,
    "seed": 42,
    "thinking_budget": 0,
    "confidence_threshold": 0.65,
    "classification_max_attempts": 2,
    "reply_max_attempts": 2,
    "min_interval_seconds": 6.5,
    "api_max_retries": 3,
    "request_timeout_seconds": 60,
    "output_dir": "outputs",
    "mock_fault_injection": {},
}


def load_settings(config_path: str | None, overrides: dict) -> dict:
    settings = dict(DEFAULTS)
    path = Path(config_path) if config_path else Path("config.json")
    if path.is_file():
        try:
            settings.update(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise ConfigError(f"invalid JSON in {path}: {e}") from e
    elif config_path:
        raise ConfigError(f"config file not found: {path}")
    settings.update({k: v for k, v in overrides.items() if v is not None})

    if not 0.0 <= float(settings["confidence_threshold"]) <= 1.0:
        raise ConfigError("confidence_threshold must be between 0 and 1")
    if settings["provider"] not in ("gemini", "mock"):
        raise ConfigError(f"unknown provider '{settings['provider']}' (expected 'gemini' or 'mock')")
    for key in ("classification_max_attempts", "reply_max_attempts"):
        if int(settings[key]) < 1:
            raise ConfigError(f"{key} must be >= 1")
    settings["confidence_threshold"] = float(settings["confidence_threshold"])
    return settings
