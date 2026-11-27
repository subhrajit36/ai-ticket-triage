"""
- Provider adapters behind one interface: generate(system, user, json_schema=None, ticket_id=None) -> str.
- GeminiClient: google-genai SDK, temperature 0, native JSON-schema output, client-side throttle + backoff for free-tier limits.
- MockClient: offline + deterministic (keyword scoring); can inject faults so the recovery paths show up in artifacts.
- LoggedLLM wraps any client: every call writes a raw-output artifact and one line to llm_calls.jsonl.
- All provider failures surface as LLMError; the pipeline turns them into human_review, never a crash.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

from .io_utils import append_jsonl, write_json
from .prompts import STRICT_RETRY_MARKER
from .stages import now_iso

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LLMError(RuntimeError):
    pass


class QuotaExhaustedError(LLMError):
    """Daily quota is gone: retrying is pointless, so the rest of the run skips the provider."""


class ConfigError(ValueError):
    pass


# --------------------------------------------------------------------------- Gemini
class GeminiClient:
    provider = "gemini"

    def __init__(self, model: str, temperature: float = 0.0, seed: int | None = 42, thinking_budget: int | None = 0,
                 min_interval_s: float = 6.5, max_retries: int = 3, timeout_s: float = 60.0):
        from dotenv import load_dotenv
        from google import genai
        from google.genai import errors, types

        load_dotenv(PROJECT_ROOT / ".env")
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ConfigError("GEMINI_API_KEY is not set (put it in .env or the environment), or run with --provider mock")

        self._types, self._errors = types, errors
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.thinking_budget = thinking_budget
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._last_call = 0.0
        self._quota_error: str | None = None  # circuit breaker: set once a daily quota error is seen

    def _throttle(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _config(self, system: str, json_schema: dict | None):
        t = self._types
        kwargs = dict(system_instruction=system, temperature=self.temperature, seed=self.seed)
        if self.thinking_budget is not None:
            kwargs["thinking_config"] = t.ThinkingConfig(thinking_budget=self.thinking_budget)
        if json_schema is not None:
            kwargs.update(response_mime_type="application/json", response_json_schema=json_schema)
        return t.GenerateContentConfig(**kwargs)

    def generate(self, system: str, user: str, json_schema: dict | None = None, ticket_id: str | None = None) -> str:
        if self._quota_error:
            raise QuotaExhaustedError(f"skipped: daily quota exhausted earlier in this run ({self._quota_error})")
        config = self._config(system, json_schema)
        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=user, config=config)
            except self._errors.ClientError as e:  # 4xx: only per-minute rate limits are worth retrying
                last_error = f"HTTP {e.code}: {e.message}"
                if e.code == 429 and re.search(r"per ?day", str(e.message), re.I):
                    self._quota_error = f"HTTP 429 daily quota for {self.model}"
                    raise QuotaExhaustedError(last_error) from e
                if e.code != 429:
                    raise LLMError(last_error) from e
            except self._errors.ServerError as e:  # 5xx: transient
                last_error = f"HTTP {e.code}: {e.message}"
            except Exception as e:  # network / timeout
                last_error = f"{type(e).__name__}: {e}"
            else:
                text = resp.text
                if text and text.strip():
                    return text
                feedback = getattr(resp, "prompt_feedback", None)
                finish = resp.candidates[0].finish_reason if resp.candidates else None
                raise LLMError(f"empty response (block_reason={getattr(feedback, 'block_reason', None)}, finish_reason={finish})")
            if attempt < self.max_retries:
                time.sleep(min(60, 8 * 2**attempt))
        raise LLMError(f"gave up after {self.max_retries + 1} attempts: {last_error}")


# --------------------------------------------------------------------------- Mock
_MOCK_KEYWORDS = {
    "billing": ["withdraw", "deposit", "payment", "refund", "charge", "fund", "invoice", "bank", "fee", "money"],
    "verification": ["verify", "verification", "document", "kyc", "identity", "proof", "address"],
    "login_access": ["log in", "login", "password", "2fa", "locked", "sign in", "credentials"],
    "technical_issue": ["slow", "crash", "error", "freeze", "bug", "not loading", "broken", "glitch"],
    "account_closure": ["close my account", "delete my account", "closure", "deactivate"],
    "feature_request": ["would be great", "feature", "please add", "wish", "suggest", "dark mode"],
}
_MOCK_HIGH = ["can't", "cannot", "still", "urgent", "locked", "missing", "immediately", "fraud", "don't see"]
_MOCK_LOW = ["would be great", "suggest", "wish", "idea", "feature"]


class MockClient:
    """Deterministic offline stand-in for an LLM. Not a real classifier - used for tests and keyless demos."""

    provider = "mock"

    def __init__(self, schema: dict, fault_injection: dict | None = None, model: str = "mock-keyword-v1"):
        self.schema = schema
        self.model = model
        fi = fault_injection or {}
        self.noisy = set(fi.get("noisy_output", []))
        self.invalid_then_fix = set(fi.get("invalid_label_then_fix", []))
        self.unparsable = set(fi.get("always_unparsable", []))

    @staticmethod
    def _ticket_text(user: str) -> str:
        m = re.search(r"<ticket>\n?(.*?)\n?</ticket>", user, re.S)
        return (m.group(1) if m else user).lower()

    def _classify(self, text: str) -> dict:
        cats, levels = self.schema["categories"], self.schema["urgency_levels"]
        scores = {}
        for c in cats:
            words = _MOCK_KEYWORDS.get(c, []) + [w for w in c.lower().split("_") if len(w) > 3]
            scores[c] = sum(w in text for w in words)
        best = max(cats, key=lambda c: (scores[c], -cats.index(c)))
        if scores[best] == 0:
            best = "other" if "other" in cats else cats[-1]
        confidence = 0.9 if scores[best] >= 2 else 0.75 if scores[best] == 1 else 0.4
        if any(w in text for w in _MOCK_LOW):
            urgency = levels[0]
        elif any(w in text for w in _MOCK_HIGH):
            urgency = levels[-1]
        else:
            urgency = levels[len(levels) // 2]
        return {"category": best, "urgency": urgency, "confidence": confidence,
                "reasoning_summary": f"keyword match score {scores.get(best, 0)} for '{best}'",
                "needs_human_review": confidence < 0.65}

    def generate(self, system: str, user: str, json_schema: dict | None = None, ticket_id: str | None = None) -> str:
        if json_schema is None:  # reply generation
            cat = re.search(r"Predicted category: (\S+)", user)
            urg = re.search(r"Predicted urgency: (\S+)", user)
            topic = cat.group(1).replace("_", " ") if cat else "support"
            parts = [f"Thank you for reaching out about your {topic} concern, and we're sorry for the trouble.",
                     "Our support team will review the details you shared."]
            if urg and urg.group(1) == self.schema["urgency_levels"][-1]:
                parts.append("We have marked your request as a priority.")
            parts.append("If you have any extra details, such as screenshots, please reply to this message.")
            return " ".join(parts)

        is_retry = STRICT_RETRY_MARKER in user
        result = self._classify(self._ticket_text(user))
        if ticket_id in self.unparsable:
            return "I'm sorry, I can't classify this ticket."
        if ticket_id in self.invalid_then_fix and not is_retry:
            return json.dumps({**result, "category": "payments_and_misc"})
        if ticket_id in self.noisy:
            return f"Sure! Here is the classification:\n```json\n{json.dumps(result, indent=2)}\n```\nHope this helps."
        return json.dumps(result)


# --------------------------------------------------------------------------- logging wrapper
def prompt_hash(system: str, user: str) -> str:
    return "sha256:" + hashlib.sha256(f"{system}\n\n{user}".encode("utf-8")).hexdigest()


def _safe_name(ticket_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", ticket_id)


class LoggedLLM:
    def __init__(self, client, out_dir: Path):
        self.client = client
        self.out_dir = Path(out_dir)
        self.log_path = self.out_dir / "llm_calls.jsonl"

    def call(self, *, stage: str, ticket_id: str, attempt: int, system: str, user: str,
             json_schema: dict | None = None) -> tuple[str | None, str | None, str]:
        """Returns (text, error, artifact_path). Never raises for provider errors."""
        p_hash = prompt_hash(system, user)
        timestamp = now_iso()
        start = time.perf_counter()
        try:
            text, error = self.client.generate(system, user, json_schema=json_schema, ticket_id=ticket_id), None
        except LLMError as e:
            text, error = None, str(e)
        latency_ms = round((time.perf_counter() - start) * 1000)

        artifact = self.out_dir / "raw" / stage / f"{_safe_name(ticket_id)}_attempt{attempt}.json"
        write_json(artifact, {
            "ticket_id": ticket_id, "stage": stage, "attempt": attempt, "timestamp": timestamp,
            "provider": self.client.provider, "model": self.client.model, "prompt_hash": p_hash,
            "system_prompt": system, "user_prompt": user, "raw_output": text, "error": error,
        })
        append_jsonl(self.log_path, {
            "stage": stage, "ticket_id": ticket_id, "timestamp": timestamp,
            "provider": self.client.provider, "model": self.client.model, "prompt_hash": p_hash,
            "output_artifact": artifact.as_posix(), "attempt": attempt, "latency_ms": latency_ms,
            "status": "ok" if error is None else "error", "error": error,
        })
        return text, error, artifact.as_posix()


def build_client(settings: dict, schema: dict):
    provider = settings["provider"]
    if provider == "gemini":
        return GeminiClient(
            model=settings["model"], temperature=settings["temperature"], seed=settings.get("seed"),
            thinking_budget=settings.get("thinking_budget"), min_interval_s=settings["min_interval_seconds"],
            max_retries=settings["api_max_retries"], timeout_s=settings["request_timeout_seconds"],
        )
    if provider == "mock":
        return MockClient(schema, settings.get("mock_fault_injection"))
    raise ConfigError(f"unknown provider '{provider}' (expected 'gemini' or 'mock')")
