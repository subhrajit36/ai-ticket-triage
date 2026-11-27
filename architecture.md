# Architecture: AI Ticket Triage Pipeline

A small pipeline you can re-run. It reads support tickets from disk, cleans them, has an LLM classify each one into a structured result, and routes each ticket in code by confidence. Tickets that are auto-triaged get a draft reply, and the rest get an internal escalation note. Every run saves its artifacts, computes metrics and checks itself.

---

## 1. Design principles

| Principle | How it shows up |
|---|---|
| **Code decides, LLM suggests** | Routing, label validation and reply checks are plain Python. The LLM only proposes values. |
| **Never crash on bad model output** | Every LLM response goes through parse, validate and recover. If that fails, the ticket goes to `human_review` with a reason. |
| **Reproducible** | `temperature=0`, fixed input order, prompts hashed, `sort_keys` JSON dumps, config in one file. |
| **No hardcoding to the sample data** | Labels come from `label_schema.json` at runtime, and prompts and validators are built from it. No keyword rules depend on the sample wording, except in the offline mock provider. |
| **Replaceable inputs** | All paths are CLI flags. Every output is regenerated on each run. |
| **Runs offline** | A deterministic `mock` provider lets the evaluator, the tests and CI run without an API key. |

---

## 2. Repository layout

```
deriv_assignment/
├── main.py                  # CLI entry point: runs the full pipeline
├── validate.py              # validation command (also: make validate)
├── config.json              # provider, model, threshold, retries, paths
├── tickets.json             # input (replaceable)
├── label_schema.json        # input (replaceable)
├── .env.example             # GEMINI_API_KEY=  (real .env is gitignored)
├── requirements.txt         # google-genai, pydantic, python-dotenv, pytest
├── Makefile                 # make run / make validate / make test
├── README.md
├── architecture.md
├── triage/
│   ├── __init__.py
│   ├── pipeline.py          # orchestrates the run, stage by stage
│   ├── config.py            # settings: CLI > config.json > defaults
│   ├── validation.py        # artifact checks shared by validate.py and the final stage
│   ├── stages.py            # Stage enum + StageTracker (enforces order)
│   ├── io_utils.py          # load/validate inputs, atomic JSON writes
│   ├── preprocess.py        # deterministic cleaning + stats
│   ├── schemas.py           # pydantic models built from label_schema
│   ├── prompts.py           # prompt templates (classification, strict retry, reply)
│   ├── llm_client.py        # provider adapter (real provider + mock) + call logger
│   ├── parsing.py           # JSON extraction + validation + recovery
│   ├── routing.py           # deterministic confidence routing
│   ├── replies.py           # reply generation + reply checks + internal notes
│   └── evaluation.py        # accuracy, failure counts, confusion summary
├── tests/
│   ├── test_preprocess.py
│   ├── test_parsing.py
│   ├── test_routing.py
│   └── test_evaluation.py
└── outputs/                 # generated, gitignored
```

---

## 3. Stage machine

The stages are a `Stage` enum. A `StageTracker` object holds the current stage and refuses to move out of order by raising `PipelineStageError`. Each move is recorded with a timestamp in `outputs/run_manifest.json`, so the evaluator can see that the stages ran in sequence.

```
RUN LEVEL         INIT ─► INPUTS_LOADED ─► TEXT_PREPROCESSED
                                                 │
PER TICKET        MODEL_PROMPTED ─► STRUCTURED_OUTPUT_PARSED ─► CONFIDENCE_CHECKED ─► ROUTED
                                                                                        │
                                       ┌─────────────── auto_triage ───────────────────┤
                                       ▼                                                │ human_review
                                RESPONSE_GENERATED                         (internal note, stage skipped)
                                                 │
RUN LEVEL         RESULTS_SAVED ─► EVALUATION_COMPUTED ─► VALIDATION_COMPLETED
```

- Run-level stages happen once per run.
- Per-ticket stages are tracked for each ticket. `RESPONSE_GENERATED` is marked **skipped** for human-review tickets, as the spec asks.
- The final stage runs the same checks as `validate.py` inside the pipeline, so a run ends only after its own outputs pass.

---

## 4. Step-by-step approach

### Step 1: Input loading (`INPUTS_LOADED`)
- Read `tickets.json` and `label_schema.json` from the paths given in the CLI flags.
- Check the structure. `categories` and `urgency_levels` must be non-empty lists of unique strings. Each ticket must have `ticket_id` and `customer_message`. The `expected_*` fields are optional, and evaluation skips tickets that lack them.
- Duplicate or empty ticket IDs fail fast with a clear message. A bad input file is the only error allowed to stop the run.

### Step 2: Deterministic preprocessing (`TEXT_PREPROCESSED`)
- `unicodedata.normalize("NFKC")`, then strip control characters.
- Collapse runs of whitespace and newlines into single spaces, and trim the ends.
- Shorten repeated punctuation: `!!!!` becomes `!` and `????` becomes `?`. `...` is kept.
- Casing is kept, because the LLM uses it as a signal. Lower-case is used only for any hashing or comparison.
- Stats: `char_count` and `word_count`, taken from the cleaned text.
- Output: `outputs/preprocessed_tickets.json` with `ticket_id, original_text, cleaned_text, char_count, word_count`.

### Step 3: Structured classification (`MODEL_PROMPTED`, then `STRUCTURED_OUTPUT_PARSED`)
**Prompt** (built in `prompts.py` from the schema, never hardcoded):
- System message: the role, the allowed `categories` and `urgency_levels` listed exactly, a short guide to what each urgency level means, and the instruction to return only one JSON object with these keys and no markdown.
- User message: the cleaned ticket text, delimited as data so the ticket cannot change the instructions (basic prompt-injection hygiene).
- Settings: `temperature=0`, with Gemini JSON mode and a response schema (see §5).

**Validation** (`schemas.py`, pydantic):
- The `ClassificationOutput` model is built at runtime from the schema. `category` and `urgency` must be in the allowed sets, compared case-insensitively and then stored in canonical form. `confidence` is a float in [0, 1]. `reasoning_summary` is a non-empty string, cut to a maximum length. `needs_human_review` is a bool.
- An unknown label is **rejected** and never coerced to `other`. It counts as a validation failure.

**Recovery path** (`parsing.py`), the "should attempt" item:
1. `json.loads` on the raw text.
2. If that fails: strip ```` ``` ```` fences and pull out the **first balanced `{...}` object** by brace matching.
3. If parsing or validation still fails, **retry once** with a stricter prompt that quotes the error, for example "category 'payments' is not allowed; choose from [...]".
4. If it still fails, mark the result `status="failed"` with `error_reason`. The ticket goes to human review and the pipeline carries on.

Every attempt is recorded: the raw text, which recovery step worked, and the errors.

**Outputs:**
- `outputs/raw/classification/<ticket_id>.json`: the raw model text for each attempt.
- `outputs/classification_predictions.json`: the parsed result, or the failure, for each ticket.

### Step 4: Deterministic routing (`CONFIDENCE_CHECKED`, then `ROUTED`)
`routing.py` is one pure function, `route(parse_result, threshold=0.65) -> RoutingDecision`:

| Condition | Route | `routing_reason` |
|---|---|---|
| Parse or validation failed | `human_review` | `"invalid_model_output: <error>"` |
| `confidence < 0.65` | `human_review` | `"low_confidence: 0.52 < 0.65"` |
| `confidence >= 0.65` | `auto_triage` | `"confidence 0.91 >= 0.65"` (notes `model_flagged_review=true` if the model asked for review) |

- The threshold comes from `config.json` or the `--threshold` flag, and defaults to 0.65.
- The model's `needs_human_review` value is recorded but **does not decide** the route. The deterministic rule is the source of truth, as the spec asks.
- Output: `outputs/routing_decisions.json` with `ticket_id, route, confidence, routing_reason`. Failed tickets get `confidence: 0.0`.

### Step 5: Reply generation (`RESPONSE_GENERATED`)
**`auto_triage`: second LLM call**
- The prompt gets the cleaned ticket plus the predicted category and urgency. The rules are 2–4 sentences, acknowledge the issue, no invented account facts such as amounts, dates or statuses, no promises beyond what the ticket supports, and a tone that matches the urgency.
- Checks in code after generation:
  - The sentence count, using a simple regex splitter, must be 2–4.
  - Banned patterns are not allowed: invented specifics such as currency amounts or exact dates absent from the ticket, and over-promises such as "we have refunded" or "guaranteed".
- If a check fails, retry once. If it still fails, use a **safe template reply** per category, so every auto-triaged ticket always ends up with a reply.

**`human_review`: no customer reply**
- `customer_reply = null`.
- The `internal_note` is built **deterministically in code**, with no LLM call. It holds the routing reason, the model's tentative labels and `reasoning_summary` if any, and the parse errors if any. This is cheap and needs no further validation.

**Output:** `outputs/triage_results.json` with `ticket_id, predicted_category, predicted_urgency, confidence, route, customer_reply, internal_note`.

### Step 6: LLM call logging
`llm_client.py` wraps every call, so logging cannot be skipped. Each call adds one line to `outputs/llm_calls.jsonl`:

```json
{"stage": "classification", "ticket_id": "T1", "timestamp": "2026-11-28T10:15:02Z",
 "provider": "gemini", "model": "gemini-3.8-flash", "prompt_hash": "sha256:…", "attempt": 1,
 "output_artifact": "outputs/raw/classification/T1.json", "latency_ms": 412, "status": "ok"}
```
- `prompt_hash` is the SHA-256 of `system + user` prompt text, so prompt changes are traceable.
- Retries are logged as separate lines with `attempt: 2`.

### Step 7: Save results (`RESULTS_SAVED`)
- All JSON is written atomically (write to a temp file, then `os.replace`) with `indent=2, ensure_ascii=False`.
- The `outputs/` directory is cleared at the start of each run, so no stale artifacts survive.

### Step 8: Evaluation (`EVALUATION_COMPUTED`)
`evaluation.py`, made of pure functions:
- **Category accuracy** and **urgency accuracy** over all labelled tickets. A failed parse counts as wrong, so failures are not hidden.
- Extra breakdowns: accuracy on the auto-triaged subset only, and **joint accuracy** (both labels right).
- Counts: `human_review_count`, `auto_triage_count`, `parse_failures`, `validation_failures`, `retries_used`.
- `outputs/prediction_comparison.json` holds, for each ticket, the expected and predicted labels, `category_match`, `urgency_match`, route and confidence.
- `outputs/evaluation_report.json` holds the metrics above plus the run metadata: model, threshold, timestamp and ticket count.
- **Stretch:** `outputs/confusion_summary.json` holds the category confusion matrix as a dict of dicts, plus the most confused pairs sorted by count, for example `{"expected": "billing", "predicted": "technical_issue", "count": 2}`.

### Step 9: Validation (`VALIDATION_COMPLETED`)
`python validate.py [--outputs outputs/]` (or `make validate`) checks:
1. Every required artifact exists.
2. Every `.json` file parses, and every line of `llm_calls.jsonl` parses and has the required keys.
3. Every input ticket ID appears exactly once in `routing_decisions.json` and `triage_results.json`.
4. Every `auto_triage` ticket has a non-empty `customer_reply` and a null `internal_note`.
5. Every `human_review` ticket has a non-empty `internal_note` and a null `customer_reply`.
6. Every predicted label is in `label_schema.json`. Failed tickets may be null.
7. Routes agree with the threshold rule (`confidence < 0.65` means `human_review`).
8. Metrics can be **recomputed** from `prediction_comparison.json` and match `evaluation_report.json`.

It prints a pass/fail line for each check and exits non-zero on any failure.

---

## 5. LLM provider strategy

- `LLMClient` is a small interface with `complete(system, user, json_mode) -> str`.
- **Real provider: Google Gemini (Google AI Studio free tier)** through the official `google-genai` SDK.
  - API key read from the `GEMINI_API_KEY` env var, loaded from a gitignored `.env` via `python-dotenv`. A `.env.example` is committed so others know which variable to set. The key never goes into the repo.
  - Model name set in `config.json`, defaulting to `gemini-3.1-flash-lite`. `gemini-2.5-flash` is closed to new keys, and `gemini-3.8-flash` allows only 20 free requests per day, too few for repeated runs. Each model has its own quota, so switching with `--model` is the escape hatch. `thinking_budget=0` keeps calls fast.
  - A **daily-quota** 429 is not retried. A circuit breaker skips the remaining calls in that run, and those tickets go to `human_review` with the reason, so the run finishes in seconds instead of waiting out a 12-hour quota.
  - **Native structured output:** `response_mime_type="application/json"` plus a `response_schema` whose `category` and `urgency` are **enums built from `label_schema.json`**. Gemini is constrained to valid labels at generation time. Pydantic validation in code still runs as the second, authoritative check.
  - `temperature=0` for both calls.
  - **Free-tier rate limits** (requests per minute and per day): a simple client-side throttle (minimum interval between calls, from `config.json`) plus exponential backoff on `429` / `RESOURCE_EXHAUSTED`. A small ticket set (about 6–20) uses about 2 calls per ticket, well within the daily quota.
  - Safety-filter blocks or empty responses are treated as invalid output, so the ticket goes to `human_review` with the block reason.
- **Mock provider** (`--provider mock`): deterministic and offline. It uses simple keyword scoring over the schema labels and fixed confidences. It can also be told to return malformed output for chosen tickets, so the recovery path is **visible in the artifacts** even without a real model. The tests use it too.
- Network errors and timeouts get a bounded retry with backoff. A failure after that is treated like an invalid output, so the ticket goes to `human_review` and the pipeline does not crash.

---

## 6. CLI

```bash
python main.py --tickets tickets.json --schema label_schema.json \
               [--out outputs/] [--provider gemini|mock] [--model NAME] \
               [--threshold 0.65] [--config config.json]
```
Precedence: CLI flags, then `config.json`, then built-in defaults.

---

## 7. Tests (`pytest`)

| Test file | Covers |
|---|---|
| `test_preprocess.py` | whitespace collapse, punctuation shortening, counts, idempotence |
| `test_parsing.py` | clean JSON, fenced JSON, JSON in noisy text, invalid label rejected, confidence out of range rejected |
| `test_stages_and_replies.py` | stage order enforced, reply rule checks, fallback reply always valid |
| `test_routing.py` | 0.64 → human, 0.65 → auto (boundary), failed parse → human, model flag ignored for the route |
| `test_evaluation.py` | accuracy with known inputs, failures counted as wrong, confusion pair counts |
| `test_pipeline_mock.py` | end-to-end run with the mock provider into a temp dir, then `validate` passes |

---

## 8. Artifacts produced

| File | Produced by |
|---|---|
| `preprocessed_tickets.json` | Step 2 |
| `raw/classification/*.json`, `classification_predictions.json` | Step 3 |
| `routing_decisions.json` | Step 4 |
| `raw/reply/*.json`, `triage_results.json` | Step 5 |
| `llm_calls.jsonl` | Step 6 (all calls) |
| `prediction_comparison.json`, `evaluation_report.json`, `confusion_summary.json` | Step 8 |
| `run_manifest.json` | Stage tracker (stage history, config, timings) |

`tickets.json` and `label_schema.json` stay at the repo root as inputs.

---

## 9. Build order

1. `stages.py`, `io_utils.py`, `preprocess.py`, and their tests
2. `schemas.py`, `parsing.py`, and their tests (the recovery path)
3. `routing.py` and its tests
4. `llm_client.py` with the **mock provider first**, then the real provider
5. `prompts.py`, the classification loop, `replies.py`
6. `evaluation.py` with the confusion summary, and its tests
7. `main.py` CLI and `validate.py`
8. End-to-end run with the mock provider, then the real provider, and a README with run instructions

---

## 10. Known trade-offs

- **LLM confidence is self-reported** and not calibrated. The 0.65 threshold is a policy choice, not a probability guarantee. A natural next step is calibrating it against labelled data.
- **Sentence counting with a regex** is approximate, which is acceptable for a short-reply check.
- **Internal notes come from a template, not an LLM.** They are less fluent, but deterministic and free.
- With `temperature=0`, hosted models are *nearly* but not fully deterministic. `llm_calls.jsonl` and the raw outputs make every run auditable.
