# AI Ticket Triage Pipeline

Reads support tickets from local JSON. Gemini classifies each ticket into a category and urgency, returning structured JSON. Code then routes low-confidence or invalid cases to human review, drafts replies only for auto-triaged tickets, and saves every artifact. Each run ends by computing evaluation metrics and validating its own outputs.

Design details: [architecture.md](architecture.md).

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your Google AI Studio key in GEMINI_API_KEY
```

## Run

```bash
python main.py --tickets tickets.json --schema label_schema.json   # real model (Gemini)
python main.py --provider mock                                     # offline, no API key needed
python validate.py                                                 # check the artifacts
python -m pytest -q                                                # tests
```

Or use `make run`, `make run-mock`, `make validate` or `make test`.

CLI flags: `--out DIR` (default `outputs`), `--provider gemini|mock`, `--model NAME`, `--threshold 0.65`, `--config config.json`.
Exit codes: `0` means the run and validation passed, `1` means validation failed, `2` means an input or config error.

With the free tier, calls are paced about 6.5 s apart (`min_interval_seconds` in `config.json`), so 6 tickets take about 1.5 minutes.

## Outputs (`outputs/`, regenerated on every run)

| File | Contents |
|---|---|
| `preprocessed_tickets.json` | original text, cleaned text, char and word counts |
| `classification_predictions.json` | parsed prediction or failure for each ticket, the recovery path used, and every attempt |
| `raw/classification/*.json`, `raw/reply_generation/*.json` | exact prompts and raw model output for every call |
| `routing_decisions.json` | route, confidence and reason |
| `triage_results.json` | labels, route, `customer_reply` (auto) or `internal_note` (human) |
| `prediction_comparison.json` | expected vs predicted for each ticket |
| `evaluation_report.json` | accuracies, review counts, failure counts |
| `confusion_summary.json` | category confusion matrix and most-confused pairs |
| `llm_calls.jsonl` | one line per LLM call: stage, timestamp, provider, model, prompt hash, artifact path |
| `run_manifest.json` | settings, stage history for the run and for each ticket, validation results |

## How it works

1. **Load and preprocess.** Inputs are validated, so a bad file fails fast. Text cleaning is deterministic: NFKC, whitespace, repeated punctuation.
2. **Classify.** The prompt lists the allowed labels from `label_schema.json`. Gemini returns JSON constrained by an enum schema, and pydantic validates it again in code, rejecting unknown labels and out-of-range confidence.
3. **Recover.** If plain JSON parsing fails, the first `{...}` object is pulled out of the noisy text. If that still fails, the model is asked once more with a stricter prompt that quotes the error. If the output is still invalid, the ticket goes to human review with the error as the reason.
4. **Route (deterministic).** Invalid output goes to `human_review`. `confidence < 0.65` goes to `human_review`. Anything else goes to `auto_triage`. The model's `needs_human_review` flag is logged but does not decide the route.
5. **Reply.** For `auto_triage` only, a second LLM call writes the draft. Code checks it: 2–4 sentences, no numbers that are not in the ticket, no promises, timelines or guarantees, and no internal labels. If it fails, the model gets one retry, and after that a safe template is used. `human_review` tickets get an internal note built in code and no customer reply.
6. **Evaluate and validate.** Metrics are computed, the confusion summary is built, and all validation checks run before the run reports success.

The mock provider (`--provider mock`) is a keyword-based stand-in, not a real classifier. It exists so tests and keyless demos can run. Its `mock_fault_injection` setting in `config.json` deliberately produces noisy output for T3, an invalid label that gets fixed on retry for T6, and unparsable output for T5, so every recovery path shows up in the artifacts.
