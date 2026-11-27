"""
- Orchestrates one full run: load -> preprocess -> per ticket (classify -> parse -> confidence -> route -> reply/note)
  -> save -> evaluate -> validate.
- Stage order is enforced by a run-level StageTracker plus one StageTracker per ticket.
- Model/provider problems never raise: they become human_review with a reason. Only bad inputs/config stop a run.
- Previously generated artifacts are deleted at the start, so every output comes from this run.
"""
import shutil
from pathlib import Path

from .evaluation import build_comparison, compute_metrics, confusion_summary
from .io_utils import load_schema, load_tickets, write_json
from .llm_client import LoggedLLM, build_client
from .parsing import ParseOutcome, parse_classification
from .preprocess import preprocess_ticket
from .prompts import classification_system_prompt, classification_user_prompt, strict_retry_user_prompt
from .replies import build_internal_note, generate_reply
from .routing import AUTO_TRIAGE, check_confidence, route
from .schemas import classification_json_schema
from .stages import RUN_STAGES, TICKET_STAGES, Stage, StageTracker, now_iso
from .validation import REQUIRED_ARTIFACTS, run_validation

GENERATED = REQUIRED_ARTIFACTS + ["run_manifest.json"]


def clean_outputs(out_dir: Path) -> None:
    """Delete only files this pipeline generates (safe even if out_dir is the repo root)."""
    for name in GENERATED:
        (out_dir / name).unlink(missing_ok=True)
    shutil.rmtree(out_dir / "raw", ignore_errors=True)


def classify_ticket(llm: LoggedLLM, rec: dict, schema: dict, max_attempts: int) -> tuple[ParseOutcome, list[dict]]:
    """LLM call -> parse/validate; on failure, re-prompt once with a stricter prompt quoting the error."""
    system = classification_system_prompt(schema)
    json_schema = classification_json_schema(schema)
    user = classification_user_prompt(rec["cleaned_text"])
    attempts: list[dict] = []
    outcome = ParseOutcome.failure("llm_error", "model was not called")
    for attempt in range(1, max_attempts + 1):
        raw, error, artifact = llm.call(stage="classification", ticket_id=rec["ticket_id"], attempt=attempt,
                                        system=system, user=user, json_schema=json_schema)
        outcome = ParseOutcome.failure("llm_error", error) if error else parse_classification(raw, schema)
        attempts.append({"attempt": attempt, "prompt": "strict_retry" if attempt > 1 else "standard",
                         "raw_output_artifact": artifact, "ok": outcome.ok, "parse_method": outcome.method,
                         "failure_kind": outcome.failure_kind, "error": outcome.error})
        if outcome.ok or outcome.failure_kind == "llm_error":
            break
        user = strict_retry_user_prompt(rec["cleaned_text"], outcome.error, schema)
    return outcome, attempts


def _recovery_label(outcome: ParseOutcome, attempts: list[dict]) -> str:
    if not outcome.ok:
        return "failed"
    if len(attempts) > 1:
        return "strict_retry"
    return "extracted_json" if outcome.method == "extracted_json" else "none_needed"


def process_ticket(rec: dict, schema: dict, llm: LoggedLLM, settings: dict) -> dict:
    tid = rec["ticket_id"]
    tracker = StageTracker(TICKET_STAGES, f"ticket {tid}")

    # MODEL_PROMPTED + STRUCTURED_OUTPUT_PARSED
    if rec["cleaned_text"]:
        outcome, attempts = classify_ticket(llm, rec, schema, settings["classification_max_attempts"])
        tracker.advance(Stage.MODEL_PROMPTED, detail=f"{len(attempts)} classification call(s)")
    else:
        outcome, attempts = ParseOutcome.failure("empty_input", "ticket text is empty after preprocessing"), []
        tracker.skip(Stage.MODEL_PROMPTED, "empty ticket text; model not called")
    recovery = _recovery_label(outcome, attempts)
    tracker.advance(Stage.STRUCTURED_OUTPUT_PARSED, status="ok" if outcome.ok else "failed",
                    detail=f"recovery={recovery}" if outcome.ok else outcome.error)

    # CONFIDENCE_CHECKED + ROUTED (deterministic, in code)
    check = check_confidence(outcome, settings["confidence_threshold"])
    tracker.advance(Stage.CONFIDENCE_CHECKED, detail=check.reason)
    decision = route(tid, check)
    tracker.advance(Stage.ROUTED, detail=decision.route)

    # RESPONSE_GENERATED (auto_triage only) or internal note
    if decision.route == AUTO_TRIAGE:
        reply, reply_meta = generate_reply(llm, rec, outcome, schema, settings["reply_max_attempts"])
        note = None
        tracker.advance(Stage.RESPONSE_GENERATED, detail=f"source={reply_meta['source']}")
    else:
        reply, reply_meta = None, {"source": None, "attempts": []}
        note = build_internal_note(decision, outcome)
        tracker.skip(Stage.RESPONSE_GENERATED, "human_review: internal note only, no customer reply")

    pred = outcome.prediction
    return {
        "tracker": tracker,
        "prediction_record": {
            "ticket_id": tid,
            "status": "ok" if outcome.ok else "failed",
            "recovery": recovery,
            "failure_kind": outcome.failure_kind,
            "error": outcome.error,
            "prediction": pred.model_dump() if pred else None,
            "attempts": attempts,
        },
        "routing": decision.to_dict(),
        "result": {
            "ticket_id": tid,
            "predicted_category": pred.category if pred else None,
            "predicted_urgency": pred.urgency if pred else None,
            "confidence": decision.confidence,
            "route": decision.route,
            "customer_reply": reply,
            "internal_note": note,
            "reply_source": reply_meta["source"],
            "failure_kind": outcome.failure_kind,
        },
    }


def run_pipeline(tickets_path: str, schema_path: str, out_dir: str, settings: dict, client=None, log=print) -> dict:
    out = Path(out_dir)
    run = StageTracker(RUN_STAGES, "run")
    run.advance(Stage.INIT)
    manifest = {"started_at": now_iso(), "status": "running",
                "inputs": {"tickets": str(tickets_path), "schema": str(schema_path)}, "output_dir": str(out),
                "settings": {k: v for k, v in settings.items() if k != "mock_fault_injection" or settings["provider"] == "mock"}}

    # INPUTS_LOADED
    schema = load_schema(schema_path)
    tickets = load_tickets(tickets_path)
    out.mkdir(parents=True, exist_ok=True)
    clean_outputs(out)
    run.advance(Stage.INPUTS_LOADED, detail=f"{len(tickets)} tickets, {len(schema['categories'])} categories")

    # TEXT_PREPROCESSED
    preprocessed = [preprocess_ticket(t) for t in tickets]
    write_json(out / "preprocessed_tickets.json", preprocessed)
    run.advance(Stage.TEXT_PREPROCESSED)

    client = client or build_client(settings, schema)
    manifest["provider"], manifest["model"] = client.provider, client.model
    llm = LoggedLLM(client, out)
    log(f"Running {len(tickets)} tickets with {client.provider}/{client.model} -> {out}/")

    processed = []
    for rec in preprocessed:
        p = process_ticket(rec, schema, llm, settings)
        r = p["result"]
        log(f"  [{r['ticket_id']}] {r['predicted_category']}/{r['predicted_urgency']} conf={r['confidence']} "
            f"-> {r['route']}" + (f" (reply: {r['reply_source']})" if r["reply_source"] else "")
            + (f" [{p['prediction_record']['recovery']}]" if p["prediction_record"]["recovery"] not in ("none_needed",) else ""))
        processed.append(p)

    # RESULTS_SAVED
    unfinished = [p["result"]["ticket_id"] for p in processed if not p["tracker"].finished]
    if unfinished:
        raise RuntimeError(f"tickets did not finish all stages: {unfinished}")
    write_json(out / "classification_predictions.json", [p["prediction_record"] for p in processed])
    write_json(out / "routing_decisions.json", [p["routing"] for p in processed])
    write_json(out / "triage_results.json", [p["result"] for p in processed])
    run.advance(Stage.RESULTS_SAVED)

    # EVALUATION_COMPUTED
    comparison = build_comparison(tickets, {p["result"]["ticket_id"]: p["result"] for p in processed})
    metrics = compute_metrics(comparison)
    write_json(out / "prediction_comparison.json", comparison)
    write_json(out / "evaluation_report.json", {
        "metrics": metrics,
        "run": {"provider": client.provider, "model": client.model,
                "confidence_threshold": settings["confidence_threshold"], "generated_at": now_iso()},
        "notes": "Failed predictions count as incorrect. Accuracy is over tickets with expected labels.",
    })
    write_json(out / "confusion_summary.json", confusion_summary(comparison, schema["categories"]))
    run.advance(Stage.EVALUATION_COMPUTED)

    # VALIDATION_COMPLETED (manifest written first so validation can read the run's inputs)
    manifest["ticket_stages"] = {p["result"]["ticket_id"]: p["tracker"].history for p in processed}
    write_json(out / "run_manifest.json", manifest)
    passed, checks = run_validation(out, tickets_path, schema_path, settings["confidence_threshold"])
    run.advance(Stage.VALIDATION_COMPLETED, status="passed" if passed else "failed")

    manifest.update(status="completed" if passed else "validation_failed", finished_at=now_iso(),
                    run_stages=run.history, metrics=metrics, validation={"passed": passed, "checks": checks})
    write_json(out / "run_manifest.json", manifest)
    return manifest
