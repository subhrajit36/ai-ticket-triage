"""
- Artifact checks used by both `validate.py` and the pipeline's VALIDATION_COMPLETED stage.
- Inputs/threshold default to what run_manifest.json recorded; can be overridden.
- Each check is isolated: one failing (or crashing) check never hides the others.
"""
import json
from pathlib import Path

from .evaluation import compute_metrics
from .io_utils import load_schema, load_tickets
from .replies import split_sentences
from .routing import AUTO_TRIAGE, DEFAULT_THRESHOLD, HUMAN_REVIEW

REQUIRED_ARTIFACTS = [
    "preprocessed_tickets.json",
    "classification_predictions.json",
    "routing_decisions.json",
    "triage_results.json",
    "prediction_comparison.json",
    "evaluation_report.json",
    "confusion_summary.json",
    "llm_calls.jsonl",
]
LOG_KEYS = {"stage", "ticket_id", "timestamp", "provider", "model", "prompt_hash", "output_artifact"}
ROUTING_KEYS = {"ticket_id", "route", "confidence", "routing_reason"}
RESULT_KEYS = {"ticket_id", "predicted_category", "predicted_urgency", "confidence", "route", "customer_reply", "internal_note"}
PREPROCESSED_KEYS = {"ticket_id", "original_text", "cleaned_text", "char_count", "word_count"}


class CheckFailed(Exception):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)


def _by_id(records: list[dict], name: str) -> dict:
    ids = [r.get("ticket_id") for r in records]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    _require(not dupes, f"{name}: duplicate ticket_ids {dupes}")
    return {r["ticket_id"]: r for r in records}


def run_validation(out_dir: str | Path, tickets_path=None, schema_path=None, threshold=None) -> tuple[bool, list[dict]]:
    out = Path(out_dir)
    manifest = {}
    if (out / "run_manifest.json").is_file():
        try:
            manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    tickets_path = tickets_path or manifest.get("inputs", {}).get("tickets", "tickets.json")
    schema_path = schema_path or manifest.get("inputs", {}).get("schema", "label_schema.json")
    threshold = threshold if threshold is not None else manifest.get("settings", {}).get("confidence_threshold", DEFAULT_THRESHOLD)

    ctx: dict = {}
    checks: list[dict] = []

    def check(name):
        def deco(fn):
            try:
                detail = fn() or "ok"
                checks.append({"check": name, "passed": True, "detail": detail})
            except Exception as e:  # noqa: BLE001 - report every failure, never crash validation
                checks.append({"check": name, "passed": False, "detail": f"{type(e).__name__}: {e}" if not isinstance(e, CheckFailed) else str(e)})
            return fn
        return deco

    @check("input files load (tickets + label schema)")
    def _():
        ctx["tickets"] = load_tickets(tickets_path)
        ctx["schema"] = load_schema(schema_path)
        ctx["ids"] = [t["ticket_id"] for t in ctx["tickets"]]
        return f"{len(ctx['ids'])} tickets from {tickets_path}"

    @check("required artifacts exist")
    def _():
        missing = [a for a in REQUIRED_ARTIFACTS if not (out / a).is_file()]
        _require(not missing, f"missing: {missing}")

    @check("JSON / JSONL artifacts are valid")
    def _():
        for a in REQUIRED_ARTIFACTS:
            p = out / a
            if a.endswith(".jsonl"):
                lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                ctx["log"] = []
                for i, ln in enumerate(lines, 1):
                    try:
                        ctx["log"].append(json.loads(ln))
                    except json.JSONDecodeError as e:
                        raise CheckFailed(f"{a} line {i}: {e}")
            else:
                try:
                    ctx[a] = json.loads(p.read_text(encoding="utf-8"))
                except json.JSONDecodeError as e:
                    raise CheckFailed(f"{a}: {e}")

    @check("preprocessed records complete")
    def _():
        recs = _by_id(ctx["preprocessed_tickets.json"], "preprocessed_tickets")
        _require(set(recs) == set(ctx["ids"]), "ticket ids do not match input")
        for r in recs.values():
            _require(PREPROCESSED_KEYS <= set(r), f"{r.get('ticket_id')}: missing keys {PREPROCESSED_KEYS - set(r)}")
            _require(r["char_count"] == len(r["cleaned_text"]), f"{r['ticket_id']}: char_count mismatch")

    @check("every ticket has exactly one routing decision")
    def _():
        recs = _by_id(ctx["routing_decisions.json"], "routing_decisions")
        _require(set(recs) == set(ctx["ids"]), f"missing: {sorted(set(ctx['ids']) - set(recs))}, extra: {sorted(set(recs) - set(ctx['ids']))}")
        for r in recs.values():
            _require(ROUTING_KEYS <= set(r), f"{r['ticket_id']}: missing keys {ROUTING_KEYS - set(r)}")
            _require(r["route"] in (AUTO_TRIAGE, HUMAN_REVIEW), f"{r['ticket_id']}: bad route '{r['route']}'")
        ctx["routes"] = recs

    @check(f"routes follow the deterministic threshold rule (< {threshold} -> human_review)")
    def _():
        for r in ctx["routes"].values():
            if r["confidence"] < threshold:
                _require(r["route"] == HUMAN_REVIEW, f"{r['ticket_id']}: confidence {r['confidence']} but auto_triage")

    @check("triage results: auto_triage has a reply, human_review has an internal note")
    def _():
        recs = _by_id(ctx["triage_results.json"], "triage_results")
        _require(set(recs) == set(ctx["ids"]), "ticket ids do not match input")
        for r in recs.values():
            tid = r["ticket_id"]
            _require(RESULT_KEYS <= set(r), f"{tid}: missing keys {RESULT_KEYS - set(r)}")
            _require(r["route"] == ctx["routes"][tid]["route"], f"{tid}: route differs from routing_decisions")
            if r["route"] == AUTO_TRIAGE:
                _require(isinstance(r["customer_reply"], str) and r["customer_reply"].strip(), f"{tid}: auto_triage without customer_reply")
                _require(r["internal_note"] is None, f"{tid}: auto_triage should not have an internal_note")
                n = len(split_sentences(r["customer_reply"]))
                _require(2 <= n <= 4, f"{tid}: reply has {n} sentences (must be 2-4)")
            else:
                _require(isinstance(r["internal_note"], str) and r["internal_note"].strip(), f"{tid}: human_review without internal_note")
                _require(r["customer_reply"] is None, f"{tid}: human_review must not have a customer_reply")
        ctx["results"] = recs

    @check("predicted labels belong to the label schema")
    def _():
        cats, levels = set(ctx["schema"]["categories"]), set(ctx["schema"]["urgency_levels"])
        for r in ctx["results"].values():
            for key, allowed in (("predicted_category", cats), ("predicted_urgency", levels)):
                v = r[key]
                _require(v is None or v in allowed, f"{r['ticket_id']}: {key} '{v}' not in schema")
                if r["route"] == AUTO_TRIAGE:
                    _require(v is not None, f"{r['ticket_id']}: auto_triage ticket has null {key}")

    @check("LLM call log complete (classification for all, replies only for auto_triage)")
    def _():
        for i, rec in enumerate(ctx["log"], 1):
            _require(LOG_KEYS <= set(rec), f"llm_calls.jsonl line {i}: missing {LOG_KEYS - set(rec)}")
            _require(rec["stage"] in ("classification", "reply_generation"), f"line {i}: bad stage '{rec['stage']}'")
            _require(Path(rec["output_artifact"]).is_file(), f"line {i}: output_artifact not found: {rec['output_artifact']}")
        classified = {r["ticket_id"] for r in ctx["log"] if r["stage"] == "classification"}
        replied = {r["ticket_id"] for r in ctx["log"] if r["stage"] == "reply_generation"}
        empty = {p["ticket_id"] for p in ctx["preprocessed_tickets.json"] if not p["cleaned_text"]}
        _require(set(ctx["ids"]) - empty <= classified, f"no classification call for {sorted(set(ctx['ids']) - empty - classified)}")
        auto = {t for t, r in ctx["routes"].items() if r["route"] == AUTO_TRIAGE}
        _require(replied <= auto, f"reply generated for non-auto tickets {sorted(replied - auto)}")
        return f"{len(ctx['log'])} calls logged"

    @check("evaluation metrics recompute and match evaluation_report.json")
    def _():
        comparison = ctx["prediction_comparison.json"]
        _require({r["ticket_id"] for r in comparison} == set(ctx["ids"]), "comparison does not cover all tickets")
        recomputed = compute_metrics(comparison)
        reported = ctx["evaluation_report.json"].get("metrics", {})
        diff = {k: (reported.get(k), v) for k, v in recomputed.items() if reported.get(k) != v}
        _require(not diff, f"mismatch (reported, recomputed): {diff}")
        return f"category_accuracy={recomputed['category_accuracy']}, urgency_accuracy={recomputed['urgency_accuracy']}"

    return all(c["passed"] for c in checks), checks
