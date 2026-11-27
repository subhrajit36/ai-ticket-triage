"""
- CLI: python main.py --tickets tickets.json --schema label_schema.json [--out outputs] [--provider gemini|mock]
- Exit codes: 0 = run + validation passed, 1 = validation failed, 2 = bad input/config.
"""
import argparse
import sys

from triage.config import load_settings
from triage.io_utils import InputError
from triage.llm_client import ConfigError
from triage.pipeline import run_pipeline


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI-powered support ticket triage pipeline")
    p.add_argument("--tickets", default="tickets.json", help="path to tickets JSON (default: tickets.json)")
    p.add_argument("--schema", default="label_schema.json", help="path to label schema JSON (default: label_schema.json)")
    p.add_argument("--config", default=None, help="optional config JSON (default: config.json if present)")
    p.add_argument("--out", dest="output_dir", default=None, help="output directory (default: outputs)")
    p.add_argument("--provider", choices=["gemini", "mock"], default=None, help="LLM provider (mock = offline, no key)")
    p.add_argument("--model", default=None, help="model name, e.g. gemini-3.8-flash")
    p.add_argument("--threshold", dest="confidence_threshold", type=float, default=None,
                   help="confidence threshold for auto_triage (default: 0.65)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    overrides = {k: v for k, v in vars(args).items() if k not in ("tickets", "schema", "config")}
    try:
        settings = load_settings(args.config, overrides)
        manifest = run_pipeline(args.tickets, args.schema, settings["output_dir"], settings)
    except (InputError, ConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    m = manifest["metrics"]
    print(f"\nCategory accuracy: {m['category_accuracy']}  Urgency accuracy: {m['urgency_accuracy']}")
    print(f"auto_triage: {m['auto_triage_count']}  human_review: {m['human_review_count']}  "
          f"parse/validation failures: {m['parse_or_validation_failures']}  llm errors: {m['llm_errors']}")
    if m["llm_errors"]:
        print(f"  WARNING: {m['llm_errors']} ticket(s) hit provider errors (see llm_calls.jsonl 'error' field); "
              f"they were routed to human_review. Try another --model or --provider mock.")
    for c in manifest["validation"]["checks"]:
        if not c["passed"]:
            print(f"  VALIDATION FAIL: {c['check']}: {c['detail']}")
    print(f"Validation: {'PASSED' if manifest['validation']['passed'] else 'FAILED'}  (artifacts in {settings['output_dir']}/)")
    return 0 if manifest["validation"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
