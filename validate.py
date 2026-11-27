"""
- Validation command: python validate.py [--out outputs] [--tickets ...] [--schema ...] [--threshold ...]
- Checks artifacts from the last run; inputs/threshold default to what run_manifest.json recorded.
- Exit code 0 = all checks passed, 1 = at least one failed.
"""
import argparse
import sys

from triage.validation import run_validation


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validate triage pipeline artifacts")
    p.add_argument("--out", default="outputs", help="artifact directory (default: outputs)")
    p.add_argument("--tickets", default=None)
    p.add_argument("--schema", default=None)
    p.add_argument("--threshold", type=float, default=None)
    args = p.parse_args(argv)

    passed, checks = run_validation(args.out, args.tickets, args.schema, args.threshold)
    for c in checks:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']}" + (f" - {c['detail']}" if c["detail"] != "ok" else ""))
    print(f"\n{sum(c['passed'] for c in checks)}/{len(checks)} checks passed -> {'VALID' if passed else 'INVALID'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
