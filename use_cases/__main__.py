"""Runnable CLI entrypoint for ``python -m use_cases``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import RUNNERS, run_all_use_cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run practical operational use cases for rl-memory-forager.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON payload.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for GRPO policy calibration.",
    )
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        choices=tuple(RUNNERS.keys()),
        help="Optional single use-case slug to run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_all_use_cases(seed=args.seed, case=args.case)

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=False))
        return 0

    print("=== rl-memory-forager Practical Use Cases ===")
    for item in payload["use_cases"]:
        print(f"\n[{item['slug']}] {item['title']}")
        print(f"  {item['summary']}")
        for key, value in item["metrics"].items():
            print(f"    {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
