#!/usr/bin/env python3
"""Draw a random list of dev questions that were not used to design the modules.

The questions come from the ``dev`` domains without the ``dev_ablation`` ones. The
``holdout`` domains are never read. The same seed always gives the same list.

Usage:
    python scripts/sample_questions.py --size 200 --seed 42 \\
        --output configs/verification_questions.json

The list is used with ``benchmark_runner.py --questions <file>``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def sample_questions(splits: dict[str, Any], input_dir: Path, size: int, seed: int) -> dict[str, list[str]]:
    """Return the drawn question ids, grouped by domain."""
    domains = sorted(set(splits["dev"]) - set(splits["dev_ablation"]) - set(splits["holdout"]))
    pool = [
        (domain, item["uuid"])
        for domain in domains
        for item in json.loads((input_dir / f"{domain}.json").read_text(encoding="utf-8"))
    ]
    drawn: dict[str, list[str]] = {}
    for domain, uuid in sorted(random.Random(seed).sample(pool, size)):
        drawn.setdefault(domain, []).append(uuid)
    return drawn


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw a random list of unused dev questions.")
    parser.add_argument("--size", type=int, default=200, help="Number of questions (default: 200)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--splits", type=Path, default=Path("configs/splits.json"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/train/capability_2_dashboard_apis/input"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    questions = sample_questions(splits, args.input_dir, args.size, args.seed)
    content = {
        "description": f"{args.size} random questions from the dev domains outside dev_ablation (seed {args.seed}).",
        "questions": questions,
    }
    args.output.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(f"{args.size} questions from {len(questions)} domains written to {args.output}")


if __name__ == "__main__":
    main()
