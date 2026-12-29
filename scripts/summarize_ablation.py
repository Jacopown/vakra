#!/usr/bin/env python3
"""Summarize VAKRA evaluator results.json files into an ablation comparison table.

Usage:
    python scripts/summarize_ablation.py \\
        baseline=output/eval_baseline.json \\
        +output_raw=output/eval_raw.json \\
        +output_clean=output/eval_clean.json \\
        --csv output/ablation_table.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_avg_tools(pred_dir: str | None, domains: set[str]) -> float | None:
    """Compute average shortlisted tools per query from {domain}_tools.json logs."""
    if not pred_dir:
        return None
    root = Path(pred_dir)
    if not root.is_dir():
        return None

    counts: list[int] = []
    for domain in sorted(domains):
        log_file = root / f"{domain}_tools.json"
        if not log_file.is_file():
            continue
        rows = json.loads(log_file.read_text(encoding="utf-8"))
        for row in rows:
            shortlisted = row.get("shortlisted_tools")
            if isinstance(shortlisted, list):
                counts.append(len(shortlisted))
    return (sum(counts) / len(counts)) if counts else None


def summarize_results_file(label: str, path: Path) -> dict[str, Any]:
    """Extract all ablation metrics from one evaluator results.json file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    domains_map = data.get("domains", {})

    turn_metas: list[dict[str, Any]] = []
    for domain_data in domains_map.values():
        for dialogue in domain_data.get("dialogues", []):
            for turn in dialogue.get("details", {}).get("per_turn", []):
                meta = turn.get("metadata")
                if isinstance(meta, dict):
                    turn_metas.append(meta)

    n_samples = int(summary.get("n_samples", len(turn_metas)))
    em_hits = sum(1 for m in turn_metas if m.get("exactmatch_score") == 1.0)
    grounded_scores = [m["groundedness_score"] for m in turn_metas if m.get("groundedness_score") is not None]
    extra_steps = [m["extra_steps"] for m in turn_metas if m.get("extra_steps") is not None]

    return {
        "run": label,
        "n_samples": n_samples,
        "accuracy": float(summary.get("mean_dialogue_score", 0.0)),
        "exact_match": (em_hits / n_samples) if n_samples else 0.0,
        "groundedness": (sum(grounded_scores) / len(grounded_scores)) if grounded_scores else None,
        "pass_at_k": float(summary.get("pass_at_k", 0.0)),
        "pass_power_k": float(summary.get("pass_power_k", 0.0)),
        "avg_extra_steps": (sum(extra_steps) / len(extra_steps)) if extra_steps else None,
        "avg_tools": _load_avg_tools(data.get("prediction_dir"), set(domains_map)),
    }


def _pct(val: float | None) -> str:
    return "-" if val is None else f"{val * 100:.1f}%"


def _num(val: float | None, decimals: int = 2) -> str:
    return "-" if val is None else f"{val:.{decimals}f}"


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Format summarized runs as a Markdown table with delta vs the first run."""
    headers = ["Run", "N", "Accuracy", "Delta Acc", "ExactMatch", "Grounded", "Pass@K", "Pass^K", "ExtraSteps", "AvgTools"]
    base_acc = rows[0]["accuracy"] if rows else 0.0

    table_rows = [headers, ["---"] * len(headers)]
    for i, r in enumerate(rows):
        delta = "-" if i == 0 else f"{(r['accuracy'] - base_acc) * 100:+.1f}pp"
        table_rows.append([
            r["run"],
            str(r["n_samples"]),
            _pct(r["accuracy"]),
            delta,
            _pct(r["exact_match"]),
            _pct(r["groundedness"]),
            _pct(r["pass_at_k"]),
            _pct(r["pass_power_k"]),
            _num(r["avg_extra_steps"], 2),
            _num(r["avg_tools"], 1),
        ])

    widths = [max(len(row[c]) for row in table_rows) for c in range(len(headers))]
    lines = []
    for idx, row in enumerate(table_rows):
        if idx == 1:
            lines.append("| " + " | ".join("-" * w for w in widths) + " |")
        else:
            lines.append("| " + " | ".join(cell.ljust(w) for cell, w in zip(row, widths)) + " |")
    return "\n".join(lines)


def write_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Save summarized ablation rows to a CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["run", "n_samples", "accuracy", "exact_match", "groundedness", "pass_at_k", "pass_power_k", "avg_extra_steps", "avg_tools"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_run_spec(spec: str) -> tuple[str, Path]:
    """Parse 'label=path/to/results.json' or plain 'path/to/results.json'."""
    if "=" in spec:
        label, raw_path = spec.split("=", 1)
        return label.strip(), Path(raw_path.strip())
    path = Path(spec.strip())
    return path.stem, path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize evaluator results.json files into an ablation table.")
    parser.add_argument("runs", nargs="+", help="Run specs as 'label=path/to/results.json' or 'path/to/results.json'")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path")
    args = parser.parse_args()

    rows = [summarize_results_file(label, path) for label, path in (parse_run_spec(s) for s in args.runs)]
    print(format_markdown_table(rows))
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\nSaved CSV to: {args.csv}")


if __name__ == "__main__":
    main()
