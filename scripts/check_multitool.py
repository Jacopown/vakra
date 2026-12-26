#!/usr/bin/env python3
"""Check how many Task 2 train queries require 0, 1, or 2+ tool calls."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Iterator

LARGE_FILE_BYTES = 50 * 1024 * 1024  # 50 MB
CHUNK_BYTES = 4 * 1024 * 1024        # 4 MB
TOOL_CALL_RE = re.compile(r'"tool_call"\s*:\s*')


def iter_tool_calls(path: Path) -> Iterator[list[dict[str, Any]]]:
    """Yield the tool_call list for every turn in a ground-truth domain JSON.

    Uses json.load for normal files and chunked streaming for huge files (>50 MB)
    so giant embedded tool_response arrays are skipped without saturating RAM.
    """
    if path.stat().st_size < LARGE_FILE_BYTES:
        for item in json.loads(path.read_text(encoding="utf-8")):
            for turn in item.get("output", []):
                yield turn.get("sequence", {}).get("tool_call", [])
        return

    decoder = json.JSONDecoder()
    buf = ""
    with path.open("r", encoding="utf-8") as fh:
        while True:
            chunk = fh.read(CHUNK_BYTES)
            buf += chunk
            pos = 0
            match = None
            while (match := TOOL_CALL_RE.search(buf, pos)) is not None:
                try:
                    tc_list, end = decoder.raw_decode(buf, match.end())
                except json.JSONDecodeError:
                    break  # incomplete at chunk boundary: wait for next chunk
                if isinstance(tc_list, list):
                    yield tc_list
                pos = end
            if not chunk:
                break
            keep_from = match.start() if match is not None else max(pos, len(buf) - 32)
            buf = buf[keep_from:]


def check_all_domains(gt_dir: Path, input_dir: Path | None) -> dict[str, Any]:
    """Count 0-tool, 1-tool, and multi-tool turns across all domain files."""
    counts: Counter[int] = Counter()
    per_domain: dict[str, dict[str, Any]] = {}
    mismatches: list[str] = []

    for gt_file in sorted(gt_dir.glob("*.json")):
        domain = gt_file.stem
        dom_counts: Counter[int] = Counter()
        for tc_list in iter_tool_calls(gt_file):
            n = len(tc_list)
            counts[n] += 1
            dom_counts[n] += 1

        total = sum(dom_counts.values())
        if input_dir and (input_dir / gt_file.name).exists():
            expected = len(json.loads((input_dir / gt_file.name).read_text(encoding="utf-8")))
            if total != expected:
                mismatches.append(f"{domain}: output={total} vs input={expected}")

        per_domain[domain] = {
            "queries": total,
            "single_tool": dom_counts[1],
            "multi_tool": sum(v for k, v in dom_counts.items() if k > 1),
            "zero_tool": dom_counts[0],
            "size_mb": round(gt_file.stat().st_size / (1024 * 1024), 2),
        }

    return {
        "num_domains": len(per_domain),
        "total_queries": sum(counts.values()),
        "tool_call_distribution": {str(k): v for k, v in sorted(counts.items())},
        "multi_tool_count": sum(v for k, v in counts.items() if k > 1),
        "zero_tool_count": counts[0],
        "mismatches": mismatches,
        "per_domain": per_domain,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check single-tool vs multi-tool queries in Task 2.")
    parser.add_argument("--gt-dir", type=Path, default=Path("data/train/capability_2_dashboard_apis/output"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/train/capability_2_dashboard_apis/input"))
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON report.")
    args = parser.parse_args()

    input_dir = args.input_dir if args.input_dir.exists() else None
    report = check_all_domains(args.gt_dir, input_dir)

    print(f"Domains: {report['num_domains']} | Total queries: {report['total_queries']}")
    print(f"Tool calls/query: {report['tool_call_distribution']}")
    print(f"Multi-tool: {report['multi_tool_count']} | Zero-tool: {report['zero_tool_count']}")
    print("Cross-check vs input/*.json:", "OK" if not report["mismatches"] else report["mismatches"])

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to: {args.output}")


if __name__ == "__main__":
    main()
