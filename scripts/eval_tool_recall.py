#!/usr/bin/env python3
"""Evaluate baseline ToolShortlister Recall@K across Capability 2 domains.

Connects to the running ``capability_2_dashboard_apis`` MCP container to fetch
each domain's tool catalog, then measures how often all ground-truth tools for
a query appear within the top-K shortlisted tools (without calling an LLM).
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
from pathlib import Path
from typing import Any, Dict

from agents.components.tool_shortlister import ToolShortlister
from benchmark.mcp_client import create_client_and_connect, load_mcp_config


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure ToolShortlister Recall@K on Capability 2 domains."
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=Path("data/train/capability_2_dashboard_apis/output"),
        help="Directory containing ground-truth domain JSON files.",
    )
    parser.add_argument(
        "--mcp-config",
        type=Path,
        default=Path("benchmark/mcp_connection_config.yaml"),
        help="Path to MCP connection config YAML.",
    )
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[5, 10, 20, 30, 50],
        help="Cutoff values K for Recall@K (default: 5 10 20 30 50).",
    )
    parser.add_argument(
        "--domains",
        type=str,
        nargs="*",
        default=None,
        help="Optional list of domain names to evaluate (default: all in --gt-dir).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name for ToolShortlister.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save per-domain and overall results as JSON.",
    )
    return parser.parse_args()


async def evaluate_recall(args: argparse.Namespace) -> Dict[str, Any]:
    ks = sorted(set(args.ks))
    cfg = load_mcp_config(str(args.mcp_config))[2]
    shortlister = ToolShortlister(top_k=max(ks), model_name=args.model_name)

    gt_files = sorted(glob.glob(str(args.gt_dir / "*.json")))
    if args.domains:
        wanted = set(args.domains)
        gt_files = [f for f in gt_files if Path(f).stem in wanted]

    if not gt_files:
        raise SystemExit(f"No ground-truth JSON files found in {args.gt_dir}")

    totals = {k: [0, 0] for k in ks}
    per_domain: Dict[str, Dict[str, Any]] = {}

    print(
        f"Evaluating Recall@{ks} using '{args.model_name}' "
        f"across {len(gt_files)} domain(s)..."
    )

    for gt_path in gt_files:
        domain = Path(gt_path).stem
        items = json.load(open(gt_path, encoding="utf-8"))

        async with create_client_and_connect(cfg, domain) as session:
            tools = [
                {"name": t.name, "description": t.description or ""}
                for t in (await session.list_tools()).tools
            ]

        all_tool_names = {t["name"] for t in tools}
        shortlister.encode_tools(tools)

        # Rank with the largest K strictly smaller than len(tools) so that
        # ToolShortlister always sorts by similarity instead of returning early.
        smaller_ks = [k for k in ks if k < len(tools)]
        rank_k = max(smaller_ks) if smaller_ks else None

        dom_hits = {k: 0 for k in ks}
        dom_total = 0

        for item in items:
            for turn in item.get("output", []):
                gt_tools = {
                    tc["name"]
                    for tc in turn.get("sequence", {}).get("tool_call", [])
                }
                if not gt_tools:
                    continue

                dom_total += 1
                if rank_k is not None:
                    shortlister.top_k = rank_k
                    ranked_names = [
                        t["name"]
                        for t in shortlister.shortlist(turn["query"], tools)
                    ]
                else:
                    ranked_names = []

                for k in ks:
                    if k >= len(tools):
                        hit = gt_tools.issubset(all_tool_names)
                    else:
                        hit = gt_tools.issubset(set(ranked_names[:k]))
                    if hit:
                        dom_hits[k] += 1
                        totals[k][0] += 1
                    totals[k][1] += 1

        if dom_total > 0:
            per_domain[domain] = {
                "samples": dom_total,
                "num_tools": len(tools),
                "recall": {str(k): dom_hits[k] / dom_total for k in ks},
                "hits": {str(k): dom_hits[k] for k in ks},
            }
            summary = " | ".join(
                f"R@{k}={dom_hits[k] / dom_total:.1%}" for k in ks
            )
            print(
                f"{domain:32s} (n={dom_total:3d}, tools={len(tools):3d}) -> {summary}"
            )

    overall = {}
    print("\n=== OVERALL RECALL@K ===")
    for k in ks:
        hits, total = totals[k]
        rate = hits / total if total else 0.0
        overall[str(k)] = {"hits": hits, "total": total, "recall": rate}
        print(f"Recall@{k:2d}: {hits}/{total} = {rate:.2%}")

    report = {
        "model_name": args.model_name,
        "gt_dir": str(args.gt_dir),
        "ks": ks,
        "overall": overall,
        "per_domain": per_domain,
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to: {args.output}")

    return report


def main() -> None:
    args = _parse_args()
    asyncio.run(evaluate_recall(args))


if __name__ == "__main__":
    main()
