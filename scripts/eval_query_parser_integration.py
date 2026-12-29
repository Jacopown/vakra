#!/usr/bin/env python3
"""Step S6 Pipeline Integration Evaluator for Structured Query Parser (VAKRA Task 2).

Evaluates the 3 pipeline insertion points defined in ``docs/execution_plan_task2.md``
strictly on Dev splits (``dev`` = 32 domains / 1,546 queries, ``dev_ablation`` =
6 domains / 222 queries) — hard-blocking ``holdout`` to prevent data leakage:

1. ``retrieval`` mode:
   - Compares baseline ``ToolShortlister`` (``all-MiniLM-L6-v2``) [``off``]
     against soft ``parsed_query`` scoring in ``pre`` (full catalog before top-K)
     and ``post_top20`` (reranking strictly within baseline top-20).
   - Supports alpha sweeps, sub-signal ablations (``op``, ``count``, ``type``,
     ``lexical``), and ``HybridQueryParser v3`` vs ``RuleBasedQueryParser``.
   - Uses exact MCP-equivalent tool catalogs extracted statically from
     ``environment/m3/rest/server/<domain>.py`` (never peeking at SQL).

2. ``tool_call`` mode:
   - Runs native OpenAI function-calling selection + argument filling over
     top-K shortlisted tools against a local/API OpenAI-compatible LLM
     (e.g., ``llama-server`` with ``Qwen2.5-7B-Instruct``).
   - Compares ``off`` vs ``tool_call`` hint vs ``pre``/``post_top20`` (+ hint)
     on ``Tool Selection Accuracy``, ``Schema Valid Call%``,
     ``Args Exact Match%``, and ``Full Call ExactMatch%``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from agents.custom.query_parser import (
    DEFAULT_PROMPT_VERSION,
    apply_parsed_query_rerank,
    create_query_parser,
    format_parsed_query_for_prompt,
    score_tools_with_parsed_query,
    score_tools_with_parsed_query_detailed,
)
from scripts.eval_query_parser import (
    DEFAULT_GT_INDEX_PATH,
    DEFAULT_SPLITS_PATH,
    build_or_load_dev_gt_index,
    param_value_match_score,
)
from scripts.explore_task2_queries import DEFAULT_SERVER_DIR, parse_server_endpoints


def load_allowed_domains(splits_path: Path, split: str) -> set:
    if split not in {"dev", "dev_ablation"}:
        raise ValueError(f"Forbidden split {split!r}: holdout is strictly off-limits.")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    return set(splits[split])

DEFAULT_CACHE_PATH = PROJECT_ROOT / "output" / "cache_qp_qwen7b_v3.json"
DEFAULT_BASE_SCORES_CACHE = PROJECT_ROOT / "output" / "s6_baseline_minilm_scores_dev.json"

_PY_TO_JSON_TYPE = {
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "str": "string",
}


# ---------------------------------------------------------------------------
# 1. Exact MCP-equivalent offline tool catalog builder (public metadata only!)
# ---------------------------------------------------------------------------

def load_domain_mcp_tools(domain: str, server_dir: Path = DEFAULT_SERVER_DIR) -> List[Dict[str, Any]]:
    """Build MCP-equivalent tool dicts from ``environment/m3/rest/server/<domain>.py``.

    Matches ``FastAPIMCPServer.convert_openapi_to_mcp_tools`` (``name = operation_id``,
    ``description = summary``, ``inputSchema`` with properties + required).
    SQL is deliberately NOT included in the returned tool dicts.
    """
    server_path = server_dir / f"{domain}.py"
    if not server_path.exists():
        raise FileNotFoundError(f"Missing server file for domain {domain!r}: {server_path}")

    endpoints = parse_server_endpoints(server_path)
    tools: List[Dict[str, Any]] = []
    for op_id, ep in endpoints.items():
        properties: Dict[str, Dict[str, Any]] = {}
        required: List[str] = []
        for p_name, p_spec in (ep.get("params") or {}).items():
            py_type = str(p_spec.get("schema_type", "str")).lower()
            json_type = _PY_TO_JSON_TYPE.get(py_type, "string")
            properties[p_name] = {
                "type": json_type,
                "description": str(p_spec.get("description") or ""),
            }
            if p_spec.get("required", True):
                required.append(p_name)

        tools.append(
            {
                "name": op_id,
                "description": str(ep.get("summary") or ""),
                "inputSchema": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            }
        )
    return tools


# ---------------------------------------------------------------------------
# 2. Baseline ToolShortlister cosine score computation + disk cache
# ---------------------------------------------------------------------------

def compute_or_load_baseline_scores(
    records: List[Dict[str, Any]],
    catalogs: Dict[str, List[Dict[str, Any]]],
    *,
    model_name: str = "all-MiniLM-L6-v2",
    cache_path: Path = DEFAULT_BASE_SCORES_CACHE,
    force_recompute: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Compute (or load cached) exact baseline ``ToolShortlister`` cosine scores.

    Returns ``{record_key: {tool_name: cosine_similarity}}`` where ``record_key``
    is ``f"{domain}::{uuid}::{turn_id}"``.
    """
    cached: Dict[str, Dict[str, float]] = {}
    if not force_recompute and cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("model_name") == model_name and isinstance(payload.get("scores"), dict):
                cached = payload["scores"]
        except Exception:
            cached = {}

    missing_by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        rk = f"{rec['domain']}::{rec['uuid']}::{rec['turn_id']}"
        if rk not in cached:
            missing_by_domain[rec["domain"]].append(rec)

    if missing_by_domain:
        import numpy as np
        from agents.components.tool_shortlister import ToolShortlister

        shortlister = ToolShortlister(top_k=128, model_name=model_name)
        for dom in sorted(missing_by_domain):
            tools = catalogs[dom]
            shortlister.encode_tools(tools)
            tool_embs = shortlister._tool_embeddings
            assert tool_embs is not None
            tool_norms = np.linalg.norm(tool_embs, axis=1, keepdims=True)
            tool_embs_normed = tool_embs / np.where(tool_norms == 0, 1, tool_norms)
            tool_names = [t["name"] for t in tools]

            dom_recs = missing_by_domain[dom]
            queries = [r["query"] for r in dom_recs]
            q_embs = shortlister.model.encode(queries, convert_to_numpy=True)
            q_norms = np.linalg.norm(q_embs, axis=1, keepdims=True)
            q_embs_normed = q_embs / np.where(q_norms == 0, 1, q_norms)

            sim_matrix = q_embs_normed @ tool_embs_normed.T  # (Q, T)
            for qi, rec in enumerate(dom_recs):
                rk = f"{rec['domain']}::{rec['uuid']}::{rec['turn_id']}"
                row = sim_matrix[qi]
                cached[rk] = {
                    tool_names[ti]: round(float(row[ti]), 6)
                    for ti in range(len(tool_names))
                }

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"model_name": model_name, "scores": cached}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(cache_path)

    return cached


# ---------------------------------------------------------------------------
# 3. Retrieval & Reranking Metrics (Recall@K, MRR, Mean/Median Rank)
# ---------------------------------------------------------------------------

def precompute_detailed_qp_scores(
    records: List[Dict[str, Any]],
    catalogs: Dict[str, List[Dict[str, Any]]],
    parsed_map: Dict[str, Optional[Dict[str, Any]]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute per-tool ``{op, count, type, lexical}`` sub-scores once per query."""
    detailed_map: Dict[str, Dict[str, Dict[str, float]]] = {}
    for rec in records:
        dom = rec["domain"]
        rk = f"{dom}::{rec['uuid']}::{rec['turn_id']}"
        detailed_map[rk] = score_tools_with_parsed_query_detailed(
            catalogs[dom], parsed_map.get(rk)
        )
    return detailed_map


def _minmax_dict(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-12:
        return {k: 0.5 for k in scores}
    inv = 1.0 / (hi - lo)
    return {k: (v - lo) * inv for k, v in scores.items()}


def evaluate_ranking_config(
    records: List[Dict[str, Any]],
    catalogs: Dict[str, List[Dict[str, Any]]],
    base_scores_map: Dict[str, Dict[str, float]],
    parsed_map: Dict[str, Optional[Dict[str, Any]]],
    *,
    mode: str,
    alpha: float,
    ks: Sequence[int] = (1, 3, 5, 10, 20, 30, 50),
    rerank_pool_k: int = 20,
    op_weight: float = 0.40,
    count_weight: float = 0.30,
    type_weight: float = 0.15,
    lexical_weight: float = 0.15,
    detailed_qp_map: Optional[Dict[str, Dict[str, Dict[str, float]]]] = None,
) -> Dict[str, Any]:
    """Evaluate a single ``(mode, alpha, weights)`` configuration on ``records``."""
    ks_sorted = sorted(set(ks))
    hits = {k: 0 for k in ks_sorted}
    mrr_sum = 0.0
    ranks_found: List[int] = []
    missing_from_catalog = 0
    per_domain_hits: Dict[str, Dict[int, int]] = defaultdict(lambda: {k: 0 for k in ks_sorted})
    per_domain_total: Dict[str, int] = defaultdict(int)
    per_domain_mrr: Dict[str, float] = defaultdict(float)

    total_w = op_weight + count_weight + type_weight + lexical_weight
    alpha_c = max(0.0, min(1.0, float(alpha)))

    n = len(records)
    for rec in records:
        dom = rec["domain"]
        rk = f"{dom}::{rec['uuid']}::{rec['turn_id']}"
        gt_tool = rec["op_id"]
        tools = catalogs[dom]
        base_scores = base_scores_map[rk]
        pq = parsed_map.get(rk)

        if detailed_qp_map is not None:
            tool_names = [t["name"] for t in tools]
            sorted_names = sorted(tool_names, key=lambda nm: base_scores.get(nm, 0.0), reverse=True)
            if mode not in {"pre", "post_top20"} or pq is None or alpha_c <= 0.0:
                ranked_names = sorted_names
            else:
                det = detailed_qp_map[rk]
                if mode == "pre":
                    base_norm = _minmax_dict({nm: base_scores.get(nm, 0.0) for nm in sorted_names})
                    ranked_names = sorted(
                        sorted_names,
                        key=lambda nm: (
                            (1.0 - alpha_c) * base_norm[nm]
                            + alpha_c
                            * (
                                op_weight * det[nm]["op"]
                                + count_weight * det[nm]["count"]
                                + type_weight * det[nm]["type"]
                                + lexical_weight * det[nm]["lexical"]
                            )
                            / total_w
                        ),
                        reverse=True,
                    )
                else:
                    pool_sz = min(len(sorted_names), max(1, rerank_pool_k))
                    head = sorted_names[:pool_sz]
                    tail = sorted_names[pool_sz:]
                    head_norm = _minmax_dict({nm: base_scores.get(nm, 0.0) for nm in head})
                    reranked_head = sorted(
                        head,
                        key=lambda nm: (
                            (1.0 - alpha_c) * head_norm[nm]
                            + alpha_c
                            * (
                                op_weight * det[nm]["op"]
                                + count_weight * det[nm]["count"]
                                + type_weight * det[nm]["type"]
                                + lexical_weight * det[nm]["lexical"]
                            )
                            / total_w
                        ),
                        reverse=True,
                    )
                    ranked_names = reranked_head + tail
        else:
            ranked_tools = apply_parsed_query_rerank(
                tools,
                base_scores,
                pq,
                mode=mode,  # type: ignore[arg-type]
                top_k=len(tools),
                rerank_pool_k=rerank_pool_k,
                alpha=alpha,
                op_weight=op_weight,
                count_weight=count_weight,
                type_weight=type_weight,
                lexical_weight=lexical_weight,
            )
            ranked_names = [t["name"] for t in ranked_tools]
        per_domain_total[dom] += 1

        try:
            rank_1 = ranked_names.index(gt_tool) + 1
        except ValueError:
            rank_1 = None
            missing_from_catalog += 1

        if rank_1 is not None:
            ranks_found.append(rank_1)
            rr = 1.0 / rank_1
            mrr_sum += rr
            per_domain_mrr[dom] += rr
            for k in ks_sorted:
                if rank_1 <= k:
                    hits[k] += 1
                    per_domain_hits[dom][k] += 1

    recall_pct = {
        f"R@{k}": round(100.0 * hits[k] / n, 2) if n else 0.0 for k in ks_sorted
    }
    per_domain_summary = {}
    for dom in sorted(per_domain_total):
        dn = per_domain_total[dom]
        per_domain_summary[dom] = {
            "n": dn,
            "num_tools": len(catalogs[dom]),
            "mrr": round(per_domain_mrr[dom] / dn, 4),
            "recall_pct": {
                f"R@{k}": round(100.0 * per_domain_hits[dom][k] / dn, 2)
                for k in ks_sorted
            },
        }

    return {
        "mode": mode,
        "alpha": alpha,
        "weights": {
            "op": op_weight,
            "count": count_weight,
            "type": type_weight,
            "lexical": lexical_weight,
        },
        "n": n,
        "missing_from_catalog": missing_from_catalog,
        "mrr": round(mrr_sum / n, 4) if n else 0.0,
        "mean_rank_found": round(statistics.mean(ranks_found), 2) if ranks_found else None,
        "median_rank_found": round(statistics.median(ranks_found), 2) if ranks_found else None,
        "recall_pct": recall_pct,
        "hits": {f"R@{k}": hits[k] for k in ks_sorted},
        "per_domain": per_domain_summary,
    }


def run_retrieval_ablation(args: argparse.Namespace) -> Dict[str, Any]:
    allowed = load_allowed_domains(args.splits, args.split)
    dev_index = build_or_load_dev_gt_index(
        splits_path=args.splits, index_path=args.index_path
    )
    records = [r for r in dev_index["records"] if r["domain"] in allowed]
    ablation_domains = load_allowed_domains(args.splits, "dev_ablation")
    unseen_records = [r for r in records if r["domain"] not in ablation_domains]
    ablation_records = [r for r in records if r["domain"] in ablation_domains]

    domains = sorted({r["domain"] for r in records})
    catalogs = {d: load_domain_mcp_tools(d) for d in domains}
    print(
        f"[S6 Retrieval] split={args.split} | domains={len(domains)} | "
        f"queries={len(records)} | total_tools={sum(len(v) for v in catalogs.values())}"
    )

    t0 = time.perf_counter()
    base_scores_map = compute_or_load_baseline_scores(
        records,
        catalogs,
        model_name=args.embedding_model,
        cache_path=args.base_scores_cache,
        force_recompute=args.recompute_embeddings,
    )
    print(f"[S6 Retrieval] Baseline MiniLM scores ready in {time.perf_counter() - t0:.2f}s")

    # Parse all queries using selected backend (Hybrid v3 cached -> ~0.05s!)
    parser_kwargs: Dict[str, Any] = {}
    if args.parser_backend in {"llm", "hybrid"}:
        parser_kwargs["prompt_version"] = args.prompt_version
        parser_kwargs["model"] = args.model
        parser_kwargs["base_url"] = args.base_url
        parser_kwargs["cache_path"] = args.cache_path
    qp = create_query_parser(args.parser_backend, **parser_kwargs)

    parsed_map: Dict[str, Optional[Dict[str, Any]]] = {}
    t1 = time.perf_counter()
    for rec in records:
        rk = f"{rec['domain']}::{rec['uuid']}::{rec['turn_id']}"
        parsed_map[rk] = qp.parse(rec["query"])
    print(
        f"[S6 Retrieval] Parsed {len(records)} queries with backend={args.parser_backend!r} "
        f"in {time.perf_counter() - t1:.2f}s (cache_stats={qp.cache_stats})",
        flush=True,
    )

    t2 = time.perf_counter()
    detailed_qp_map = precompute_detailed_qp_scores(records, catalogs, parsed_map)
    print(
        f"[S6 Retrieval] Precomputed per-tool sub-scores in {time.perf_counter() - t2:.2f}s",
        flush=True,
    )

    ks = (1, 3, 5, 10, 20, 30, 50)
    results: Dict[str, Any] = {
        "split": args.split,
        "parser_backend": args.parser_backend,
        "embedding_model": args.embedding_model,
        "n_total": len(records),
        "n_ablation": len(ablation_records),
        "n_unseen_dev": len(unseen_records),
        "experiments": {},
    }

    # 1. Baseline (off)
    off_res = evaluate_ranking_config(
        records, catalogs, base_scores_map, parsed_map, mode="off", alpha=0.0, ks=ks,
        detailed_qp_map=detailed_qp_map,
    )
    results["experiments"]["off"] = off_res

    # 2. Alpha sweep for pre and post_top20 (default balanced weights)
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    for mode in ("pre", "post_top20"):
        for alpha in alphas:
            key = f"{mode}_a{int(round(alpha * 100)):02d}"
            results["experiments"][key] = evaluate_ranking_config(
                records, catalogs, base_scores_map, parsed_map, mode=mode, alpha=alpha, ks=ks,
                detailed_qp_map=detailed_qp_map,
            )

    # 3. Sub-signal ablation (at alpha=0.15 for both pre and post_top20)
    sub_configs = {
        "op_only": (1.0, 0.0, 0.0, 0.0),
        "count_only": (0.0, 1.0, 0.0, 0.0),
        "type_only": (0.0, 0.0, 1.0, 0.0),
        "lexical_only": (0.0, 0.0, 0.0, 1.0),
        "op_count": (0.55, 0.45, 0.0, 0.0),
        "op_count_type": (0.45, 0.35, 0.20, 0.0),
        "op_count_lex": (0.45, 0.35, 0.0, 0.20),
    }
    for mode in ("pre", "post_top20"):
        for sub_name, (ow, cw, tw, lw) in sub_configs.items():
            key = f"{mode}_{sub_name}_a15"
            results["experiments"][key] = evaluate_ranking_config(
                records,
                catalogs,
                base_scores_map,
                parsed_map,
                mode=mode,
                alpha=0.15,
                ks=ks,
                op_weight=ow,
                count_weight=cw,
                type_weight=tw,
                lexical_weight=lw,
                detailed_qp_map=detailed_qp_map,
            )

    # Print concise summary table
    print("\n=== S6 RETRIEVAL ABLATION SUMMARY ===", flush=True)
    hdr = f"{'Config':28s} | {'MRR':>6s} | {'R@1':>6s} | {'R@3':>6s} | {'R@5':>6s} | {'R@10':>6s} | {'R@20':>6s} | {'R@30':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for name, res in results["experiments"].items():
        r = res["recall_pct"]
        print(
            f"{name:28s} | {res['mrr']:6.4f} | {r['R@1']:6.2f} | {r['R@3']:6.2f} | "
            f"{r['R@5']:6.2f} | {r['R@10']:6.2f} | {r['R@20']:6.2f} | {r['R@30']:6.2f}"
        )

    # If running on full dev, also report generalization breakdown (dev_ablation vs 26 unseen dev)
    if args.split == "dev" and unseen_records:
        # Pick best pre and best post_top20 on dev_ablation ONLY (anti-overfitting protocol!)
        best_pre_cfg = None
        best_pre_score = -1.0
        best_post_cfg = None
        best_post_score = -1.0
        for name, res in results["experiments"].items():
            if name == "off":
                continue
            w = res["weights"]
            abl_eval = evaluate_ranking_config(
                ablation_records,
                catalogs,
                base_scores_map,
                parsed_map,
                mode=res["mode"],
                alpha=res["alpha"],
                ks=ks,
                op_weight=w["op"],
                count_weight=w["count"],
                type_weight=w["type"],
                lexical_weight=w["lexical"],
                detailed_qp_map=detailed_qp_map,
            )
            if res["mode"] == "pre":
                # Objective for pre: R@20 primary, MRR tie-breaker
                score = abl_eval["recall_pct"]["R@20"] + 10.0 * abl_eval["mrr"]
                if score > best_pre_score:
                    best_pre_score = score
                    best_pre_cfg = (name, res, abl_eval)
            elif res["mode"] == "post_top20":
                # Objective for post_top20: MRR + R@5 (R@20 is fixed by pool)
                score = abl_eval["mrr"] * 100.0 + abl_eval["recall_pct"]["R@5"]
                if score > best_post_score:
                    best_post_score = score
                    best_post_cfg = (name, res, abl_eval)

        gen_report: Dict[str, Any] = {}
        off_abl = evaluate_ranking_config(
            ablation_records, catalogs, base_scores_map, parsed_map, mode="off", alpha=0.0, ks=ks,
            detailed_qp_map=detailed_qp_map,
        )
        off_unseen = evaluate_ranking_config(
            unseen_records, catalogs, base_scores_map, parsed_map, mode="off", alpha=0.0, ks=ks,
            detailed_qp_map=detailed_qp_map,
        )
        gen_report["off"] = {"dev_ablation": off_abl, "unseen_26": off_unseen}

        for label, best in (("best_pre_selected_on_ablation", best_pre_cfg), ("best_post20_selected_on_ablation", best_post_cfg)):
            if best is None:
                continue
            bname, bres, babl = best
            bw = bres["weights"]
            bunseen = evaluate_ranking_config(
                unseen_records,
                catalogs,
                base_scores_map,
                parsed_map,
                mode=bres["mode"],
                alpha=bres["alpha"],
                ks=ks,
                op_weight=bw["op"],
                count_weight=bw["count"],
                type_weight=bw["type"],
                lexical_weight=bw["lexical"],
                detailed_qp_map=detailed_qp_map,
            )
            gen_report[label] = {
                "selected_config": bname,
                "dev_ablation": babl,
                "unseen_26": bunseen,
                "full_dev": bres,
            }

        results["generalization_check"] = gen_report
        print("\n=== GENERALIZATION CHECK (tuned on dev_ablation=222 -> tested on unseen_26=1324) ===")
        for label, block in gen_report.items():
            cfg_tag = block.get("selected_config", "off")
            u = block["unseen_26"]
            a = block["dev_ablation"]
            print(
                f"{label:34s} ({cfg_tag:22s}) | "
                f"ablation: MRR={a['mrr']:.4f} R@5={a['recall_pct']['R@5']:.2f} R@20={a['recall_pct']['R@20']:.2f} | "
                f"unseen_26: MRR={u['mrr']:.4f} R@5={u['recall_pct']['R@5']:.2f} R@20={u['recall_pct']['R@20']:.2f}"
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved retrieval ablation report to: {args.output}")
    return results


# ---------------------------------------------------------------------------
# 4. Tool-Call Ablation (Point 3: off vs tool_call hint vs pre/post + hint)
# ---------------------------------------------------------------------------

def _mcp_tool_to_openai_tool(tool: Dict[str, Any]) -> Dict[str, Any]:
    schema = tool.get("inputSchema") or {"type": "object", "properties": {}, "required": []}
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": {
                "type": "object",
                "properties": schema.get("properties") or {},
                "required": schema.get("required") or [],
            },
        },
    }


def _validate_call_against_schema(
    tool_dict: Optional[Dict[str, Any]],
    args_dict: Any,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if tool_dict is None:
        return False, ["tool_not_in_shortlist"]
    if not isinstance(args_dict, dict):
        return False, ["arguments_not_dict"]

    schema = tool_dict.get("inputSchema") or {}
    props = schema.get("properties") or {}
    required = schema.get("required") or []

    for req in required:
        if req not in args_dict or args_dict[req] is None or args_dict[req] == "":
            errors.append(f"missing_required:{req}")
    for k, v in args_dict.items():
        if k not in props:
            errors.append(f"unknown_param:{k}")
            continue
        expected_t = props[k].get("type", "string")
        if expected_t == "integer":
            if isinstance(v, bool) or not (
                isinstance(v, int) or (isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()))
            ):
                errors.append(f"bad_type:{k}:expected_int")
        elif expected_t == "number":
            if isinstance(v, bool):
                errors.append(f"bad_type:{k}:expected_num")
            else:
                try:
                    float(v)
                except (TypeError, ValueError):
                    errors.append(f"bad_type:{k}:expected_num")
    return len(errors) == 0, errors


def _compare_call_args_vs_gt(
    pred_args: Any,
    gt_args: Dict[str, Any],
) -> Tuple[bool, bool]:
    """Return ``(exact_strict, exact_normalized)`` comparing predicted args vs GT."""
    if not isinstance(pred_args, dict):
        return False, False

    pred_keys = {k for k, v in pred_args.items() if v is not None}
    gt_keys = set(gt_args.keys())
    if pred_keys != gt_keys:
        return False, False

    strict_ok = True
    norm_ok = True
    for k, gt_v in gt_args.items():
        pv = pred_args.get(k)
        gt_s = str(gt_v).strip()
        p_s = str(pv).strip()
        if p_s.lower() != gt_s.lower():
            strict_ok = False
            if param_value_match_score(pv, gt_s) == 0:
                norm_ok = False
    return strict_ok, norm_ok


def run_tool_call_ablation(args: argparse.Namespace) -> Dict[str, Any]:
    load_dotenv(override=False)
    from openai import OpenAI

    allowed = load_allowed_domains(args.splits, args.split)
    dev_index = build_or_load_dev_gt_index(
        splits_path=args.splits, index_path=args.index_path
    )
    records = [r for r in dev_index["records"] if r["domain"] in allowed]
    if args.limit and args.limit > 0:
        records = records[: args.limit]

    domains = sorted({r["domain"] for r in records})
    catalogs = {d: load_domain_mcp_tools(d) for d in domains}
    base_scores_map = compute_or_load_baseline_scores(
        records,
        catalogs,
        model_name=args.embedding_model,
        cache_path=args.base_scores_cache,
        force_recompute=args.recompute_embeddings,
    )

    qp = create_query_parser(
        args.parser_backend,
        prompt_version=args.prompt_version,
        model=args.model,
        base_url=args.base_url,
        cache_path=args.cache_path,
    )
    parsed_map: Dict[str, Optional[Dict[str, Any]]] = {}
    for rec in records:
        rk = f"{rec['domain']}::{rec['uuid']}::{rec['turn_id']}"
        parsed_map[rk] = qp.parse(rec["query"])

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:8080/v1")
    api_key = os.getenv("OPENAI_API_KEY", "local-no-key")
    model = args.model or os.getenv("QUERY_PARSER_MODEL", "Qwen2.5-7B-Instruct")
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=60.0)

    # Load disk cache for tool_call responses
    tc_cache_path = args.tool_call_cache
    tc_cache: Dict[str, Any] = {}
    if tc_cache_path and tc_cache_path.exists():
        try:
            tc_cache = json.loads(tc_cache_path.read_text(encoding="utf-8"))
        except Exception:
            tc_cache = {}

    # Conditions to evaluate
    # Each condition: (name, shortlist_mode, alpha, inject_hint, op_w, cnt_w, typ_w, lex_w)
    conditions = [
        ("off_baseline", "off", 0.0, False, 0.40, 0.30, 0.15, 0.15),
        ("tool_call_hint_only", "off", 0.0, True, 0.40, 0.30, 0.15, 0.15),
        (
            f"pre_a{int(round(args.alpha * 100)):02d}_no_hint",
            "pre",
            args.alpha,
            False,
            args.op_weight,
            args.count_weight,
            args.type_weight,
            args.lexical_weight,
        ),
        (
            f"pre_a{int(round(args.alpha * 100)):02d}_plus_hint",
            "pre",
            args.alpha,
            True,
            args.op_weight,
            args.count_weight,
            args.type_weight,
            args.lexical_weight,
        ),
        (
            f"post20_a{int(round(args.alpha * 100)):02d}_no_hint",
            "post_top20",
            args.alpha,
            False,
            args.op_weight,
            args.count_weight,
            args.type_weight,
            args.lexical_weight,
        ),
    ]
    if args.conditions:
        wanted = set(args.conditions)
        conditions = [c for c in conditions if c[0] in wanted]

    sys_msg = (
        "You are a helpful data analysis assistant with access to dashboard API tools. "
        "Select the single most appropriate tool to answer the user's question and fill "
        "its parameters accurately according to the tool's parameter descriptions."
    )

    report: Dict[str, Any] = {
        "split": args.split,
        "model": model,
        "top_k": args.top_k,
        "n": len(records),
        "conditions": {},
    }

    dirty_cache = 0
    for cname, sl_mode, alpha, inject_hint, ow, cw, tw, lw in conditions:
        n = len(records)
        gt_in_top_k = 0
        tool_called = 0
        tool_exact = 0
        tool_exact_given_in_topk = 0
        schema_valid = 0
        args_exact_strict = 0
        args_exact_norm = 0
        full_exact_strict = 0
        full_exact_norm = 0
        latencies_ms: List[float] = []
        prompt_tokens_list: List[int] = []
        failures: List[Dict[str, Any]] = []

        print(f"\n[S6 Tool-Call] Running condition={cname!r} on {n} queries (top_k={args.top_k})...")
        for idx_i, rec in enumerate(records, 1):
            dom = rec["domain"]
            rk = f"{dom}::{rec['uuid']}::{rec['turn_id']}"
            gt_tool = rec["op_id"]
            raw_gt_args = rec.get("gt_args") or []
            if isinstance(raw_gt_args, list):
                gt_args = {item["name"]: item["raw_value"] for item in raw_gt_args}
            else:
                gt_args = dict(raw_gt_args)
            tools = catalogs[dom]
            base_scores = base_scores_map[rk]
            pq = parsed_map.get(rk)

            shortlisted = apply_parsed_query_rerank(
                tools,
                base_scores,
                pq,
                mode=sl_mode,  # type: ignore[arg-type]
                top_k=args.top_k,
                rerank_pool_k=args.top_k,
                alpha=alpha,
                op_weight=ow,
                count_weight=cw,
                type_weight=tw,
                lexical_weight=lw,
            )
            shortlist_map = {t["name"]: t for t in shortlisted}
            in_topk = gt_tool in shortlist_map
            if in_topk:
                gt_in_top_k += 1

            user_content = rec["query"]
            if inject_hint and pq is not None:
                hint_block = format_parsed_query_for_prompt(pq)
                if hint_block:
                    user_content = f"{rec['query']}\n\n{hint_block}"

            shortlist_sig = ",".join(t["name"] for t in shortlisted)
            cache_key = hashlib.sha256(
                f"tc_v1|{model}|{args.top_k}|{cname}|{shortlist_sig}|{user_content}".encode("utf-8")
            ).hexdigest()

            cached_entry = tc_cache.get(cache_key)
            if cached_entry is not None:
                pred_name = cached_entry.get("pred_name")
                pred_args = cached_entry.get("pred_args")
                lat_ms = float(cached_entry.get("latency_ms", 0.0))
                p_toks = int(cached_entry.get("prompt_tokens", 0))
            else:
                oa_tools = [_mcp_tool_to_openai_tool(t) for t in shortlisted]
                t0 = time.perf_counter()
                pred_name = None
                pred_args = None
                p_toks = 0
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        temperature=0.0,
                        max_tokens=256,
                        messages=[
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_content},
                        ],
                        tools=oa_tools,
                        tool_choice="auto",
                    )
                    if resp.usage and getattr(resp.usage, "prompt_tokens", None):
                        p_toks = int(resp.usage.prompt_tokens)
                    msg = resp.choices[0].message
                    if msg.tool_calls:
                        tc0 = msg.tool_calls[0]
                        pred_name = tc0.function.name
                        raw_arg_s = tc0.function.arguments or "{}"
                        try:
                            pred_args = json.loads(raw_arg_s)
                        except Exception:
                            pred_args = raw_arg_s
                except Exception as exc:
                    pred_name = None
                    pred_args = {"_error": str(exc)}
                lat_ms = (time.perf_counter() - t0) * 1000.0
                tc_cache[cache_key] = {
                    "pred_name": pred_name,
                    "pred_args": pred_args,
                    "latency_ms": round(lat_ms, 2),
                    "prompt_tokens": p_toks,
                }
                dirty_cache += 1
                if tc_cache_path and dirty_cache >= 15:
                    tc_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = tc_cache_path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(tc_cache, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(tc_cache_path)
                    dirty_cache = 0

            latencies_ms.append(lat_ms)
            if p_toks:
                prompt_tokens_list.append(p_toks)

            if pred_name:
                tool_called += 1

            t_match = pred_name == gt_tool
            if t_match:
                tool_exact += 1
                if in_topk:
                    tool_exact_given_in_topk += 1

            s_ok, s_errs = _validate_call_against_schema(
                shortlist_map.get(pred_name) if pred_name else None, pred_args
            )
            if s_ok:
                schema_valid += 1

            a_strict, a_norm = (
                _compare_call_args_vs_gt(pred_args, gt_args) if t_match else (False, False)
            )
            if a_strict:
                args_exact_strict += 1
            if a_norm:
                args_exact_norm += 1
            if t_match and a_strict:
                full_exact_strict += 1
            if t_match and a_norm:
                full_exact_norm += 1

            if not (t_match and a_norm) and len(failures) < 100:
                failures.append(
                    {
                        "domain": dom,
                        "uuid": rec["uuid"],
                        "query": rec["query"],
                        "gt_in_top_k": in_topk,
                        "gt_tool": gt_tool,
                        "gt_args": gt_args,
                        "pred_tool": pred_name,
                        "pred_args": pred_args,
                        "schema_valid": s_ok,
                        "schema_errors": s_errs,
                    }
                )

            if idx_i % 50 == 0 or idx_i == n:
                print(
                    f"  [{cname}] {idx_i}/{n} | R@{args.top_k}={100*gt_in_top_k/idx_i:.1f}% | "
                    f"ToolAcc={100*tool_exact/idx_i:.1f}% | FullEM(norm)={100*full_exact_norm/idx_i:.1f}%"
                )

        if tc_cache_path and dirty_cache > 0:
            tc_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = tc_cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(tc_cache, ensure_ascii=False), encoding="utf-8")
            tmp.replace(tc_cache_path)
            dirty_cache = 0

        report["conditions"][cname] = {
            "shortlist_mode": sl_mode,
            "alpha": alpha,
            "inject_hint": inject_hint,
            "n": n,
            "gt_in_top_k_pct": round(100.0 * gt_in_top_k / n, 2) if n else 0.0,
            "tool_called_pct": round(100.0 * tool_called / n, 2) if n else 0.0,
            "tool_exact_pct": round(100.0 * tool_exact / n, 2) if n else 0.0,
            "tool_exact_given_in_topk_pct": (
                round(100.0 * tool_exact_given_in_topk / gt_in_top_k, 2) if gt_in_top_k else 0.0
            ),
            "schema_valid_call_pct": round(100.0 * schema_valid / n, 2) if n else 0.0,
            "full_exact_strict_pct": round(100.0 * full_exact_strict / n, 2) if n else 0.0,
            "full_exact_norm_pct": round(100.0 * full_exact_norm / n, 2) if n else 0.0,
            "avg_latency_ms": round(statistics.mean(latencies_ms), 1) if latencies_ms else 0.0,
            "avg_prompt_tokens": round(statistics.mean(prompt_tokens_list), 1) if prompt_tokens_list else 0.0,
            "counts": {
                "gt_in_top_k": gt_in_top_k,
                "tool_called": tool_called,
                "tool_exact": tool_exact,
                "schema_valid": schema_valid,
                "full_exact_strict": full_exact_strict,
                "full_exact_norm": full_exact_norm,
            },
            "sample_failures": failures[:30],
        }

    print("\n=== S6 TOOL-CALL ABLATION SUMMARY ===")
    hdr = (
        f"{'Condition':24s} | {'R@K%':>6s} | {'Called%':>7s} | {'ToolAcc%':>8s} | "
        f"{'Tool|InK':>8s} | {'Schema%':>7s} | {'EM-Strict':>9s} | {'EM-Norm':>7s} | {'Tok':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for cname, m in report["conditions"].items():
        print(
            f"{cname:24s} | {m['gt_in_top_k_pct']:6.2f} | {m['tool_called_pct']:7.2f} | "
            f"{m['tool_exact_pct']:8.2f} | {m['tool_exact_given_in_topk_pct']:8.2f} | "
            f"{m['schema_valid_call_pct']:7.2f} | {m['full_exact_strict_pct']:9.2f} | "
            f"{m['full_exact_norm_pct']:7.2f} | {m['avg_prompt_tokens']:6.0f}"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved tool_call ablation report to: {args.output}")
    return report


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step S6 Query Parser Integration Evaluator.")
    p.add_argument(
        "--eval-mode",
        choices=["retrieval", "tool_call"],
        required=True,
        help="Evaluation stage: 'retrieval' (off/pre/post_top20) or 'tool_call'.",
    )
    p.add_argument(
        "--split",
        choices=["dev", "dev_ablation"],
        default="dev",
        help="Allowed Dev split (holdout is strictly blocked).",
    )
    p.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    p.add_argument("--index-path", type=Path, default=DEFAULT_GT_INDEX_PATH)
    p.add_argument("--embedding-model", type=str, default="all-MiniLM-L6-v2")
    p.add_argument("--base-scores-cache", type=Path, default=DEFAULT_BASE_SCORES_CACHE)
    p.add_argument("--recompute-embeddings", action="store_true")
    p.add_argument("--parser-backend", type=str, default="hybrid")
    p.add_argument("--prompt-version", type=str, default=DEFAULT_PROMPT_VERSION)
    p.add_argument("--model", type=str, default="Qwen2.5-7B-Instruct")
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--alpha", type=float, default=0.15)
    p.add_argument("--op-weight", type=float, default=0.40)
    p.add_argument("--count-weight", type=float, default=0.30)
    p.add_argument("--type-weight", type=float, default=0.15)
    p.add_argument("--lexical-weight", type=float, default=0.15)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--conditions", nargs="*", default=None)
    p.add_argument(
        "--tool-call-cache",
        type=Path,
        default=PROJECT_ROOT / "output" / "cache_s6_tool_call_qwen7b.json",
    )
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.eval_mode == "retrieval":
        run_retrieval_ablation(args)
    else:
        run_tool_call_ablation(args)


if __name__ == "__main__":
    main()
