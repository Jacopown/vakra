#!/usr/bin/env python3
"""Standalone evaluation harness for the VAKRA Task 2 Query Parser.

Evaluates any ``QueryParser`` backend strictly against the Dev-Set
(``dev`` = 32 domains / 1,546 queries, or ``dev_ablation`` = 6 domains / 222
queries) defined in ``configs/splits.json``. Never reads ``holdout`` domains.

Builds a compact gitignored ground-truth index at ``output/dev_gt_index.json``
on first run (streaming through the large GB files once) so every subsequent
evaluation executes in milliseconds.

Metrics computed (grounded in Step S1 EDA findings):
  1. non_null_pct                     % of queries returning a non-None dict
  2. schema_validity_pct              % of queries producing schema-valid ParsedQuery
  3. operation_accuracy_pct           % exact match vs SQL-derived GT operation
  4. param_value_recall_all_pct       micro recall across ALL 1,991 GT params
  5. param_value_recall_explicit_pct  micro recall across explicit/query-grounded GT params
  6. param_value_precision_gt_pct     micro precision of extracted params vs GT params
  7. param_value_precision_grounded_pct % of extracted params grounded in query text (anti-hallucination)
  8. param_type_accuracy_strict_pct   exact type match vs FastAPI schema type (matched params)
  9. param_type_accuracy_tolerant_pct tolerant type match (int<->float, numeric str<->int, bool flags)
 10. arg_count_exact_match_pct & MAE  accuracy of extracted parameter count vs GT arg count
 11. avg_latency_ms & p95_latency_ms  per-query parser latency
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.custom.query_parser import (  # noqa: E402
    OPERATION_VALUES,
    ParsedQuery,
    QueryParser,
    create_query_parser,
)
from scripts.explore_task2_queries import (  # noqa: E402
    DEFAULT_GT_DIR,
    DEFAULT_SERVER_DIR,
    DEFAULT_SPLITS_PATH,
    INT_RE,
    FLOAT_RE,
    classify_grounding,
    classify_value_shape,
    load_domain_records,
    parse_server_endpoints,
)

GT_INDEX_VERSION = 3
DEFAULT_GT_INDEX_PATH = PROJECT_ROOT / "output" / "dev_gt_index.json"
DEFAULT_GOLD_SET_PATH = PROJECT_ROOT / "scripts" / "gold_query_parser_dev.json"

WORD_NUMBER_MAP: Dict[str, float] = {
    "zero": 0.0,
    "one": 1.0,
    "first": 1.0,
    "single": 1.0,
    "once": 1.0,
    "two": 2.0,
    "second": 2.0,
    "twice": 2.0,
    "double": 2.0,
    "three": 3.0,
    "third": 3.0,
    "triple": 3.0,
    "four": 4.0,
    "fourth": 4.0,
    "five": 5.0,
    "fifth": 5.0,
    "six": 6.0,
    "sixth": 6.0,
    "seven": 7.0,
    "seventh": 7.0,
    "eight": 8.0,
    "eighth": 8.0,
    "nine": 9.0,
    "ninth": 9.0,
    "ten": 10.0,
    "tenth": 10.0,
}

TRUE_STRS = {"true", "yes", "1"}
FALSE_STRS = {"false", "no", "0"}
BOOL_FLAG_STRS = TRUE_STRS | FALSE_STRS


# ---------------------------------------------------------------------------
# 1. Refined SQL-based GT Operation Classifier (audited in S2)
# ---------------------------------------------------------------------------

def _extract_outer_select_clause(sql_upper: str) -> str:
    """Return the top-level SELECT ... FROM projection clause, respecting parentheses."""
    m = re.match(r"^\s*SELECT\s+", sql_upper)
    if not m:
        return sql_upper
    pos = m.end()
    depth = 0
    i = pos
    n = len(sql_upper)
    while i < n:
        ch = sql_upper[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and sql_upper[i : i + 6] == " FROM ":
            return sql_upper[pos:i]
        i += 1
    return sql_upper[pos:]


def classify_gt_operation(sql: str, op_id: str) -> str:
    """Derive canonical contract operation in {avg, count, sum, min, max, list, other}.

    Improvements over S1 quick classifier:
    - Detects ``WHERE col = (SELECT MAX/MIN(...))`` and ``IN (SELECT MAX/MIN(...))``.
    - Detects ``ORDER BY ... DESC/ASC LIMIT N`` and ``LIMIT ?`` (top-K / bottom-K).
    - Detects count/sum/max-min differences (``SUM(...) - SUM(...)``, ``AS DIFF``) as ``other``.
    """
    op_low = (op_id or "").lower()
    if not sql:
        # Fallback for the 3 endpoints absent from server/*.py
        if any(k in op_low for k in ("percentage", "percent", "ratio", "proportion", "difference")):
            return "other"
        if any(k in op_low for k in ("_avg_", "avg_", "average", "_mean_")):
            return "avg"
        if any(k in op_low for k in ("_count_", "count_", "_count")):
            return "count"
        if any(k in op_low for k in ("_sum_", "sum_", "total_")):
            return "sum"
        if any(k in op_low for k in ("_max_", "max_", "highest", "most_", "largest", "longest", "top_")):
            return "max"
        if any(k in op_low for k in ("_min_", "min_", "lowest", "least_", "smallest", "shortest", "earliest")):
            return "min"
        return "list"

    s = " ".join(sql.split())
    su = s.upper()
    select_clause = _extract_outer_select_clause(su)

    # 1. Percentage, ratio, proportion, or arithmetic difference -> 'other'
    has_pct = bool(re.search(r"\*\s*100(?:\.0)?\b|\b100(?:\.0)?\s*\*", select_clause))
    has_div = "/" in select_clause
    has_agg_diff = bool(
        re.search(
            r"\b(?:SUM|COUNT|AVG|MAX|MIN)\s*\([^)]*\)\s*-\s*(?:SUM|COUNT|AVG|MAX|MIN)\s*\(",
            select_clause,
        )
        or re.search(r"\bAS\s+DIFF(?:ERENCE)?\b", select_clause)
    )
    is_avg_named = any(k in op_low for k in ("average", "_avg_", "avg_", "_mean_"))

    if has_pct or has_agg_diff or "percentage" in op_low:
        return "other"
    if has_div and is_avg_named:
        return "avg"
    if has_div and re.search(r"\b(?:SUM|COUNT|CAST)\s*\(", select_clause):
        return "other"

    # 2. AVG
    if re.search(r"\bAVG\s*\(", select_clause):
        return "avg"

    # 3. COUNT via SUM(CASE WHEN ... THEN 1 ELSE 0 END) or COUNT(...)
    is_case_count = bool(
        re.search(r"\bSUM\s*\(\s*(?:CASE\b|IIF\b)", select_clause)
        and ("THEN 1" in select_clause or ", 1," in select_clause)
    )
    if is_case_count:
        return "count"

    has_order_desc_limit = bool(re.search(r"\bORDER\s+BY\b[^;]*\bDESC\s+LIMIT\s+(?:\d+|\?)", su))
    has_order_asc_limit = bool(re.search(r"\bORDER\s+BY\b[^;]*\bASC\s+LIMIT\s+(?:\d+|\?)", su))
    has_order_plain_limit = bool(
        re.search(r"\bORDER\s+BY\b[^;]*\bLIMIT\s+(?:\d+|\?)", su)
        and not has_order_desc_limit
        and not has_order_asc_limit
    )

    if re.search(r"\bCOUNT\s*\(", select_clause):
        if (has_order_desc_limit or has_order_asc_limit) and not re.match(r"^\s*COUNT\s*\(", select_clause):
            return "min" if has_order_asc_limit else "max"
        return "count"

    # 4. SUM
    if re.search(r"\bSUM\s*\(", select_clause):
        if (has_order_desc_limit or has_order_asc_limit) and not re.match(r"^\s*SUM\s*\(", select_clause):
            return "min" if has_order_asc_limit else "max"
        return "sum"

    # 5. MAX / MIN in outer SELECT
    if re.search(r"\bMAX\s*\(", select_clause):
        return "max"
    if re.search(r"\bMIN\s*\(", select_clause):
        return "min"

    # 6. Subquery argmax / argmin: WHERE col = (SELECT MAX/MIN(...))
    if re.search(r"(?:=|IN)\s*\(\s*SELECT\s+MAX\s*\(", su):
        return "max"
    if re.search(r"(?:=|IN)\s*\(\s*SELECT\s+MIN\s*\(", su):
        return "min"

    # 7. ORDER BY ... DESC/ASC LIMIT N/? (argmax / top-K / argmin / bottom-K)
    if has_order_desc_limit:
        return "max"
    if has_order_asc_limit or has_order_plain_limit:
        return "min"

    # 8. Plain lookup / list
    return "list"


# ---------------------------------------------------------------------------
# 2. Fast Dev-Set GT Index (cached in output/dev_gt_index.json)
# ---------------------------------------------------------------------------

def build_or_load_dev_gt_index(
    *,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    gt_dir: Path = DEFAULT_GT_DIR,
    server_dir: Path = DEFAULT_SERVER_DIR,
    index_path: Path = DEFAULT_GT_INDEX_PATH,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Build or load the compact Dev-Set ground-truth index (never touches holdout)."""
    if not rebuild and index_path.exists():
        try:
            cached = json.loads(index_path.read_text(encoding="utf-8"))
            if cached.get("version") == GT_INDEX_VERSION and cached.get("records"):
                return cached
        except Exception:
            pass

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    dev_domains: List[str] = splits["dev"]
    ablation_set = set(splits.get("dev_ablation", []))

    records: List[Dict[str, Any]] = []
    for dom in tqdm(dev_domains, desc="Building Dev GT index", unit="domain"):
        gt_path = gt_dir / f"{dom}.json"
        srv_path = server_dir / f"{dom}.py"
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing dev GT file: {gt_path}")

        dom_recs = load_domain_records(gt_path)
        endpoints = parse_server_endpoints(srv_path) if srv_path.exists() else {}

        for rec in dom_recs:
            tc = rec["tool_call"][0]
            op_id = tc["name"]
            raw_args = tc.get("arguments") or {}
            ep = endpoints.get(op_id)
            sql = ep["sql"] if ep else ""
            gt_op = classify_gt_operation(sql, op_id)

            gt_args: List[Dict[str, Any]] = []
            for p_name, p_val in raw_args.items():
                s_type = "unknown"
                required = True
                if ep is not None and p_name in ep["params"]:
                    s_type = ep["params"][p_name]["schema_type"]
                    required = ep["params"][p_name]["required"]
                grounding = classify_grounding(p_val, rec["query"])
                gt_args.append(
                    {
                        "name": p_name,
                        "raw_value": str(p_val),
                        "schema_type": s_type,
                        "required": required,
                        "value_shape": classify_value_shape(p_val),
                        "grounding": grounding,
                        "is_explicit": grounding != "ungrounded_implicit",
                    }
                )

            records.append(
                {
                    "uuid": rec["uuid"],
                    "domain": dom,
                    "in_dev_ablation": dom in ablation_set,
                    "turn_id": rec["turn_id"],
                    "query": rec["query"],
                    "op_id": op_id,
                    "gt_operation": gt_op,
                    "gt_args": gt_args,
                }
            )

    payload = {
        "version": GT_INDEX_VERSION,
        "split": "dev",
        "num_domains": len(dev_domains),
        "num_queries": len(records),
        "records": records,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# 3. Parameter Value & Type Matching
# ---------------------------------------------------------------------------

def _try_parse_number(val: Any) -> Optional[float]:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return None
    s = val.strip().lower().replace(",", "")
    if not s:
        return None
    if s in WORD_NUMBER_MAP:
        return WORD_NUMBER_MAP[s]
    if INT_RE.match(s) or FLOAT_RE.match(s):
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _norm_punct(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


_YMD_DATE_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")


def _norm_date(text: str) -> Optional[str]:
    m = _YMD_DATE_RE.match(text.strip())
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return f"{y:04d}-{mo:02d}-{d:02d}"


def param_value_match_score(pred_val: Any, gt_raw_value: str) -> int:
    """Return match strength (0 = no match, higher = stricter match) for greedy 1-to-1 matching."""
    pred_str = str(pred_val).strip().strip("\"'")
    gt_str = str(gt_raw_value).strip()
    if not pred_str or not gt_str:
        return 0

    gt_no_wc = gt_str.strip("%").strip()
    p_low = pred_str.lower()
    g_low = gt_str.lower()
    g_wc_low = gt_no_wc.lower()

    # Level 5: exact case-insensitive match
    if p_low == g_low:
        return 5
    # Level 4: exact match after stripping SQL % wildcards on GT
    if gt_no_wc and p_low == g_wc_low:
        return 4
    # Level 3: numeric equivalence (e.g. 2007 vs "2007", 2000 vs "2,000", "five" vs "5")
    p_num = _try_parse_number(pred_val)
    g_num = _try_parse_number(gt_no_wc)
    if p_num is not None and g_num is not None and abs(p_num - g_num) < 1e-6:
        return 3
    # Level 3b: normalized YYYY-MM-DD date match (e.g. "2013/10/7" == "2013-10-07")
    p_dt = _norm_date(pred_str)
    g_dt = _norm_date(gt_no_wc)
    if p_dt is not None and g_dt is not None and p_dt == g_dt:
        return 3
    # Level 2: punctuation/whitespace normalized match (min len 2 to avoid trivial 1-char hits)
    np_pred = _norm_punct(pred_str)
    np_gt = _norm_punct(gt_no_wc)
    if len(np_gt) >= 2 and np_pred == np_gt:
        return 2
    # Level 1: explicit boolean synonym match (bool <-> yes/no/true/false/1/0)
    if isinstance(pred_val, bool):
        if pred_val and g_low in TRUE_STRS:
            return 1
        if (not pred_val) and g_low in FALSE_STRS:
            return 1
    elif p_low in {"true", "false", "yes", "no"} and g_low in BOOL_FLAG_STRS:
        if (p_low in TRUE_STRS and g_low in TRUE_STRS) or (
            p_low in FALSE_STRS and g_low in FALSE_STRS
        ):
            return 1
    return 0


def match_params_one_to_one(
    pred_params: List[Dict[str, Any]],
    gt_args: List[Dict[str, Any]],
) -> List[Tuple[int, int, int]]:
    """Greedy 1-to-1 matching maximizing match strictness between pred_params and gt_args."""
    candidates: List[Tuple[int, int, int]] = []
    for pi, pp in enumerate(pred_params):
        for gi, ga in enumerate(gt_args):
            score = param_value_match_score(pp.get("value", ""), ga["raw_value"])
            if score > 0:
                candidates.append((score, pi, gi))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))

    used_p = set()
    used_g = set()
    matches: List[Tuple[int, int, int]] = []
    for score, pi, gi in candidates:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            matches.append((pi, gi, score))
    return matches


def check_param_type_match(
    pred_type: str, gt_schema_type: str, gt_raw_value: str
) -> Tuple[Optional[bool], Optional[bool]]:
    """Return ``(strict_match, tolerant_match)`` or ``(None, None)`` if schema type unknown."""
    if gt_schema_type not in {"int", "float", "str", "bool"}:
        return None, None

    strict = pred_type == gt_schema_type
    if strict:
        return True, True

    gt_clean = str(gt_raw_value).strip().strip("%")
    is_int_literal = bool(INT_RE.match(gt_clean))

    # Tolerant rules justified by Step S1 EDA:
    # 1. Integer passed to float schema (54 cases in Dev-Set: thresholds/ratings)
    if pred_type == "int" and gt_schema_type == "float" and is_int_literal:
        return False, True
    if pred_type == "float" and gt_schema_type == "int" and is_int_literal:
        return False, True
    # 2. Numeric/year string typed as str in FastAPI (49 years + 20 codes in Dev-Set)
    if is_int_literal and {pred_type, gt_schema_type} == {"int", "str"}:
        return False, True
    # 3. Boolean flags modeled as str ("Yes"/"No"/"true") or int ("0"/"1") in FastAPI
    if pred_type == "bool" and gt_clean.lower() in BOOL_FLAG_STRS:
        return False, True

    return False, False


def is_extracted_param_grounded(pred_param: Dict[str, Any], query: str) -> bool:
    """Return True if an extracted param value is grounded in the query text."""
    val = pred_param.get("value", "")
    if isinstance(val, bool) or pred_param.get("type") == "bool":
        # Grounded if explicit yes/no/true/false or negation/boolean wording appears
        q_low = query.lower()
        if any(w in q_low for w in ("yes", "no", "not", "true", "false", "without", "never", "implement", "credited", "compiled", "optional", "paid", "free", "open", "closed", "active", "disabled")):
            return True
    return classify_grounding(val, query) != "ungrounded_implicit"


# ---------------------------------------------------------------------------
# 4. Evaluation Engine
# ---------------------------------------------------------------------------

def evaluate_parser(
    parser: QueryParser,
    records: List[Dict[str, Any]],
    *,
    gold_map: Optional[Dict[str, Dict[str, Any]]] = None,
    max_failures_dump: int = 200,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    n = len(records)
    non_null_count = 0
    schema_valid_count = 0
    op_correct = 0
    op_total = 0

    gold_op_correct = 0
    gold_op_total = 0
    sql_vs_gold_agree = 0
    sql_vs_gold_total = 0

    gt_args_all_total = 0
    gt_args_all_matched = 0
    gt_args_explicit_total = 0
    gt_args_explicit_matched = 0

    pred_params_total = 0
    pred_params_gt_matched = 0
    pred_params_grounded = 0

    type_total = 0
    type_strict_correct = 0
    type_tolerant_correct = 0

    arg_count_exact = 0
    arg_count_abs_err = 0

    full_query_explicit_recall = 0
    latencies_ms: List[float] = []
    op_confusion: Dict[str, Counter[str]] = defaultdict(Counter)
    per_domain_acc: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    failures: List[Dict[str, Any]] = []

    for rec in tqdm(records, desc=f"Evaluating {type(parser).__name__}", unit="query"):
        query = rec["query"]
        gt_op = rec["gt_operation"]
        gt_args = rec["gt_args"]
        dom = rec["domain"]

        parsed, meta = parser.parse_with_meta(query)
        latencies_ms.append(float(meta.get("latency_ms", 0.0)))

        dom_b = per_domain_acc[dom]
        dom_b["queries"] += 1

        # Audit SQL GT vs manual gold-set if provided
        gold_entry = gold_map.get(rec["uuid"]) if gold_map else None
        if gold_entry is not None:
            sql_vs_gold_total += 1
            if gt_op == gold_entry["gold_operation"]:
                sql_vs_gold_agree += 1

        gt_args_all_total += len(gt_args)
        explicit_indices = {i for i, a in enumerate(gt_args) if a["is_explicit"]}
        gt_args_explicit_total += len(explicit_indices)
        op_total += 1
        if gold_entry is not None:
            gold_op_total += 1

        if parsed is None:
            op_confusion[gt_op]["<NONE>"] += 1
            arg_count_abs_err += len(gt_args)
            if len(failures) < max_failures_dump:
                failures.append(
                    {
                        "uuid": rec["uuid"],
                        "domain": dom,
                        "query": query,
                        "failure_types": ["returned_none"],
                        "error": meta.get("error"),
                        "gt_operation": gt_op,
                        "gt_args": [
                            {"name": a["name"], "value": a["raw_value"], "type": a["schema_type"], "explicit": a["is_explicit"]}
                            for a in gt_args
                        ],
                        "parsed": None,
                    }
                )
            continue

        non_null_count += 1
        try:
            ParsedQuery.validate_contract(parsed)
            schema_valid_count += 1
            dom_b["schema_valid"] += 1
        except Exception as exc:
            op_confusion[gt_op]["<INVALID_SCHEMA>"] += 1
            if len(failures) < max_failures_dump:
                failures.append(
                    {
                        "uuid": rec["uuid"],
                        "domain": dom,
                        "query": query,
                        "failure_types": ["invalid_schema"],
                        "error": str(exc),
                        "gt_operation": gt_op,
                        "parsed": parsed,
                    }
                )
            continue

        pred_op = parsed["operation"]
        pred_params = parsed.get("params", [])

        op_confusion[gt_op][pred_op] += 1
        op_ok = pred_op == gt_op
        if op_ok:
            op_correct += 1
            dom_b["op_correct"] += 1

        if gold_entry is not None and pred_op == gold_entry["gold_operation"]:
            gold_op_correct += 1

        # Match parameters 1-to-1
        matches = match_params_one_to_one(pred_params, gt_args)
        matched_pred_idx = {pi for pi, _, _ in matches}
        matched_gt_idx = {gi for _, gi, _ in matches}

        gt_args_all_matched += len(matched_gt_idx)
        matched_explicit = len(matched_gt_idx & explicit_indices)
        gt_args_explicit_matched += matched_explicit
        dom_b["gt_explicit_total"] += len(explicit_indices)
        dom_b["gt_explicit_matched"] += matched_explicit

        if len(explicit_indices) == 0 or matched_explicit == len(explicit_indices):
            full_query_explicit_recall += 1

        pred_params_total += len(pred_params)
        pred_params_gt_matched += len(matched_pred_idx)

        ungrounded_preds: List[Dict[str, Any]] = []
        for pp in pred_params:
            if is_extracted_param_grounded(pp, query):
                pred_params_grounded += 1
            else:
                ungrounded_preds.append(pp)

        type_errors: List[Dict[str, Any]] = []
        for pi, gi, _ in matches:
            pp = pred_params[pi]
            ga = gt_args[gi]
            strict_ok, tol_ok = check_param_type_match(
                pp["type"], ga["schema_type"], ga["raw_value"]
            )
            if strict_ok is not None:
                type_total += 1
                if strict_ok:
                    type_strict_correct += 1
                if tol_ok:
                    type_tolerant_correct += 1
                else:
                    type_errors.append(
                        {
                            "param": ga["name"],
                            "value": ga["raw_value"],
                            "pred_type": pp["type"],
                            "gt_schema_type": ga["schema_type"],
                        }
                    )

        if len(pred_params) == len(gt_args):
            arg_count_exact += 1
        arg_count_abs_err += abs(len(pred_params) - len(gt_args))

        # Log failure if any issue occurred
        fail_tags: List[str] = []
        if not op_ok:
            fail_tags.append("operation_mismatch")
        missing_explicit = [
            {"name": gt_args[i]["name"], "value": gt_args[i]["raw_value"], "type": gt_args[i]["schema_type"]}
            for i in sorted(explicit_indices - matched_gt_idx)
        ]
        if missing_explicit:
            fail_tags.append("missing_explicit_param")
        if ungrounded_preds:
            fail_tags.append("spurious_ungrounded_param")
        if type_errors:
            fail_tags.append("type_mismatch_tolerant")

        if fail_tags and len(failures) < max_failures_dump:
            failures.append(
                {
                    "uuid": rec["uuid"],
                    "domain": dom,
                    "query": query,
                    "op_id": rec["op_id"],
                    "failure_types": fail_tags,
                    "gt_operation": gt_op,
                    "pred_operation": pred_op,
                    "missing_explicit_params": missing_explicit,
                    "ungrounded_pred_params": ungrounded_preds,
                    "type_errors": type_errors,
                    "gt_args": [
                        {"name": a["name"], "value": a["raw_value"], "type": a["schema_type"], "explicit": a["is_explicit"]}
                        for a in gt_args
                    ],
                    "parsed": parsed,
                }
            )

    def pct(num: int, den: int) -> Optional[float]:
        return round(100.0 * num / den, 2) if den > 0 else None

    sorted_lat = sorted(latencies_ms)
    avg_lat = round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0
    p95_lat = round(sorted_lat[int(len(sorted_lat) * 0.95)], 3) if sorted_lat else 0.0

    metrics: Dict[str, Any] = {
        "parser_class": type(parser).__name__,
        "cache_namespace": parser.cache_namespace,
        "cache_stats": parser.cache_stats,
        "num_queries": n,
        "non_null_pct": pct(non_null_count, n),
        "schema_validity_pct": pct(schema_valid_count, n),
        "operation_accuracy_pct": pct(op_correct, op_total),
        "param_value_recall_all_pct": pct(gt_args_all_matched, gt_args_all_total),
        "param_value_recall_explicit_pct": pct(gt_args_explicit_matched, gt_args_explicit_total),
        "full_query_explicit_recall_pct": pct(full_query_explicit_recall, n),
        "param_value_precision_gt_pct": pct(pred_params_gt_matched, pred_params_total),
        "param_value_precision_grounded_pct": pct(pred_params_grounded, pred_params_total),
        "param_type_accuracy_strict_pct": pct(type_strict_correct, type_total),
        "param_type_accuracy_tolerant_pct": pct(type_tolerant_correct, type_total),
        "arg_count_exact_match_pct": pct(arg_count_exact, n),
        "arg_count_mae": round(arg_count_abs_err / n, 3) if n else 0.0,
        "avg_latency_ms": avg_lat,
        "p95_latency_ms": p95_lat,
        "counts": {
            "non_null": non_null_count,
            "schema_valid": schema_valid_count,
            "op_correct": op_correct,
            "op_total": op_total,
            "gt_args_all_matched": gt_args_all_matched,
            "gt_args_all_total": gt_args_all_total,
            "gt_args_explicit_matched": gt_args_explicit_matched,
            "gt_args_explicit_total": gt_args_explicit_total,
            "pred_params_gt_matched": pred_params_gt_matched,
            "pred_params_grounded": pred_params_grounded,
            "pred_params_total": pred_params_total,
            "type_strict_correct": type_strict_correct,
            "type_tolerant_correct": type_tolerant_correct,
            "type_total": type_total,
        },
        "operation_confusion": {k: dict(v) for k, v in sorted(op_confusion.items())},
        "per_domain": {
            dom: {
                "queries": d["queries"],
                "op_accuracy_pct": pct(d["op_correct"], d["queries"]),
                "param_recall_explicit_pct": pct(
                    d["gt_explicit_matched"], d["gt_explicit_total"]
                ),
            }
            for dom, d in sorted(per_domain_acc.items())
        },
    }

    if gold_op_total > 0:
        metrics["gold_set"] = {
            "queries": gold_op_total,
            "parser_gold_op_accuracy_pct": pct(gold_op_correct, gold_op_total),
            "sql_gt_vs_gold_agreement_pct": pct(sql_vs_gold_agree, sql_vs_gold_total),
            "sql_gt_vs_gold_agree": sql_vs_gold_agree,
        }

    return metrics, failures


def print_metrics(metrics: Dict[str, Any], split: str) -> None:
    print(f"\n=== QUERY PARSER EVALUATION ({metrics['parser_class']} | split={split} | n={metrics['num_queries']}) ===")
    rows = [
        ("Non-Null Output %", metrics["non_null_pct"]),
        ("Schema Validity %", metrics["schema_validity_pct"]),
        ("Operation Accuracy % (SQL GT)", metrics["operation_accuracy_pct"]),
        ("Param Value Recall % (explicit GT)", metrics["param_value_recall_explicit_pct"]),
        ("Param Value Recall % (all GT)", metrics["param_value_recall_all_pct"]),
        ("Full-Query Explicit Recall %", metrics["full_query_explicit_recall_pct"]),
        ("Param Value Precision % (vs GT)", metrics["param_value_precision_gt_pct"]),
        ("Param Value Precision % (grounded)", metrics["param_value_precision_grounded_pct"]),
        ("Param Type Accuracy % (strict)", metrics["param_type_accuracy_strict_pct"]),
        ("Param Type Accuracy % (tolerant)", metrics["param_type_accuracy_tolerant_pct"]),
        ("Arg Count Exact Match %", metrics["arg_count_exact_match_pct"]),
        ("Arg Count MAE", metrics["arg_count_mae"]),
        ("Avg Latency (ms)", metrics["avg_latency_ms"]),
        ("P95 Latency (ms)", metrics["p95_latency_ms"]),
    ]
    for label, val in rows:
        val_str = "N/A" if val is None else f"{val}"
        print(f"  {label:38s}: {val_str}")

    if "gold_set" in metrics:
        g = metrics["gold_set"]
        print(
            f"\n  [Gold-Set n={g['queries']}] "
            f"Parser Op Acc = {g['parser_gold_op_accuracy_pct']}% | "
            f"SQL-GT vs Manual Gold Agreement = {g['sql_gt_vs_gold_agreement_pct']}% "
            f"({g['sql_gt_vs_gold_agree']}/{g['queries']})"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a QueryParser backend on the VAKRA Task 2 Dev-Set."
    )
    p.add_argument(
        "--backend",
        type=str,
        default="empty",
        help="Parser backend name passed to create_query_parser (e.g. none, empty, rule_based, llm, hybrid).",
    )
    p.add_argument(
        "--split",
        choices=["dev", "dev_ablation"],
        default="dev",
        help="Dev split to evaluate on (strictly excludes holdout).",
    )
    p.add_argument(
        "--domains",
        type=str,
        nargs="*",
        default=None,
        help="Optional subset of Dev domains to evaluate.",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of queries evaluated (useful for quick smoke checks).",
    )
    p.add_argument(
        "--gt-index",
        type=Path,
        default=DEFAULT_GT_INDEX_PATH,
        help="Path to cached Dev-Set GT index JSON.",
    )
    p.add_argument(
        "--rebuild-gt-index",
        action="store_true",
        help="Force rebuilding the Dev-Set GT index from data/train.",
    )
    p.add_argument(
        "--gold-set",
        type=Path,
        default=DEFAULT_GOLD_SET_PATH,
        help="Optional manually verified Dev gold-set JSON for auditing GT operations.",
    )
    p.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional parser disk cache JSON path.",
    )
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional LLM model override (for 'llm' / 'hybrid' backends).",
    )
    p.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible base_url override (for 'llm' / 'hybrid' backends).",
    )
    p.add_argument(
        "--prompt-version",
        type=str,
        default="v1",
        help="Prompt version ID (for 'llm' / 'hybrid' backends; default: v1).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save evaluation metrics JSON.",
    )
    p.add_argument(
        "--failures-out",
        type=Path,
        default=None,
        help="Optional path to dump failed cases JSON for error analysis.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gt_index = build_or_load_dev_gt_index(
        index_path=args.gt_index,
        rebuild=args.rebuild_gt_index,
    )
    records = gt_index["records"]
    if args.split == "dev_ablation":
        records = [r for r in records if r.get("in_dev_ablation")]
    if args.domains:
        wanted = set(args.domains)
        records = [r for r in records if r["domain"] in wanted]
    if args.max_samples is not None:
        records = records[: args.max_samples]

    if not records:
        raise SystemExit("No records selected for evaluation.")

    gold_map: Optional[Dict[str, Dict[str, Any]]] = None
    if args.gold_set and args.gold_set.exists():
        gold_data = json.loads(args.gold_set.read_text(encoding="utf-8"))
        gold_map = {item["uuid"]: item for item in gold_data.get("items", [])}

    parser_kwargs: Dict[str, Any] = {}
    if args.cache_path is not None:
        parser_kwargs["cache_path"] = args.cache_path
        parser_kwargs["auto_flush_every"] = 25
    if args.backend.strip().lower() in {"llm", "hybrid"}:
        if args.model is not None:
            parser_kwargs["model"] = args.model
        if args.base_url is not None:
            parser_kwargs["base_url"] = args.base_url
        parser_kwargs["prompt_version"] = args.prompt_version

    with create_query_parser(args.backend, **parser_kwargs) as qp:
        metrics, failures = evaluate_parser(qp, records, gold_map=gold_map)

    print_metrics(metrics, split=args.split)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nSaved metrics JSON to: {args.output}")

    if args.failures_out:
        args.failures_out.parent.mkdir(parents=True, exist_ok=True)
        args.failures_out.write_text(
            json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Saved {len(failures)} failure sample(s) to: {args.failures_out}")


if __name__ == "__main__":
    main()
