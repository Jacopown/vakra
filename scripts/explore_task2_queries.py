#!/usr/bin/env python3
"""Exploratory Data Analysis (EDA) on the VAKRA Task 2 Dev-Set.

Strictly restricts analysis to domains in ``configs/splits.json`` under
``dev`` (32 domains, 1,546 queries) or ``dev_ablation`` (6 domains, 222
queries) to prevent any data leakage from the ``holdout`` split.

Key capabilities:
- Memory-safe streaming JSON extractor for large output files (e.g.
  ``movie_platform.json`` 2.1 GB, ``talkingdata.json`` 567 MB,
  ``bike_share_1.json`` 330 MB) that skips giant ``answer`` and
  ``tool_response`` payloads while extracting exact ``uuid``, ``domain``,
  ``turn_id``, ``query``, and ``tool_call`` fields.
- Static AST inspection of ``environment/m3/rest/server/<domain>.py`` (only
  for the selected Dev domains) to cross-reference ground-truth calls with
  FastAPI parameter schemas (types, required flags) and SQL query templates.
- Saves a structured JSON summary to ``output/query_parser_eda.json``.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_CONTAINER_TOKEN_RE = re.compile(r'["{}\[\]]')
_STR_TOKEN_RE = re.compile(r'["\\]')


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "configs" / "splits.json"
DEFAULT_GT_DIR = (
    PROJECT_ROOT / "data" / "train" / "capability_2_dashboard_apis" / "output"
)
DEFAULT_SERVER_DIR = PROJECT_ROOT / "environment" / "m3" / "rest" / "server"
DEFAULT_OUT_PATH = PROJECT_ROOT / "output" / "query_parser_eda.json"

STREAMING_THRESHOLD_BYTES = 50 * 1024 * 1024  # 50 MB


# ---------------------------------------------------------------------------
# 1. Streaming-safe loader for Task 2 output JSON files
# ---------------------------------------------------------------------------

def _iter_records_standard(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = []
    for item in data:
        uuid = item.get("uuid", "")
        domain = item.get("domain", path.stem)
        for turn in item.get("output", []):
            records.append(
                {
                    "uuid": uuid,
                    "domain": domain,
                    "turn_id": turn.get("turn_id", 0),
                    "query": turn.get("query", ""),
                    "tool_call": turn.get("sequence", {}).get("tool_call", []),
                }
            )
    return records


def _iter_records_streaming(path: Path) -> List[Dict[str, Any]]:
    """Stream-parse a huge Task 2 output JSON array without loading answer/tool_response.

    Reads the file in buffered chunks using an incremental JSON scanner that
    parses only lightweight keys (uuid, domain, turn_id, query, tool_call)
    and skips heavyweight values (answer, tool_response) byte-by-byte.
    """
    decoder = json.JSONDecoder()
    CHUNK_SIZE = 4 * 1024 * 1024  # 4 MB

    class BufferedScanner:
        def __init__(self, f):
            self.f = f
            self.buf = ""
            self.pos = 0
            self.eof = False

        def _fill(self, min_chars: int = 1) -> None:
            while not self.eof and (len(self.buf) - self.pos) < min_chars:
                if self.pos > 0:
                    self.buf = self.buf[self.pos :]
                    self.pos = 0
                chunk = self.f.read(CHUNK_SIZE)
                if not chunk:
                    self.eof = True
                else:
                    self.buf += chunk

        def skip_ws(self) -> None:
            while True:
                self._fill(1)
                n = len(self.buf)
                while self.pos < n and self.buf[self.pos] in " \t\r\n":
                    self.pos += 1
                if self.pos < n or self.eof:
                    return

        def peek(self) -> str:
            self.skip_ws()
            if self.pos >= len(self.buf):
                return ""
            return self.buf[self.pos]

        def consume(self, expected: str) -> None:
            ch = self.peek()
            if ch != expected:
                ctx = self.buf[self.pos : self.pos + 80]
                raise ValueError(f"Expected {expected!r}, got {ch!r} near {ctx!r}")
            self.pos += 1

        def read_json_value(self) -> Any:
            """Decode a small JSON value (string, number, object, array)."""
            self.skip_ws()
            while True:
                try:
                    val, end = decoder.raw_decode(self.buf, self.pos)
                    self.pos = end
                    return val
                except json.JSONDecodeError:
                    if self.eof:
                        raise
                    if self.pos > 0:
                        self.buf = self.buf[self.pos :]
                        self.pos = 0
                    chunk = self.f.read(CHUNK_SIZE)
                    if not chunk:
                        self.eof = True
                    else:
                        self.buf += chunk

        def skip_json_value(self) -> None:
            """Skip an arbitrarily large JSON value using O(1) memory."""
            ch = self.peek()
            if ch == '"':
                self._skip_string()
            elif ch in "{[":
                self._skip_container()
            else:
                # primitive: number, true, false, null
                while True:
                    self._fill(64)
                    n = len(self.buf)
                    while self.pos < n and self.buf[self.pos] not in ",}] \t\r\n":
                        self.pos += 1
                    if self.pos < n or self.eof:
                        return

        def _skip_string(self) -> None:
            # Assumes current char is '"'
            self.pos += 1
            escape = False
            while True:
                self._fill(1)
                if self.pos >= len(self.buf):
                    raise ValueError("Unterminated JSON string")
                buf = self.buf
                n = len(buf)
                if escape:
                    self.pos += 1
                    escape = False
                    continue
                # Fast-path jump to next quote or backslash
                q = buf.find('"', self.pos)
                b = buf.find("\\", self.pos)
                if q == -1 and b == -1:
                    self.pos = n
                    continue
                if b != -1 and (q == -1 or b < q):
                    self.pos = b + 1
                    escape = True
                else:
                    self.pos = q + 1
                    return

        def _skip_container(self) -> None:
            # Assumes current char is '{' or '[' — uses C-level regex scanning
            depth = 0
            in_str = False
            escape = False
            while True:
                self._fill(1)
                if self.pos >= len(self.buf):
                    raise ValueError("Unterminated JSON container")
                buf = self.buf
                n = len(buf)
                p = self.pos
                while p < n:
                    if in_str:
                        if escape:
                            escape = False
                            p += 1
                            continue
                        m = _STR_TOKEN_RE.search(buf, p)
                        if m is None:
                            p = n
                            break
                        ch = m.group(0)
                        p = m.end()
                        if ch == "\\":
                            escape = True
                        else:
                            in_str = False
                    else:
                        m = _CONTAINER_TOKEN_RE.search(buf, p)
                        if m is None:
                            p = n
                            break
                        ch = m.group(0)
                        p = m.end()
                        if ch == '"':
                            in_str = True
                        elif ch == "{" or ch == "[":
                            depth += 1
                        else:
                            depth -= 1
                            if depth == 0:
                                self.pos = p
                                return
                self.pos = p

    def parse_sequence(sc: BufferedScanner) -> List[Dict[str, Any]]:
        tool_calls: List[Dict[str, Any]] = []
        sc.consume("{")
        while sc.peek() != "}":
            key = sc.read_json_value()
            sc.consume(":")
            if key == "tool_call":
                tool_calls = sc.read_json_value()
            else:
                sc.skip_json_value()
            if sc.peek() == ",":
                sc.consume(",")
        sc.consume("}")
        return tool_calls

    def parse_turn(sc: BufferedScanner) -> Dict[str, Any]:
        turn: Dict[str, Any] = {"turn_id": 0, "query": "", "tool_call": []}
        sc.consume("{")
        while sc.peek() != "}":
            key = sc.read_json_value()
            sc.consume(":")
            if key == "turn_id":
                turn["turn_id"] = sc.read_json_value()
            elif key == "query":
                turn["query"] = sc.read_json_value()
            elif key == "sequence":
                turn["tool_call"] = parse_sequence(sc)
            else:
                sc.skip_json_value()
            if sc.peek() == ",":
                sc.consume(",")
        sc.consume("}")
        return turn

    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        sc = BufferedScanner(f)
        sc.consume("[")
        while sc.peek() != "]":
            sc.consume("{")
            uuid = ""
            domain = path.stem
            turns: List[Dict[str, Any]] = []
            while sc.peek() != "}":
                key = sc.read_json_value()
                sc.consume(":")
                if key == "uuid":
                    uuid = sc.read_json_value()
                elif key == "domain":
                    domain = sc.read_json_value()
                elif key == "output":
                    sc.consume("[")
                    while sc.peek() != "]":
                        turns.append(parse_turn(sc))
                        if sc.peek() == ",":
                            sc.consume(",")
                    sc.consume("]")
                else:
                    sc.skip_json_value()
                if sc.peek() == ",":
                    sc.consume(",")
            sc.consume("}")
            for t in turns:
                records.append(
                    {
                        "uuid": uuid,
                        "domain": domain,
                        "turn_id": t["turn_id"],
                        "query": t["query"],
                        "tool_call": t["tool_call"],
                    }
                )
            if sc.peek() == ",":
                sc.consume(",")
        sc.consume("]")
    return records


def load_domain_records(path: Path) -> List[Dict[str, Any]]:
    if path.stat().st_size >= STREAMING_THRESHOLD_BYTES:
        return _iter_records_streaming(path)
    return _iter_records_standard(path)


# ---------------------------------------------------------------------------
# 2. Static AST parser for environment/m3/rest/server/<domain>.py
# ---------------------------------------------------------------------------

def _unparse_type(annotation: Optional[ast.AST]) -> str:
    if annotation is None:
        return "unknown"
    raw = ast.unparse(annotation)
    # Normalize Optional[X] / X | None
    raw_clean = re.sub(r"Optional\[(.+)\]", r"\1", raw)
    raw_clean = re.sub(r"\s*\|\s*None", "", raw_clean)
    raw_clean = re.sub(r"None\s*\|\s*", "", raw_clean)
    return raw_clean.strip()


def parse_server_endpoints(server_path: Path) -> Dict[str, Dict[str, Any]]:
    """Extract operation_id -> {summary, sql, params} from a FastAPI router file."""
    source = server_path.read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    endpoints: Dict[str, Dict[str, Any]] = {}

    for node in tree.body:
        if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            continue
        op_id: Optional[str] = None
        summary: str = ""
        route_path: Optional[str] = None

        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr in {"get", "post", "put", "delete", "patch"}
            ):
                if dec.args:
                    try:
                        route_path = ast.literal_eval(dec.args[0])
                    except Exception:
                        route_path = None
                for kw in dec.keywords:
                    if kw.arg == "operation_id":
                        try:
                            op_id = ast.literal_eval(kw.value)
                        except Exception:
                            pass
                    elif kw.arg == "summary":
                        try:
                            summary = ast.literal_eval(kw.value)
                        except Exception:
                            pass
        if route_path is None:
            continue
        if op_id is None:
            op_id = node.name

        # Parameters
        args = node.args.args
        defaults = node.args.defaults
        num_no_default = len(args) - len(defaults)
        params: Dict[str, Dict[str, Any]] = {}
        for idx, arg in enumerate(args):
            if arg.arg in {"self", "request"}:
                continue
            schema_type = _unparse_type(arg.annotation)
            required = True
            default_val: Any = None
            desc = ""
            if idx >= num_no_default:
                def_node = defaults[idx - num_no_default]
                if (
                    isinstance(def_node, ast.Call)
                    and isinstance(def_node.func, ast.Name)
                    and def_node.func.id in {"Query", "Path"}
                ):
                    if def_node.args:
                        first = def_node.args[0]
                        if isinstance(first, ast.Constant) and first.value is Ellipsis:
                            required = True
                        else:
                            required = False
                            try:
                                default_val = ast.literal_eval(first)
                            except Exception:
                                default_val = ast.unparse(first)
                    for kw in def_node.keywords:
                        if kw.arg == "description":
                            try:
                                desc = ast.literal_eval(kw.value)
                            except Exception:
                                pass
                        elif kw.arg == "default":
                            if isinstance(kw.value, ast.Constant) and kw.value.value is Ellipsis:
                                required = True
                            else:
                                required = False
                                try:
                                    default_val = ast.literal_eval(kw.value)
                                except Exception:
                                    default_val = ast.unparse(kw.value)
                else:
                    required = False
                    try:
                        default_val = ast.literal_eval(def_node)
                    except Exception:
                        default_val = ast.unparse(def_node)

            params[arg.arg] = {
                "schema_type": schema_type,
                "required": required,
                "default": default_val,
                "description": desc,
            }

        # Extract SQL query string(s)
        sql_list: List[str] = []
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr == "execute"
                and child.args
            ):
                try:
                    sql_list.append(str(ast.literal_eval(child.args[0])))
                except Exception:
                    sql_list.append(ast.unparse(child.args[0]))

        endpoints[op_id] = {
            "operation_id": op_id,
            "route_path": route_path,
            "summary": summary,
            "params": params,
            "sql": sql_list[0] if sql_list else "",
        }

    return endpoints


# ---------------------------------------------------------------------------
# 3. Classifiers for Operation, Value Pattern, and Grounding
# ---------------------------------------------------------------------------

def classify_sql_operation(sql: str, op_id: str) -> str:
    """Infer semantic operation from the actual SQL SELECT query (+ op_id tie-breaker)."""
    s = " ".join(sql.split())
    su = s.upper()
    # Extract outer SELECT ... FROM clause (up to top-level FROM)
    m = re.match(r"SELECT\s+(.*?)\s+FROM\b", su)
    select_clause = m.group(1) if m else su
    op_low = op_id.lower()

    # Check percentage / ratio / rate / difference arithmetic first
    has_div = "/" in select_clause
    has_pct = "* 100" in select_clause or "100 *" in select_clause or "100.0 *" in select_clause or "* 100.0" in select_clause
    if has_pct or "percentage" in op_low or "percent" in op_low:
        return "percentage_ratio"

    if re.search(r"\bAVG\s*\(", select_clause):
        return "avg"
    # Manual average: SUM(...) / COUNT(...) or COUNT(...) / COUNT(DISTINCT ...)
    if has_div and ("average" in op_low or "avg" in op_low or "mean" in op_low):
        return "avg"
    if has_div and (re.search(r"\bSUM\s*\(", select_clause) or re.search(r"\bCOUNT\s*\(", select_clause)):
        return "percentage_ratio"

    # Count via SUM(CASE WHEN ... THEN 1 ELSE 0 END)
    if re.search(r"\bSUM\s*\(\s*(?:CASE\b|IIF\b)", select_clause) and (
        "THEN 1" in select_clause or ", 1," in select_clause
    ):
        return "count"

    if re.search(r"\bCOUNT\s*\(", select_clause):
        # Watch out for ORDER BY COUNT(...) DESC LIMIT 1 -> actually max/min entity lookup!
        if re.search(r"\bORDER\s+BY\b.*?\bLIMIT\s+1\b", su) and not re.match(r"^\s*COUNT\s*\(", select_clause):
            if re.search(r"\bASC\s+LIMIT\s+1\b", su):
                return "min"
            return "max"
        return "count"

    if re.search(r"\bSUM\s*\(", select_clause):
        if re.search(r"\bORDER\s+BY\b.*?\bLIMIT\s+1\b", su) and not re.match(r"^\s*SUM\s*\(", select_clause):
            if re.search(r"\bASC\s+LIMIT\s+1\b", su):
                return "min"
            return "max"
        return "sum"

    if re.search(r"\bMAX\s*\(", select_clause):
        return "max"
    if re.search(r"\bMIN\s*\(", select_clause):
        return "min"

    # ORDER BY ... DESC/ASC LIMIT 1 -> argmax / argmin (highest/lowest entity)
    if re.search(r"\bORDER\s+BY\b.*?\bDESC\s+LIMIT\s+1\b", su):
        return "max"
    if re.search(r"\bORDER\s+BY\b.*?\bASC\s+LIMIT\s+1\b", su):
        return "min"
    if re.search(r"\bORDER\s+BY\b[^;]*\bLIMIT\s+1\b", su):
        # Default SQL ORDER BY without DESC is ASC
        return "min"

    # Otherwise plain SELECT lookup / list
    return "list"


def classify_op_id_heuristic(op_id: str) -> str:
    """Heuristic operation from tool name only (without SQL)."""
    name = op_id.lower()
    if any(k in name for k in ("percentage", "percent", "ratio", "proportion", "rate_of", "difference")):
        return "other"
    if any(k in name for k in ("_avg_", "avg_", "average", "_mean_")):
        return "avg"
    if any(k in name for k in ("_count_", "count_", "num_of_", "number_of_")):
        return "count"
    if any(k in name for k in ("_sum_", "sum_", "total_")):
        return "sum"
    if any(k in name for k in ("_max_", "max_", "highest", "most_", "largest", "longest", "oldest", "newest", "latest", "top_")):
        return "max"
    if any(k in name for k in ("_min_", "min_", "lowest", "least_", "smallest", "shortest", "earliest", "youngest", "fewest")):
        return "min"
    return "list"


def classify_query_phrasing(query: str) -> str:
    q = query.lower().strip()
    if re.search(r"\b(percent|percentage|proportion|ratio|fraction)\b", q):
        return "percentage_ratio"
    if re.search(r"\b(average|mean|avg)\b", q):
        return "avg"
    if re.search(r"\b(how many|number of|count of|total number)\b", q):
        return "count"
    if re.search(r"\b(total|sum of|combined|in total|altogether)\b", q):
        return "sum"
    if re.search(
        r"\b(highest|maximum|max|most|largest|biggest|longest|oldest|tallest|heaviest|greatest|top\s+\d+|best)\b",
        q,
    ):
        return "max"
    if re.search(
        r"\b(lowest|minimum|min|least|smallest|shortest|youngest|lightest|fewest|earliest|worst)\b",
        q,
    ):
        return "min"
    if re.search(r"\b(list|which|what are|name all|give all|find all|show all|who are)\b", q):
        return "list"
    return "other"


INT_RE = re.compile(r"^[+-]?\d+$")
FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d+|\d+\.\d*|\.\d+)$")
DATE_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$")
YEAR_RE = re.compile(r"^(?:1[5-9]\d{2}|20\d{2})$")
BOOL_STRS = {"true", "false", "yes", "no", "y", "n", "t", "f"}


def classify_value_shape(val: Any) -> str:
    if val is None:
        return "none"
    if isinstance(val, bool):
        return "py_bool"
    if isinstance(val, int):
        return "py_int"
    if isinstance(val, float):
        return "py_float"
    if not isinstance(val, str):
        return f"py_{type(val).__name__}"

    s = val.strip()
    if not s:
        return "str_empty"
    if "%" in s:
        return "str_sql_wildcard"
    if YEAR_RE.match(s):
        return "str_year_int"
    if INT_RE.match(s):
        return "str_int"
    if FLOAT_RE.match(s):
        return "str_float"
    if DATE_RE.match(s):
        return "str_date"
    if s.lower() in BOOL_STRS:
        return "str_bool_like"
    if len(s) <= 3 and s.isupper() and s.isalpha():
        return "str_short_code"
    if " " in s:
        return "str_multi_word"
    return "str_single_word"


def classify_grounding(val: Any, query: str) -> str:
    """Measure how directly a ground-truth argument value appears in the query text."""
    s = str(val).strip()
    if not s:
        return "empty"

    if s in query:
        return "exact_cs"

    s_low = s.lower()
    q_low = query.lower()
    if s_low in q_low:
        return "exact_ci"

    # Check SQL wildcard stripped (%foo%)
    if "%" in s:
        stripped = s.strip("%").strip()
        if stripped and stripped.lower() in q_low:
            return "wildcard_stripped"

    # Numeric equivalence (e.g. 2007.0 vs 2007, 1000 vs 1,000, 1000000 vs 1 million)
    num_val: Optional[float] = None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        num_val = float(val)
    elif INT_RE.match(s) or FLOAT_RE.match(s):
        num_val = float(s)

    if num_val is not None:
        q_nums = re.findall(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?", query)
        for qn in q_nums:
            try:
                if abs(float(qn.replace(",", "")) - num_val) < 1e-6:
                    return "numeric_eq"
            except ValueError:
                pass
        # Check English word numbers for small integers (one..ten, first..tenth)
        word_nums = {
            0: ("zero",),
            1: ("one", "first", "single"),
            2: ("two", "second", "twice", "double"),
            3: ("three", "third", "triple"),
            4: ("four", "fourth"),
            5: ("five", "fifth"),
            6: ("six", "sixth"),
            7: ("seven", "seventh"),
            8: ("eight", "eighth"),
            9: ("nine", "ninth"),
            10: ("ten", "tenth"),
        }
        if num_val.is_integer() and int(num_val) in word_nums:
            for w in word_nums[int(num_val)]:
                if re.search(rf"\b{w}\b", q_low):
                    return "word_number_eq"

    # Punctuation / whitespace normalized match (e.g. hyphen vs space, apostrophe, slash date)
    norm_s = re.sub(r"[^a-z0-9]+", " ", s_low).strip()
    norm_q = re.sub(r"[^a-z0-9]+", " ", q_low).strip()
    if norm_s and len(norm_s) >= 2 and norm_s in norm_q:
        return "punct_norm_eq"

    # Token overlap (for multi-word values where >=50% tokens appear)
    s_tokens = [t for t in norm_s.split() if len(t) >= 3]
    q_tokens = set(norm_q.split())
    if s_tokens and any(t in q_tokens for t in s_tokens):
        return "partial_token_overlap"

    return "ungrounded_implicit"


# ---------------------------------------------------------------------------
# 4. Main EDA runner
# ---------------------------------------------------------------------------

def run_eda(
    splits_path: Path,
    split_name: str,
    gt_dir: Path,
    server_dir: Path,
    out_path: Path,
) -> Dict[str, Any]:
    if split_name not in {"dev", "dev_ablation"}:
        raise ValueError(
            f"Refusing split={split_name!r}: EDA must ONLY run on 'dev' or 'dev_ablation' (never 'holdout')."
        )

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    domains: List[str] = splits[split_name]
    ablation_set = set(splits.get("dev_ablation", []))

    # Self-verify streaming parser on a small dev domain first
    small_dom = "trains" if "trains" in domains else domains[0]
    small_path = gt_dir / f"{small_dom}.json"
    if small_path.exists():
        std_recs = _iter_records_standard(small_path)
        str_recs = _iter_records_streaming(small_path)
        assert std_recs == str_recs, (
            f"Streaming parser mismatch on {small_dom}: std={len(std_recs)} vs stream={len(str_recs)}"
        )

    # Counters
    total_queries = 0
    total_ablation_queries = 0
    domain_stats: Dict[str, Dict[str, Any]] = {}
    matched_endpoints = 0
    missing_endpoints: List[Tuple[str, str]] = []

    sql_op_counter: Counter[str] = Counter()
    op_id_heuristic_counter: Counter[str] = Counter()
    query_phrasing_counter: Counter[str] = Counter()
    phrasing_vs_sql: Dict[str, Counter[str]] = defaultdict(Counter)
    heuristic_vs_sql: Dict[str, Counter[str]] = defaultdict(Counter)
    op_id_prefix_counter: Counter[str] = Counter()

    arg_count_dist: Counter[int] = Counter()
    endpoint_req_vs_opt: Counter[str] = Counter()
    gt_arg_py_type_counter: Counter[str] = Counter()
    schema_type_counter: Counter[str] = Counter()
    value_shape_counter: Counter[str] = Counter()
    shape_vs_schema_type: Dict[str, Counter[str]] = defaultdict(Counter)
    grounding_counter: Counter[str] = Counter()
    param_name_pattern_counter: Counter[str] = Counter()

    query_features: Counter[str] = Counter()
    query_word_lengths: List[int] = []

    # Sample buckets for error/edge-case inspection
    examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    MAX_EX = 25

    def add_ex(bucket: str, entry: Dict[str, Any]) -> None:
        if len(examples[bucket]) < MAX_EX:
            examples[bucket].append(entry)

    for dom in domains:
        gt_path = gt_dir / f"{dom}.json"
        srv_path = server_dir / f"{dom}.py"
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing GT file for dev domain {dom}: {gt_path}")

        records = load_domain_records(gt_path)
        endpoints = parse_server_endpoints(srv_path) if srv_path.exists() else {}

        dom_sql_ops: Counter[str] = Counter()
        dom_arg_total = 0
        dom_arg_ungrounded = 0

        for rec in records:
            total_queries += 1
            if dom in ablation_set:
                total_ablation_queries += 1

            query = rec["query"]
            tcs = rec["tool_call"]
            assert len(tcs) == 1, f"Expected 1 tool call in Task 2, got {len(tcs)} in {dom}/{rec['uuid']}"
            tc = tcs[0]
            op_id = tc["name"]
            arguments = tc.get("arguments") or {}

            # Query lexical features
            words = query.split()
            query_word_lengths.append(len(words))
            if "'" in query or '"' in query:
                query_features["has_quotes"] += 1
            if re.search(r"\d", query):
                query_features["has_digits"] += 1
            if re.search(r"\bbetween\b.+\band\b|\bfrom\b.+\bto\b", query, re.IGNORECASE):
                query_features["has_range_phrase"] += 1
            if re.search(r"\b(more than|greater than|less than|fewer than|at least|at most|above|below|over|under|before|after)\b", query, re.IGNORECASE):
                query_features["has_comparison_phrase"] += 1
            if re.search(r"\b(not|except|excluding|without|never|no\s+\w+)\b", query, re.IGNORECASE):
                query_features["has_negation_phrase"] += 1

            # Prefix of operation_id
            parts = op_id.split("_")
            prefix = "_".join(parts[:2]) if len(parts) >= 2 else op_id
            op_id_prefix_counter[prefix] += 1

            ep = endpoints.get(op_id)
            if ep is not None:
                matched_endpoints += 1
                sql_op = classify_sql_operation(ep["sql"], op_id)
                for p_name, p_meta in ep["params"].items():
                    endpoint_req_vs_opt["required" if p_meta["required"] else "optional"] += 1
            else:
                missing_endpoints.append((dom, op_id))
                sql_op = "unknown_no_ep"

            heur_op = classify_op_id_heuristic(op_id)
            phr_op = classify_query_phrasing(query)

            sql_op_counter[sql_op] += 1
            dom_sql_ops[sql_op] += 1
            op_id_heuristic_counter[heur_op] += 1
            query_phrasing_counter[phr_op] += 1
            phrasing_vs_sql[phr_op][sql_op] += 1
            heuristic_vs_sql[heur_op][sql_op] += 1

            if phr_op == "count" and sql_op == "sum":
                add_ex("how_many_is_sum", {"domain": dom, "query": query, "op_id": op_id, "sql": ep["sql"] if ep else ""})
            if sql_op == "percentage_ratio":
                add_ex("percentage_ratio", {"domain": dom, "query": query, "op_id": op_id, "args": arguments})
            if heur_op != sql_op and sql_op != "percentage_ratio":
                add_ex("heuristic_vs_sql_diff", {"domain": dom, "query": query, "op_id": op_id, "heur": heur_op, "sql_op": sql_op})

            arg_count_dist[len(arguments)] += 1

            # Parameter name patterns
            arg_names = list(arguments.keys())
            if any(re.search(r"(?:^|_)(start|min|from|lower|begin)", n.lower()) for n in arg_names) and any(
                re.search(r"(?:^|_)(end|max|to|upper|finish)", n.lower()) for n in arg_names
            ):
                param_name_pattern_counter["range_pair_query"] += 1
            if any(re.search(r"[a-z_]1$", n.lower()) for n in arg_names) and any(
                re.search(r"[a-z_]2$", n.lower()) for n in arg_names
            ):
                param_name_pattern_counter["numbered_pair_query"] += 1

            for p_name, p_val in arguments.items():
                dom_arg_total += 1
                py_t = "NoneType" if p_val is None else type(p_val).__name__
                gt_arg_py_type_counter[py_t] += 1

                shape = classify_value_shape(p_val)
                value_shape_counter[shape] += 1

                s_type = "unknown"
                if ep is not None and p_name in ep["params"]:
                    s_type = ep["params"][p_name]["schema_type"]
                schema_type_counter[s_type] += 1
                shape_vs_schema_type[shape][s_type] += 1

                g = classify_grounding(p_val, query)
                grounding_counter[g] += 1

                if g == "ungrounded_implicit":
                    dom_arg_ungrounded += 1
                    add_ex(
                        "ungrounded_implicit",
                        {
                            "domain": dom,
                            "query": query,
                            "op_id": op_id,
                            "param": p_name,
                            "value": p_val,
                            "schema_type": s_type,
                        },
                    )
                elif g == "wildcard_stripped":
                    add_ex(
                        "wildcard_stripped",
                        {
                            "domain": dom,
                            "query": query,
                            "op_id": op_id,
                            "param": p_name,
                            "value": p_val,
                        },
                    )
                elif g == "word_number_eq":
                    add_ex(
                        "word_number_eq",
                        {
                            "domain": dom,
                            "query": query,
                            "op_id": op_id,
                            "param": p_name,
                            "value": p_val,
                            "schema_type": s_type,
                        },
                    )

                if shape in {"str_year_int", "str_int"} and s_type == "str":
                    add_ex(
                        "numeric_value_but_str_schema",
                        {
                            "domain": dom,
                            "query": query,
                            "op_id": op_id,
                            "param": p_name,
                            "value": p_val,
                            "schema_type": s_type,
                        },
                    )
                if shape == "str_bool_like":
                    add_ex(
                        "bool_like_values",
                        {
                            "domain": dom,
                            "query": query,
                            "op_id": op_id,
                            "param": p_name,
                            "value": p_val,
                            "schema_type": s_type,
                        },
                    )

        domain_stats[dom] = {
            "queries": len(records),
            "apis_in_server": len(endpoints),
            "in_dev_ablation": dom in ablation_set,
            "total_args": dom_arg_total,
            "ungrounded_args": dom_arg_ungrounded,
            "ungrounded_pct": round(100.0 * dom_arg_ungrounded / dom_arg_total, 2) if dom_arg_total else 0.0,
            "sql_ops": dict(dom_sql_ops),
        }

    total_args = sum(gt_arg_py_type_counter.values())
    sorted_lens = sorted(query_word_lengths)
    summary = {
        "split": split_name,
        "num_domains": len(domains),
        "total_queries": total_queries,
        "dev_ablation_queries_covered": total_ablation_queries,
        "matched_endpoints": matched_endpoints,
        "missing_endpoints_count": len(missing_endpoints),
        "missing_endpoints_sample": missing_endpoints[:10],
        "total_gt_arguments": total_args,
        "avg_args_per_query": round(total_args / total_queries, 3) if total_queries else 0.0,
        "query_word_length": {
            "min": sorted_lens[0] if sorted_lens else 0,
            "median": sorted_lens[len(sorted_lens) // 2] if sorted_lens else 0,
            "p90": sorted_lens[int(len(sorted_lens) * 0.9)] if sorted_lens else 0,
            "max": sorted_lens[-1] if sorted_lens else 0,
        },
        "query_features": {
            k: {"count": v, "pct": round(100.0 * v / total_queries, 2)}
            for k, v in query_features.items()
        },
        "arg_count_distribution": {
            str(k): {"count": v, "pct": round(100.0 * v / total_queries, 2)}
            for k, v in sorted(arg_count_dist.items())
        },
        "endpoint_param_required_vs_optional": dict(endpoint_req_vs_opt),
        "param_name_patterns": dict(param_name_pattern_counter),
        "sql_operation_distribution": {
            k: {"count": v, "pct": round(100.0 * v / total_queries, 2)}
            for k, v in sql_op_counter.most_common()
        },
        "op_id_heuristic_distribution": {
            k: {"count": v, "pct": round(100.0 * v / total_queries, 2)}
            for k, v in op_id_heuristic_counter.most_common()
        },
        "query_phrasing_distribution": {
            k: {"count": v, "pct": round(100.0 * v / total_queries, 2)}
            for k, v in query_phrasing_counter.most_common()
        },
        "phrasing_vs_sql_matrix": {k: dict(v) for k, v in phrasing_vs_sql.items()},
        "heuristic_vs_sql_matrix": {k: dict(v) for k, v in heuristic_vs_sql.items()},
        "top_25_op_id_prefixes": op_id_prefix_counter.most_common(25),
        "gt_arg_raw_python_types": dict(gt_arg_py_type_counter),
        "fastapi_schema_types": {
            k: {"count": v, "pct": round(100.0 * v / total_args, 2)}
            for k, v in schema_type_counter.most_common()
        },
        "value_shape_distribution": {
            k: {"count": v, "pct": round(100.0 * v / total_args, 2)}
            for k, v in value_shape_counter.most_common()
        },
        "value_shape_vs_fastapi_schema_type": {
            k: dict(v) for k, v in shape_vs_schema_type.items()
        },
        "grounding_distribution": {
            k: {"count": v, "pct": round(100.0 * v / total_args, 2)}
            for k, v in grounding_counter.most_common()
        },
        "per_domain": domain_stats,
        "examples": dict(examples),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def print_summary(s: Dict[str, Any]) -> None:
    print(f"=== VAKRA TASK 2 DEV-SET EDA ({s['split']}: {s['num_domains']} domains, {s['total_queries']} queries) ===")
    print(f"Matched FastAPI endpoints: {s['matched_endpoints']}/{s['total_queries']} (missing={s['missing_endpoints_count']})")
    print(f"Total GT arguments: {s['total_gt_arguments']} (avg {s['avg_args_per_query']}/query)")
    print(f"Endpoint params required vs optional: {s['endpoint_param_required_vs_optional']}")
    print(f"Param name patterns: {s['param_name_patterns']}")
    print(f"Query word length: {s['query_word_length']}")
    print(f"Query features: {s['query_features']}")

    print("\n--- Arg Count per Query ---")
    for k, v in s["arg_count_distribution"].items():
        print(f"  {k} args: {v['count']:4d} ({v['pct']:5.2f}%)")

    print("\n--- SQL-derived Operation Distribution ---")
    for k, v in s["sql_operation_distribution"].items():
        print(f"  {k:18s}: {v['count']:4d} ({v['pct']:5.2f}%)")

    print("\n--- Query Phrasing vs SQL Operation ---")
    for phr, row in sorted(s["phrasing_vs_sql_matrix"].items()):
        print(f"  phr={phr:18s} -> {dict(sorted(row.items(), key=lambda x: -x[1]))}")

    print("\n--- GT Raw Python Types in output/*.json ---")
    print(" ", s["gt_arg_raw_python_types"])

    print("\n--- FastAPI OpenAPI Schema Types (on GT called params) ---")
    for k, v in s["fastapi_schema_types"].items():
        print(f"  {k:12s}: {v['count']:4d} ({v['pct']:5.2f}%)")

    print("\n--- Value Shape vs FastAPI Schema Type ---")
    for shape, row in sorted(s["value_shape_vs_fastapi_schema_type"].items(), key=lambda x: -sum(x[1].values())):
        tot = sum(row.values())
        print(f"  {shape:18s} (n={tot:4d}) -> {dict(sorted(row.items(), key=lambda x: -x[1]))}")

    print("\n--- Grounding of GT Param Values in Query Text ---")
    for k, v in s["grounding_distribution"].items():
        print(f"  {k:22s}: {v['count']:4d} ({v['pct']:5.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA strictly on VAKRA Task 2 Dev-Set.")
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--split", choices=["dev", "dev_ablation"], default="dev")
    parser.add_argument("--gt-dir", type=Path, default=DEFAULT_GT_DIR)
    parser.add_argument("--server-dir", type=Path, default=DEFAULT_SERVER_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    summary = run_eda(
        splits_path=args.splits,
        split_name=args.split,
        gt_dir=args.gt_dir,
        server_dir=args.server_dir,
        out_path=args.output,
    )
    print_summary(summary)
    print(f"\nSaved full EDA report to: {args.output}")


if __name__ == "__main__":
    main()
