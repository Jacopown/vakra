"""Structured Query Parser for VAKRA Task 2 (Large-Scale Tool Selection).

Shared team contract (see ``docs/execution_plan_task2.md`` Section 3):
    ``.parse(query: str) -> dict | None``

When enabled and successful, returns a plain JSON-serializable dict matching:
    {
        "operation": "avg | count | sum | min | max | list | other",
        "target_output": ["..."],
        "params": [
            {"hint": "...", "value": "...", "type": "int | float | str | bool"}
        ],
    }

When disabled or if parsing/validation/LLM call fails for any reason, returns
``None`` and logs a warning so downstream consumers (``scorers.py``,
``hybrid_shortlister.py``, ``tool_executor.py``) never crash.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

OperationType = Literal["avg", "count", "sum", "min", "max", "list", "other"]
ParamType = Literal["int", "float", "str", "bool"]
ParamValue = Union[bool, int, float, str]

OPERATION_VALUES: Tuple[str, ...] = (
    "avg",
    "count",
    "sum",
    "min",
    "max",
    "list",
    "other",
)
PARAM_TYPE_VALUES: Tuple[str, ...] = ("int", "float", "str", "bool")


class ParsedParam(BaseModel):
    """A single filter/parameter extracted from the natural-language query."""

    model_config = ConfigDict(extra="forbid")

    hint: str = Field(
        ...,
        min_length=1,
        description="Semantic role or likely column/parameter name (e.g. 'year', 'city', 'limit').",
    )
    value: ParamValue = Field(
        ...,
        description="Literal or normalized scalar value extracted from the query.",
    )
    type: ParamType = Field(
        ...,
        description="Inferred scalar type: one of 'int', 'float', 'str', 'bool'.",
    )

    @field_validator("hint")
    @classmethod
    def _strip_hint(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if not cleaned:
            raise ValueError("hint must be a non-empty string")
        return cleaned

    @field_validator("value")
    @classmethod
    def _clean_value(cls, v: ParamValue) -> ParamValue:
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                raise ValueError("string parameter value must not be empty")
            return cleaned
        return v


class ParsedQuery(BaseModel):
    """Canonical structured representation of a VAKRA Task 2 natural-language query."""

    model_config = ConfigDict(extra="forbid")

    operation: OperationType = Field(
        ...,
        description="Primary aggregation or retrieval operation requested by the query.",
    )
    target_output: List[str] = Field(
        default_factory=list,
        description="Entity or attribute names requested as the output of the query.",
    )
    params: List[ParsedParam] = Field(
        default_factory=list,
        description="Explicit filter/limit values mentioned in the query.",
    )

    @field_validator("target_output")
    @classmethod
    def _clean_target_output(cls, items: List[str]) -> List[str]:
        cleaned: List[str] = []
        seen = set()
        for item in items:
            s = " ".join(str(item).strip().split())
            if s and s.lower() not in seen:
                seen.add(s.lower())
                cleaned.append(s)
        return cleaned

    def to_contract_dict(self) -> Dict[str, Any]:
        """Return a plain dict strictly adhering to the shared team contract."""
        return self.model_dump(mode="python")

    @classmethod
    def validate_contract(cls, data: Any) -> "ParsedQuery":
        """Validate a dict or ParsedQuery instance against the shared schema."""
        if isinstance(data, cls):
            return data
        return cls.model_validate(data)

    @classmethod
    def json_schema_strict(cls) -> Dict[str, Any]:
        """Return a strict JSON Schema compatible with OpenAI & llama-server GBNF."""
        return {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": list(OPERATION_VALUES),
                },
                "target_output": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "params": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "hint": {"type": "string"},
                            "value": {
                                "anyOf": [
                                    {"type": "string"},
                                    {"type": "integer"},
                                    {"type": "number"},
                                    {"type": "boolean"},
                                ]
                            },
                            "type": {
                                "type": "string",
                                "enum": list(PARAM_TYPE_VALUES),
                            },
                        },
                        "required": ["hint", "value", "type"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["operation", "target_output", "params"],
            "additionalProperties": False,
        }


class QueryParser(ABC):
    """Abstract base class for Task 2 query parsers with caching & safe fallback.

    Subclasses implement ``_parse_impl(query)`` and automatically inherit:
    - ``enabled=False`` bypass (returns ``None`` immediately);
    - defensive error catching (any exception/ValidationError -> logs warning, returns ``None``);
    - deterministic on-disk JSON cache keyed by ``sha256(cache_namespace + query)``;
    - latency & cache instrumentation via ``parse_with_meta()``.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        cache_path: Optional[Union[str, Path]] = None,
        cache_namespace: str = "base",
        auto_flush_every: int = 1,
    ) -> None:
        self.enabled = enabled
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.cache_namespace = cache_namespace
        self.auto_flush_every = max(1, int(auto_flush_every))

        self._cache: Dict[str, Any] = {}
        self._dirty_writes = 0
        self._cache_hits = 0
        self._cache_misses = 0

        if self.cache_path is not None:
            self._load_cache()

    @property
    def cache_stats(self) -> Dict[str, int]:
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "entries": len(self._cache),
        }

    def _cache_key(self, query: str) -> str:
        payload = f"{self.cache_namespace}\0{query}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _load_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._cache = raw
        except Exception as exc:
            logger.warning(
                "QueryParser failed to load cache from %s (%s); starting empty.",
                self.cache_path,
                exc,
            )
            self._cache = {}

    def save_cache(self) -> None:
        """Persist in-memory cache entries to disk (atomic temp-file swap)."""
        if self.cache_path is None or self._dirty_writes == 0:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(self._cache, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self.cache_path)
            self._dirty_writes = 0
        except Exception as exc:
            logger.warning(
                "QueryParser failed to save cache to %s: %s", self.cache_path, exc
            )

    def _record_cache(self, key: str, value: Optional[Dict[str, Any]]) -> None:
        if self.cache_path is None:
            return
        self._cache[key] = value
        self._dirty_writes += 1
        if self._dirty_writes >= self.auto_flush_every:
            self.save_cache()

    @abstractmethod
    def _parse_impl(
        self, query: str
    ) -> Optional[Union[ParsedQuery, Dict[str, Any]]]:
        """Backend-specific parsing logic. May raise exceptions or return None."""

    def parse_with_meta(
        self, query: str
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Parse ``query`` and return ``(parsed_dict_or_none, metadata)``."""
        t0 = time.perf_counter()
        meta: Dict[str, Any] = {
            "enabled": self.enabled,
            "cache_hit": False,
            "schema_valid": False,
            "error": None,
            "latency_ms": 0.0,
        }

        if not self.enabled:
            meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
            return None, meta

        if not isinstance(query, str) or not query.strip():
            meta["error"] = "empty_query"
            meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
            return None, meta

        key = self._cache_key(query)
        if self.cache_path is not None and key in self._cache:
            cached = self._cache[key]
            self._cache_hits += 1
            meta["cache_hit"] = True
            if cached is None:
                meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
                return None, meta
            try:
                validated = ParsedQuery.validate_contract(cached)
                meta["schema_valid"] = True
                meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
                return validated.to_contract_dict(), meta
            except ValidationError as exc:
                logger.warning("Invalid cached entry for key=%s: %s", key[:12], exc)
                # Fall through and recompute

        self._cache_misses += 1
        try:
            raw = self._parse_impl(query)
            if raw is None:
                meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
                return None, meta
            validated = ParsedQuery.validate_contract(raw)
            out = validated.to_contract_dict()
            self._record_cache(key, out)
            meta["schema_valid"] = True
            meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
            return out, meta
        except Exception as exc:
            logger.warning(
                "QueryParser (%s) failed on query %.120r: %s: %s",
                type(self).__name__,
                query,
                type(exc).__name__,
                exc,
            )
            meta["error"] = f"{type(exc).__name__}: {exc}"
            meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0
            return None, meta

    def parse(self, query: str) -> Optional[Dict[str, Any]]:
        """Public shared contract: parse query or return None on disable/error."""
        parsed, _ = self.parse_with_meta(query)
        return parsed

    def __enter__(self) -> "QueryParser":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.save_cache()


class NullQueryParser(QueryParser):
    """No-op parser that always returns None (ablation 'off' baseline & dry-run)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("cache_namespace", "null")
        super().__init__(**kwargs)

    def _parse_impl(self, query: str) -> None:
        return None


class EmptyQueryParser(QueryParser):
    """Minimal schema-valid stub returning empty params and operation='other'."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("cache_namespace", "empty")
        super().__init__(**kwargs)

    def _parse_impl(self, query: str) -> ParsedQuery:
        return ParsedQuery(operation="other", target_output=[], params=[])


# ---------------------------------------------------------------------------
# Deterministic helpers (shared between S3 RuleBasedQueryParser & S4 Hybrid)
# ---------------------------------------------------------------------------

_INT_LITERAL_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_LITERAL_RE = re.compile(r"^[+-]?(?:\d+\.\d+|\.\d+)$")
_YEAR_RE = re.compile(r"^(?:1[5-9]\d{2}|20\d{2})$")

_RULE_WORD_NUMBERS: Dict[str, int] = {
    "zero": 0,
    "one": 1,
    "first": 1,
    "single": 1,
    "once": 1,
    "two": 2,
    "second": 2,
    "twice": 2,
    "double": 2,
    "three": 3,
    "third": 3,
    "triple": 3,
    "four": 4,
    "fourth": 4,
    "five": 5,
    "fifth": 5,
    "six": 6,
    "sixth": 6,
    "seven": 7,
    "seventh": 7,
    "eight": 8,
    "eighth": 8,
    "nine": 9,
    "ninth": 9,
    "ten": 10,
    "tenth": 10,
}

_ACRONYM_STOPWORDS = {
    "ID",
    "IDS",
    "NO",
    "OR",
    "AND",
    "IN",
    "ON",
    "OF",
    "TO",
    "BY",
    "AT",
    "AS",
    "IS",
    "IT",
    "IF",
    "AN",
    "THE",
    "FOR",
    "ALL",
    "NOT",
    "WHO",
    "HOW",
    "ARE",
    "WAS",
    "HAS",
    "HAD",
    "DID",
}

_URL_RE = re.compile(r"https?://[^\s\"'<>?,;]+")
_DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{4})\b"
)
_SEASON_RANGE_RE = re.compile(r"\b((?:19|20)\d{2}-(?:19|20)\d{2})\b")
_DOUBLE_QUOTED_RE = re.compile(r'"([^"]{1,160})"')
_SINGLE_QUOTED_RE = re.compile(r"(?<![A-Za-z0-9])'([^']{1,160})'(?![A-Za-z0-9])")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_./-])([+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)(?![A-Za-z0-9_/\-])(?!\.\d)")
_ORDINAL_DIGIT_RE = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,5})\b")

# Word-number only in quantitative/ordinal contexts (avoids false hits like "one of the")
_QUANT_WORD_NUM_RE = re.compile(
    r"\b(?:top|any|at\s+least|at\s+most|more\s+than|less\s+than|fewer\s+than|over|under|"
    r"have|has|had|with|in|for|the)\s+"
    r"(zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b"
    r"|\b(twice|once|triple)\b",
    re.IGNORECASE,
)


def infer_scalar_type_and_value(raw_val: Any) -> Tuple[ParamValue, ParamType]:
    """Deterministically normalize a scalar value and infer its contract ParamType."""
    if isinstance(raw_val, bool):
        return raw_val, "bool"
    if isinstance(raw_val, int):
        return raw_val, "int"
    if isinstance(raw_val, float):
        if raw_val.is_integer():
            return int(raw_val), "int"
        return raw_val, "float"

    s = str(raw_val).strip()
    s_no_comma = s.replace(",", "") if re.match(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$", s) else s

    if _INT_LITERAL_RE.match(s_no_comma):
        # Preserve leading-zero numeric codes (e.g. "07") as str
        digits_only = s_no_comma.lstrip("+-")
        if len(digits_only) > 1 and digits_only.startswith("0"):
            return s, "str"
        return int(s_no_comma), "int"
    if _FLOAT_LITERAL_RE.match(s_no_comma):
        return float(s_no_comma), "float"
    if s.lower() in {"true", "false"}:
        return (s.lower() == "true"), "bool"
    return s, "str"


def detect_operation_rules(query: str) -> OperationType:
    """Domain-agnostic keyword/regex classifier for the 7 contract operations."""
    q = " ".join(query.lower().strip().split())

    # 1. Percentage / ratio / proportion / arithmetic difference -> 'other'
    if re.search(
        r"\b(percentage|proportion|ratio|fraction|probability|possibility)\b"
        r"|\b(what|how\s+many)\s+percent\b"
        r"|\bpercent\s+(more|less|of)\b"
        r"|\bin\s+percentage\b"
        r"|\bdifference\s+(between|of|in)\b",
        q,
    ):
        return "other"

    # 2. Average / mean -> 'avg'
    if re.search(r"\b(average|mean|avg)\b", q):
        # Distinguish "highest average house value" (max of an avg column) vs "what is the average ..."
        if re.search(
            r"\b(highest|largest|most|maximum|max)\s+(?:average|mean)\b", q
        ):
            return "max"
        if re.search(
            r"\b(lowest|smallest|least|minimum|min)\s+(?:average|mean)\b", q
        ):
            return "min"
        return "avg"

    # 3. Count -> 'count' (unless explicitly asking for a total sum of a measurable quantity)
    if re.search(
        r"\b(how\s+many|in\s+how\s+many|number\s+of|total\s+number\s+of|count\s+of)\b",
        q,
    ):
        if re.search(r"\bhow\s+many\s+total\b|\bin\s+total\b", q) and re.search(
            r"\b(units|minutes|points|goals|wins|losses|wheels|dollars|sales|revenue|hours|seconds|yards|miles|followers)\b",
            q,
        ):
            return "sum"
        # "How many X ...? Indicate their names/list..." -> still count unless no count question
        return "count"

    # 4. Sum -> 'sum'
    if re.search(
        r"\b(sum\s+of|total\s+(?:amount|sum|number\s+of\s+units|units|sales|revenue|points|minutes|price|cost|salary|weight|height|score|population|duration|goals|wins|downloads|views|clicks|votes|followers|quantity|quantities|wheels|students|distance|area))\b"
        r"|\b(altogether|combined\s+total|in\s+total)\b",
        q,
    ):
        return "sum"

    # 5. Extremum: max vs min
    max_pat = (
        r"\b(highest|maximum|max|most|largest|biggest|longest|oldest|tallest|"
        r"heaviest|greatest|best|bestseller|newest|latest|richest|widest|deepest|"
        r"top\s+(?:\d+|two|three|four|five|six|seven|eight|nine|ten))\b"
    )
    min_pat = (
        r"\b(lowest|minimum|min|least|smallest|shortest|youngest|lightest|"
        r"fewest|earliest|worst|cheapest|fastest|lowest-priced|least\s+used|"
        r"bottom\s+(?:\d+|two|three|four|five|ten))\b"
    )
    # Ignore "minimum/maximum <metric> is less/more than X" when used purely as a filter column name
    has_min_filter_col = bool(
        re.search(
            r"\b(?:min|minimum|max|maximum)\s+(?:temperature|humidity|wind|speed|price|rating|score|age|year|value)\s+(?:is|was|of|over|under|less|more|above|below|greater|at\s+least|at\s+most)\b",
            q,
        )
    )
    has_max = bool(re.search(max_pat, q)) and not (
        has_min_filter_col and not re.search(r"\b(highest|most|largest|biggest|longest|oldest|top\s+\d+)\b", q)
    )
    has_min = bool(re.search(min_pat, q)) and not (
        has_min_filter_col and not re.search(r"\b(lowest|least|smallest|shortest|youngest|earliest|worst)\b", q)
    )

    # Check "greatest decline" -> min
    if re.search(r"\bgreatest\s+decline\b|\blargest\s+drop\b", q):
        return "min"

    if has_max and has_min:
        return "other"
    if has_max:
        return "max"
    if has_min:
        return "min"

    # 6. Plain retrieval / list -> 'list'
    if re.search(
        r"\b(list|which|what|who|where|when|name|give|find|show|provide|"
        r"indicate|enumerate|tell|state|write\s+down|identify|get|retrieve)\b",
        q,
    ):
        return "list"

    return "other"


def extract_target_output_rules(query: str) -> List[str]:
    """Lightweight regex extraction of the primary requested output phrase."""
    patterns = [
        r"(?:how\s+many)\s+([A-Za-z][A-Za-z0-9_\s-]{1,40}?)(?:\s+(?:are|were|did|do|does|have|has|had|in|on|of|from|with|who|that|which|whose)\b|[?.!,])",
        r"(?:average|mean|total|sum|percentage|ratio|number|count)\s+of\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_\s-]{1,40}?)(?:\s+(?:for|of|in|on|from|with|who|that|which|by|among|between)\b|[?.!,])",
        r"(?:list|name|give|find|show|provide|indicate|enumerate|state|tell|identify)\s+(?:me\s+)?(?:out\s+)?(?:all\s+)?(?:the\s+)?([A-Za-z][A-Za-z0-9_\s-]{1,40}?)(?:\s+(?:of|for|in|on|from|with|who|that|which|whose|where|by)\b|[?.!,])",
        r"(?:what|which)\s+(?:is|are|was|were)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_\s-]{1,40}?)(?:\s+(?:of|for|in|on|from|with|who|that|which|whose|where|by)\b|[?.!,])",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            cand = " ".join(m.group(1).strip().split())
            if cand and len(cand) >= 2:
                return [cand]
    return []


def _infer_hint_from_context(query: str, start: int, end: int, val: ParamValue, ptype: ParamType) -> str:
    """Infer a short semantic parameter hint from the words surrounding [start:end]."""
    left = query[max(0, start - 45) : start].strip()
    right = query[end : min(len(query), end + 30)].strip()
    left_low = left.lower()
    right_low = right.lower()

    if isinstance(val, str) and val.startswith(("http://", "https://")):
        return "url"
    if isinstance(val, str) and _DATE_RE.fullmatch(val):
        return "date"
    if isinstance(val, str) and _SEASON_RANGE_RE.fullmatch(val):
        return "season"

    if ptype == "int" and isinstance(val, int) and 1500 <= val <= 2099:
        if re.search(r"\b(from|between|since|after)\s*$", left_low):
            return "start_year"
        if re.search(r"\b(to|and|until|before)\s*$", left_low):
            return "end_year"
        if re.search(r"\b(in|year|during|season)\s*$", left_low) or re.search(r"^\s*(season|year)\b", right_low):
            return "year"

    if re.search(r"\b(top|any|first|last|limit)\s*$", left_low):
        return "limit"
    if re.search(r"\b(id|no\.?|number|#)\s*$", left_low):
        # Capture preceding noun if available (e.g. "train no." -> "train_id")
        m_noun = re.search(r"([a-z]+)\s+(?:id|no\.?|number|#)\s*$", left_low)
        if m_noun and m_noun.group(1) not in {"the", "a", "an", "with", "of", "for", "whose", "is"}:
            return f"{m_noun.group(1)}_id"
        return "id"

    if re.search(r"\b(more\s+than|greater\s+than|over|above|at\s+least|no\s+less\s+than)\s*$", left_low):
        return "min_value"
    if re.search(r"\b(less\s+than|fewer\s+than|under|below|at\s+most|no\s+more\s+than)\s*$", left_low):
        return "max_value"

    # Generic noun right before quoted/numeric value (e.g. "journal", "city", "team", "movie")
    m_prev = re.search(r"\b([a-z][a-z0-9_]{2,20})\s*(?:is|was|of|=|:|named|called|titled|tagged|as)?\s*$", left_low)
    if m_prev and m_prev.group(1) not in {
        "the", "and", "for", "with", "from", "that", "which", "whose", "where",
        "have", "has", "had", "were", "was", "are", "been", "than", "into",
        "about", "under", "over", "between", "among", "during", "after", "before",
    }:
        return m_prev.group(1)

    if ptype == "str" and isinstance(val, str) and val.isupper() and 2 <= len(val) <= 5:
        return "code"
    if ptype in {"int", "float"}:
        m_next = re.match(r"^\s*([a-z][a-z0-9_]{2,20})\b", right_low)
        if m_next and m_next.group(1) not in {"and", "the", "for", "with", "that", "who", "was", "were", "are", "have"}:
            return m_next.group(1)
        return "number"
    return "value"


class RuleBasedQueryParser(QueryParser):
    """Lightweight deterministic baseline parser (zero LLM, <1 ms latency).

    Extracts:
    - ``operation`` via domain-agnostic keyword/regex rules;
    - ``target_output`` via simple syntactic noun-phrase templates;
    - ``params`` via ordered non-overlapping span extraction (URLs, dates,
      season ranges, quoted strings, numbers/ordinals, contextual word numbers,
      and short uppercase codes) with deterministic type inference.
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("cache_namespace", "rule_based_v1")
        super().__init__(**kwargs)

    def _parse_impl(self, query: str) -> ParsedQuery:
        operation = detect_operation_rules(query)
        target_output = extract_target_output_rules(query)
        params = self._extract_params(query)
        return ParsedQuery(
            operation=operation,
            target_output=target_output,
            params=params,
        )

    def _extract_params(self, query: str) -> List[ParsedParam]:
        used_spans: List[Tuple[int, int]] = []
        extracted: List[Tuple[int, ParsedParam]] = []

        def overlaps(s: int, e: int) -> bool:
            return any(not (e <= us or s >= ue) for us, ue in used_spans)

        def add_span(s: int, e: int, raw_val: Any, forced_type: Optional[ParamType] = None, forced_hint: Optional[str] = None) -> None:
            if overlaps(s, e):
                return
            if forced_type is not None:
                val: ParamValue = str(raw_val).strip() if forced_type == "str" else raw_val
                ptype: ParamType = forced_type
            else:
                val, ptype = infer_scalar_type_and_value(raw_val)
            if isinstance(val, str) and not val:
                return
            hint = forced_hint or _infer_hint_from_context(query, s, e, val, ptype)
            used_spans.append((s, e))
            extracted.append((s, ParsedParam(hint=hint, value=val, type=ptype)))

        # 1. URLs
        for m in _URL_RE.finditer(query):
            url = m.group(0).rstrip(".,;:?!)")
            add_span(m.start(), m.start() + len(url), url, forced_type="str", forced_hint="url")

        # 2. Double-quoted and single-quoted strings
        for m in _DOUBLE_QUOTED_RE.finditer(query):
            add_span(m.start(), m.end(), m.group(1))
        for m in _SINGLE_QUOTED_RE.finditer(query):
            add_span(m.start(), m.end(), m.group(1))

        # 3. Explicit dates (YYYY-MM-DD, YYYY/MM/DD, M/D/YYYY)
        for m in _DATE_RE.finditer(query):
            add_span(m.start(), m.end(), m.group(0), forced_type="str", forced_hint="date")

        # 4. Season ranges like 2000-2001
        for m in _SEASON_RANGE_RE.finditer(query):
            add_span(m.start(), m.end(), m.group(1), forced_type="str", forced_hint="season")

        # 5. Numeric literals (including comma-formatted integers and floats)
        for m in _NUMBER_RE.finditer(query):
            add_span(m.start(1), m.end(1), m.group(1))

        # 6. Digit ordinals (e.g. "9th", "185th", "1st")
        for m in _ORDINAL_DIGIT_RE.finditer(query):
            add_span(m.start(), m.end(), int(m.group(1)), forced_type="int")

        # 7. Contextual English word numbers (e.g. "top five", "first episode", "twice")
        for m in _QUANT_WORD_NUM_RE.finditer(query):
            word = (m.group(1) or m.group(2) or "").lower()
            if word in _RULE_WORD_NUMBERS:
                g_idx = 1 if m.group(1) else 2
                # Skip phrases like "one of the" or "in one of"
                tail = query[m.end(g_idx) : m.end(g_idx) + 10].lower()
                if word == "one" and re.match(r"^\s+of\b", tail):
                    continue
                add_span(m.start(g_idx), m.end(g_idx), _RULE_WORD_NUMBERS[word], forced_type="int")

        # 8. Short uppercase codes/acronyms (e.g. CA, USA, BOS, INFN, NHL)
        for m in _ACRONYM_RE.finditer(query):
            tok = m.group(1)
            if tok in _ACRONYM_STOPWORDS:
                continue
            add_span(m.start(1), m.end(1), tok, forced_type="str")

        extracted.sort(key=lambda x: x[0])
        return [p for _, p in extracted]


def create_query_parser(backend: str = "none", **kwargs: Any) -> QueryParser:
    """Factory for instantiating a QueryParser backend by name.

    Supported backends:
    - ``"none"`` / ``"off"`` / ``"null"`` -> ``NullQueryParser``
    - ``"empty"`` -> ``EmptyQueryParser``
    - ``"rule_based"`` / ``"rules"`` -> ``RuleBasedQueryParser``
    """
    name = (backend or "none").strip().lower()
    if name in {"none", "off", "null"}:
        return NullQueryParser(**kwargs)
    if name == "empty":
        return EmptyQueryParser(**kwargs)
    if name in {"rule_based", "rules"}:
        return RuleBasedQueryParser(**kwargs)
    raise ValueError(
        f"Unknown query parser backend: {backend!r}. "
        "Available backends: 'none', 'empty', 'rule_based'."
    )
