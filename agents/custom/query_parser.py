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
import os
import re
import time
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from dotenv import load_dotenv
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


# ---------------------------------------------------------------------------
# S4: Versioned Prompts, LLMQueryParser & HybridQueryParser
# ---------------------------------------------------------------------------

DEFAULT_PROMPT_VERSION = "v3"

_SYSTEM_PROMPT_V1 = """\
You are a strict structured query parser for database API selection.
Given a natural-language question, output a JSON object matching the exact schema:
{
  "operation": "avg | count | sum | min | max | list | other",
  "target_output": ["..."],
  "params": [{"hint": "...", "value": ..., "type": "int | float | str | bool"}]
}

Rules for "operation":
- "count": counting records/entities (e.g. "How many users/papers/cars...?", "number of ...").
- "sum": summing a numeric attribute/quantity (e.g. "total units/points/goals/wheels/minutes/sales", "How many units/goals/wheels...").
- "avg": average or mean value.
- "max": maximum value, highest/most/largest/oldest/longest/best item, or top-N ranking.
- "min": minimum value, lowest/least/smallest/youngest/earliest/worst item, or bottom-N ranking.
- "list": retrieving records, names, IDs, or attributes without aggregation or extremum.
- "other": percentages, ratios, proportions, probabilities, arithmetic differences between two groups, or dual max+min questions.

Rules for "target_output":
- List 1 to 3 concise noun phrases naming what the question asks to return (e.g. ["employees"], ["phone number", "address"]).

Rules for "params":
- Extract ONLY explicit filter values, entity names, dates, numbers, codes, or explicit limits (e.g. "top 3" -> 3, "any five" -> 5) that actually appear in the question.
- NEVER put the requested output entity or column name itself into "params" (e.g. in "How many coaches worked in 2007?", "coaches" belongs in "target_output", NOT in "params").
- NEVER invent, guess, or infer implicit database codes, abbreviations, or boolean defaults not explicitly written in the question.
- If the question has no explicit filter values, return "params": [].
- For range expressions ("from 2015 to 2020", "between 10 and 20"), extract both endpoints as separate params (e.g. start_year/end_year or min_value/max_value).
- For "value" and "type":
  - Integer literals (years, counts, IDs, limits) -> JSON integer with type "int" (keep leading-zero codes as string "str").
  - Decimal numbers (e.g. 4.5, -122.4) -> JSON float with type "float".
  - Names, categories, dates, codes, URLs, phrases -> JSON string with type "str" (strip outer quotes and do NOT add SQL % wildcards).
  - Use type "bool" ONLY when an explicit true/false boolean literal is present.
"""

# 8 synthetic, domain-agnostic few-shot examples (zero overlap with dev_ablation / gold-set / holdout)
_FEW_SHOT_V1: List[Tuple[str, Dict[str, Any]]] = [
    (
        "How many employees joined the Engineering department in 2019?",
        {
            "operation": "count",
            "target_output": ["employees"],
            "params": [
                {"hint": "department", "value": "Engineering", "type": "str"},
                {"hint": "year", "value": 2019, "type": "int"},
            ],
        },
    ),
    (
        "How many total units of product 42 were sold in Boston?",
        {
            "operation": "sum",
            "target_output": ["units"],
            "params": [
                {"hint": "product_id", "value": 42, "type": "int"},
                {"hint": "city", "value": "Boston", "type": "str"},
            ],
        },
    ),
    (
        "What is the average price of organic coffee rated above 4.5?",
        {
            "operation": "avg",
            "target_output": ["price"],
            "params": [
                {"hint": "category", "value": "organic coffee", "type": "str"},
                {"hint": "min_rating", "value": 4.5, "type": "float"},
            ],
        },
    ),
    (
        "List the top three cities with the highest rainfall in 2021.",
        {
            "operation": "max",
            "target_output": ["cities"],
            "params": [
                {"hint": "limit", "value": 3, "type": "int"},
                {"hint": "year", "value": 2021, "type": "int"},
            ],
        },
    ),
    (
        "Which warehouse has the lowest operating cost?",
        {
            "operation": "min",
            "target_output": ["warehouse"],
            "params": [],
        },
    ),
    (
        'List the reviewers who commented on "Modern Optics" from 2015 to 2020.',
        {
            "operation": "list",
            "target_output": ["reviewers"],
            "params": [
                {"hint": "title", "value": "Modern Optics", "type": "str"},
                {"hint": "start_year", "value": 2015, "type": "int"},
                {"hint": "end_year", "value": 2020, "type": "int"},
            ],
        },
    ),
    (
        "What percentage of flights from Seattle to Denver were delayed on 2022-05-14?",
        {
            "operation": "other",
            "target_output": ["percentage of flights"],
            "params": [
                {"hint": "origin_city", "value": "Seattle", "type": "str"},
                {"hint": "destination_city", "value": "Denver", "type": "str"},
                {"hint": "date", "value": "2022-05-14", "type": "str"},
            ],
        },
    ),
    (
        "Find the phone number and address of customers living in New Jersey with more than 2 orders.",
        {
            "operation": "list",
            "target_output": ["phone number", "address"],
            "params": [
                {"hint": "state", "value": "New Jersey", "type": "str"},
                {"hint": "min_orders", "value": 2, "type": "int"},
            ],
        },
    ),
]

_SYSTEM_PROMPT_V2 = """\
You are a strict, high-precision structured query parser for database API selection.
Given a natural-language question, output a JSON object matching the exact schema:
{
  "operation": "avg | count | sum | min | max | list | other",
  "target_output": ["..."],
  "params": [{"hint": "...", "value": ..., "type": "int | float | str | bool"}]
}

Rules for "operation" (pick the SINGLE primary operation requested by the main question):
- "count": counting distinct records/entities (e.g. "How many users/papers/cars/eateries...?", "total number of players..."). If a query asks "How many X ..." with a nested superlative clause (e.g. "How many inspections did the business with the most violations have?"), the primary operation is STILL "count".
- "sum": summing a numeric quantity/score/metric across records (e.g. "total units/goals/wins/losses/assists/points/minutes/sales/wheels", "How many goals/units/wins/wheels ...").
- "avg": average or mean value.
- "max": maximum value, highest/most/largest/oldest/longest/best item, top-N ranking, or comparing which of two items has more ("Which X has more Y, A or B?").
- "min": minimum value, lowest/least/smallest/youngest/earliest/worst item, bottom-N ranking, or "top N least ...".
- "list": retrieving ANY specific value, attribute, date, name, ID, yes/no fact ("Is X a Y?", "Is there any..."), or list of records without aggregation or extremum. Use "list" even when the answer is a single record or single value!
- "other": ONLY for explicit percentages ("what percentage of..."), ratios/proportions between two counts, probabilities, arithmetic differences ("difference between A and B", "how much more"), or dual max+min questions. NEVER use "other" for ordinary lookup questions or when "percentage"/"ratio" is merely the name of a column/indicator being ranked (e.g. "lowest percentage of ..." -> "min", "highest proportion of ..." -> "max").

Rules for "target_output":
- List 1 to 3 concise noun phrases naming what the question asks to return (e.g. ["business name"], ["phone number", "address"]).

Rules for "params":
- Extract ONLY concrete filter values, entity names, named indicators/topics, categories, dates, numbers, codes, or explicit limits ("top 5" -> 5, "any three" -> 3) that actually appear in the question.
- ALWAYS extract EVERY quoted literal ("..." or '...') and EVERY explicit numeric filter (including written numbers like "three" -> 3, "first" -> 1, and every year in a range).
- Split comma-separated locations (e.g. street address + city, or city + state) into separate params.
- For named statistical indicators or categories (e.g. "Net Migration", "Consumer Price Index", "organic coffee"), extract the clean indicator/category name as a "str" param.
- NEVER put generic table/entity nouns, column/metric names, sort orders, or superlative words into "params" (FORBIDDEN as param values: "most", "highest", "lowest", "least", "asc", "desc", "downloads", "time played", "number of courses", or the requested target_output entity itself).
- NEVER invent implicit database codes or defaults not written in the question. If there are no concrete filter values, return "params": [].
- Types: integer literals -> JSON int ("int", except leading-zero codes as "str"); decimals -> JSON float ("float"); names/dates/codes/phrases -> JSON string ("str", strip outer quotes and trailing generic words like "award" when redundant; do NOT add SQL % wildcards); "bool" ONLY for explicit true/false literals.
"""

# 9 synthetic, domain-agnostic few-shot examples (zero overlap with dev / dev_ablation / holdout)
_FEW_SHOT_V2: List[Tuple[str, Dict[str, Any]]] = [
    (
        "How many employees joined the Engineering department in 2019?",
        {
            "operation": "count",
            "target_output": ["employees"],
            "params": [
                {"hint": "department", "value": "Engineering", "type": "str"},
                {"hint": "year", "value": 2019, "type": "int"},
            ],
        },
    ),
    (
        "For the branch with the most complaints in 2021, how many audits did it have?",
        {
            "operation": "count",
            "target_output": ["audits"],
            "params": [
                {"hint": "year", "value": 2021, "type": "int"},
            ],
        },
    ),
    (
        "How many total units of product 42 were sold in Boston?",
        {
            "operation": "sum",
            "target_output": ["units"],
            "params": [
                {"hint": "product_id", "value": 42, "type": "int"},
                {"hint": "city", "value": "Boston", "type": "str"},
            ],
        },
    ),
    (
        "What is the average price of organic coffee rated above 4.5?",
        {
            "operation": "avg",
            "target_output": ["price"],
            "params": [
                {"hint": "category", "value": "organic coffee", "type": "str"},
                {"hint": "min_rating", "value": 4.5, "type": "float"},
            ],
        },
    ),
    (
        "What are the tags of the top 5 least streamed acoustic playlists?",
        {
            "operation": "min",
            "target_output": ["tags"],
            "params": [
                {"hint": "limit", "value": 5, "type": "int"},
                {"hint": "genre", "value": "acoustic", "type": "str"},
            ],
        },
    ),
    (
        "Is the manager of store no. 9 a full-time contractor?",
        {
            "operation": "list",
            "target_output": ["contractor status"],
            "params": [
                {"hint": "store_id", "value": 9, "type": "int"},
            ],
        },
    ),
    (
        'Among clinics located at 410 Oak Ave, Austin, list the ones that reviewed "Modern Optics" from 2015 to 2020.',
        {
            "operation": "list",
            "target_output": ["clinics"],
            "params": [
                {"hint": "address", "value": "410 Oak Ave", "type": "str"},
                {"hint": "city", "value": "Austin", "type": "str"},
                {"hint": "title", "value": "Modern Optics", "type": "str"},
                {"hint": "start_year", "value": 2015, "type": "int"},
                {"hint": "end_year", "value": 2020, "type": "int"},
            ],
        },
    ),
    (
        "What was the Consumer Price Index in France in 2018?",
        {
            "operation": "list",
            "target_output": ["Consumer Price Index"],
            "params": [
                {"hint": "indicator", "value": "Consumer Price Index", "type": "str"},
                {"hint": "country", "value": "France", "type": "str"},
                {"hint": "year", "value": 2018, "type": "int"},
            ],
        },
    ),
    (
        "What percentage of flights from Seattle to Denver were delayed on 2022-05-14?",
        {
            "operation": "other",
            "target_output": ["percentage of flights"],
            "params": [
                {"hint": "origin_city", "value": "Seattle", "type": "str"},
                {"hint": "destination_city", "value": "Denver", "type": "str"},
                {"hint": "date", "value": "2022-05-14", "type": "str"},
            ],
        },
    ),
]

_SYSTEM_PROMPT_V3 = """\
You are a strict, high-precision structured query parser for database API selection.
Given a natural-language question, output a JSON object matching the exact schema:
{
  "operation": "avg | count | sum | min | max | list | other",
  "target_output": ["..."],
  "params": [{"hint": "...", "value": ..., "type": "int | float | str | bool"}]
}

Rules for "operation" (choose the SINGLE primary operation of the question):
- "count": counting distinct records/entities ("How many users/papers/cars/eateries...?", "total number of players..."). When "How many ..." contains a nested superlative clause ("How many inspections did the business with the most violations have?"), the primary operation is STILL "count".
- "sum": summing a numeric metric/quantity ("total units/goals/wins/losses/assists/points/minutes/sales/wheels", "How many goals/units/wins/wheels...").
- "avg": average or mean value.
- "max": maximum value, top-N ranking, comparing which of two items has more, OR looking up any attribute (ID, name, birthday, hand, year) of the item with the highest/most/largest/heaviest/oldest/longest/best metric.
- "min": minimum value, bottom-N ranking ("top N least ..."), OR looking up any attribute of the item with the lowest/least/smallest/youngest/earliest/worst metric.
- "list": retrieving ANY specific value, attribute, date, name, ID, yes/no fact ("Is X a Y?", "Is there any..."), or list of records when there is NO aggregation and NO superlative extremum. Use "list" even for single-value lookups!
- "other": ONLY for explicit percentages ("what percentage of..."), ratios/proportions between two counts, probabilities, arithmetic differences ("difference between A and B", "how much more"), or dual max+min queries. NEVER use "other" for ordinary lookup questions or when "percentage"/"ratio" is only part of a ranked metric name ("lowest percentage of ..." -> "min", "highest proportion of ..." -> "max").

Rules for "target_output":
- List 1 to 3 concise noun phrases naming what the question asks to return.

Rules for "params":
- Extract ONLY concrete filter values: proper names, quoted strings, categories, dates, codes, numbers, range endpoints ("from 2015 to 2020" -> 2015 and 2020), and explicit numeric limits/counts ("top 3" -> 3, "list 10" -> 10, "at least two" -> 2).
- ALWAYS extract EVERY quoted literal ("..." or '...') and EVERY explicit number/year/count in the question.
- Split comma-separated street address and city (or city and state) into separate params.
- NEVER put generic table/entity nouns, roles, column/metric names, sort orders, or superlative phrases into "params" (e.g. do NOT extract "most", "highest", "downloads", "number of courses", "time played", or the subject entity being queried/counted).
- NEVER invent implicit database codes or defaults not written in the question. If the question has NO concrete filter values, return "params": [].
- Types: integer literals -> JSON int ("int", keep leading-zero codes as "str"); decimals -> JSON float ("float"); names/dates/codes/phrases -> JSON string ("str", strip outer quotes; do NOT add SQL % wildcards); "bool" ONLY for explicit true/false literals.
"""

# 9 synthetic, domain-agnostic few-shot examples combining best of v1 & v2 (zero overlap with dev / holdout)
_FEW_SHOT_V3: List[Tuple[str, Dict[str, Any]]] = [
    (
        "How many employees joined the Engineering department in 2019?",
        {
            "operation": "count",
            "target_output": ["employees"],
            "params": [
                {"hint": "department", "value": "Engineering", "type": "str"},
                {"hint": "year", "value": 2019, "type": "int"},
            ],
        },
    ),
    (
        "For the branch with the most complaints in 2021, how many audits did it have?",
        {
            "operation": "count",
            "target_output": ["audits"],
            "params": [
                {"hint": "year", "value": 2021, "type": "int"},
            ],
        },
    ),
    (
        "How many total units of product 42 were sold in Boston?",
        {
            "operation": "sum",
            "target_output": ["units"],
            "params": [
                {"hint": "product_id", "value": 42, "type": "int"},
                {"hint": "city", "value": "Boston", "type": "str"},
            ],
        },
    ),
    (
        "What is the average price of organic coffee rated above 4.5?",
        {
            "operation": "avg",
            "target_output": ["price"],
            "params": [
                {"hint": "category", "value": "organic coffee", "type": "str"},
                {"hint": "min_rating", "value": 4.5, "type": "float"},
            ],
        },
    ),
    (
        "In which city was the author who sold the most books in 2018 born?",
        {
            "operation": "max",
            "target_output": ["city"],
            "params": [
                {"hint": "year", "value": 2018, "type": "int"},
            ],
        },
    ),
    (
        "List the top three cities with the highest rainfall in 2021.",
        {
            "operation": "max",
            "target_output": ["cities"],
            "params": [
                {"hint": "limit", "value": 3, "type": "int"},
                {"hint": "year", "value": 2021, "type": "int"},
            ],
        },
    ),
    (
        "Which warehouse has the lowest operating cost?",
        {
            "operation": "min",
            "target_output": ["warehouse"],
            "params": [],
        },
    ),
    (
        "Is the manager of store no. 9 a full-time contractor?",
        {
            "operation": "list",
            "target_output": ["contractor status"],
            "params": [
                {"hint": "store_id", "value": 9, "type": "int"},
            ],
        },
    ),
    (
        'Among clinics located at 410 Oak Ave, Austin, list 5 that reviewed "Modern Optics" from 2015 to 2020.',
        {
            "operation": "list",
            "target_output": ["clinics"],
            "params": [
                {"hint": "address", "value": "410 Oak Ave", "type": "str"},
                {"hint": "city", "value": "Austin", "type": "str"},
                {"hint": "limit", "value": 5, "type": "int"},
                {"hint": "title", "value": "Modern Optics", "type": "str"},
                {"hint": "start_year", "value": 2015, "type": "int"},
                {"hint": "end_year", "value": 2020, "type": "int"},
            ],
        },
    ),
    (
        "What percentage of flights from Seattle to Denver were delayed on 2022-05-14?",
        {
            "operation": "other",
            "target_output": ["percentage of flights"],
            "params": [
                {"hint": "origin_city", "value": "Seattle", "type": "str"},
                {"hint": "destination_city", "value": "Denver", "type": "str"},
                {"hint": "date", "value": "2022-05-14", "type": "str"},
            ],
        },
    ),
]

PROMPT_REGISTRY: Dict[str, Tuple[str, List[Tuple[str, Dict[str, Any]]]]] = {
    "v1": (_SYSTEM_PROMPT_V1, _FEW_SHOT_V1),
    "v2": (_SYSTEM_PROMPT_V2, _FEW_SHOT_V2),
    "v3": (_SYSTEM_PROMPT_V3, _FEW_SHOT_V3),
}


def _extract_first_json_object(text: str) -> Optional[str]:
    """Robustly extract the first balanced JSON object from raw LLM text."""
    if not text:
        return None
    s = text.strip()
    if s.startswith("{") and s.endswith("}"):
        return s
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1)
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start : i + 1]
    return None


class LLMQueryParser(QueryParser):
    """LLM-based structured query parser supporting OpenAI-compatible endpoints.

    Uses ``response_format={"type": "json_schema", ...}`` (native GBNF grammar
    decoding in ``llama-server``) with automatic fallback to ``json_object`` /
    JSON extraction + Pydantic validation.
    """

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        temperature: float = 0.0,
        max_tokens: int = 320,
        timeout_s: float = 30.0,
        use_json_schema: bool = True,
        client: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        load_dotenv(override=False)
        if prompt_version not in PROMPT_REGISTRY:
            raise ValueError(
                f"Unknown prompt_version={prompt_version!r}. Available: {sorted(PROMPT_REGISTRY)}"
            )
        self.model = model or os.getenv("QUERY_PARSER_MODEL", "Qwen2.5-7B-Instruct")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:8080/v1")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "local-no-key")
        self.prompt_version = prompt_version
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.use_json_schema = bool(use_json_schema)
        self._client = client

        kwargs.setdefault("cache_namespace", f"llm:{self.model}:{self.prompt_version}")
        super().__init__(**kwargs)

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout_s,
            )
        return self._client

    def _build_messages(self, query: str) -> List[Dict[str, str]]:
        system_prompt, examples = PROMPT_REGISTRY[self.prompt_version]
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for ex_q, ex_out in examples:
            messages.append({"role": "user", "content": ex_q})
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(ex_out, ensure_ascii=False),
                }
            )
        messages.append({"role": "user", "content": query})
        return messages

    def _call_llm_raw(self, messages: List[Dict[str, str]]) -> str:
        client = self._get_client()
        req_kwargs: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if self.use_json_schema:
            req_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "parsed_query",
                    "strict": True,
                    "schema": ParsedQuery.json_schema_strict(),
                },
            }
            try:
                resp = client.chat.completions.create(**req_kwargs)
                return resp.choices[0].message.content or ""
            except Exception as exc:
                # Fallback only if server rejects response_format json_schema (HTTP 400/422)
                err_str = str(exc).lower()
                if "response_format" not in err_str and "json_schema" not in err_str:
                    raise
                logger.warning(
                    "Server rejected json_schema response_format (%s); retrying with json_object.",
                    exc,
                )
                req_kwargs["response_format"] = {"type": "json_object"}
                resp = client.chat.completions.create(**req_kwargs)
                return resp.choices[0].message.content or ""

        resp = client.chat.completions.create(**req_kwargs)
        return resp.choices[0].message.content or ""

    def _parse_impl(self, query: str) -> Optional[ParsedQuery]:
        messages = self._build_messages(query)
        raw_text = self._call_llm_raw(messages)
        json_str = _extract_first_json_object(raw_text)
        if not json_str:
            raise ValueError(f"No JSON object found in LLM output: {raw_text[:200]!r}")
        data = json.loads(json_str)
        # Drop empty/whitespace-only string values emitted by the LLM (2/1546 edge cases)
        if isinstance(data, dict) and isinstance(data.get("params"), list):
            data["params"] = [
                p
                for p in data["params"]
                if not (
                    isinstance(p, dict)
                    and (
                        p.get("value") is None
                        or (isinstance(p.get("value"), str) and not p["value"].strip())
                    )
                )
            ]
        return ParsedQuery.validate_contract(data)


# ---------------------------------------------------------------------------
# Deterministic post-processing guardrails for HybridQueryParser (S4)
# ---------------------------------------------------------------------------

_MONTH_NAMES: Dict[str, str] = {
    "january": "01", "jan": "01",
    "february": "02", "feb": "02",
    "march": "03", "mar": "03",
    "april": "04", "apr": "04",
    "may": "05",
    "june": "06", "jun": "06",
    "july": "07", "jul": "07",
    "august": "08", "aug": "08",
    "september": "09", "sep": "09", "sept": "09",
    "october": "10", "oct": "10",
    "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}


def is_value_grounded_in_query(value: ParamValue, query: str) -> bool:
    """Strict-but-fair check that an LLM-extracted param value is anchored in ``query``."""
    q_low = query.lower()

    if isinstance(value, bool):
        return bool(
            re.search(r"\b(yes|no|not|true|false|without|never)\b", q_low)
        )

    s = str(value).strip().strip("\"'")
    if not s:
        return False
    s_low = s.lower()

    # 1. Direct case-insensitive substring
    if s_low in q_low:
        return True

    # 2. Numeric equivalence (handles "2000" vs "2,000", 5 vs "five", 1 vs "first", 2007.0 vs 2007)
    num_val: Optional[float] = None
    if isinstance(value, (int, float)):
        num_val = float(value)
    else:
        s_nc = s.replace(",", "")
        if _INT_LITERAL_RE.match(s_nc) or _FLOAT_LITERAL_RE.match(s_nc):
            num_val = float(s_nc)

    if num_val is not None:
        for qn in re.findall(r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?", query):
            try:
                if abs(float(qn.replace(",", "")) - num_val) < 1e-6:
                    return True
            except ValueError:
                pass
        if num_val.is_integer():
            target_i = int(num_val)
            for word, w_num in _RULE_WORD_NUMBERS.items():
                if w_num == target_i and re.search(rf"\b{word}\b", q_low):
                    return True
        return False

    # 3. Date normalization (e.g. LLM outputs "2013-10-07" for "2013/10/7" or "2014-02" for "February 2014")
    m_ymd = re.match(r"^(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?$", s)
    if m_ymd:
        y = m_ymd.group(1)
        mo = int(m_ymd.group(2))
        d = int(m_ymd.group(3)) if m_ymd.group(3) else None
        if y in query:
            if d is not None:
                # Match YYYY/M/D, YYYY-M-D, M/D/YYYY, or "Month D, YYYY"
                if re.search(rf"\b{y}[-/]0?{mo}[-/]0?{d}\b|\b0?{mo}[-/]0?{d}[-/]{y}\b", query):
                    return True
            for mname, mcode in _MONTH_NAMES.items():
                if int(mcode) == mo and re.search(rf"\b{mname}\b", q_low):
                    if d is None or re.search(rf"\b0?{d}(?:st|nd|rd|th)?\b", q_low):
                        return True

    # 4. Punctuation / whitespace normalization (e.g. "air_force" vs "air force")
    norm_s = re.sub(r"[^a-z0-9]+", " ", s_low).strip()
    norm_q = re.sub(r"[^a-z0-9]+", " ", q_low).strip()
    if len(norm_s) >= 2 and norm_s in norm_q:
        return True

    # 5. Multi-word token grounding: all content tokens (>=3 chars) appear (allowing simple inflection)
    s_tokens = [t for t in norm_s.split() if len(t) >= 3]
    if s_tokens:
        q_tokens = norm_q.split()
        matched = sum(
            1
            for st in s_tokens
            if any(qt == st or qt.startswith(st[:4]) or st.startswith(qt[:4]) for qt in q_tokens if len(qt) >= 3)
        )
        if matched == len(s_tokens):
            return True

    return False


_FORBIDDEN_PARAM_HINTS = {
    "attribute",
    "metric",
    "statistic",
    "sort_order",
    "order",
    "order_by",
    "sorting",
}

_SUPERLATIVE_NOISE_VALUES = {
    "most",
    "highest",
    "lowest",
    "least",
    "maximum",
    "minimum",
    "max",
    "min",
    "asc",
    "desc",
    "ascending",
    "descending",
    "largest",
    "smallest",
    "longest",
    "shortest",
    "oldest",
    "youngest",
    "best",
    "worst",
    "fastest",
}


def postprocess_parsed_query(
    query: str,
    parsed: Dict[str, Any],
    *,
    rescue_quoted: bool = True,
) -> ParsedQuery:
    """Apply S4/S5 deterministic guardrails to a raw LLM ParsedQuery dict.

    Guardrails:
    1. Value cleanup & deterministic type normalization (reusing S3's 99.91%
       tolerant ``infer_scalar_type_and_value`` while preserving dates/seasons).
    2. Anti-hallucination grounding check: drop any param not grounded in ``query``,
       non-quoted superlative/sort/attribute noise params, or unquoted duplicates
       of ``target_output`` (except explicit indicator/topic filters).
    3. Deduplication of duplicate extracted values (preserving distinct occurrences
       when the value appears multiple times in the query).
    4. High-precision rescue of explicitly quoted literals (``"..."`` / ``'...'``)
       missed by the LLM.
    5. Conservative operation sanity normalization:
       - explicit target percentage/ratio/proportion (excluding ranked metric
         names like "highest proportion" or "turnover ratio") -> ``"other"``;
       - if LLM outputs ``"other"`` on a query with no percentage/ratio/difference
         wording, normalize using ``detect_operation_rules`` for clear ``count``/``avg``.
    """
    operation: OperationType = parsed["operation"]
    target_output: List[str] = list(parsed.get("target_output", []))
    raw_params: List[Dict[str, Any]] = list(parsed.get("params", []))

    q_low = " ".join(query.lower().split())
    target_low_set = {t.strip().lower() for t in target_output if t.strip()}

    # Collect quoted strings in query so we never drop (and can rescue) explicitly quoted literals
    quoted_literals: List[Tuple[int, str]] = []
    for m in _DOUBLE_QUOTED_RE.finditer(query):
        val_q = m.group(1).strip()
        if val_q:
            quoted_literals.append((m.start(), val_q))
    for m in _SINGLE_QUOTED_RE.finditer(query):
        val_q = m.group(1).strip()
        if val_q:
            quoted_literals.append((m.start(), val_q))
    quoted_literals.sort(key=lambda x: x[0])
    quoted_low = {v.lower() for _, v in quoted_literals}

    cleaned_params: List[ParsedParam] = []
    seen_vals: Dict[str, int] = {}

    for pp in raw_params:
        hint = " ".join(str(pp.get("hint", "")).strip().split()) or "value"
        hint_low = hint.lower()
        raw_val = pp.get("value")
        orig_type = pp.get("type", "str")

        if raw_val is None:
            continue

        # Clean stray quotes / SQL wildcards on string values
        if isinstance(raw_val, str):
            val_str = raw_val.strip().strip("\"'")
            # Strip wrapping SQL % wildcards if LLM emitted them
            if val_str.startswith("%") or val_str.endswith("%"):
                stripped = val_str.strip("%").strip()
                if stripped:
                    val_str = stripped
            if not val_str:
                continue
            raw_val = val_str

        # Preserve explicit dates and season ranges (e.g. "2000-2001") as str
        if isinstance(raw_val, str) and (
            _DATE_RE.fullmatch(raw_val)
            or _SEASON_RANGE_RE.fullmatch(raw_val)
            or re.fullmatch(r"\d{4}[-/]\d{1,2}", raw_val)
        ):
            norm_val: ParamValue = raw_val
            norm_type: ParamType = "str"
        elif orig_type == "bool" and isinstance(raw_val, bool):
            norm_val, norm_type = raw_val, "bool"
        else:
            norm_val, norm_type = infer_scalar_type_and_value(raw_val)

        # Grounding check (anti-hallucination)
        if not is_value_grounded_in_query(norm_val, query):
            continue

        val_low = str(norm_val).lower()
        is_quoted = val_low in quoted_low

        # Drop unquoted meta/sort/superlative noise params (S5 error analysis)
        if not is_quoted and norm_type == "str":
            if hint_low in _FORBIDDEN_PARAM_HINTS:
                continue
            if val_low in _SUPERLATIVE_NOISE_VALUES:
                continue
            if re.match(r"^(?:most|highest|lowest|least|largest|smallest)\s+\w+", val_low):
                continue

        # Drop unquoted generic noun that duplicates target_output (keep named indicators!)
        if (
            norm_type == "str"
            and isinstance(norm_val, str)
            and val_low in target_low_set
            and not is_quoted
            and hint_low not in {"indicator", "indicator_name", "series", "topic"}
        ):
            continue

        # Deduplicate repeated identical values (allow duplicate only if appears >=2x in query)
        val_key = f"{norm_type}:{val_low}"
        count_seen = seen_vals.get(val_key, 0)
        if count_seen > 0:
            occ = q_low.count(val_low)
            if occ < count_seen + 1:
                continue
        seen_vals[val_key] = count_seen + 1

        cleaned_params.append(ParsedParam(hint=hint, value=norm_val, type=norm_type))

    # High-precision rescue of explicitly quoted literals completely missed by the LLM
    if rescue_quoted and quoted_literals:
        extracted_low_strs = [str(p.value).lower() for p in cleaned_params]
        for q_pos, q_lit in quoted_literals:
            q_lit_low = q_lit.lower()
            # Skip if already extracted (exact or substring/numeric match)
            already = any(
                q_lit_low == ev or q_lit_low in ev or ev in q_lit_low
                for ev in extracted_low_strs
                if ev
            )
            if already:
                continue
            r_val, r_type = infer_scalar_type_and_value(q_lit)
            r_hint = _infer_hint_from_context(
                query, q_pos, q_pos + len(q_lit) + 2, r_val, r_type
            )
            cleaned_params.append(ParsedParam(hint=r_hint, value=r_val, type=r_type))
            extracted_low_strs.append(str(r_val).lower())

    # Operation sanity guardrails (strictly conservative — avoids metric-name false triggers!)
    is_target_pct_or_ratio = bool(
        re.search(
            r"\b(?:what|calculate|find|give|state|show)\s+(?:is\s+)?(?:the\s+)?(?:percentage|proportion|ratio|fraction)\b"
            r"|\b(?:what|how\s+many)\s+percent\b"
            r"|\bpercent\s+(?:more|less)\b"
            r"|\bin\s+percentage\b",
            q_low,
        )
    )
    if is_target_pct_or_ratio and operation != "other":
        if not re.search(
            r"\b(highest|lowest|most|least|maximum|minimum|max|min)\s+(?:percentage|proportion|ratio)\b",
            q_low,
        ):
            operation = "other"
    elif operation == "other" and not is_target_pct_or_ratio and not re.search(
        r"\b(percentage|proportion|ratio|fraction|difference|probability|possibility|percent)\b",
        q_low,
    ):
        rule_op = detect_operation_rules(query)
        if rule_op in {"count", "avg", "list"}:
            operation = rule_op

    return ParsedQuery(
        operation=operation,
        target_output=target_output,
        params=cleaned_params,
    )


class HybridQueryParser(QueryParser):
    """Hybrid parser: LLM semantic extraction + S4 deterministic guardrails.

    Delegates raw LLM inference to an internal ``LLMQueryParser`` (sharing its
    disk cache if ``cache_path`` is provided, so comparing ``LLMQueryParser`` vs
    ``HybridQueryParser`` requires zero duplicate LLM calls!) and applies
    ``postprocess_parsed_query`` deterministically on top.
    """

    def __init__(
        self,
        *,
        llm_parser: Optional[LLMQueryParser] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        temperature: float = 0.0,
        max_tokens: int = 320,
        timeout_s: float = 30.0,
        use_json_schema: bool = True,
        cache_path: Optional[Union[str, Path]] = None,
        auto_flush_every: int = 1,
        enabled: bool = True,
        client: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        if llm_parser is not None:
            self._llm_parser = llm_parser
        else:
            self._llm_parser = LLMQueryParser(
                model=model,
                base_url=base_url,
                api_key=api_key,
                prompt_version=prompt_version,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                use_json_schema=use_json_schema,
                cache_path=cache_path,
                auto_flush_every=auto_flush_every,
                enabled=enabled,
                client=client,
            )
        # Hybrid post-processing is <0.1 ms, so caching happens at the LLM layer
        # (sharing the exact LLM cache_path with zero duplication!).
        kwargs.setdefault(
            "cache_namespace",
            f"hybrid:{self._llm_parser.model}:{self._llm_parser.prompt_version}",
        )
        super().__init__(enabled=enabled, cache_path=None, **kwargs)

    @property
    def cache_stats(self) -> Dict[str, int]:
        return self._llm_parser.cache_stats

    def save_cache(self) -> None:
        self._llm_parser.save_cache()

    def _parse_impl(self, query: str) -> Optional[ParsedQuery]:
        llm_out, llm_meta = self._llm_parser.parse_with_meta(query)
        if llm_out is None:
            if llm_meta.get("error"):
                raise RuntimeError(llm_meta["error"])
            return None
        return postprocess_parsed_query(query, llm_out)


def create_query_parser(backend: str = "none", **kwargs: Any) -> QueryParser:
    """Factory for instantiating a QueryParser backend by name.

    Supported backends:
    - ``"none"`` / ``"off"`` / ``"null"`` -> ``NullQueryParser``
    - ``"empty"`` -> ``EmptyQueryParser``
    - ``"rule_based"`` / ``"rules"`` -> ``RuleBasedQueryParser``
    - ``"llm"`` -> ``LLMQueryParser``
    - ``"hybrid"`` -> ``HybridQueryParser``
    """
    name = (backend or "none").strip().lower()
    if name in {"none", "off", "null"}:
        return NullQueryParser(**kwargs)
    if name == "empty":
        return EmptyQueryParser(**kwargs)
    if name in {"rule_based", "rules"}:
        return RuleBasedQueryParser(**kwargs)
    if name == "llm":
        return LLMQueryParser(**kwargs)
    if name == "hybrid":
        return HybridQueryParser(**kwargs)
    raise ValueError(
        f"Unknown query parser backend: {backend!r}. "
        "Available backends: 'none', 'empty', 'rule_based', 'llm', 'hybrid'."
    )


# ---------------------------------------------------------------------------
# Step S6 — Downstream Integration Helpers (soft scoring + tool_call prompt)
# ---------------------------------------------------------------------------

IntegrationMode = Literal["off", "pre", "post_top20", "tool_call", "pre+tool_call"]
INTEGRATION_MODES: Tuple[str, ...] = ("off", "pre", "post_top20", "tool_call", "pre+tool_call")

_OPENAPI_TYPE_MAP: Dict[str, ParamType] = {
    "int": "int",
    "integer": "int",
    "float": "float",
    "number": "float",
    "double": "float",
    "decimal": "float",
    "bool": "bool",
    "boolean": "bool",
    "str": "str",
    "string": "str",
}

_STOPWORDS_EN = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "get",
    "give", "has", "have", "in", "is", "it", "its", "of", "on", "or", "per",
    "retrieve", "retrieves", "return", "returns", "specific", "specified",
    "that", "the", "their", "this", "to", "used", "value", "with",
}


def _normalize_schema_param_type(raw_type: Any) -> ParamType:
    t = str(raw_type or "str").strip().lower()
    return _OPENAPI_TYPE_MAP.get(t, "str")


def extract_tool_schema_info(tool: Any) -> Dict[str, Any]:
    """Extract normalized ``{name, description, params}`` from any VAKRA tool object.

    Supports:
    - Plain dicts with MCP ``inputSchema`` (``{"name", "description", "inputSchema"}``)
    - Plain dicts from AST catalog (``{"name"/"operation_id", "description"/"summary", "params"}``)
    - ``mcp.types.Tool`` objects (``.name``, ``.description``, ``.inputSchema``)
    - LangChain ``StructuredTool`` objects (``.name``, ``.description``, ``.args_schema``)
    """
    if isinstance(tool, dict):
        name = str(tool.get("name") or tool.get("operation_id") or "")
        description = str(tool.get("description") or tool.get("summary") or "")
        input_schema = tool.get("inputSchema") or tool.get("input_schema")
        raw_params = tool.get("params")
    else:
        name = str(getattr(tool, "name", "") or "")
        description = str(getattr(tool, "description", "") or "")
        input_schema = getattr(tool, "inputSchema", None)
        if input_schema is None:
            args_schema = getattr(tool, "args_schema", None)
            if isinstance(args_schema, dict):
                input_schema = args_schema
            elif args_schema is not None and hasattr(args_schema, "model_json_schema"):
                try:
                    input_schema = args_schema.model_json_schema()
                except Exception:
                    input_schema = None
        raw_params = None

    params: Dict[str, Dict[str, Any]] = {}
    if isinstance(input_schema, dict) and isinstance(input_schema.get("properties"), dict):
        req_set = set(input_schema.get("required") or [])
        for p_name, p_spec in input_schema["properties"].items():
            if not isinstance(p_spec, dict):
                continue
            p_type = p_spec.get("type")
            if p_type is None and isinstance(p_spec.get("anyOf"), list):
                for branch in p_spec["anyOf"]:
                    if isinstance(branch, dict) and branch.get("type") not in {None, "null"}:
                        p_type = branch.get("type")
                        break
            params[str(p_name)] = {
                "type": _normalize_schema_param_type(p_type),
                "required": str(p_name) in req_set,
                "description": str(p_spec.get("description") or ""),
            }
    elif isinstance(raw_params, dict):
        for p_name, p_spec in raw_params.items():
            if not isinstance(p_spec, dict):
                continue
            params[str(p_name)] = {
                "type": _normalize_schema_param_type(
                    p_spec.get("type") or p_spec.get("schema_type")
                ),
                "required": bool(p_spec.get("required", True)),
                "description": str(p_spec.get("description") or ""),
            }

    return {
        "name": name,
        "description": description,
        "params": params,
    }


@lru_cache(maxsize=8192)
def infer_tool_operations(tool_name: str, tool_description: str = "") -> Tuple[str, frozenset]:
    """Infer a tool's semantic operation purely from its public name & description.

    Never reads SQL or private server internals. Returns ``(primary_op, soft_ops)``
    where ``primary_op`` is in ``OPERATION_VALUES`` and ``soft_ops`` includes
    semantically compatible secondary operations (e.g. ``sum`` <-> ``count`` when
    a summary mentions "total number ... sum").
    """
    name_low = tool_name.lower().replace("-", "_")
    name_tokens = set(re.findall(r"[a-z0-9]+", name_low))
    desc_low = " ".join((tool_description or "").lower().split())
    # Focus primarily on the first sentence of the summary (describes the target output)
    first_sent = desc_low.split(".", 1)[0] if desc_low else ""

    detected: List[str] = []

    # 1. Percentage / ratio / difference -> other (unless explicitly asking for max/min percentage)
    is_other_name = bool(
        name_tokens & {"percentage", "percent", "pct", "ratio", "proportion", "diff", "difference", "fraction", "rate"}
    )
    is_other_desc = bool(
        re.search(
            r"\b(?:percentage|proportion|ratio|difference|fraction|probability|share)\s+of\b"
            r"|\b(?:difference|ratio)\s+between\b"
            r"|\b(?:calculate|compute|retrieve|retrieves|return|returns)\s+(?:the\s+)?(?:percentage|proportion|ratio|difference|fraction)\b",
            first_sent,
        )
    )
    has_superlative_name = bool(
        name_tokens & {
            "max", "maximum", "highest", "most", "largest", "longest", "top",
            "oldest", "newest", "latest", "heaviest", "tallest", "best", "greatest",
            "min", "minimum", "lowest", "least", "smallest", "shortest", "bottom",
            "youngest", "earliest", "lightest", "cheapest", "worst", "fewest",
        }
    )
    if (is_other_name or is_other_desc) and not has_superlative_name:
        detected.append("other")

    # 2. Average / mean -> avg
    if (name_tokens & {"avg", "average", "mean"}) or re.search(
        r"\b(?:retrieve|retrieves|calculate|compute|return|returns|get|find)\s+(?:the\s+)?(?:average|mean)\b"
        r"|\baverage\s+(?:number|score|price|rating|salary|age|duration|amount|value|count|weight|height|length|time|cost|distance)\b",
        first_sent,
    ):
        detected.append("avg")

    # 3. Sum -> sum
    if (name_tokens & {"sum", "total_sum"}) or re.search(
        r"\b(?:sum\s+of|total\s+sum|cumulative\s+sum|calculate\s+(?:and\s+return\s+)?the\s+sum)\b",
        desc_low,
    ):
        detected.append("sum")

    # 4. Count -> count (strict: name has count/num_of, or first sentence explicitly
    #    asks to retrieve/return the count/number of ... — avoids "highest number of" & ID columns)
    is_count_name = bool(name_tokens & {"count", "counts"}) or bool(
        re.search(r"(?:^|_)(?:num|number)_of_", name_low)
    )
    is_count_desc = bool(
        re.search(
            r"\b(?:retrieve|retrieves|return|returns|get|gets|find|finds|calculate|calculates|compute|computes)\s+"
            r"(?:the\s+)?(?:total\s+)?(?:number\s+of|count\s+of|count\b)"
            r"|\bhow\s+many\b",
            first_sent,
        )
    )
    if is_count_name or is_count_desc:
        detected.append("count")

    # 5. Max / Top-K -> max
    if (
        name_tokens
        & {
            "max", "maximum", "highest", "most", "largest", "longest", "top",
            "oldest", "newest", "latest", "heaviest", "tallest", "best", "greatest",
        }
    ) or re.search(
        r"\b(?:highest|maximum|largest|longest|most\s+\w+|top\s+\d+|top\s+k|top\s+n|oldest|newest|latest|heaviest|tallest|greatest|best)\b",
        first_sent,
    ):
        detected.append("max")

    # 6. Min / Bottom-K -> min
    if (
        name_tokens
        & {
            "min", "minimum", "lowest", "least", "smallest", "shortest", "bottom",
            "youngest", "earliest", "lightest", "cheapest", "worst", "fewest",
        }
    ) or re.search(
        r"\b(?:lowest|minimum|smallest|shortest|least\s+\w+|bottom\s+\d+|youngest|earliest|lightest|cheapest|worst|fewest)\b",
        first_sent,
    ):
        detected.append("min")

    if not detected:
        return "list", frozenset({"list"})

    primary = detected[0]
    soft = set(detected)
    # Soft semantic bridges reflecting natural SQL/English overlap
    if "sum" in soft:
        soft.add("count")
    if "max" in soft or "min" in soft:
        soft.add("list")
    return primary, frozenset(soft)


@lru_cache(maxsize=16384)
def _tokenize_hint_text(text: str) -> frozenset:
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    tokens = set(re.findall(r"[a-z]{2,}", cleaned.lower().replace("_", " ")))
    return frozenset(tokens - _STOPWORDS_EN)


def _param_type_compatible_soft(
    parsed_type: ParamType,
    parsed_value: Any,
    schema_type: ParamType,
) -> bool:
    """Tolerant compatibility matching S2/S5 schema findings (99.93% accuracy)."""
    if parsed_type == schema_type:
        return True
    # int values frequently map to float/number or str (years/codes) in FastAPI schemas
    if parsed_type == "int" and schema_type in {"float", "str"}:
        return True
    # bool values may map to str ("Yes"/"No"/"true") or int (1/0)
    if parsed_type == "bool" and schema_type in {"str", "int"}:
        return True
    # float matching integer if whole number
    if parsed_type == "float" and schema_type == "int":
        try:
            fv = float(parsed_value)
            if fv.is_integer():
                return True
        except (TypeError, ValueError):
            pass
    return False


def _score_single_tool_detailed(
    tool_info: Dict[str, Any],
    parsed_query: Dict[str, Any],
) -> Dict[str, float]:
    """Compute per-signal soft compatibility scores in ``[0.0, 1.0]`` for one tool."""
    q_op = str(parsed_query.get("operation") or "other")
    q_params = parsed_query.get("params") or []
    q_targets = parsed_query.get("target_output") or []

    # 1. Operation compatibility score
    tool_primary_op, tool_soft_ops = infer_tool_operations(
        tool_info["name"], tool_info["description"]
    )
    if q_op == tool_primary_op:
        op_score = 1.0
    elif q_op in tool_soft_ops:
        op_score = 0.75
    elif q_op == "other" and tool_primary_op in {"count", "avg", "sum"}:
        # Percentages/ratios/diffs are often described via count/sum/avg phrasing
        op_score = 0.45
    elif q_op == "list" and tool_primary_op in {"max", "min"}:
        op_score = 0.40
    elif q_op in {"max", "min"} and tool_primary_op == "list":
        # Extreme attribute lookups often have generic "get_..." names
        op_score = 0.50
    elif q_op == "sum" and tool_primary_op == "count":
        op_score = 0.65
    elif q_op == "count" and tool_primary_op == "sum":
        op_score = 0.65
    else:
        op_score = 0.0

    # 2. Parameter count / missing-required soft penalty (respects 11.75% implicit DB params)
    tool_params = tool_info["params"]
    req_params = [
        (pname, pspec)
        for pname, pspec in tool_params.items()
        if pspec.get("required", True)
    ]
    all_tool_params = list(tool_params.items())
    r_count = len(req_params)
    t_count = len(all_tool_params)
    p_count = len(q_params)

    if r_count <= p_count <= t_count:
        count_score = 1.0
    elif r_count == p_count + 1:
        # 1 missing required param could easily be an implicit DB param -> gentle penalty
        count_score = 0.65
    elif r_count > p_count + 1:
        # 2+ missing required params -> progressively stronger soft penalty
        missing = r_count - p_count
        count_score = max(0.0, 1.0 - 0.35 * missing)
    else:
        # p_count > t_count: query specifies filters not accepted by the tool
        excess = p_count - t_count
        if t_count == 0 and p_count >= 1:
            count_score = max(0.0, 0.50 - 0.25 * (p_count - 1))
        else:
            count_score = max(0.0, 1.0 - 0.25 * excess)

    # 3. Parameter type compatibility score (1-to-1 greedy match with tolerant schema types)
    if t_count == 0 and p_count == 0:
        type_score = 1.0
    elif t_count == 0 or p_count == 0:
        type_score = 0.25 if max(r_count, p_count) == 1 else 0.0
    else:
        # Prefer exact type matches first, then tolerant matches
        used_t: set = set()
        used_q: set = set()
        matched = 0
        for exact_only in (True, False):
            for qi, qp in enumerate(q_params):
                if qi in used_q:
                    continue
                q_t = _normalize_schema_param_type(qp.get("type"))
                q_v = qp.get("value")
                for ti, (_, tspec) in enumerate(all_tool_params):
                    if ti in used_t:
                        continue
                    t_t = _normalize_schema_param_type(tspec.get("type"))
                    ok = (q_t == t_t) if exact_only else _param_type_compatible_soft(q_t, q_v, t_t)
                    if ok:
                        used_q.add(qi)
                        used_t.add(ti)
                        matched += 1
                        break
        denom = max(r_count, p_count, 1)
        type_score = min(1.0, matched / denom)

    # 4. Hint & target_output lexical overlap against tool parameter names/descriptions
    hint_tokens: set = set()
    for qp in q_params:
        hint_tokens |= _tokenize_hint_text(qp.get("hint", ""))
    target_tokens: set = set()
    for tgt in q_targets:
        target_tokens |= _tokenize_hint_text(tgt)

    tool_param_tokens: set = set()
    for pname, pspec in all_tool_params:
        tool_param_tokens |= _tokenize_hint_text(pname)
        tool_param_tokens |= _tokenize_hint_text(pspec.get("description", ""))
    tool_text_tokens = (
        _tokenize_hint_text(tool_info["name"])
        | _tokenize_hint_text(tool_info["description"])
        | tool_param_tokens
    )

    if hint_tokens and tool_param_tokens:
        hint_overlap = len(hint_tokens & tool_param_tokens) / len(hint_tokens)
    elif not hint_tokens and not tool_param_tokens:
        hint_overlap = 1.0
    else:
        hint_overlap = 0.5

    if target_tokens and tool_text_tokens:
        target_overlap = len(target_tokens & tool_text_tokens) / len(target_tokens)
    else:
        target_overlap = 0.5

    lexical_score = 0.6 * hint_overlap + 0.4 * target_overlap

    return {
        "op": op_score,
        "count": count_score,
        "type": type_score,
        "lexical": lexical_score,
    }


def score_tools_with_parsed_query_detailed(
    tools: List[Any],
    parsed_query: Optional[Dict[str, Any]],
    *,
    op_weight: float = 0.40,
    count_weight: float = 0.30,
    type_weight: float = 0.15,
    lexical_weight: float = 0.15,
) -> Dict[str, Dict[str, float]]:
    """Compute detailed per-signal and combined ``[0, 1]`` scores for each tool."""
    total_w = op_weight + count_weight + type_weight + lexical_weight
    if total_w <= 0:
        raise ValueError("Sum of scoring weights must be positive.")

    results: Dict[str, Dict[str, float]] = {}
    for tool in tools:
        info = extract_tool_schema_info(tool)
        t_name = info["name"]
        if parsed_query is None:
            results[t_name] = {
                "op": 0.5,
                "count": 0.5,
                "type": 0.5,
                "lexical": 0.5,
                "combined": 0.5,
            }
            continue
        parts = _score_single_tool_detailed(info, parsed_query)
        combined = (
            op_weight * parts["op"]
            + count_weight * parts["count"]
            + type_weight * parts["type"]
            + lexical_weight * parts["lexical"]
        ) / total_w
        parts["combined"] = max(0.0, min(1.0, combined))
        results[t_name] = parts
    return results


def score_tools_with_parsed_query(
    tools: List[Any],
    parsed_query: Optional[Dict[str, Any]],
    *,
    op_weight: float = 0.40,
    count_weight: float = 0.30,
    type_weight: float = 0.15,
    lexical_weight: float = 0.15,
) -> Dict[str, float]:
    """Return a ``{tool_name: score_in_[0, 1]}`` dict compatible with ``scorers.py``.

    Designed for direct consumption by ``agents/custom/scorers.py`` (Riccardo)
    and ``agents/custom/hybrid_shortlister.py`` (Matilde). If ``parsed_query``
    is ``None``, returns neutral ``0.5`` scores for every tool.
    """
    detailed = score_tools_with_parsed_query_detailed(
        tools,
        parsed_query,
        op_weight=op_weight,
        count_weight=count_weight,
        type_weight=type_weight,
        lexical_weight=lexical_weight,
    )
    return {name: vals["combined"] for name, vals in detailed.items()}


def _minmax_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-12:
        return {k: 0.5 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def apply_parsed_query_rerank(
    tools: List[Any],
    base_scores: Dict[str, float],
    parsed_query: Optional[Dict[str, Any]],
    *,
    mode: IntegrationMode = "pre",
    top_k: int = 20,
    rerank_pool_k: int = 20,
    alpha: float = 0.40,
    op_weight: float = 0.40,
    count_weight: float = 0.30,
    type_weight: float = 0.15,
    lexical_weight: float = 0.15,
) -> List[Any]:
    """Rank/shortlist tools combining ``base_scores`` with soft ``parsed_query`` signals.

    Supports the exact S6 pipeline placement switch:
    - ``"off"`` / ``"tool_call"`` (or ``parsed_query is None`` or ``alpha <= 0``):
      preserves the baseline ordering strictly by ``base_scores``.
    - ``"pre"`` / ``"pre+tool_call"``: blends normalized ``base_scores`` and
      ``parsed_query`` scores across the **entire** candidate catalog before
      selecting ``top_k`` (empirically optimal in S6).
    - ``"post_top20"``: takes the top ``rerank_pool_k`` (default 20) candidates
      strictly by ``base_scores``, then softly reranks **only** within that pool.
    """
    if not tools:
        return []

    tool_names = [extract_tool_schema_info(t)["name"] for t in tools]
    pinned = [t for t, n in zip(tools, tool_names) if n.startswith("query_")]
    candidates = [(t, n) for t, n in zip(tools, tool_names) if not n.startswith("query_")]
    remaining_slots = max(0, top_k - len(pinned))
    if remaining_slots == 0 or not candidates:
        return pinned[:top_k]

    sorted_base = sorted(
        candidates,
        key=lambda tn: float(base_scores.get(tn[1], 0.0)),
        reverse=True,
    )

    effective_mode = "pre" if mode == "pre+tool_call" else mode
    if effective_mode not in {"pre", "post_top20"} or parsed_query is None or alpha <= 0.0:
        return pinned + [t for t, _ in sorted_base[:remaining_slots]]

    alpha_clamped = max(0.0, min(1.0, float(alpha)))

    if effective_mode == "pre":
        pool_tools = [t for t, _ in sorted_base]
        pool_base = {n: float(base_scores.get(n, 0.0)) for _, n in sorted_base}
        pool_base_norm = _minmax_normalize(pool_base)
        qp_scores = score_tools_with_parsed_query(
            pool_tools,
            parsed_query,
            op_weight=op_weight,
            count_weight=count_weight,
            type_weight=type_weight,
            lexical_weight=lexical_weight,
        )
        reranked = sorted(
            sorted_base,
            key=lambda tn: (
                (1.0 - alpha_clamped) * pool_base_norm[tn[1]]
                + alpha_clamped * qp_scores[tn[1]]
            ),
            reverse=True,
        )
        return pinned + [t for t, _ in reranked[:remaining_slots]]

    # mode == "post_top20": only rerank within top rerank_pool_k base candidates
    pool_size = min(len(sorted_base), max(1, rerank_pool_k))
    head = sorted_base[:pool_size]
    tail = sorted_base[pool_size:]

    head_tools = [t for t, _ in head]
    head_base = {n: float(base_scores.get(n, 0.0)) for _, n in head}
    head_base_norm = _minmax_normalize(head_base)
    qp_scores = score_tools_with_parsed_query(
        head_tools,
        parsed_query,
        op_weight=op_weight,
        count_weight=count_weight,
        type_weight=type_weight,
        lexical_weight=lexical_weight,
    )
    reranked_head = sorted(
        head,
        key=lambda tn: (
            (1.0 - alpha_clamped) * head_base_norm[tn[1]]
            + alpha_clamped * qp_scores[tn[1]]
        ),
        reverse=True,
    )
    combined = reranked_head + tail
    return pinned + [t for t, _ in combined[:remaining_slots]]


def format_parsed_query_for_prompt(
    parsed_query: Optional[Dict[str, Any]],
) -> str:
    """Format ``parsed_query`` as a compact, non-prescriptive hint for ``tool_call``.

    Designed for optional injection into ``tool_executor.py`` (Jacopo) or the
    ReAct agent system/user context. Returns ``""`` when ``parsed_query`` is
    ``None`` so disabling the parser has zero prompt side-effects.
    """
    if not parsed_query:
        return ""

    op = parsed_query.get("operation", "other")
    targets = parsed_query.get("target_output") or []
    params = parsed_query.get("params") or []

    lines = [
        "[Structured Query Hint (soft guidance — always verify against tool schemas)]",
        f"- Requested operation: {op}",
    ]
    if targets:
        lines.append(f"- Target output: {', '.join(str(t) for t in targets)}")
    if params:
        lines.append("- Explicit filter/limit values found in query:")
        for p in params:
            hint = p.get("hint", "value")
            val = p.get("value")
            ptype = p.get("type", "str")
            lines.append(f"  - {hint} = {json.dumps(val, ensure_ascii=False)} ({ptype})")
    else:
        lines.append("- Explicit filter/limit values found in query: none")

    lines.append(
        "- Note: Some endpoints expect domain-specific encodings (e.g. abbreviations, "
        "SQL '%' wildcards) or implicit parameters; follow the selected tool's schema."
    )
    return "\n".join(lines)
