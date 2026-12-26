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


def create_query_parser(backend: str = "none", **kwargs: Any) -> QueryParser:
    """Factory for instantiating a QueryParser backend by name.

    Supported backends (extended in S3/S4):
    - ``"none"`` / ``"off"`` / ``"null"`` -> ``NullQueryParser``
    - ``"empty"`` -> ``EmptyQueryParser``
    """
    name = (backend or "none").strip().lower()
    if name in {"none", "off", "null"}:
        return NullQueryParser(**kwargs)
    if name == "empty":
        return EmptyQueryParser(**kwargs)
    raise ValueError(
        f"Unknown query parser backend: {backend!r}. "
        "Available backends: 'none', 'empty'."
    )
