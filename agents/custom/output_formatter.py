"""Direct deterministic output formatter (Member 5).

When a tool call succeeds with a valid, non-empty payload, this module bypasses
the final LLM reformulation step and returns the tool output directly (raw JSON
or clean deterministic text), pruning failed/empty retries from the trace.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Literal, Mapping, Sequence

FormatMode = Literal["raw", "clean"]
MultiValidPolicy = Literal["last", "fallback"]

_ERROR_EXACT = {"error", "failed", "no result"}
_ERROR_PREFIXES = ("error:", "error calling ", "exception:", "traceback")


@dataclass(frozen=True)
class FormattedOutput:
    """Result returned by the direct output formatter."""

    answer: str
    used_bypass: bool
    reason: str
    selected_tool_calls: tuple[Mapping[str, Any], ...] = ()


def _validate_options(mode: str, on_multiple_valid: str = "last") -> None:
    if mode not in ("raw", "clean"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'raw' or 'clean'.")
    if on_multiple_valid not in ("last", "fallback"):
        raise ValueError(
            f"Unsupported on_multiple_valid {on_multiple_valid!r}; expected 'last' or 'fallback'."
        )


def _has_valid_payload(value: Any) -> bool:
    """Return True if a parsed JSON/Python value contains non-empty data."""
    if value is None:
        return False
    if isinstance(value, (bool, int, float)):
        return True  # 0, 0.0 and False are valid answers (e.g. {"count": 0})
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(_has_valid_payload(item) for item in value)
    if isinstance(value, dict):
        if not value or value.get("error") or value.get("errors"):
            return False
        if str(value.get("status", "")).lower() in {"error", "failed"}:
            return False
        return any(_has_valid_payload(v) for v in value.values())
    return True


def is_valid_tool_result(raw_result: Any) -> bool:
    """Return True if a tool result is neither an error nor an empty payload."""
    if raw_result is None:
        return False
    if isinstance(raw_result, str):
        text = raw_result.strip()
        low = text.lower()
        if not text or low in _ERROR_EXACT or low.startswith(_ERROR_PREFIXES):
            return False
        try:
            return _has_valid_payload(json.loads(text))
        except json.JSONDecodeError:
            return True  # Non-JSON plain text response
    return _has_valid_payload(raw_result)


def _format_value(value: Any) -> str:
    """Deterministically turn a parsed JSON value into clean, grounded text."""
    if value is None:
        return ""
    if isinstance(value, (bool, int, float, str)):
        return str(value)
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_format_value(v)}" for k, v in value.items())
    if isinstance(value, list):
        if not value:
            return ""
        if all(isinstance(row, list) and len(row) == 1 for row in value):
            return ", ".join(_format_value(row[0]) for row in value)
        if any(isinstance(item, (list, dict)) for item in value):
            return "\n".join(_format_value(item) for item in value)
        return ", ".join(_format_value(item) for item in value)
    return str(value)


def format_tool_result(raw_result: Any, mode: FormatMode = "clean") -> str:
    """Format a single valid tool result in ``raw`` or ``clean`` mode."""
    _validate_options(mode)
    if mode == "raw":
        return raw_result.strip() if isinstance(raw_result, str) else json.dumps(raw_result, ensure_ascii=False)

    parsed = raw_result
    if isinstance(raw_result, str):
        text = raw_result.strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return text

    if isinstance(parsed, dict) and len(parsed) == 1:
        parsed = next(iter(parsed.values()))
    return _format_value(parsed)


def format_direct_output(
    tool_calls: Sequence[Mapping[str, Any]],
    mode: FormatMode = "clean",
    fallback_answer: str = "",
    on_multiple_valid: MultiValidPolicy = "last",
) -> FormattedOutput:
    """Decide whether to bypass LLM synthesis and return the direct tool output."""
    _validate_options(mode, on_multiple_valid)

    if not tool_calls:
        return FormattedOutput(fallback_answer, False, "fallback_no_tool_calls", ())

    valid_calls = [tc for tc in tool_calls if is_valid_tool_result(tc.get("result"))]
    if not valid_calls:
        return FormattedOutput(fallback_answer, False, "fallback_all_failed_or_empty", tuple(tool_calls))

    if len(valid_calls) == 1:
        winning = valid_calls[0]
        reason = "direct_single_tool" if len(tool_calls) == 1 else "direct_after_retry"
        return FormattedOutput(format_tool_result(winning.get("result"), mode), True, reason, (winning,))

    if on_multiple_valid == "fallback":
        return FormattedOutput(fallback_answer, False, "fallback_multiple_valid_tools", tuple(valid_calls))

    winning = valid_calls[-1]
    return FormattedOutput(
        format_tool_result(winning.get("result"), mode),
        True,
        "direct_last_of_multiple_valid",
        (winning,),
    )


class DirectOutputFormatter:
    """Configurable wrapper around ``format_direct_output`` for ablation pipelines."""

    def __init__(self, mode: FormatMode = "clean", on_multiple_valid: MultiValidPolicy = "last") -> None:
        _validate_options(mode, on_multiple_valid)
        self.mode = mode
        self.on_multiple_valid = on_multiple_valid

    def format(self, tool_calls: Sequence[Mapping[str, Any]], fallback_answer: str = "") -> FormattedOutput:
        return format_direct_output(tool_calls, self.mode, fallback_answer, self.on_multiple_valid)
