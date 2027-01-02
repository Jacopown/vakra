"""Tool executor (Member 4): recover from empty results and shorten huge ones.

The APIs do not report a badly formatted value: searching for "Hayward" when the
database stores "HAYWARD" simply returns an empty list. When a call comes back
empty, this module repeats it changing only the upper/lower case of the text
arguments (no LLM involved) and stops at the first one that returns data.

    LLM call -> API -> ok / error : returned unchanged
                    -> empty      : try the variants -> data found : return it, with a note
                                                     -> still empty: return the first result

Some APIs return a huge amount of data (one returned 320,000 rows), which does not fit
in the context of the LLM. The LLM can be given only the beginning, while the complete
result is kept for the final answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from typing import Any, Awaitable, Callable, Iterator, Literal, Sequence

from langchain_core.tools import StructuredTool

from agents.custom.output_formatter import is_valid_tool_result

logger = logging.getLogger(__name__)

Outcome = Literal["ok", "empty", "error"]
CallTool = Callable[..., Awaitable[Any]]

DEFAULT_MAX_VARIANTS = 12
DEFAULT_MAX_OUTPUT_CHARS = 8000


@dataclass
class ToolExecution:
    """What happened during one tool call requested by the LLM."""

    result: Any  # complete API result, without the notes and cuts made for the LLM
    outcome: Outcome
    changed_args: dict[str, str] = field(default_factory=dict)  # empty if not recovered
    variants_tried: int = 0
    truncated: bool = False  # True if the LLM received only the beginning


def classify_result(raw_result: Any) -> Outcome:
    """Classify an API result. Zero and False are data, so they count as "ok"."""
    if is_valid_tool_result(raw_result):
        return "ok"

    payload = raw_result
    if isinstance(raw_result, str):
        if raw_result.strip().lower().startswith(("error", "exception", "traceback", "failed")):
            return "error"
        try:
            payload = json.loads(raw_result)
        except json.JSONDecodeError:
            return "empty"

    if isinstance(payload, dict):
        has_error = payload.get("error") or payload.get("errors")
        if has_error or str(payload.get("status", "")).lower() in {"error", "failed"}:
            return "error"
    return "empty"


# Only upper/lower case changes: they are generic and do not depend on a domain.
_REWRITES: tuple[Callable[[str], str], ...] = (
    str.upper,  # Hayward    -> HAYWARD
    str.lower,  # Single     -> single
    str.capitalize,  # complaint  -> Complaint
    str.title,  # new york   -> New York
)


def generate_variants(arguments: dict[str, Any]) -> Iterator[dict[str, str]]:
    """Yield the arguments to change in each new attempt, without duplicates.

    Each rewrite is applied to one text argument at a time, then to all of them.
    Numbers and strings without letters (dates, codes) are never touched.
    """
    texts = {
        name: value
        for name, value in arguments.items()
        if isinstance(value, str) and any(char.isalpha() for char in value)
    }
    seen: list[dict[str, str]] = [{}]
    for rewrite in _REWRITES:
        changes = {name: rewrite(value) for name, value in texts.items()}
        changes = {name: new for name, new in changes.items() if new != texts[name]}
        for candidate in [*({name: new} for name, new in changes.items()), changes]:
            if candidate not in seen:
                seen.append(candidate)
                yield candidate


async def execute_with_variants(
    call_tool: CallTool,
    arguments: dict[str, Any],
    max_variants: int = DEFAULT_MAX_VARIANTS,
) -> ToolExecution:
    """Call the tool and, only if the result is empty, try the format variants."""
    first_result = await call_tool(**arguments)
    outcome = classify_result(first_result)
    execution = ToolExecution(result=first_result, outcome=outcome)
    if outcome != "empty":
        return execution

    for changed in generate_variants(arguments):
        if execution.variants_tried >= max_variants:
            break
        execution.variants_tried += 1
        try:
            result = await call_tool(**{**arguments, **changed})
        except Exception as exc:
            logger.warning("Variant %s failed: %s", changed, exc)
            break
        outcome = classify_result(result)
        if outcome == "ok":
            execution.result = result
            execution.outcome = "ok"
            execution.changed_args = changed
            break
        if outcome == "error":
            # Typically the 30 s API timeout: further attempts would wait again.
            break
    return execution


def truncate_output(text: str, max_chars: int) -> str:
    """Keep the beginning of a long result and tell the LLM that it was cut."""
    return (
        f"{text[:max_chars]}\n\n"
        f"[Output cut: only the first {max_chars:,} of {len(text):,} characters are shown. "
        "The list is not complete, so do not count or compare its items. If you need a count "
        "or a specific value, use a more specific tool.]"
    )


def _content_for_llm(arguments: dict[str, Any], execution: ToolExecution, max_output_chars: int) -> Any:
    """Return what the LLM reads: the result, cut if too long, plus a note if we changed a value."""
    content = execution.result
    if max_output_chars > 0 and isinstance(content, str) and len(content) > max_output_chars:
        content = truncate_output(content, max_output_chars)
        execution.truncated = True

    if not execution.changed_args:
        return content
    old = {name: arguments[name] for name in execution.changed_args}
    return (
        f"{content}\n\n"
        f"Note: no data was found with {json.dumps(old, ensure_ascii=False)}. "
        f"The data above was found with {json.dumps(execution.changed_args, ensure_ascii=False)}."
    )


def wrap_tools(
    tools: Sequence[StructuredTool],
    max_variants: int = 0,
    max_output_chars: int = 0,
) -> list[StructuredTool]:
    """Return copies of the tools with format variants and output cut (0 = off).

    Name, description and parameters are unchanged, so the LLM and the shortlister
    see the same tools. The ToolExecution is attached to the message as `artifact`.
    """

    def wrap(tool: StructuredTool) -> StructuredTool:
        async def run(**kwargs: Any) -> tuple[Any, ToolExecution]:
            execution = await execute_with_variants(tool.coroutine, kwargs, max_variants)
            return _content_for_llm(kwargs, execution, max_output_chars), execution

        return tool.model_copy(
            update={"func": None, "coroutine": run, "response_format": "content_and_artifact"}
        )

    return [wrap(tool) for tool in tools]


def build_tool_call_record(
    tool_name: str,
    arguments: dict[str, Any],
    content: Any,
    execution: Any = None,
) -> dict[str, Any]:
    """Build the entry saved in `tool_calls` for one call.

    Without a ToolExecution (module off) the entry is the baseline one. Otherwise it
    holds the call that produced the data and the complete result.
    """
    if not isinstance(execution, ToolExecution):
        return {"tool_name": tool_name, "arguments": arguments, "result": content}
    return {
        "tool_name": tool_name,
        "arguments": {**arguments, **execution.changed_args},
        "result": execution.result,
        "outcome": execution.outcome,
        "changed_args": execution.changed_args,
        "variants_tried": execution.variants_tried,
        "truncated": execution.truncated,
    }
