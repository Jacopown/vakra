"""Tool guidance (Member 4): help the LLM choose the right tool before the first call.

In Task 2 the LLM receives only the question and the shortlisted tools, with no advice
on how to choose. This module adds a system message that asks it to compare the best
candidates in writing before calling one, and a sentence for the loop retry that sends
it back to that comparison.
"""

from __future__ import annotations

from typing import Sequence

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

# Fixed before any test: two similar tools plus one alternative
MAX_COMPARED_TOOLS = 3

COMPARISON = """\
Before your first tool call, write briefly:
1. What the question asks for: the result (a number, a list, a name...) and the values it gives.
2. The {count} tools that fit best. For each one: what it returns, which values it needs, and how \
it differs from the others. If you see no difference, say so.
3. The tool that answers the question most directly, using only values given in the question.
Then call that tool."""

SINGLE_TOOL = "When you call the tool, use only values given in the question."

RETRY_ADVICE = (
    " Go back to your comparison of the tools. Decide whether the tool was wrong "
    "or only a value was wrong, then make a different call."
)


def build_guidance(tool_count: int) -> str:
    """Return the instructions for the LLM, given how many tools it can call."""
    if tool_count == 0:
        return ""
    if tool_count == 1:
        return SINGLE_TOOL
    return COMPARISON.format(count=min(MAX_COMPARED_TOOLS, tool_count))


def add_guidance(messages: Sequence[BaseMessage], tool_count: int) -> list[BaseMessage]:
    """Return the messages with the guidance in the system message."""
    guidance = build_guidance(tool_count)
    if not guidance:
        return list(messages)
    if messages and isinstance(messages[0], SystemMessage):
        return [SystemMessage(content=f"{messages[0].content}\n\n{guidance}"), *messages[1:]]
    return [SystemMessage(content=guidance), *messages]


def comparison_written(new_messages: Sequence[BaseMessage]) -> bool:
    """Tell whether the LLM wrote some text before (or together with) its first call."""
    text_found = False
    for message in new_messages:
        if isinstance(message, AIMessage):
            text_found = text_found or bool(message.content)
            if message.tool_calls:
                return text_found
    return False


def build_retry_advice(new_messages: Sequence[BaseMessage], tool_count: int) -> str:
    """Return the sentence added to the loop retry (empty if there is no comparison)."""
    return RETRY_ADVICE if tool_count > 1 and comparison_written(new_messages) else ""
