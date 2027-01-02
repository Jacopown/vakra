"""Anti loop (Member 4): stop the LLM when it keeps repeating the same tool calls.

Sometimes the LLM gets stuck and writes the same call hundreds of times in one reply,
until the context is full. All the copies are executed, and the last one, cut in half,
makes the LLM server reject the next request. This module:

    1. limits the length of each reply (limit_reply_length);
    2. removes incomplete calls and copies inside one reply (check_reply);
    3. answers calls already made earlier with a reminder, without executing them.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

logger = logging.getLogger(__name__)

DEFAULT_MAX_REPLY_TOKENS = 2048
# After this many replies in a row made only of repeated calls, the loop is closed
MAX_REPEATED_REPLIES = 2

REPEATED_CALL = "repeated_call"  # artifact of the messages that replace a repeated call
REPEATED_CALL_MESSAGE = (
    "You have already made this exact call: its result is above. "
    "Use that result, or make a different call."
)


def limit_reply_length(llm: BaseChatModel, max_tokens: int) -> BaseChatModel:
    """Return a copy of the LLM that writes at most max_tokens per reply."""
    for name in ("max_tokens", "num_predict"):  # num_predict is the name used by Ollama
        if name in type(llm).model_fields:
            return llm.model_copy(update={name: max_tokens})
    logger.warning("Cannot limit the reply length of %s", type(llm).__name__)
    return llm


def _signature(tool_call: dict[str, Any]) -> str:
    return json.dumps([tool_call["name"], tool_call["args"]], sort_keys=True, default=str)


def is_repeated_call(message: BaseMessage) -> bool:
    """Tell whether a tool message is the reminder for a call that was not executed."""
    return isinstance(message, ToolMessage) and message.artifact == REPEATED_CALL


def _repeated_replies_in_a_row(messages: Sequence[BaseMessage]) -> int:
    """Count the latest consecutive replies in which no call was executed."""
    count = 0
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            count += 1
        elif not is_repeated_call(message):
            break
    return count


def check_reply(state: dict[str, Any]) -> dict[str, list[BaseMessage]]:
    """Clean the last LLM reply before its calls are executed (LangGraph hook)."""
    *previous, reply = state["messages"]
    already_made = {
        _signature(call)
        for message in previous
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }

    unique: dict[str, dict[str, Any]] = {}
    for call in reply.tool_calls:
        unique.setdefault(_signature(call), call)
    calls = list(unique.values())
    repeated = [call for call in calls if _signature(call) in already_made]

    if calls and len(repeated) == len(calls):
        if _repeated_replies_in_a_row(previous) >= MAX_REPEATED_REPLIES:
            calls, repeated = [], []  # still stuck: no calls left means end of the loop

    removed = len(reply.tool_calls) + len(reply.invalid_tool_calls) - len(calls)
    cleaned = reply.model_copy(
        update={
            "tool_calls": calls,
            "invalid_tool_calls": [],
            "additional_kwargs": {
                key: value for key, value in reply.additional_kwargs.items() if key != "tool_calls"
            },
            "response_metadata": {**reply.response_metadata, "calls_removed": removed},
        }
    )
    reminders = [
        ToolMessage(
            content=REPEATED_CALL_MESSAGE,
            tool_call_id=call["id"],
            name=call["name"],
            artifact=REPEATED_CALL,
        )
        for call in repeated
    ]
    return {"messages": [cleaned, *reminders]}


def count_interventions(messages: Sequence[BaseMessage]) -> dict[str, int]:
    """Count what this module did, to report it in the ablation."""
    replies = [m.response_metadata for m in messages if isinstance(m, AIMessage)]
    return {
        "replies_cut": sum(r.get("finish_reason") == "length" for r in replies),
        "calls_removed": sum(r.get("calls_removed", 0) for r in replies),
        "calls_repeated": sum(is_repeated_call(m) for m in messages),
    }
