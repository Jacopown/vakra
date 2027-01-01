"""Loop retry (Member 4): do not let the LLM finish without data.

The agent loop ends as soon as the LLM writes an answer instead of a tool call, even
if no call returned data. While there are retries left, this module sends it back
into the loop with a short message, keeping the whole conversation.

    LLM wants to finish -> some call returned data       : finish
                        -> only empty results or errors  : back into the loop
                        -> no tool called                : back into the loop
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agents.custom.anti_loop import is_repeated_call
from agents.custom.tool_executor import ToolExecution, classify_result

logger = logging.getLogger(__name__)

AskAgent = Callable[[list[BaseMessage]], Awaitable[dict[str, Any]]]

DEFAULT_MAX_LOOP_RETRIES = 2

NO_CALL_MESSAGE = (
    "You have not called any tool. Do not answer from memory: "
    "call the tool that best matches the question."
)
NO_DATA_MESSAGE = (
    "None of your tool calls returned data, so do not answer yet. "
    "Check how the values are written (for example names, codes or dates) against the "
    "question and the parameter descriptions, or try a different tool. "
    "Do not repeat a call you have already made."
)
CASE_ALREADY_TRIED = " Changing only the upper/lower case has already been tried."


def has_data(message: ToolMessage) -> bool:
    """Tell whether a tool message contains data (zero and False are data)."""
    if is_repeated_call(message):
        return False
    if isinstance(message.artifact, ToolExecution):
        return message.artifact.outcome == "ok"
    return classify_result(message.content) == "ok"


def retry_message(new_messages: Sequence[BaseMessage]) -> str | None:
    """Return the message that sends the LLM back into the loop, or None to finish."""
    tool_messages = [m for m in new_messages if isinstance(m, ToolMessage)]
    if not tool_messages:
        return NO_CALL_MESSAGE
    if any(has_data(m) for m in tool_messages):
        return None
    case_tried = any(
        isinstance(m.artifact, ToolExecution) and m.artifact.variants_tried
        for m in tool_messages
    )
    return NO_DATA_MESSAGE + (CASE_ALREADY_TRIED if case_tried else "")


async def run_until_data(
    ask_agent: AskAgent,
    messages: list[BaseMessage],
    max_retries: int = 0,
    is_text_tool_call: Callable[[str], bool] = lambda text: False,
    no_data_advice: Callable[[Sequence[BaseMessage]], str] = lambda new_messages: "",
) -> tuple[dict[str, Any], int]:
    """Run the agent loop, repeating it while there is no data and retries are left.

    With max_retries=0 the agent is run once, as in the baseline.
    no_data_advice(new_messages) is added to the message sent when the calls returned no data.
    A tool call written as text is left to the fallback of the agent, which runs it.
    Returns the last result and the number of retries used.
    """
    result = await ask_agent(messages)
    retries = 0
    while retries < max_retries:
        new_messages = result["messages"][len(messages):]  # skip the previous turns
        text = retry_message(new_messages)
        if text is None:
            break

        last = new_messages[-1] if new_messages else None
        if text == NO_CALL_MESSAGE and isinstance(last, AIMessage) and is_text_tool_call(last.content):
            break
        if text != NO_CALL_MESSAGE:
            text += no_data_advice(new_messages)

        retries += 1
        logger.info("Loop retry %d/%d: %s", retries, max_retries, text)
        try:
            result = await ask_agent([*result["messages"], HumanMessage(content=text)])
        except Exception as exc:
            # Keep the answer we already had instead of losing the whole question
            logger.warning("Loop retry %d failed: %s", retries, exc)
            break
    return result, retries
