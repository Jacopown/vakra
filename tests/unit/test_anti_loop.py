"""Unit tests for agents.custom.anti_loop (Member 4)."""

import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from pydantic import create_model
import pytest

from agents.agent_interface import LangGraphReActAgent
from agents.custom.anti_loop import (
    REPEATED_CALL,
    REPEATED_CALL_MESSAGE,
    check_reply,
    limit_reply_length,
)
from agents.custom.loop_retry import has_data

DATA = '{"names": ["Bar Roma"]}'


class FakeLLM(GenericFakeChatModel):
    max_tokens: int | None = None
    requests: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.requests.append(list(messages))
        # The real server rejects a conversation that contains an incomplete call
        if any(isinstance(m, AIMessage) and m.invalid_tool_calls for m in messages):
            raise RuntimeError("Failed to parse tool call arguments as JSON")
        return super()._generate(messages, *args, **kwargs)


_next_id = iter(range(10_000))


def reply(*cities, incomplete=False, content="", **metadata):
    calls = [{"name": "get_names", "args": {"city": c}, "id": str(next(_next_id))} for c in cities]
    broken = [{"name": "get_names", "args": '{"ci', "id": "x", "error": None}] if incomplete else []
    return AIMessage(
        content=content, tool_calls=calls, invalid_tool_calls=broken, response_metadata=metadata
    )


def run(replies, max_reply_tokens=2048, **options):
    executed = []

    async def get_names(city):
        executed.append(city)
        return DATA

    tool = StructuredTool(
        name="get_names",
        description="Names by city",
        coroutine=get_names,
        args_schema=create_model("Input", city=(str, ...)),
    )
    llm = FakeLLM(messages=iter(replies), requests=[])
    agent = LangGraphReActAgent(llm=llm, tools=[tool], max_reply_tokens=max_reply_tokens, **options)
    return asyncio.run(agent.run("question")), executed


DONE = AIMessage(content="done")


def test_module_off_is_the_baseline():
    response, executed = run([reply("Rome", "Rome"), reply("Rome"), DONE], max_reply_tokens=0)
    assert executed == ["Rome"] * 3 and len(response.tool_calls) == 3
    assert response.metadata == {}


def test_module_off_crashes_on_an_incomplete_call():
    with pytest.raises(RuntimeError):
        run([reply("Rome", incomplete=True), DONE], max_reply_tokens=0)


def test_different_calls_are_all_executed():
    response, executed = run([reply("Rome", "Milan"), reply("Turin"), DONE])
    assert sorted(executed[:2]) == ["Milan", "Rome"] and executed[2] == "Turin"
    assert response.metadata == {} and response.content == "done"


def test_copies_in_one_reply_are_executed_once():
    response, executed = run([reply(*["Rome"] * 262, "Milan"), DONE])
    assert sorted(executed) == ["Milan", "Rome"]
    assert len(response.tool_calls) == 2
    assert response.metadata == {"calls_removed": 261}


def test_order_of_the_calls_is_kept():
    message = reply("Rome", "Milan", "Rome", "Turin")
    (cleaned,) = check_reply({"messages": [message]})["messages"]
    assert [call["args"]["city"] for call in cleaned.tool_calls] == ["Rome", "Milan", "Turin"]


def test_incomplete_call_is_removed_instead_of_crashing():
    response, executed = run([reply("Rome", incomplete=True, finish_reason="length"), DONE])
    assert executed == ["Rome"] and response.content == "done"
    assert response.metadata == {"replies_cut": 1, "calls_removed": 1}


def test_call_already_made_is_not_executed_again():
    response, executed = run([reply("Rome"), reply("Rome"), reply("Milan"), DONE])
    assert executed == ["Rome", "Milan"]
    assert [tc["arguments"]["city"] for tc in response.tool_calls] == ["Rome", "Milan"]
    seen = [s["content"] for s in response.trajectory if s["type"] == "ToolMessage"]
    assert seen == [DATA, REPEATED_CALL_MESSAGE, DATA]
    assert response.metadata == {"calls_repeated": 1}


def test_new_calls_are_executed_next_to_a_repeated_one():
    response, executed = run([reply("Rome"), reply("Rome", "Milan"), DONE])
    assert executed == ["Rome", "Milan"] and response.content == "done"


def test_loop_is_closed_if_the_llm_never_stops_repeating():
    replies = [reply("Rome"), reply("Rome"), reply("Rome"), reply("Rome", content="stuck"), DONE]
    response, executed = run(replies)
    assert executed == ["Rome"] and response.content == "stuck"


def test_reminder_does_not_count_as_data():
    message = ToolMessage(content=REPEATED_CALL_MESSAGE, tool_call_id="1", artifact=REPEATED_CALL)
    assert has_data(message) is False


def test_works_together_with_loop_retry():
    replies = [reply(incomplete=True), reply("Rome", "Rome"), DONE]
    response, executed = run(replies, max_loop_retries=2)
    assert executed == ["Rome"] and response.content == "done"
    assert response.metadata == {"loop_retries": 1, "calls_removed": 2}


def test_reply_length_reaches_the_request():
    llm = ChatOpenAI(model="x", api_key="x", base_url="http://localhost:1")
    limited = limit_reply_length(llm, 123)
    payload = limited._get_request_payload([("user", "hi")])
    assert 123 in (payload.get("max_tokens"), payload.get("max_completion_tokens"))
    assert llm.max_tokens is None
