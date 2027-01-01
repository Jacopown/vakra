"""Unit tests for agents.custom.tool_guidance (Member 4)."""

import asyncio
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from pydantic import Field, create_model
import pytest

from agents.agent_interface import LangGraphReActAgent, Message
from agents.custom.loop_retry import NO_CALL_MESSAGE, NO_DATA_MESSAGE
from agents.custom.tool_guidance import RETRY_ADVICE, SINGLE_TOOL, add_guidance, build_guidance


async def get_names(city):
    return '{"names": ["Bar Roma"]}' if city == "Rome" else '{"names": []}'


def make_tools(count):
    schema = create_model("Input", city=(str, ...))
    return [
        StructuredTool(name=f"get_names_{i}", description="Names by city", coroutine=get_names, args_schema=schema)
        for i in range(count)
    ]


class FakeLLM(GenericFakeChatModel):
    received: Any = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.received.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def call(city, text=""):
    return AIMessage(content=text, tool_calls=[{"name": "get_names_0", "args": {"city": city}, "id": city}])


def run(replies, tool_count=4, question="question", **options):
    """Return the response and the messages received by the LLM at each step."""
    llm = FakeLLM(messages=iter(replies))
    agent = LangGraphReActAgent(llm=llm, tools=make_tools(tool_count), **options)
    return asyncio.run(agent.run(question)), llm.received


@pytest.mark.parametrize("tool_count, compared", [(20, 3), (3, 3), (2, 2)])
def test_never_asks_to_compare_more_tools_than_available(tool_count, compared):
    assert f"The {compared} tools that fit best" in build_guidance(tool_count)


def test_nothing_to_compare():
    assert build_guidance(1) == SINGLE_TOOL
    assert build_guidance(0) == ""
    assert add_guidance([HumanMessage(content="q")], 0) == [HumanMessage(content="q")]


def test_existing_system_message_is_kept():
    messages = add_guidance([SystemMessage(content="policy"), HumanMessage(content="q")], 5)
    assert [type(m) for m in messages] == [SystemMessage, HumanMessage]
    assert messages[0].content == "policy\n\n" + build_guidance(5)


def test_module_off_is_the_baseline():
    response, received = run([call("Rome"), AIMessage(content="Bar Roma")])
    assert received[0] == [HumanMessage(content="question", id=received[0][0].id)]
    assert response.metadata == {}


def test_guidance_reaches_the_llm_once():
    history = [Message(role="user", content="q1"), Message(role="assistant", content="a1"),
               Message(role="user", content="q2")]
    response, received = run([call("Rome", "1. A name..."), AIMessage(content="Bar Roma")],
                             question=history, tool_guidance=True)
    for messages in received:
        assert [m.content for m in messages if isinstance(m, SystemMessage)] == [build_guidance(4)]
        assert isinstance(messages[0], SystemMessage)
    assert response.content == "Bar Roma"
    assert response.metadata == {"comparison_written": 1}


def test_counts_the_shortlisted_tools(monkeypatch):
    class TwoTools:
        def __init__(self, top_k):
            pass

        def encode_tools(self, tools):
            pass

        def shortlist(self, query, tools):
            return tools[:2]

    monkeypatch.setattr("agents.agent_interface.ToolShortlister", TwoTools)
    _, received = run([call("Rome"), AIMessage(content="x")], tool_count=10, top_k_tools=2, tool_guidance=True)
    assert received[0][0].content == build_guidance(2)


def sent_back(received):
    return received[-1][-1].content if isinstance(received[-1][-1], HumanMessage) else None


@pytest.mark.parametrize("options, tool_count, text, expected", [
    ({"tool_guidance": True}, 4, "1. A name...", NO_DATA_MESSAGE + RETRY_ADVICE),
    ({"tool_guidance": True}, 4, "", NO_DATA_MESSAGE),
    ({"tool_guidance": True}, 1, "1. A name...", NO_DATA_MESSAGE),
    ({}, 4, "1. A name...", NO_DATA_MESSAGE),
], ids=["compared", "comparison skipped", "single tool", "module off"])
def test_retry_mentions_the_comparison_only_if_written(options, tool_count, text, expected):
    replies = [call("Oslo", text), AIMessage(content="nothing"), AIMessage(content="still nothing")]
    _, received = run(replies, tool_count, max_loop_retries=1, **options)
    assert sent_back(received) == expected


def test_comparison_without_a_call_is_sent_back():
    replies = [AIMessage(content="1. A name..."), call("Oslo"), AIMessage(content="nothing"),
               call("Rome"), AIMessage(content="Bar Roma")]
    response, received = run(replies, tool_guidance=True, max_loop_retries=2)
    assert received[1][-1].content == NO_CALL_MESSAGE
    assert received[3][-1].content == NO_DATA_MESSAGE + RETRY_ADVICE
    assert response.content == "Bar Roma"
    assert response.metadata == {"loop_retries": 2, "comparison_written": 1}
