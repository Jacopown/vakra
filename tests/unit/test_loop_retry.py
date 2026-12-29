"""Unit tests for agents.custom.loop_retry (Member 4)."""

import asyncio
import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from pydantic import create_model
import pytest

from agents.agent_interface import LangGraphReActAgent, Message
from agents.custom.loop_retry import CASE_ALREADY_TRIED, NO_CALL_MESSAGE, NO_DATA_MESSAGE
from agents.custom.tool_executor import with_format_variants

RESULTS = {
    "Rome": '{"names": ["Bar Roma"]}',
    "Zero": '{"count": 0}',
    "Slow": "Error calling API: ",
}
EMPTY = '{"names": []}'


async def get_names(city):
    return RESULTS.get(city, EMPTY)


TOOL = StructuredTool(
    name="get_names",
    description="Names by city",
    coroutine=get_names,
    args_schema=create_model("Input", city=(str, ...)),
)


class FakeLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(city):
    return AIMessage(content="", tool_calls=[{"name": "get_names", "args": {"city": city}, "id": city}])


def say(text):
    return AIMessage(content=text)


def failing_replies(*replies):
    """Yield the replies, then fail like the LLM server does on malformed JSON."""
    yield from replies
    raise RuntimeError("Failed to parse tool call arguments as JSON")


def run(replies, max_loop_retries=2, tools=(TOOL,), question="question"):
    agent = LangGraphReActAgent(
        llm=FakeLLM(messages=iter(replies)), tools=list(tools), max_loop_retries=max_loop_retries
    )
    return asyncio.run(agent.run(question))


def sent_back(response):
    """Messages added by the module (the first human message is the question)."""
    return [s["content"] for s in response.trajectory if s["type"] == "HumanMessage"][1:]


def cities(response):
    return [tc["arguments"]["city"] for tc in response.tool_calls]


@pytest.mark.parametrize("first", [[call("Oslo"), say("nothing")], [say("I think 3")]])
def test_module_off_is_the_baseline(first):
    response = run(first, max_loop_retries=0)
    assert sent_back(response) == [] and response.metadata == {}
    assert response.content == first[-1].content


@pytest.mark.parametrize("city", ["Rome", "Zero"])
def test_finishes_immediately_when_there_is_data(city):
    response = run([call(city), say("answer")])
    assert sent_back(response) == [] and response.content == "answer"


@pytest.mark.parametrize("city", ["Oslo", "Slow"], ids=["empty", "error"])
def test_no_data_goes_back_into_the_loop(city):
    response = run([call(city), say("nothing found"), call("Rome"), say("Bar Roma")])
    assert sent_back(response) == [NO_DATA_MESSAGE]
    assert cities(response) == [city, "Rome"]
    assert response.content == "Bar Roma"
    assert response.metadata == {"loop_retries": 1}


def test_no_call_goes_back_into_the_loop():
    response = run([say("I think 3"), call("Rome"), say("Bar Roma")])
    assert sent_back(response) == [NO_CALL_MESSAGE]
    assert cities(response) == ["Rome"] and response.content == "Bar Roma"


def test_data_found_before_an_empty_result_is_enough():
    response = run([call("Rome"), call("Oslo"), say("Bar Roma")])
    assert sent_back(response) == []


def test_stops_when_retries_are_over():
    replies = [call("Oslo"), say("no 1"), call("Paris"), say("no 2"), call("Berlin"), say("no 3")]
    response = run(replies)
    assert cities(response) == ["Oslo", "Paris", "Berlin"]
    assert response.content == "no 3" and response.metadata == {"loop_retries": 2}


def test_crash_during_a_retry_keeps_the_previous_answer():
    response = run(failing_replies(call("Oslo"), say("nothing found")))
    assert cities(response) == ["Oslo"] and response.content == "nothing found"


def test_crash_before_any_retry_is_still_an_error():
    with pytest.raises(RuntimeError):
        run(failing_replies())


def test_tool_call_written_as_text_is_left_to_the_agent_fallback():
    text_call = json.dumps({"name": "get_names", "arguments": {"city": "Rome"}})
    response = run([say(text_call)])
    assert sent_back(response) == [] and cities(response) == ["Rome"]


def test_previous_turns_do_not_count():
    history = [Message(role="user", content="q1"), Message(role="assistant", content="a1"),
               Message(role="user", content="q2")]
    response = run([say("I think 3"), call("Rome"), say("Bar Roma")], question=history)
    assert sent_back(response)[-1] == NO_CALL_MESSAGE


def test_works_together_with_format_variants():
    tools = with_format_variants([TOOL])
    recovered = run([call("ROME"), say("Bar Roma")], tools=tools)
    assert sent_back(recovered) == [] and cities(recovered) == ["Rome"]

    empty = run([call("Oslo"), say("nothing"), call("Rome"), say("Bar Roma")], tools=tools)
    assert sent_back(empty) == [NO_DATA_MESSAGE + CASE_ALREADY_TRIED]
