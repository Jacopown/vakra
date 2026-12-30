"""Unit tests for agents.custom.tool_executor (Member 4)."""

import asyncio
import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from pydantic import create_model
import pytest

from agents.agent_interface import LangGraphReActAgent
from agents.custom.tool_executor import (
    classify_result,
    execute_with_variants,
    generate_variants,
    wrap_tools,
)

EMPTY = '{"names": []}'
FOUND = '{"names": ["Bar Roma"]}'


class FakeApi:
    """API that returns data only for city="HAYWARD" and records every call."""

    def __init__(self, on_other=EMPTY):
        self.on_other = on_other
        self.calls = []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["city"] == "HAYWARD":
            return FOUND
        if isinstance(self.on_other, Exception) and len(self.calls) > 1:
            raise self.on_other
        return EMPTY if isinstance(self.on_other, Exception) else self.on_other


def make_tool(api):
    async def coroutine(**kwargs):
        return await api(**kwargs)

    return StructuredTool(
        name="get_names",
        description="Names by city",
        coroutine=coroutine,
        args_schema=create_model("Input", city=(str, ...), year=(int, ...)),
    )


@pytest.mark.parametrize(
    "raw, expected",
    [
        (FOUND, "ok"),
        ('{"count": 0}', "ok"),
        ('{"active": false}', "ok"),
        (EMPTY, "empty"),
        ('{"count": null}', "empty"),
        ("{}", "empty"),
        ("No result", "empty"),
        (None, "empty"),
        ("Error calling API: ", "error"),  # message of a timeout
        ("Error: bad value", "error"),
        ('{"error": "not found"}', "error"),
        ('{"status": "failed"}', "error"),
    ],
)
def test_classify_result(raw, expected):
    assert classify_result(raw) == expected


@pytest.mark.parametrize(
    "wrong, right",
    [
        ("Hayward", "HAYWARD"),
        ("Single", "single"),
        ("complaint", "Complaint"),
        ("new york", "New York"),
    ],
)
def test_variants_include_the_right_format(wrong, right):
    assert {"value": right} in list(generate_variants({"value": wrong}))


def test_variants_only_change_the_case():
    text = "Low-income group_a only."
    variants = list(generate_variants({"value": text}))
    assert variants and all(v["value"].lower() == text.lower() for v in variants)


def test_variants_skip_numbers_and_have_no_duplicates():
    assert list(generate_variants({"year": 2013, "date": "2013-01-02", "x": None})) == []
    variants = list(generate_variants({"a": "Foo", "b": "Bar", "year": 2013}))
    assert {"a": "FOO"} in variants and {"a": "FOO", "b": "BAR"} in variants
    assert all(variants.count(v) == 1 and "year" not in v for v in variants)
    assert {} not in variants


def test_result_with_data_is_never_retried():
    api = FakeApi(on_other='{"count": 0}')
    execution = asyncio.run(execute_with_variants(api, {"city": "Hayward"}))
    assert len(api.calls) == 1
    assert execution.outcome == "ok" and execution.variants_tried == 0


def test_error_is_never_retried():
    api = FakeApi(on_other="Error calling API: ")
    execution = asyncio.run(execute_with_variants(api, {"city": "Hayward"}))
    assert len(api.calls) == 1
    assert execution.outcome == "error"


def test_empty_result_is_recovered_with_a_variant():
    api = FakeApi()
    execution = asyncio.run(execute_with_variants(api, {"city": "Hayward", "year": 2013}))
    assert execution.outcome == "ok" and execution.result == FOUND
    assert execution.changed_args == {"city": "HAYWARD"}
    assert api.calls[-1] == {"city": "HAYWARD", "year": 2013}


def test_first_result_is_kept_when_no_variant_works():
    api = FakeApi()
    execution = asyncio.run(execute_with_variants(api, {"city": "Oakland"}, max_variants=2))
    assert execution.outcome == "empty" and execution.result == EMPTY
    assert execution.changed_args == {} and execution.variants_tried == 2
    assert len(api.calls) == 3


def test_exception_in_a_variant_stops_and_keeps_the_first_result():
    api = FakeApi(on_other=RuntimeError("boom"))
    execution = asyncio.run(execute_with_variants(api, {"city": "Oakland"}))
    assert execution.result == EMPTY and execution.variants_tried == 1


def test_wrapped_tool_looks_the_same_to_the_llm():
    tool = make_tool(FakeApi())
    (wrapped,) = wrap_tools([tool], max_variants=12)
    assert (wrapped.name, wrapped.description, wrapped.args) == (tool.name, tool.description, tool.args)


class FakeLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def run_agent(tools, first_message):
    llm = FakeLLM(messages=iter([first_message, AIMessage(content="done")]))
    return asyncio.run(LangGraphReActAgent(llm=llm, tools=tools).run("question"))


ARGS = {"city": "Hayward", "year": 2013}
NATIVE_CALL = AIMessage(content="", tool_calls=[{"name": "get_names", "args": ARGS, "id": "1"}])
TEXT_CALL = AIMessage(content=json.dumps({"name": "get_names", "arguments": ARGS}))


@pytest.mark.parametrize("message", [NATIVE_CALL, TEXT_CALL], ids=["native", "text"])
def test_agent_with_module_off_is_the_baseline(message):
    api = FakeApi()
    response = run_agent([make_tool(api)], message)
    assert response.tool_calls == [{"tool_name": "get_names", "arguments": ARGS, "result": EMPTY}]
    assert len(api.calls) == 1


@pytest.mark.parametrize("message", [NATIVE_CALL, TEXT_CALL], ids=["native", "text"])
def test_agent_records_the_successful_call(message):
    response = run_agent(wrap_tools([make_tool(FakeApi())], max_variants=12), message)
    (call,) = response.tool_calls
    assert call["arguments"] == {"city": "HAYWARD", "year": 2013}
    assert call["result"] == FOUND  # complete result, without the note
    assert call["outcome"] == "ok" and call["changed_args"] == {"city": "HAYWARD"}


def test_llm_reads_which_value_worked():
    response = run_agent(wrap_tools([make_tool(FakeApi())], max_variants=12), NATIVE_CALL)
    (seen,) = [step["content"] for step in response.trajectory if step["type"] == "ToolMessage"]
    assert seen.startswith(FOUND)
    assert '"HAYWARD"' in seen and '"Hayward"' in seen


def test_long_output_is_cut_only_for_the_llm():
    long_result = json.dumps({"names": ["Bar Roma"] * 1000})
    (tool,) = wrap_tools([make_tool(FakeApi(on_other=long_result))], max_output_chars=100)
    response = run_agent([tool], NATIVE_CALL)
    (seen,) = [step["content"] for step in response.trajectory if step["type"] == "ToolMessage"]
    assert seen.startswith(long_result[:100]) and "Output cut" in seen and len(seen) < 500
    assert response.tool_calls[0]["result"] == long_result  # complete for the final answer
    assert response.tool_calls[0]["truncated"] is True


def test_short_output_is_not_changed_by_the_cut():
    api = FakeApi()
    (tool,) = wrap_tools([make_tool(api)], max_output_chars=100)
    response = run_agent([tool], NATIVE_CALL)
    (seen,) = [step["content"] for step in response.trajectory if step["type"] == "ToolMessage"]
    assert seen == EMPTY and response.tool_calls[0]["truncated"] is False
    assert len(api.calls) == 1  # the format variants stay off
