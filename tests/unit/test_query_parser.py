"""Unit tests for agents.custom.query_parser (Step S7 — VAKRA Task 2).

All tests run 100% offline with zero LLM/GPU calls and zero access to holdout data.
Covers:
- Shared Pydantic contract (ParsedParam, ParsedQuery, strict JSON schema)
- Defensive fallback to None (disabled, exceptions, malformed JSON, empty values)
- RuleBasedQueryParser & scalar/operation helpers
- LLMQueryParser (mocked OpenAI client, json_schema -> json_object fallback)
- HybridQueryParser & deterministic post-processing guardrails
- Atomic disk cache persistence & namespace isolation
- Step S6 soft integration helpers (scoring, reranking modes, tool_call prompt)
- Hold-out anti-leakage guard in integration evaluator
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pytest
from pydantic import BaseModel, ValidationError

from agents.custom.query_parser import (
    DEFAULT_PROMPT_VERSION,
    INTEGRATION_MODES,
    OPERATION_VALUES,
    PARAM_TYPE_VALUES,
    PROMPT_REGISTRY,
    EmptyQueryParser,
    HybridQueryParser,
    LLMQueryParser,
    NullQueryParser,
    ParsedParam,
    ParsedQuery,
    QueryParser,
    RuleBasedQueryParser,
    apply_parsed_query_rerank,
    create_query_parser,
    detect_operation_rules,
    extract_tool_schema_info,
    format_parsed_query_for_prompt,
    infer_scalar_type_and_value,
    infer_tool_operations,
    is_value_grounded_in_query,
    postprocess_parsed_query,
    score_tools_with_parsed_query,
    score_tools_with_parsed_query_detailed,
)


# ---------------------------------------------------------------------------
# Helpers / Fakes
# ---------------------------------------------------------------------------

class _FailingParser(QueryParser):
    def _parse_impl(self, query: str) -> Optional[ParsedQuery]:
        raise TimeoutError("Simulated LLM timeout")


class _CountingParser(QueryParser):
    def __init__(self, **kwargs: Any) -> None:
        self.calls = 0
        super().__init__(**kwargs)

    def _parse_impl(self, query: str) -> Optional[ParsedQuery]:
        self.calls += 1
        return ParsedQuery(
            operation="count",
            target_output=["items"],
            params=[ParsedParam(hint="year", value=2020, type="int")],
        )


class _FakeCompletions:
    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=nxt))]
        )


def _make_fake_client(responses: List[Any]) -> Any:
    completions = _FakeCompletions(responses)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


# ---------------------------------------------------------------------------
# 1. Shared Pydantic Contract & JSON Schema
# ---------------------------------------------------------------------------

class TestContractSchema:
    def test_valid_contract_roundtrip_and_dedup(self) -> None:
        pq = ParsedQuery.validate_contract(
            {
                "operation": "avg",
                "target_output": ["  price ", "Price", "rating"],
                "params": [
                    {"hint": "  genre  ", "value": "  Dating ", "type": "str"},
                    {"hint": "year", "value": 2018, "type": "int"},
                ],
            }
        )
        out = pq.to_contract_dict()
        assert set(out.keys()) == {"operation", "target_output", "params"}
        assert out["operation"] == "avg"
        assert out["target_output"] == ["price", "rating"]
        assert out["params"] == [
            {"hint": "genre", "value": "Dating", "type": "str"},
            {"hint": "year", "value": 2018, "type": "int"},
        ]

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            ParsedQuery.validate_contract(
                {
                    "operation": "list",
                    "target_output": [],
                    "params": [],
                    "unexpected_key": 123,
                }
            )
        with pytest.raises(ValidationError):
            ParsedParam(hint="city", value="Rome", type="str", extra_field=True)  # type: ignore[call-arg]

    def test_rejects_invalid_operation_empty_hint_or_empty_value(self) -> None:
        with pytest.raises(ValidationError):
            ParsedQuery(operation="median")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            ParsedParam(hint="   ", value=10, type="int")
        with pytest.raises(ValidationError):
            ParsedParam(hint="city", value="   ", type="str")

    def test_json_schema_strict_matches_enums(self) -> None:
        schema = ParsedQuery.json_schema_strict()
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert schema["properties"]["operation"]["enum"] == list(OPERATION_VALUES)
        param_props = schema["properties"]["params"]["items"]["properties"]
        assert param_props["type"]["enum"] == list(PARAM_TYPE_VALUES)


# ---------------------------------------------------------------------------
# 2. Defensive Fallback, Factory & Disabled Mode
# ---------------------------------------------------------------------------

class TestDefensiveFallbackAndFactory:
    def test_null_parser_and_disabled_return_none(self) -> None:
        assert NullQueryParser().parse("How many cars in 2010?") is None
        assert create_query_parser("none").parse("How many cars in 2010?") is None
        assert create_query_parser("off").parse("How many cars in 2010?") is None

        rb_disabled = RuleBasedQueryParser(enabled=False)
        assert rb_disabled.parse("How many cars in 2010?") is None

    def test_empty_parser_returns_valid_empty_contract(self) -> None:
        out = EmptyQueryParser().parse("Anything")
        assert out == {"operation": "other", "target_output": [], "params": []}

    def test_empty_query_string_returns_none(self) -> None:
        assert RuleBasedQueryParser().parse("   ") is None

    def test_exception_in_subclass_returns_none_never_crashes(self) -> None:
        parser = _FailingParser()
        out, meta = parser.parse_with_meta("How many items?")
        assert out is None
        assert "TimeoutError" in (meta.get("error") or "")
        assert parser.parse("How many items?") is None

    def test_factory_rejects_unknown_backend(self) -> None:
        with pytest.raises(ValueError):
            create_query_parser("does_not_exist")


# ---------------------------------------------------------------------------
# 3. RuleBasedQueryParser & Scalar / Operation Helpers
# ---------------------------------------------------------------------------

class TestRuleBasedAndHelpers:
    def test_infer_scalar_type_and_value(self) -> None:
        assert infer_scalar_type_and_value("2007") == (2007, "int")
        assert infer_scalar_type_and_value("2,500") == (2500, "int")
        assert infer_scalar_type_and_value("3.75") == (3.75, "float")
        assert infer_scalar_type_and_value("007") == ("007", "str")  # preserves leading zero
        assert infer_scalar_type_and_value(True) == (True, "bool")
        assert infer_scalar_type_and_value("California") == ("California", "str")

    def test_detect_operation_rules_core_classes(self) -> None:
        assert detect_operation_rules("How many coaches worked in 2007?") == "count"
        assert detect_operation_rules("What is the average price of products?") == "avg"
        assert detect_operation_rules("What is the total sum of sales in 2020?") == "sum"
        assert detect_operation_rules("Which player had the highest score?") == "max"
        assert detect_operation_rules("Find the youngest employee in Rome.") == "min"
        assert detect_operation_rules("What percentage of students passed?") == "other"
        assert detect_operation_rules("List all cities in France.") == "list"

    def test_rule_based_extracts_number_before_period_quotes_and_dates(self) -> None:
        rb = RuleBasedQueryParser()
        out = rb.parse('Find records for "Alice Smith" in zip code 38015.')
        assert out is not None
        vals = {p["value"] for p in out["params"]}
        assert "Alice Smith" in vals
        assert 38015 in vals

        out_date = rb.parse("How many trips occurred on 2013-08-29 in season 2012-2013?")
        assert out_date is not None
        assert out_date["operation"] == "count"
        vals_d = {p["value"]: p["type"] for p in out_date["params"]}
        assert vals_d["2013-08-29"] == "str"
        assert vals_d["2012-2013"] == "str"


# ---------------------------------------------------------------------------
# 4. LLMQueryParser (Mocked OpenAI Client + Fallbacks + Empty-Value Sanitization)
# ---------------------------------------------------------------------------

class TestLLMQueryParser:
    def test_prompt_registry_contains_v1_v2_v3_and_default(self) -> None:
        assert {"v1", "v2", "v3"}.issubset(set(PROMPT_REGISTRY.keys()))
        assert DEFAULT_PROMPT_VERSION == "v3"
        with pytest.raises(ValueError):
            LLMQueryParser(prompt_version="v999")

    def test_json_schema_success_and_empty_value_sanitization(self) -> None:
        payload = json.dumps(
            {
                "operation": "count",
                "target_output": ["works"],
                "params": [
                    {"hint": "year", "value": 1600, "type": "int"},
                    {"hint": "junk", "value": "   ", "type": "str"},
                ],
            }
        )
        client, completions = _make_fake_client([payload])
        parser = LLMQueryParser(client=client, prompt_version="v3")
        out = parser.parse("How many works before 1600?")
        assert out is not None
        assert out["operation"] == "count"
        assert out["params"] == [{"hint": "year", "value": 1600, "type": "int"}]
        assert completions.calls[0]["response_format"]["type"] == "json_schema"

    def test_fallback_from_json_schema_to_json_object(self) -> None:
        fenced = 'Here is the JSON:\n```json\n{"operation": "list", "target_output": ["titles"], "params": []}\n```'
        client, completions = _make_fake_client(
            [RuntimeError("HTTP 400: unsupported response_format json_schema"), fenced]
        )
        parser = LLMQueryParser(client=client, prompt_version="v3")
        out = parser.parse("List all titles.")
        assert out == {"operation": "list", "target_output": ["titles"], "params": []}
        assert len(completions.calls) == 2
        assert completions.calls[0]["response_format"]["type"] == "json_schema"
        assert completions.calls[1]["response_format"]["type"] == "json_object"

    def test_malformed_llm_output_falls_back_to_none(self) -> None:
        client, _ = _make_fake_client(["Sorry, I cannot parse this query."])
        parser = LLMQueryParser(client=client)
        assert parser.parse("Broken response test") is None


# ---------------------------------------------------------------------------
# 5. HybridQueryParser & Deterministic Post-Processing Guardrails
# ---------------------------------------------------------------------------

class TestHybridGuardrails:
    def test_grounding_check_handles_numbers_words_dates_and_hallucinations(self) -> None:
        assert is_value_grounded_in_query(2007, "How many coaches worked in 2007?")
        assert is_value_grounded_in_query(5, "List the top five players.")
        assert is_value_grounded_in_query("2013-08-29", "Trips on August 29, 2013?")
        assert not is_value_grounded_in_query("CA", "Trips in Texas during 2013?")
        assert not is_value_grounded_in_query("HallucinatedCity", "How many works exist?")

    def test_postprocess_filters_hallucinations_meta_noise_and_rescues_quotes(self) -> None:
        query = 'How many players won an award in 1983 for team "Montreal Canadiens"?'
        raw = {
            "operation": "count",
            "target_output": ["players"],
            "params": [
                {"hint": "year", "value": "1983", "type": "str"},  # normalized to int
                {"hint": "hallucinated_code", "value": "MTL", "type": "str"},  # ungrounded -> dropped
                {"hint": "sort_order", "value": "highest", "type": "str"},  # meta noise -> dropped
                {"hint": "entity", "value": "players", "type": "str"},  # target leak -> dropped
                # Note: "Montreal Canadiens" deliberately omitted to test quoted rescue!
            ],
        }
        cleaned = postprocess_parsed_query(query, raw).to_contract_dict()
        assert cleaned["operation"] == "count"
        by_val = {p["value"]: p["type"] for p in cleaned["params"]}
        assert by_val[1983] == "int"
        assert by_val["Montreal Canadiens"] == "str"
        assert "MTL" not in by_val
        assert "highest" not in by_val
        assert "players" not in by_val

    def test_postprocess_strips_sql_wildcards_and_keeps_superlative_proportion(self) -> None:
        q = "Which country had the highest proportion of renewable energy in '%2015%'?"
        raw = {
            "operation": "max",
            "target_output": ["country"],
            "params": [{"hint": "year", "value": "%2015%", "type": "str"}],
        }
        cleaned = postprocess_parsed_query(q, raw).to_contract_dict()
        # Must NOT override 'max' to 'other' for "highest proportion"
        assert cleaned["operation"] == "max"
        assert cleaned["params"][0]["value"] == 2015
        assert cleaned["params"][0]["type"] == "int"

    def test_postprocess_forces_other_for_explicit_percentage_target(self) -> None:
        q = "What is the percentage of students enrolled in 2020?"
        raw = {
            "operation": "count",
            "target_output": ["percentage"],
            "params": [{"hint": "year", "value": 2020, "type": "int"}],
        }
        cleaned = postprocess_parsed_query(q, raw).to_contract_dict()
        assert cleaned["operation"] == "other"

    def test_hybrid_shares_llm_disk_cache_zero_duplicate_calls(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "qp_cache.json"
        payload = json.dumps(
            {
                "operation": "count",
                "target_output": ["coaches"],
                "params": [
                    {"hint": "year", "value": "2007", "type": "str"},
                    {"hint": "fake", "value": "GHOST", "type": "str"},
                ],
            }
        )
        client1, comp1 = _make_fake_client([payload])
        llm_p = LLMQueryParser(client=client1, cache_path=cache_file, auto_flush_every=1)
        out_llm = llm_p.parse("How many coaches worked in 2007?")
        assert out_llm is not None
        assert len(comp1.calls) == 1

        # HybridQueryParser with failing client MUST hit cache and apply guardrails!
        client2, comp2 = _make_fake_client([RuntimeError("Should never be called!")])
        hyb_p = HybridQueryParser(client=client2, cache_path=cache_file)
        out_hyb = hyb_p.parse("How many coaches worked in 2007?")
        assert len(comp2.calls) == 0
        assert hyb_p.cache_stats["hits"] == 1
        assert out_hyb is not None
        # Guardrail normalized "2007" -> int and dropped ungrounded "GHOST"
        assert out_hyb["params"] == [{"hint": "year", "value": 2007, "type": "int"}]


# ---------------------------------------------------------------------------
# 6. Disk Cache Persistence & Namespace Isolation
# ---------------------------------------------------------------------------

class TestDiskCache:
    def test_cache_persists_across_instances_and_isolates_namespaces(self, tmp_path: Path) -> None:
        cache_file = tmp_path / "disk_cache.json"
        p1 = _CountingParser(cache_path=cache_file, cache_namespace="ns_v1", auto_flush_every=1)
        res1 = p1.parse("How many items in 2020?")
        res2 = p1.parse("How many items in 2020?")
        assert res1 == res2
        assert p1.calls == 1
        assert p1.cache_stats["hits"] == 1
        assert cache_file.exists()

        # Reload with same namespace -> 0 new calls
        p2 = _CountingParser(cache_path=cache_file, cache_namespace="ns_v1")
        res3 = p2.parse("How many items in 2020?")
        assert res3 == res1
        assert p2.calls == 0
        assert p2.cache_stats["hits"] == 1

        # Reload with different namespace -> cache miss -> 1 call
        p3 = _CountingParser(cache_path=cache_file, cache_namespace="ns_v2")
        p3.parse("How many items in 2020?")
        assert p3.calls == 1


# ---------------------------------------------------------------------------
# 7. Step S6 Downstream Integration Helpers (Soft Scoring, Rerank & Prompt)
# ---------------------------------------------------------------------------

class _DummyArgsSchema(BaseModel):
    year: int
    city: str


class TestS6IntegrationHelpers:
    def _sample_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "get_count_works_before_date",
                "description": "Retrieves the total number of works created before a specified year.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"date": {"type": "integer", "description": "Year in YYYY format"}},
                    "required": ["date"],
                },
            },
            {
                "name": "get_chapter_description",
                "description": "Retrieves the description of a chapter given title, act, and scene.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Title of the work"},
                        "act": {"type": "integer", "description": "Act number"},
                        "scene": {"type": "integer", "description": "Scene number"},
                    },
                    "required": ["title", "act", "scene"],
                },
            },
            {
                "name": "get_average_work_length",
                "description": "Calculate the average length of works in a genre.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"genre": {"type": "string", "description": "Work genre"}},
                    "required": ["genre"],
                },
            },
        ]

    def test_extract_tool_schema_info_all_tool_formats(self) -> None:
        # 1. MCP dict
        t_mcp = self._sample_tools()[0]
        info1 = extract_tool_schema_info(t_mcp)
        assert info1["name"] == "get_count_works_before_date"
        assert info1["params"]["date"]["type"] == "int"
        assert info1["params"]["date"]["required"] is True

        # 2. AST-style dict
        t_ast = {
            "operation_id": "get_foo",
            "summary": "Retrieve foo",
            "params": {"limit": {"schema_type": "int", "required": False, "description": "Max rows"}},
        }
        info2 = extract_tool_schema_info(t_ast)
        assert info2["name"] == "get_foo"
        assert info2["params"]["limit"] == {"type": "int", "required": False, "description": "Max rows"}

        # 3. StructuredTool-like object with Pydantic args_schema
        t_lc = SimpleNamespace(
            name="get_city_stats",
            description="Get stats for a city and year.",
            args_schema=_DummyArgsSchema,
        )
        info3 = extract_tool_schema_info(t_lc)
        assert info3["params"]["year"]["type"] == "int"
        assert info3["params"]["city"]["type"] == "str"
        assert info3["params"]["year"]["required"] is True

    def test_infer_tool_operations_avoids_id_number_and_superlative_traps(self) -> None:
        assert infer_tool_operations("get_phone_number", "Retrieves the phone number of a store.")[0] == "list"
        assert infer_tool_operations(
            "get_player_highest_goals",
            "Retrieves the player with the highest number of goals.",
        )[0] == "max"
        assert infer_tool_operations(
            "get_count_works_before_date",
            "Retrieves the total number of works before a year.",
        )[0] == "count"
        assert infer_tool_operations(
            "get_pct_passing",
            "Retrieves the percentage of students who passed.",
        )[0] == "other"
        assert infer_tool_operations(
            "get_avg_salary",
            "Calculate the average salary of employees.",
        )[0] == "avg"

    def test_score_tools_bounds_neutral_none_and_ordering(self) -> None:
        tools = self._sample_tools()

        # Neutral 0.5 when parsed_query is None
        neutral = score_tools_with_parsed_query(tools, None)
        assert all(v == 0.5 for v in neutral.values())

        pq = {
            "operation": "count",
            "target_output": ["works"],
            "params": [{"hint": "year", "value": 1600, "type": "int"}],
        }
        scores = score_tools_with_parsed_query(tools, pq)
        assert all(0.0 <= v <= 1.0 for v in scores.values())
        assert scores["get_count_works_before_date"] > scores["get_average_work_length"]
        assert scores["get_count_works_before_date"] > scores["get_chapter_description"]

        detailed = score_tools_with_parsed_query_detailed(tools, pq)
        assert detailed["get_count_works_before_date"]["op"] == 1.0
        assert detailed["get_count_works_before_date"]["count"] == 1.0
        assert detailed["get_count_works_before_date"]["type"] == 1.0

    def test_apply_parsed_query_rerank_modes_and_pinning(self) -> None:
        assert set(INTEGRATION_MODES) == {"off", "pre", "post_top20", "tool_call", "pre+tool_call"}
        tools = self._sample_tools() + [
            {
                "name": "get_unrelated_weather",
                "description": "Retrieves weather forecast for a date.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"day": {"type": "string", "description": "Day"}},
                    "required": ["day"],
                },
            },
            {
                "name": "query_meta_info",
                "description": "Always pinned helper.",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            },
        ]
        # Give baseline higher score to get_chapter_description than get_count_works_before_date
        base_scores = {
            "get_chapter_description": 0.80,
            "get_average_work_length": 0.78,
            "get_count_works_before_date": 0.72,
            "get_unrelated_weather": 0.20,
            "query_meta_info": 0.10,
        }
        pq = {
            "operation": "count",
            "target_output": ["works"],
            "params": [{"hint": "year", "value": 1600, "type": "int"}],
        }

        # mode="off" preserves baseline order (+ query_* pinned first)
        off_order = [
            t["name"]
            for t in apply_parsed_query_rerank(tools, base_scores, pq, mode="off", top_k=5)
        ]
        assert off_order[0] == "query_meta_info"
        assert off_order[1] == "get_chapter_description"

        # mode="pre" and "pre+tool_call" promote get_count_works_before_date to top non-pinned slot
        for mode in ("pre", "pre+tool_call"):
            pre_order = [
                t["name"]
                for t in apply_parsed_query_rerank(
                    tools, base_scores, pq, mode=mode, top_k=5, alpha=0.40  # type: ignore[arg-type]
                )
            ]
            assert pre_order[0] == "query_meta_info"
            assert pre_order[1] == "get_count_works_before_date"

        # mode="post_top20" with rerank_pool_k=2 CANNOT promote item ranked #3 in base!
        post_order = [
            t["name"]
            for t in apply_parsed_query_rerank(
                tools, base_scores, pq, mode="post_top20", top_k=5, rerank_pool_k=2, alpha=0.40
            )
        ]
        assert post_order[0] == "query_meta_info"
        assert post_order[3] == "get_count_works_before_date"

    def test_format_parsed_query_for_prompt(self) -> None:
        assert format_parsed_query_for_prompt(None) == ""
        hint = format_parsed_query_for_prompt(
            {
                "operation": "count",
                "target_output": ["instructors"],
                "params": [{"hint": "course", "value": 11, "type": "int"}],
            }
        )
        assert "Requested operation: count" in hint
        assert "Target output: instructors" in hint
        assert "course = 11 (int)" in hint
        assert "soft guidance" in hint


# ---------------------------------------------------------------------------
# 8. Hold-out Anti-Leakage Guard
# ---------------------------------------------------------------------------

def test_integration_evaluator_blocks_holdout_split() -> None:
    from scripts.eval_query_parser_integration import load_allowed_domains

    splits_path = Path(__file__).resolve().parents[2] / "configs" / "splits.json"
    with pytest.raises(ValueError, match="holdout"):
        load_allowed_domains(splits_path, "holdout")
    dev_doms = load_allowed_domains(splits_path, "dev")
    abl_doms = load_allowed_domains(splits_path, "dev_ablation")
    assert len(dev_doms) == 32
    assert len(abl_doms) == 6
    assert abl_doms.issubset(dev_doms)
