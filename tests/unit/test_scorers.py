"""Unit tests for agents.custom.scorers."""

from types import SimpleNamespace

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agents.custom.query_parser import create_query_parser
from agents.custom.scorers import (
    BM25ToolScorer,
    EnrichedEmbeddingScorer,
    build_embedding_tool_text,
    build_enriched_tool_text,
    extract_tool_schema,
    get_model_prefixes,
    light_stem,
    score_bm25,
    score_embedding,
    tokenize_text,
)


def _sample_tools() -> list[dict]:
    return [
        {
            "name": "get_count_tags_by_pattern",
            "description": "Retrieves the total count of tags matching a pattern.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "tag_pattern": {
                        "type": "string",
                        "description": "Tag pattern (e.g. '1980s')",
                    }
                },
                "required": ["tag_pattern"],
            },
        },
        {
            "name": "get_scene_count",
            "description": "Retrieves the total number of scenes.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "work_id": {"type": "integer", "description": "ID of the work"},
                    "act": {"type": "integer", "description": "Act number"},
                },
                "required": ["work_id", "act"],
            },
        },
        {
            "name": "get_student_count_in_phase",
            "description": "Retrieves the total number of students in a phase.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "in_phase": {
                        "type": "string",
                        "description": "Phase of the student (e.g., 'Pre_Quals')",
                    }
                },
                "required": ["in_phase"],
            },
        },
    ]


def test_extract_tool_schema_mcp_1x_and_2x_and_pydantic():
    mcp_1x = SimpleNamespace(
        name="t1",
        description="desc",
        inputSchema={
            "type": "object",
            "properties": {"year": {"type": "integer", "description": "Year"}},
            "required": ["year"],
        },
    )
    mcp_2x = SimpleNamespace(
        name="t2",
        description="desc",
        input_schema={
            "type": "object",
            "properties": {"tag": {"type": "string", "description": "Tag"}},
            "required": [],
        },
    )

    class Args(BaseModel):
        work_id: int = Field(..., description="Work identifier")
        limit: int | None = Field(default=None, description="Max rows")

    lc_tool = StructuredTool.from_function(
        func=lambda work_id, limit=None: "",
        name="t3",
        description="desc",
        args_schema=Args,
    )

    s1 = extract_tool_schema(mcp_1x)
    assert s1["required"] == ["year"]
    assert s1["properties"]["year"]["type"] == "integer"
    assert s1["properties"]["year"]["required"] is True

    s2 = extract_tool_schema(mcp_2x)
    assert s2["required"] == []
    assert s2["properties"]["tag"]["required"] is False

    s3 = extract_tool_schema(lc_tool)
    assert s3["required"] == ["work_id"]
    assert s3["properties"]["work_id"]["type"] == "integer"
    assert s3["properties"]["limit"]["type"] == "integer"
    assert s3["properties"]["limit"]["required"] is False


def test_tokenize_snake_and_camel_case():
    tokens = tokenize_text("get_goalies_shootCatch Pre_Quals 1980s")
    assert "goalies" in tokens
    assert "shoot" in tokens
    assert "catch" in tokens
    assert "pre" in tokens
    assert "quals" in tokens
    assert "1980s" in tokens


def test_light_stem_aligns_plurals_and_inflections():
    assert light_stem("players") == light_stem("player")
    assert light_stem("coaches") == light_stem("coach")
    assert light_stem("tagged") == light_stem("tag")
    assert light_stem("tags") == light_stem("tag")
    assert light_stem("releases") == light_stem("released") == light_stem("release")
    assert light_stem("countries") == light_stem("country")
    assert light_stem("movies") == light_stem("movie")
    assert light_stem("winning") == light_stem("win")
    # Short words and numbers stay intact
    assert light_stem("1980s") == "1980s"
    assert light_stem("act") == "act"
    assert light_stem("id") == "id"


def test_build_enriched_tool_text_includes_params_and_required():
    text = build_enriched_tool_text(_sample_tools()[1])
    assert "get_scene_count" in text
    assert "work_id" in text
    assert "integer, required" in text
    assert "Act number" in text


def test_build_embedding_tool_text_is_clean_and_deduplicated():
    text = build_embedding_tool_text(_sample_tools()[1])
    assert "get scene count" in text
    assert "ID of the work" in text
    assert "Act number" in text
    # No repeated boilerplate or raw snake_case duplicates
    assert "get_scene_count" not in text
    assert "required" not in text
    assert "work_id" not in text

    no_param_tool = {"name": "get_all_teams", "description": "List all teams."}
    no_param_text = build_embedding_tool_text(no_param_tool)
    assert "Inputs:" not in no_param_text
    assert "Parameters: none" not in no_param_text


def test_bm25_scorer_range_ranking_and_zero_case():
    tools = _sample_tools()
    scorer = BM25ToolScorer()

    scores = scorer.score("How many scenes are in Act 5 of work ID 9?", tools)
    assert set(scores.keys()) == {t["name"] for t in tools}
    assert all(0.0 <= v <= 1.0 for v in scores.values())
    assert max(scores, key=scores.get) == "get_scene_count"

    # Zero-match query must return all 0.0 safely (no NaN / ZeroDivisionError)
    zero_scores = scorer.score("zzzzunlikelytokenxyz", tools)
    assert all(v == 0.0 for v in zero_scores.values())

    # Functional wrapper + parsed_query support (field-weighted JSON fields)
    parsed = {
        "operation": "count",
        "target_output": ["students"],
        "params": [{"hint": "in_phase", "value": "Pre_Quals", "type": "str"}],
    }
    p_scores = score_bm25("students in pre phase", tools, parsed_query=parsed)
    assert all(0.0 <= v <= 1.0 for v in p_scores.values())
    assert max(p_scores, key=p_scores.get) == "get_student_count_in_phase"

    # Operation synonym boost + parsed-only mode
    parsed_only_scorer = BM25ToolScorer(use_parsed_only=True)
    po_scores = parsed_only_scorer.score(
        "How many releases are tagged 1980s?",
        tools,
        parsed_query={
            "operation": "count",
            "target_output": ["tags"],
            "params": [{"hint": "tag_pattern", "value": "1980s", "type": "str"}],
        },
    )
    assert all(0.0 <= v <= 1.0 for v in po_scores.values())
    assert max(po_scores, key=po_scores.get) == "get_count_tags_by_pattern"


def test_integration_with_nello_rule_based_query_parser():
    tools = _sample_tools()
    qp = create_query_parser("rule_based")
    query = "How many scenes are there in Act 5 of work ID 9?"
    parsed = qp.parse(query)
    assert isinstance(parsed, dict)

    bm25_scores = score_bm25(query, tools, parsed_query=parsed)
    assert set(bm25_scores.keys()) == {t["name"] for t in tools}
    assert all(0.0 <= v <= 1.0 for v in bm25_scores.values())
    assert max(bm25_scores, key=bm25_scores.get) == "get_scene_count"


def test_get_model_prefixes():
    q_bge, p_bge = get_model_prefixes("BAAI/bge-base-en-v1.5")
    assert "Represent this sentence" in q_bge
    assert p_bge == ""

    q_e5, p_e5 = get_model_prefixes("intfloat/e5-base-v2")
    assert q_e5 == "query: "
    assert p_e5 == "passage: "

    assert get_model_prefixes("all-MiniLM-L6-v2") == ("", "")
    assert get_model_prefixes("ibm-granite/granite-embedding-english-r2") == ("", "")


def test_embedding_scorer_range_and_contract():
    tools = _sample_tools()
    scorer = EnrichedEmbeddingScorer()

    scores = scorer.score("How many releases are tagged 1980s?", tools)
    assert set(scores.keys()) == {t["name"] for t in tools}
    assert all(0.0 <= v <= 1.0 for v in scores.values())
    assert max(scores, key=scores.get) == "get_count_tags_by_pattern"

    # Default EnrichedEmbeddingScorer keeps raw query clean (ignores parsed_query)
    parsed = {
        "operation": "count",
        "target_output": ["scenes"],
        "params": [{"hint": "work_id", "value": "9", "type": "int"}],
    }
    raw_s = score_embedding("scenes in act 5 of work 9", tools, parsed_query=None)
    same_s = score_embedding("scenes in act 5 of work 9", tools, parsed_query=parsed)
    assert raw_s == same_s

    # Explicit opt-in for A/B testing embedding + parsed_query
    p_scores = score_embedding(
        "scenes in act 5 of work 9",
        tools,
        parsed_query=parsed,
        use_parsed_query=True,
    )
    assert all(0.0 <= v <= 1.0 for v in p_scores.values())
    assert scorer.score("anything", []) == {}
