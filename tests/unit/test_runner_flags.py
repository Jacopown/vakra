"""Offline unit tests for --split and --output-mode in benchmark_runner.py."""

import json
import pytest

import benchmark_runner
from agents.custom.output_formatter import DirectOutputFormatter
from benchmark.runner_helpers import BenchmarkResult, save_results_ground_truth


def test_load_split_domains():
    dev = benchmark_runner.load_split_domains("dev")
    dev_ablation = benchmark_runner.load_split_domains("dev_ablation")
    holdout = benchmark_runner.load_split_domains("holdout")

    assert (len(dev), len(dev_ablation), len(holdout)) == (32, 6, 8)
    assert set(dev_ablation).issubset(dev) and set(dev).isdisjoint(holdout)

    with pytest.raises(ValueError):
        benchmark_runner.load_split_domains("unknown")


def test_cli_flags():
    default_args = benchmark_runner.build_arg_parser().parse_args(["--capability_id", "2"])
    assert default_args.split is None and default_args.output_mode == "off"

    custom_args = benchmark_runner.build_arg_parser().parse_args(
        ["--capability_id", "2", "--split", "dev_ablation", "--output-mode", "clean"]
    )
    assert custom_args.split == "dev_ablation" and custom_args.output_mode == "clean"


def test_output_mode_off_preserves_baseline():
    res = BenchmarkResult(
        uuid="u1", domain="hockey", query="Goals?", answer="About 42 goals.",
        tool_calls=[{"tool_name": "get_goals", "arguments": {}, "result": '{"goals": 42}'}],
    )
    benchmark_runner._apply_output_formatter(res, None, tlog=lambda _: None)
    assert res.answer == "About 42 goals."


def test_output_mode_clean_prunes_retries_and_saves_valid_json(tmp_path):
    res = BenchmarkResult(
        uuid="u2", domain="hockey", query="Goals?", answer="42 goals (est. 1.5/game).",
        tool_calls=[
            {"tool_name": "get_goals", "arguments": {"id": "bad"}, "result": "Error: bad id"},
            {"tool_name": "get_goals", "arguments": {"id": 1}, "result": '{"goals": 42}'},
        ],
        status="success",
    )
    benchmark_runner._apply_output_formatter(res, DirectOutputFormatter("clean"), tlog=lambda _: None)
    assert res.answer == "42"
    assert len(res.tool_calls) == 1

    save_results_ground_truth([res], tmp_path)
    saved = json.loads((tmp_path / "hockey.json").read_text(encoding="utf-8"))
    assert saved[0]["output"][0]["answer"] == "42"
    assert saved[0]["output"][0]["sequence"]["tool_call"] == [{"name": "get_goals", "arguments": {"id": 1}}]


def test_output_mode_raw_and_fallback():
    ok = BenchmarkResult(
        uuid="u3", domain="music_tracker", query="Count?", answer="LLM fluff",
        tool_calls=[{"tool_name": "count", "arguments": {}, "result": '{"count": 0}'}],
    )
    benchmark_runner._apply_output_formatter(ok, DirectOutputFormatter("raw"), tlog=lambda _: None)
    assert ok.answer == '{"count": 0}'

    failed = BenchmarkResult(
        uuid="u4", domain="music_tracker", query="Count?", answer="Could not fetch.",
        tool_calls=[{"tool_name": "count", "arguments": {}, "result": "Error: timeout"}],
    )
    benchmark_runner._apply_output_formatter(failed, DirectOutputFormatter("raw"), tlog=lambda _: None)
    assert failed.answer == "Could not fetch."
