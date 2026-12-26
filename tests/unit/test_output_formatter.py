"""Unit tests for agents.custom.output_formatter (Member 5)."""

import pytest

from agents.custom.output_formatter import (
    DirectOutputFormatter,
    format_direct_output,
    format_tool_result,
    is_valid_tool_result,
)


class TestIsValidToolResult:
    @pytest.mark.parametrize(
        "result",
        [
            '{"count": 710}',
            '{"count": 0}',
            '{"ratio": 0.0}',
            '{"active": false}',
            '{"tags": ["breaks", "2000s"]}',
            '{"goalies": [["Patrick Roy", 1965]]}',
            "Plain text answer",
        ],
    )
    def test_valid_results(self, result):
        assert is_valid_tool_result(result) is True

    @pytest.mark.parametrize(
        "result",
        [
            None,
            "",
            "   ",
            "No result",
            "Error calling API: 422 Unprocessable Entity",
            "Error: invalid parameter",
            "Exception: database locked",
            '{"error": "Tool failed"}',
            '{"status": "error", "message": "bad request"}',
            '{"players": []}',
            '{"count": null}',
            "{}",
            "[]",
            "[[]]",
        ],
    )
    def test_invalid_or_empty_results(self, result):
        assert is_valid_tool_result(result) is False


class TestFormatToolResult:
    def test_raw_mode_preserves_json(self):
        raw = '  {"count": 710}  '
        assert format_tool_result(raw, mode="raw") == '{"count": 710}'

    def test_clean_scalar_and_zero(self):
        assert format_tool_result('{"count": 710}', mode="clean") == "710"
        assert format_tool_result('{"count": 0}', mode="clean") == "0"
        assert format_tool_result('{"average_weight": 195.2}', mode="clean") == "195.2"

    def test_clean_flat_list(self):
        assert (
            format_tool_result('{"zip_codes": ["90001", "90002"]}', mode="clean")
            == "90001, 90002"
        )

    def test_clean_single_column_nested_rows(self):
        assert (
            format_tool_result('{"tags": [["breaks"], ["2000s"], ["melbourne"]]}', mode="clean")
            == "breaks, 2000s, melbourne"
        )

    def test_clean_multi_column_rows(self):
        payload = '{"goalies": [["Patrick Roy", 1965], ["Martin Brodeur", 1972]]}'
        assert (
            format_tool_result(payload, mode="clean")
            == "Patrick Roy, 1965\nMartin Brodeur, 1972"
        )

    def test_clean_list_of_dicts(self):
        payload = '{"charter_numbers": [{"CharterNum": "001", "AvgScrWrite": 550}]}'
        assert (
            format_tool_result(payload, mode="clean")
            == "CharterNum: 001, AvgScrWrite: 550"
        )

    def test_clean_multi_key_dict(self):
        payload = '{"artist": "kanye west", "tag": "staff.picks"}'
        assert (
            format_tool_result(payload, mode="clean")
            == "artist: kanye west, tag: staff.picks"
        )


class TestFormatDirectOutput:
    def test_single_valid_tool_bypasses_llm(self):
        calls = [{"tool_name": "get_count", "arguments": {"tag": "1980s"}, "result": '{"count": 710}'}]
        out = format_direct_output(calls, mode="clean", fallback_answer="About 710 releases (est.).")
        assert out.used_bypass is True
        assert out.answer == "710"
        assert out.reason == "direct_single_tool"
        assert out.selected_tool_calls == (calls[0],)

    def test_retry_then_valid_tool_bypasses_llm_and_prunes_failed_calls(self):
        calls = [
            {"tool_name": "get_tags", "arguments": {"year": "bad"}, "result": "Error calling API: 422"},
            {"tool_name": "get_tags", "arguments": {"tag": "jazz"}, "result": '{"tags": []}'},
            {"tool_name": "get_tags", "arguments": {"tag": "1980s"}, "result": '{"tags": ["breaks", "2000s"]}'},
        ]
        out = format_direct_output(calls, mode="clean", fallback_answer="LLM fallback")
        assert out.used_bypass is True
        assert out.answer == "breaks, 2000s"
        assert out.reason == "direct_after_retry"
        # Official SemEval Q&A A2: failed/empty retries are pruned from trace
        assert out.selected_tool_calls == (calls[2],)

    def test_no_tool_calls_uses_fallback(self):
        out = format_direct_output([], fallback_answer="I could not find a matching tool.")
        assert out.used_bypass is False
        assert out.answer == "I could not find a matching tool."
        assert out.reason == "fallback_no_tool_calls"
        assert out.selected_tool_calls == ()

    def test_all_failed_or_empty_uses_fallback(self):
        calls = [
            {"tool_name": "get_players", "arguments": {}, "result": "Error calling API: 500"},
            {"tool_name": "get_players", "arguments": {}, "result": '{"players": []}'},
        ]
        out = format_direct_output(calls, fallback_answer="No players found.")
        assert out.used_bypass is False
        assert out.answer == "No players found."
        assert out.reason == "fallback_all_failed_or_empty"
        assert out.selected_tool_calls == tuple(calls)

    def test_multiple_valid_calls_last_vs_fallback(self):
        calls = [
            {"tool_name": "get_err", "arguments": {}, "result": "Error: bad param"},
            {"tool_name": "get_a", "arguments": {}, "result": '{"count": 5}'},
            {"tool_name": "get_b", "arguments": {}, "result": '{"count": 12}'},
        ]
        out_last = format_direct_output(calls, mode="clean", fallback_answer="17 total", on_multiple_valid="last")
        assert out_last.used_bypass is True
        assert out_last.answer == "12"
        assert out_last.reason == "direct_last_of_multiple_valid"
        assert out_last.selected_tool_calls == (calls[2],)

        out_fb = format_direct_output(calls, mode="clean", fallback_answer="17 total", on_multiple_valid="fallback")
        assert out_fb.used_bypass is False
        assert out_fb.answer == "17 total"
        assert out_fb.reason == "fallback_multiple_valid_tools"
        assert out_fb.selected_tool_calls == (calls[1], calls[2])

    def test_wrapper_class_and_invalid_options(self):
        formatter = DirectOutputFormatter(mode="raw", on_multiple_valid="last")
        calls = [{"tool_name": "get_count", "arguments": {}, "result": '{"count": 42}'}]
        out = formatter.format(calls, fallback_answer="ignored")
        assert out.used_bypass is True
        assert out.answer == '{"count": 42}'

        with pytest.raises(ValueError, match="Unsupported mode"):
            DirectOutputFormatter(mode="xml")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported on_multiple_valid"):
            DirectOutputFormatter(on_multiple_valid="first")  # type: ignore[arg-type]
