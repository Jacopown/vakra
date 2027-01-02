"""Tests for the tool executor metrics (invented data, no LLM and no API)."""

import json
import tarfile

import pytest

from agents.custom.anti_loop import REPEATED_CALL_MESSAGE
from agents.custom.loop_retry import NO_CALL_MESSAGE
from scripts.eval_tool_executor import (
    build_summary,
    compare,
    last_result_is_correct,
    load_run,
    read_log_block,
    sign_test,
    write_archive,
)

RIGHT = {"name": "get_count", "arguments": {"year": "2012"}}
WRONG = {"name": "get_total", "arguments": {}}


@pytest.mark.parametrize(
    "improved, worsened, p",
    [(0, 0, 1.0), (2, 0, 0.5), (5, 0, 0.0625), (11, 0, 2 / 2048), (11, 2, 2 * 92 / 8192), (3, 3, 1.0)],
)
def test_sign_test(improved, worsened, p):
    assert sign_test(improved, worsened) == pytest.approx(p)
    assert sign_test(worsened, improved) == pytest.approx(p)


@pytest.mark.parametrize(
    "calls, results, correct",
    [
        ([RIGHT], ['{"n": 5}'], True),
        ([WRONG, RIGHT], ['{"n": 9}', '{"n": 5}'], True),
        ([RIGHT, WRONG], ['{"n": 5}', '{"n": 9}'], False),
        ([RIGHT, WRONG], ['{"n": 5}', '{"n": []}'], True),  # the last one is empty
        ([RIGHT, WRONG], ['{"n": 5}', '{"n": 5}'], True),  # another API with the same data
        ([RIGHT], ['{"n": []}'], False),  # no data at all
        ([RIGHT], [], True),  # call written as text: not in the log, but it is the only one
        ([WRONG, RIGHT], [], False),
    ],
)
def test_last_result_is_correct(calls, results, correct):
    assert last_result_is_correct(calls, results, RIGHT, exact_match=True) is correct
    assert last_result_is_correct(calls, results, RIGHT, exact_match=False) is False


def test_numbers_and_text_are_the_same_argument():
    as_number = {"name": "get_count", "arguments": {"year": 2012}}
    assert last_result_is_correct([WRONG, as_number], ['{"n": 9}', '{"n": 5}'], RIGHT, True)


def _block(query, *results, extra=""):
    text = f"[10:00:00.000] \n  [1/1] Query: {query}\n{extra}"
    for result in results:
        text += f"[10:00:01.000] \n    [TOOL RESULT] some_tool\n      {result}\n"
    return text + "[10:00:02.000] \n    [FINAL ANSWER]\n      done\n"


def test_log_block():
    extra = (
        "[10:00:01.000]     Format variants: get_count | tried=2 | outcome=ok | changed={'a': 'B'}\n"
        "[10:00:01.000]     Format variants: get_count | tried=3 | outcome=empty | changed={}\n"
        "[10:00:01.000]     Output cut: get_count | 9000 chars\n"
        "[10:00:01.000]     Interventions: {'loop_retries': 1, 'calls_repeated': 1, 'comparison_written': 1}\n"
    )
    logged = read_log_block(_block("q", '{\n  "n": 5\n}', REPEATED_CALL_MESSAGE, extra=extra))
    assert logged["results"] == ['{\n  "n": 5\n}']  # repeated calls were not executed
    assert (logged["variants_used"], logged["variants_recovered"]) == (2, 1)
    assert (logged["outputs_cut"], logged["loop_retries"], logged["calls_repeated"]) == (1, 1, 1)
    assert logged["comparison_written"] == 1
    assert logged["no_call_retries"] == 0
    assert logged["replies_cut"] == 0


def test_retries_without_calls_are_counted():
    extra = f"[10:00:01.000] \n    [USER]\n      {NO_CALL_MESSAGE}\n"
    assert read_log_block(_block("q", "5", extra=extra))["no_call_retries"] == 1


def _write_run(root, name, questions, failed=()):
    """questions: (uuid, status, calls, results, shortlist, exact match, score)."""
    run = root / name
    run.mkdir()
    log = "[10:00:00.000] # DOMAIN: toy (3 items)\n"
    predictions, tools, dialogues = [], [], []
    for uuid, status, calls, results, shortlist, exact_match, score in questions:
        output = [{"answer": "a", "sequence": {"tool_call": calls}}] if status == "success" else []
        predictions.append({"uuid": uuid, "status": status, "duration_s": 60, "output": output})
        tools.append({"uuid": uuid, "shortlisted_tools": shortlist})
        metadata = {"exactmatch_score": exact_match, "answer_score": None, "groundedness_score": score}
        dialogues.append({"uuid": uuid, "score": score, "details": {"per_turn": [{"metadata": metadata}]}})
        log += _block(uuid, *results)
    (run / "toy.json").write_text(json.dumps(predictions))
    (run / "toy_tools.json").write_text(json.dumps(tools))
    errors = [{"type": "ground_truth_tool_call", "uuid": u, "recovered": r} for u, r in failed]
    evaluation = {"domains": {"toy": {"dialogues": dialogues}}, "evaluation_errors": {"toy": errors}}
    (run / "eval_results_local.json").write_text(json.dumps(evaluation))
    (run / "run.log").write_text(log)
    return run


@pytest.fixture
def example(tmp_path):
    gt = tmp_path / "gt"
    gt.mkdir()
    items = [{"uuid": u, "output": [{"answer": [[5]], "sequence": {"tool_call": [RIGHT]}}]} for u in "abc"]
    (gt / "toy.json").write_text(json.dumps(items))
    both = ["get_count", "get_total"]
    baseline = _write_run(tmp_path, "b0", [
        ("a", "error", [], [], both, 0, 0),
        ("b", "success", [WRONG], ['{"n": 9}'], both, 0, 0),
        ("c", "success", [WRONG], ['{"n": 9}'], ["get_total"], 0, 0),
    ])
    changed = _write_run(tmp_path, "all", [
        ("a", "success", [RIGHT, WRONG], ['{"n": 5}', '{"n": 9}'], both, 1, 1),
        ("b", "success", [RIGHT], ['{"n": 5}'], both, 1, 0),
        ("c", "success", [WRONG], ['{"n": 9}'], ["get_total"], 0, 0),
    ])
    return gt, baseline, changed


def test_load_run_and_compare(example):
    gt, baseline, changed = example
    b0, rows = load_run(baseline, gt), load_run(changed, gt)
    assert [r["remaining_error"] for r in b0] == ["crashed", "never_called", "not_in_shortlist"]
    assert [r["crashed"] for r in b0] == [True, False, False]
    assert [r["last_result_correct"] for r in rows] == [False, True, False]
    assert compare(rows, b0, "exact_match") == (2, 0, 0.5)
    assert compare(b0, rows, "exact_match") == (0, 2, 0.5)
    summary = build_summary({"b0": b0, "all": rows})
    assert "| all | 2/2 | 100.0% | 2 | 0 | 0.500 |" in summary  # only with the API in the shortlist
    assert "| all | 2/3 | 66.7% | 2 | 0 | 0.500 |" in summary


def test_questions_whose_correct_call_failed_are_shown_apart(tmp_path, example):
    gt, _, changed = example
    questions = [(u, "success", [WRONG], ['{"n": 9}'], ["get_count"], 0, 0) for u in "abc"]
    baseline = _write_run(tmp_path, "unstable", questions, failed=[("a", False), ("b", True)])
    summary = build_summary({"unstable": load_run(baseline, gt), "all": load_run(changed, gt)})
    assert "at least one run (1)" in summary  # "b" worked at the second attempt
    assert "| all | 2/3 |" in summary and "| all | 1/2 |" in summary  # "a" is removed from both runs


def test_missing_questions_in_the_log_are_an_error(example):
    gt, baseline, _ = example
    (baseline / "run.log").write_text("[10:00:00.000] # DOMAIN: toy (3 items)\n" + _block("a"))
    with pytest.raises(ValueError, match="3 answers, 1 in run.log"):
        load_run(baseline, gt)


def test_archive_gives_the_same_results(example, tmp_path):
    gt, baseline, changed = example
    for name in ("first.tar.gz", "second.tar.gz"):
        write_archive([baseline, changed], gt, tmp_path / name)
    assert (tmp_path / "first.tar.gz").read_bytes() == (tmp_path / "second.tar.gz").read_bytes()
    with tarfile.open(tmp_path / "first.tar.gz") as archive:
        archive.extractall(tmp_path / "copy", filter="data")
    copy = tmp_path / "copy"
    assert load_run(copy / "all", copy / "ground_truth") == load_run(changed, gt)
