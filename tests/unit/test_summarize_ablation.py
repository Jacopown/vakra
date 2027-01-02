"""Offline unit tests for scripts/summarize_ablation.py."""

import json
from pathlib import Path

from scripts.summarize_ablation import (
    format_markdown_table,
    parse_run_spec,
    summarize_results_file,
    write_csv,
)


def _make_eval_json(
    pred_dir: Path,
    dialogues: list[dict],
    pass_at_k: float,
    pass_power_k: float,
) -> dict:
    scores = [d["score"] for d in dialogues]
    return {
        "groundedness_k": 1,
        "prediction_dir": str(pred_dir),
        "domains": {"hockey": {"dialogues": dialogues}},
        "summary": {
            "n_samples": len(dialogues),
            "n_correct": sum(scores),
            "mean_dialogue_score": sum(scores) / len(dialogues),
            "pass_at_k": pass_at_k,
            "pass_power_k": pass_power_k,
        },
    }


def _dialogue(score: float, em: float, grounded: float | None, extra: int) -> dict:
    return {
        "score": score,
        "details": {
            "per_turn": [
                {
                    "metadata": {
                        "exactmatch_score": em,
                        "groundedness_score": grounded,
                        "extra_steps": extra,
                    }
                }
            ]
        },
    }


def test_summarize_and_format_table_with_tools_log(tmp_path):
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    (pred_dir / "hockey_tools.json").write_text(
        json.dumps([
            {"shortlisted_tools": ["t1", "t2", "t3", "t4"]},
            {"shortlisted_tools": ["t1", "t2"]},
        ]),
        encoding="utf-8",
    )

    # Baseline: 1/4 right (25%), 2/4 ExactMatch (50%), 1/2 Grounded (50%), avg extra 0.50
    base_file = tmp_path / "base.json"
    base_file.write_text(json.dumps(_make_eval_json(
        pred_dir,
        [
            _dialogue(1.0, em=1.0, grounded=1.0, extra=0),
            _dialogue(0.0, em=1.0, grounded=0.0, extra=1),  # ungrounded!
            _dialogue(0.0, em=0.0, grounded=None, extra=1),
            _dialogue(0.0, em=0.0, grounded=None, extra=0),
        ],
        pass_at_k=0.25,
        pass_power_k=0.25,
    )), encoding="utf-8")

    # +output_clean: fixes the ungrounded query -> 2/4 right (50%), Grounded 100%, extra 0.00
    clean_file = tmp_path / "clean.json"
    clean_file.write_text(json.dumps(_make_eval_json(
        tmp_path / "missing_preds_dir",  # missing pred_dir -> AvgTools should be '-'
        [
            _dialogue(1.0, em=1.0, grounded=1.0, extra=0),
            _dialogue(1.0, em=1.0, grounded=1.0, extra=0),
            _dialogue(0.0, em=0.0, grounded=None, extra=0),
            _dialogue(0.0, em=0.0, grounded=None, extra=0),
        ],
        pass_at_k=0.50,
        pass_power_k=0.50,
    )), encoding="utf-8")

    rows = [
        summarize_results_file("baseline", base_file),
        summarize_results_file("+output_clean", clean_file),
    ]

    assert rows[0]["accuracy"] == 0.25
    assert rows[0]["exact_match"] == 0.50
    assert rows[0]["groundedness"] == 0.50
    assert rows[0]["avg_extra_steps"] == 0.50
    assert rows[0]["avg_tools"] == 3.0

    assert rows[1]["accuracy"] == 0.50
    assert rows[1]["groundedness"] == 1.00
    assert rows[1]["avg_extra_steps"] == 0.0
    assert rows[1]["avg_tools"] is None

    md = format_markdown_table(rows)
    assert "| baseline" in md and "| 25.0%" in md and "| 3.0" in md
    assert "| +output_clean" in md and "| +25.0pp" in md and "| 100.0%" in md and "| -" in md

    csv_out = tmp_path / "summary.csv"
    write_csv(rows, csv_out)
    lines = csv_out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("run,n_samples,accuracy")


def test_parse_run_spec():
    label, path = parse_run_spec("+output=output/eval_clean.json")
    assert label == "+output" and path == Path("output/eval_clean.json")

    label2, path2 = parse_run_spec("output/eval_base.json")
    assert label2 == "eval_base" and path2 == Path("output/eval_base.json")
