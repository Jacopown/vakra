#!/usr/bin/env python3
"""Compute the metrics of the tool executor from saved benchmark runs.

Reads what ``benchmark_runner.py`` and ``evaluator/evaluator.py`` already wrote (no LLM,
no API calls) and compares every run with the baseline, question by question.

Usage:
    python scripts/eval_tool_executor.py \\
        --baseline output/ablation_1229/b0 \\
        --runs output/ablation_1229/all output/ablation_1229/only_anti_loop \\
        --output results/tool_executor/ablation_1229

Each run directory must contain, for every domain, ``<domain>.json`` and
``<domain>_tools.json``, plus ``run.log`` and ``eval_results_local.json``.

Files written to --output:
    summary.md         the tables for the report
    per_question.csv   one row per question and run
    runs.tar.gz        the files read by this script, to compute everything again
    CONFIG.txt         copy of the configuration, if present next to the baseline
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import io
import json
import re
import shutil
import tarfile
from math import comb
from pathlib import Path
from typing import Any, Callable, Sequence

from agents.custom.anti_loop import REPEATED_CALL_MESSAGE
from agents.custom.loop_retry import NO_CALL_MESSAGE
from agents.custom.output_formatter import is_valid_tool_result

EVAL_FILE = "eval_results_local.json"
INTERVENTIONS = ("loop_retries", "replies_cut", "calls_removed", "calls_repeated", "comparison_written")

Row = dict[str, Any]


# --- Reading one run -------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_expected_calls(gt_dir: Path, domains: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Return the correct call of every question (the training questions need exactly one)."""
    return {
        item["uuid"]: item["output"][0]["sequence"]["tool_call"][0]
        for domain in domains
        for item in _load_json(gt_dir / f"{domain}.json")
    }


def split_log(text: str) -> dict[str, list[str]]:
    """Split run.log into one block of text per question, grouped by domain."""
    parts = re.split(r"# DOMAIN: (\S+) \(", text)[1:]
    return {
        domain: re.split(r"\n  \[\d+/\d+\] Query: ", block)[1:]
        for domain, block in zip(parts[::2], parts[1::2])
    }


def read_log_block(block: str) -> dict[str, Any]:
    """Extract the tool results and what the optional modules did for one question.

    The log holds the first 300 characters of each result: enough to tell data from
    empty results and errors, which are short.
    """
    results = re.findall(
        r"\[TOOL RESULT\] \S+\n      (.*?)(?=\n\[\d\d:\d\d:\d\d\.\d+\] *\n|\Z)", block, re.S
    )
    variants = re.findall(r"Format variants: \S+ \| tried=\d+ \| outcome=\S+ \| changed=(.*)", block)
    interventions = re.search(r"Interventions: (\{.*\})", block)
    return {
        "results": [r for r in results if not r.startswith(REPEATED_CALL_MESSAGE)],
        "variants_used": len(variants),
        "variants_recovered": sum(changed.strip() != "{}" for changed in variants),
        "outputs_cut": len(re.findall(r"Output cut: ", block)),
        "no_call_retries": block.count(NO_CALL_MESSAGE),  # loop retries because no tool was called
        **dict.fromkeys(INTERVENTIONS, 0),
        **(ast.literal_eval(interventions.group(1)) if interventions else {}),
    }


def _same_call(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Compare two calls; the dataset writes numbers as text ("2012"), the LLM often does not."""
    def args(call: dict[str, Any]) -> dict[str, str]:
        return {name: str(value) for name, value in call["arguments"].items()}

    return a["name"] == b["name"] and args(a) == args(b)


def last_result_is_correct(
    calls: Sequence[dict[str, Any]],
    results: Sequence[str],
    expected: dict[str, Any],
    exact_match: bool,
) -> bool:
    """Tell whether the last call that returned data is the one with the correct data.

    ExactMatch accepts the correct data among many wrong results; this does not.
    """
    if not exact_match:
        return False
    if len(results) != len(calls):
        # Calls written as text by the LLM are executed at the end and are not in the log
        return len(calls) == 1
    with_data = [(call, result) for call, result in zip(calls, results) if is_valid_tool_result(result)]
    if not with_data:
        return False
    last_call, last_result = with_data[-1]
    if all(result == last_result for _, result in with_data):
        return True  # only one distinct result, so it is the one ExactMatch found
    return _same_call(last_call, expected) or any(
        result == last_result and _same_call(call, expected) for call, result in with_data
    )


def _remaining_error(row: Row, calls: Sequence[dict[str, Any]], expected: dict[str, Any]) -> str:
    """Tell where a question without the correct data went wrong."""
    if row["exact_match"]:
        return ""
    if not row["in_shortlist"]:
        return "not_in_shortlist"
    if row["crashed"]:
        return "crashed"
    if any(call["name"] == expected["name"] for call in calls):
        return "called_without_expected_data"
    return "never_called"


def load_run(run_dir: Path, gt_dir: Path) -> list[Row]:
    """Return one row per question of a run."""
    evaluation = _load_json(run_dir / EVAL_FILE)
    domains = evaluation["domains"]
    domains = list(domains.values()) if isinstance(domains, dict) else domains
    judged = {
        dialogue["uuid"]: (dialogue["score"], dialogue["details"]["per_turn"][0]["metadata"])
        for domain in domains
        for dialogue in domain["dialogues"]
    }
    failed = {
        error["uuid"]
        for errors in evaluation["evaluation_errors"].values()
        for error in errors
        if error["type"] == "ground_truth_tool_call" and not error["recovered"]
    }
    names = sorted(p.name.removesuffix("_tools.json") for p in run_dir.glob("*_tools.json"))
    expected_calls = load_expected_calls(gt_dir, names)
    log = split_log((run_dir / "run.log").read_text(encoding="utf-8"))

    rows: list[Row] = []
    for domain in names:
        predictions = _load_json(run_dir / f"{domain}.json")
        shortlists = {t["uuid"]: t["shortlisted_tools"] for t in _load_json(run_dir / f"{domain}_tools.json")}
        blocks = log.get(domain, [])
        if len(blocks) != len(predictions):
            raise ValueError(f"{run_dir.name}/{domain}: {len(predictions)} answers, {len(blocks)} in run.log")

        for prediction, block in zip(predictions, blocks):
            uuid = prediction["uuid"]
            score, metadata = judged[uuid]
            expected = expected_calls[uuid]
            output = prediction["output"][0] if prediction["output"] else {}
            calls = output.get("sequence", {}).get("tool_call", [])
            logged = read_log_block(block)
            results = logged.pop("results")
            exact_match = metadata["exactmatch_score"] == 1
            row: Row = {
                "run": run_dir.name,
                "uuid": uuid,
                "domain": domain,
                "crashed": prediction["status"] != "success",
                "duration_s": round(prediction["duration_s"], 1),
                "expected_call_failed": uuid in failed,
                "in_shortlist": expected["name"] in shortlists[uuid],
                "exact_match": exact_match,
                "last_result_correct": last_result_is_correct(calls, results, expected, exact_match),
                "final_correct": score == 1,
                "correctness": metadata["answer_score"],
                "groundedness": metadata["groundedness_score"],
                "n_calls": len(calls),
                **logged,
                "expected_call": json.dumps(expected, ensure_ascii=False),
                "calls": json.dumps(calls, ensure_ascii=False),
            }
            row["remaining_error"] = _remaining_error(row, calls, expected)
            rows.append(row)
    return rows


# --- Comparing runs --------------------------------------------------------------------


def sign_test(improved: int, worsened: int) -> float:
    """Two-sided exact sign test (exact McNemar) on the questions that changed."""
    n = improved + worsened
    tail = sum(comb(n, i) for i in range(min(improved, worsened) + 1))
    return min(1.0, 2 * tail / 2**n)


def compare(rows: Sequence[Row], baseline: Sequence[Row], metric: str) -> tuple[int, int, float]:
    """Return improved questions, worsened questions and p value for a yes/no metric."""
    before = {row["uuid"]: row[metric] for row in baseline}
    improved = sum(row[metric] and not before[row["uuid"]] for row in rows)
    worsened = sum(before[row["uuid"]] and not row[metric] for row in rows)
    return improved, worsened, sign_test(improved, worsened)


def _table(header: Sequence[str], body: Sequence[Sequence[Any]]) -> str:
    lines = [header, ["---"] * len(header), *body]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines) + "\n"


def _metric_table(runs: dict[str, list[Row]], metric: str) -> str:
    """Correct questions of every run, compared with the first one (the baseline)."""
    baseline = next(iter(runs.values()))
    body = []
    for name, rows in runs.items():
        correct = sum(row[metric] for row in rows)
        cells = [name, f"{correct}/{len(rows)}", f"{correct / len(rows):.1%}" if rows else "-"]
        if rows is baseline:
            cells += ["", "", ""]
        else:
            improved, worsened, p = compare(rows, baseline, metric)
            cells += [improved, worsened, "<0.001" if p < 0.001 else f"{p:.3f}"]
        body.append(cells)
    return _table(["Run", "Correct", "%", "Improved", "Worsened", "p"], body)


def _select(runs: dict[str, list[Row]], keep: Callable[[Row], bool]) -> dict[str, list[Row]]:
    return {name: [row for row in rows if keep(row)] for name, rows in runs.items()}


def build_summary(runs: dict[str, list[Row]]) -> str:
    """Write all the tables in Markdown. The first run is the baseline."""
    views = [("all questions", runs)]
    # When the correct call fails during the evaluation (timeouts), the score is not reliable
    unreliable = {r["uuid"] for rows in runs.values() for r in rows if r["expected_call_failed"]}
    if unreliable:
        views.append((
            f"without the questions whose correct call failed in the evaluation of at least one run ({len(unreliable)})",
            _select(runs, lambda r: r["uuid"] not in unreliable),
        ))

    out = [
        "# Tool executor metrics\n",
        "Generated by `scripts/eval_tool_executor.py`. "
        f"Improved, worsened and p (two-sided exact sign test) are relative to `{next(iter(runs))}`.\n",
    ]
    sections = [
        ("1. Correct data obtained, when the correct API is in the shortlist", "exact_match", True,
         "ExactMatch: the correct data is among the results of the calls."),
        ("2. Last result is the correct one, when the correct API is in the shortlist", "last_result_correct", True,
         "Stricter than ExactMatch: the last call that returned data must be the correct one."),
        ("3. Whole pipeline: ExactMatch", "exact_match", False, "All the questions."),
        ("4. Whole pipeline: final score", "final_correct", False, "All the questions, as scored by the evaluator."),
    ]
    for title, metric, shortlist_only, note in sections:
        out.append(f"## {title}\n\n{note}\n")
        for label, view in views:
            selected = _select(view, lambda r: r["in_shortlist"]) if shortlist_only else view
            out.append(f"**{label[0].upper()}{label[1:]}**\n\n{_metric_table(selected, metric)}")

    out.append("## 5. Stability and cost\n")
    out.append(_table(
        ["Run", "Crashes", "Minutes", "Calls per question", "Questions with more than one call"],
        [[name, sum(r["crashed"] for r in rows), f"{sum(r['duration_s'] for r in rows) / 60:.0f}",
          f"{sum(r['n_calls'] for r in rows) / len(rows):.2f}", sum(r["n_calls"] > 1 for r in rows)]
         for name, rows in runs.items()],
    ))

    errors = ("not_in_shortlist", "crashed", "never_called", "called_without_expected_data")
    out.append("## 6. Where the questions without the correct data went wrong\n")
    for label, view in views:
        out.append(f"**{label[0].upper()}{label[1:]}**\n")
        out.append(_table(
            ["Run", "API not in the shortlist", "Crash", "API never called", "API called, expected data not obtained"],
            [[name, *(sum(r["remaining_error"] == e for r in rows) for e in errors)] for name, rows in view.items()],
        ))

    used = ("variants_used", "variants_recovered", "loop_retries", "no_call_retries", "outputs_cut",
            "replies_cut", "calls_removed", "calls_repeated", "comparison_written")
    out.append("## 7. Questions in which each module acted\n")
    out.append(_table(
        ["Run", *(name.replace("_", " ") for name in used)],
        [[name, *(sum(r[u] > 0 for r in rows) for u in used)] for name, rows in runs.items()],
    ))

    out.append("## 8. ExactMatch per domain, when the correct API is in the shortlist\n")
    domains = sorted({r["domain"] for r in next(iter(runs.values()))})
    selected = _select(runs, lambda r: r["in_shortlist"])
    out.append(_table(["Run", *domains], [
        [name, *(f"{sum(r['exact_match'] for r in rows if r['domain'] == d)}/{sum(r['domain'] == d for r in rows)}"
                 for d in domains)]
        for name, rows in selected.items()
    ]))
    return "\n".join(out)


# --- Writing the results ---------------------------------------------------------------


def write_csv(runs: dict[str, list[Row]], path: Path) -> None:
    rows = [row for run in runs.values() for row in run]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_archive(run_dirs: Sequence[Path], gt_dir: Path, path: Path) -> None:
    """Save the files read by this script, with the correct calls of the same questions."""
    def add(archive: tarfile.TarFile, name: str, content: bytes) -> None:
        info = tarfile.TarInfo(name)  # no date or user, so the archive changes only with its content
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))

    home = str(Path.home()).encode()
    domains = sorted(p.name.removesuffix("_tools.json") for p in run_dirs[0].glob("*_tools.json"))
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as archive:
            for domain in domains:
                uuids = {p["uuid"] for p in _load_json(run_dirs[0] / f"{domain}.json")}
                items = [
                    {"uuid": i["uuid"], "output": [{"sequence": {"tool_call": i["output"][0]["sequence"]["tool_call"]}}]}
                    for i in _load_json(gt_dir / f"{domain}.json") if i["uuid"] in uuids
                ]
                add(archive, f"ground_truth/{domain}.json", json.dumps(items, ensure_ascii=False).encode())
            for run_dir in run_dirs:
                files = [f"{d}{suffix}.json" for d in domains for suffix in ("", "_tools")]
                for name in [*files, "run.log", EVAL_FILE]:
                    content = (run_dir / name).read_bytes().replace(home, b"~")  # no personal paths
                    add(archive, f"{run_dir.name}/{name}", content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Metrics of the tool executor from saved runs.")
    parser.add_argument("--baseline", type=Path, required=True, help="Run directory of the baseline")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run directories to compare with it")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the results")
    parser.add_argument(
        "--gt-dir", type=Path, default=Path("data/train/capability_2_dashboard_apis/output"),
        help="Directory with the ground-truth JSON files (or ground_truth/ from runs.tar.gz)",
    )
    args = parser.parse_args()

    run_dirs = [args.baseline, *args.runs]
    runs = {run_dir.name: load_run(run_dir, args.gt_dir) for run_dir in run_dirs}
    questions = {row["uuid"] for row in runs[args.baseline.name]}
    for name, rows in runs.items():
        if {row["uuid"] for row in rows} != questions:
            parser.error(f"{name} does not have the same questions as the baseline")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.md").write_text(build_summary(runs), encoding="utf-8")
    write_csv(runs, args.output / "per_question.csv")
    write_archive(run_dirs, args.gt_dir, args.output / "runs.tar.gz")
    config = args.baseline.parent / "CONFIG.txt"
    if config.is_file():
        shutil.copyfile(config, args.output / "CONFIG.txt")
    print(f"Results of {len(runs)} runs on {len(questions)} questions written to {args.output}")


if __name__ == "__main__":
    main()
