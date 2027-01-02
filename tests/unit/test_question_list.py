"""Tests for the random question list and for running only the listed questions."""

import asyncio
import json
from types import SimpleNamespace

import pytest

import benchmark_runner
from scripts.sample_questions import sample_questions

SPLITS = {"dev": ["a", "b", "c"], "dev_ablation": ["c"], "holdout": ["d"]}


@pytest.fixture
def input_dir(tmp_path):
    for domain in "ab":  # files of dev_ablation and holdout do not exist: they must not be read
        items = [{"uuid": f"{domain}{i}"} for i in range(20)]
        (tmp_path / f"{domain}.json").write_text(json.dumps(items))
    return tmp_path


def test_sample_is_repeatable_and_uses_only_unused_domains(input_dir):
    drawn = sample_questions(SPLITS, input_dir, size=10, seed=1)
    uuids = [uuid for ids in drawn.values() for uuid in ids]
    assert len(set(uuids)) == 10
    assert set(drawn) <= {"a", "b"}
    assert drawn == sample_questions(SPLITS, input_dir, size=10, seed=1)
    assert drawn != sample_questions(SPLITS, input_dir, size=10, seed=2)


def _run(monkeypatch, tmp_path, questions):
    """Run a fake benchmark and return the ids of the questions given to each domain."""
    items = [SimpleNamespace(uuid=f"{d}{i}", domain=d) for d in "abc" for i in range(3)]
    done = {}

    async def fake_domain(*args, **kwargs):
        chosen = kwargs.get("items") or next(a for a in args if isinstance(a, list))
        done[chosen[0].domain] = [item.uuid for item in chosen]
        return []

    monkeypatch.setattr(benchmark_runner, "load_benchmark_data",
                        lambda capability_id, domains: ([i for i in items if not domains or i.domain in domains], []))
    monkeypatch.setattr(benchmark_runner, "run_benchmark_for_domain", fake_domain)
    monkeypatch.setattr(benchmark_runner, "create_llm", lambda **kwargs: None)
    cfg = SimpleNamespace(command=None, mode="stdio", container_name="none")
    asyncio.run(benchmark_runner.run_capability(2, cfg, output_dir=str(tmp_path / "out"), questions=questions))
    return done


def test_only_the_listed_questions_are_run(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, {"a": ["a1"], "c": ["c0", "c2"]}) == {"a": ["a1"], "c": ["c0", "c2"]}


def test_without_a_list_everything_is_run(monkeypatch, tmp_path):
    assert {d: len(ids) for d, ids in _run(monkeypatch, tmp_path, None).items()} == {"a": 3, "b": 3, "c": 3}


def test_unknown_questions_are_an_error(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="Found 1 of the 2"):
        _run(monkeypatch, tmp_path, {"a": ["a1", "missing"]})
