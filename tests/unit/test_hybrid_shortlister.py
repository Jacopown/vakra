"""Run from repo root: .venv/bin/python -m unittest discover -s tests/unit -p test_hybrid_shortlister.py"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

# Load the standalone module without importing the optional MCP stack.
from importlib.util import module_from_spec, spec_from_file_location

path = Path(__file__).resolve().parents[2] / "agents/custom/hybrid_shortlister.py"
spec = spec_from_file_location("hybrid_shortlister", path)
hybrid = module_from_spec(spec)
spec.loader.exec_module(hybrid)


class TestHybridShortlister(unittest.TestCase):
    def setUp(self):
        self.tools = [{"name": "a"}, SimpleNamespace(name="b")]
        self.semantic = Mock(return_value={"a": 0.9, "b": 0.6})
        self.lexical = Mock(return_value={"b": 1.0, "a": 0.1})
        self.model = hybrid.HybridShortlister(self.semantic, self.lexical, alpha=0.5, top_k=1, enrich_retrieval=True)

    def test_alignment_and_selection(self):
        parsed = {"params": []}
        self.assertEqual(self.model.score_all("q", self.tools), {"a": 0.5, "b": 0.8})
        self.assertEqual(self.model.shortlist("q", self.tools, parsed), self.tools[1:])
        self.semantic.assert_called_with("q", self.tools, parsed)
        self.lexical.assert_called_with("q", self.tools, parsed)

    def test_endpoints(self):
        a, b = {"x": 0.8}, {"x": 0.3}
        self.assertEqual(hybrid.fuse_scores(a, b, 0), b)
        self.assertEqual(hybrid.fuse_scores(a, b, 1), a)

    def test_invalid_inputs(self):
        for value in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                hybrid.fuse_scores({"x": value}, {"x": 0}, 0.5)
            with self.assertRaises(ValueError):
                hybrid.fuse_scores({}, {}, value)
        with self.assertRaises(ValueError):
            hybrid.fuse_scores({"x": 1}, {"y": 1}, 0.5)
        with self.assertRaises(ValueError):
            self.model.score_all("q", self.tools + [{"name": "c"}])

    def test_pinned_and_small_catalogs(self):
        pinned = {"name": "query_demo"}
        self.assertEqual(self.model.shortlist("q", self.tools + [pinned]), [pinned])
        self.assertEqual(self.model.shortlist("q", []), [])
        self.assertEqual(self.model.shortlist("q", self.tools[:1]), self.tools[:1])
        self.semantic.assert_not_called()

    def test_ties_keep_catalog_order(self):
        self.semantic.return_value = {"a": 1, "b": 0}
        self.lexical.return_value = {"b": 1, "a": 0}
        self.assertEqual(self.model.shortlist("q", self.tools), self.tools[:1])

    def test_three_signals_and_separate_enrichment(self):
        parser = Mock(return_value={"b": 0.0, "a": 1.0})
        model = hybrid.HybridShortlister(
            self.semantic, self.lexical, alpha=5/7, top_k=1,
            parser_scorer=parser, parser_weight=0.3,
        )
        parsed = {"params": []}
        scores = model.score_all("q", self.tools, parsed)
        self.assertAlmostEqual(scores["a"], 0.77)
        self.assertAlmostEqual(scores["b"], 0.50)
        parser.assert_called_once_with(self.tools, parsed)
        self.semantic.assert_called_once_with("q", self.tools, None)
        self.lexical.assert_called_once_with("q", self.tools, None)
        self.assertEqual(model.shortlist("q", self.tools, parsed), self.tools[:1])

    def test_missing_parse_preserves_scores(self):
        parser = Mock()
        model = hybrid.HybridShortlister(
            self.semantic, self.lexical, alpha=0.5, parser_weight=0.4, parser_scorer=parser
        )
        self.assertEqual(model.score_all("q", self.tools), {"a": 0.5, "b": 0.8})
        parser.assert_not_called()

    def test_disabled_signals_are_skipped(self):
        parser = Mock()
        model = hybrid.HybridShortlister(self.semantic, self.lexical, alpha=1, parser_scorer=parser)
        self.assertEqual(model.score_all("q", self.tools, {}), self.semantic.return_value)
        self.lexical.assert_not_called()
        parser.assert_not_called()

    def test_parser_validation(self):
        for weight in (-1, 1.1, float("nan"), 0.1):
            with self.assertRaises(ValueError):
                hybrid.HybridShortlister(self.semantic, self.lexical, alpha=0.5, parser_weight=weight)
        parser = Mock(return_value={"a": 1})
        model = hybrid.HybridShortlister(
            self.semantic, self.lexical, alpha=0, parser_scorer=parser, parser_weight=1
        )
        with self.assertRaises(ValueError):
            model.score_all("q", self.tools, {})
        parser.return_value = {"a": 0, "b": 1}
        self.assertEqual(model.score_all("q", self.tools, {}), parser.return_value)
        self.semantic.assert_not_called()
        self.lexical.assert_not_called()
