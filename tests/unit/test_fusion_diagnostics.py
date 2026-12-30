"""Small offline checks for the dev-only fusion experiments."""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import eval_fusion_diagnostics as diag


class FusionDiagnosticsTests(unittest.TestCase):
    def test_midrank_handles_parser_and_lexical_ties(self):
        scores = {"first": 1, "b": .5, "a": .5, "c": 0, "d": 0}
        self.assertEqual(diag.midranks(scores), {"first": 1, "b": 2.5, "a": 2.5, "c": 4.5, "d": 4.5})

    def test_rrf_stable_tie_and_missing_gold(self):
        rows = [dict(names=["b", "a"], ranks=[(1, 2, 1), (2, 1, 2)], gold=g)
                for g in ("b", "a", "missing")]
        terms = diag.reciprocal_terms(rows, 60)
        self.assertEqual(diag.rrf_ranks(rows, terms, (1, 1, 0)), [1, 2, 0])
        self.assertEqual(diag.rrf_ranks(rows, terms, (0, 1, 0)), [2, 1, 0])

    def test_batch_budget_preserves_counts_and_small_catalogs(self):
        rows = [dict(scores=[1.0] + [v]*(n-1), sizes={"K20": min(n, 20), "A5": k})
                for n, v, k in [(30, .1, 30), (30, .8, 10), (30, .4, 20), (19, .9, 19)]]
        sizes = diag.matched_sizes(rows, 5)
        self.assertEqual(sizes, [10, 30, 20, 19])
        self.assertEqual(Counter(sizes), Counter(r["sizes"]["A5"] for r in rows))

    def test_rejects_non_dev_and_duplicate_turns(self):
        split = dict(dev=["a", "b"], dev_ablation=["a"],
                     summary=dict(dev_queries=2, dev_ablation_queries=1))
        cache = dict(config=dict(domains=["a", "b"], model="BAAI/bge-base-en-v1.5",
                                 enrich=True, smoke=False))
        for domains in (["a", "other"], ["a", "a"]):
            cache["rows"] = [dict(domain=d, uuid="q", turn_id=0) for d in domains]
            with self.assertRaises(ValueError):
                diag.split_rows(cache, split)

    def test_missing_gold_remains_in_denominator(self):
        metrics = diag.metrics([1, 21, 0, 5])
        self.assertEqual(metrics["recall20"], 50)
        self.assertAlmostEqual(metrics["mrr"], (1 + 1/21 + 1/5)/4)
