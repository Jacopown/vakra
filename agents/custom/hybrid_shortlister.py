"""Task 2: weighted score fusion and fixed or adaptive selection, independent of the models."""

from collections.abc import Callable, Mapping
from math import ceil
from typing import Any

Scores = Mapping[str, float]
Scorer = Callable[[str, list, dict | None], Scores]


ParserScorer = Callable[[list, dict], Scores]


def fuse_scores(embedding: Scores, bm25: Scores, alpha: float) -> dict[str, float]:
    """Combine normalized scores by tool name. Alpha weights the embedding."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if embedding.keys() != bm25.keys():
        raise ValueError("Both scorers must cover the same tools")

    fused = {}
    for name, semantic in embedding.items():
        lexical = bm25[name]
        if not (0 <= semantic <= 1 and 0 <= lexical <= 1):
            raise ValueError(f"Expected normalized scores in [0, 1] for {name}")
        fused[name] = alpha * semantic + (1 - alpha) * lexical
    return fused


def _name(tool: Any) -> str:
    return tool["name"] if isinstance(tool, Mapping) else tool.name


class AdaptiveTopK:
    """Select a prefix of descending candidate scores. Bounds include pinned tools."""

    def __init__(self, mode: str, threshold: float, min_k: int = 5, max_k: int = 30,
                 *, position: int = 5, upper: float | None = None):
        if mode == "margin":
            if type(position) is not int or position < 2:
                raise ValueError("Margin position must be an integer >= 2")
            if upper is None or not 0 <= threshold < upper <= 1:
                raise ValueError("Expected 0 <= lower < upper <= 1")
            self.position, self.upper = position, upper
        elif mode not in {"absolute", "relative", "drop"}:
            raise ValueError("Unknown selection mode")
        if not 0 <= threshold <= 1 or (mode == "drop" and threshold == 0):
            raise ValueError("Threshold must be in [0, 1] and positive for drop")
        if type(min_k) is not int or type(max_k) is not int or not 1 <= min_k <= max_k:
            raise ValueError("Expected integer bounds 1 <= min_k <= max_k")
        self.mode, self.threshold = mode, threshold
        self.min_k, self.max_k = min_k, max_k

    @staticmethod
    def _validate(scores):
        if any(not 0 <= x <= 1 for x in scores) or any(
            x < y for x, y in zip(scores, scores[1:])
        ):
            raise ValueError("Expected descending scores in [0, 1]")

    @classmethod
    def from_percentiles(cls, rankings, position: int, low: int, high: int):
        """Fit once on separate, normalized calibration rankings without pinned tools."""
        if not (type(low) is int and type(high) is int and 0 < low < high < 100):
            raise ValueError("Expected integer percentiles 0 < low < high < 100")
        if type(position) is not int or position < 2:
            raise ValueError("Invalid margin position")
        gaps = []
        for scores in rankings:
            cls._validate(scores)
            if len(scores) >= max(30, position):
                gaps.append(scores[0] - scores[position - 1])
        if not gaps:
            raise ValueError("No eligible calibration rankings")
        gaps.sort()
        def cutoff(p):
            return gaps[min(len(gaps) - 1, ceil(len(gaps) * p / 100))]
        return cls("margin", cutoff(low), position=position, upper=cutoff(high))

    def select_k(self, scores: list[float], *, pinned: int = 0, fallback: int = 20) -> int:
        """Return total K. Pinned tools always survive, even above max_k."""
        if pinned < 0 or fallback < 1:
            raise ValueError("Invalid pinned count or fallback")
        self._validate(scores)
        high = min(len(scores), max(0, self.max_k - pinned))
        low = min(high, max(0, self.min_k - pinned))
        if not high:
            return pinned
        if scores[0] - scores[-1] <= 1e-12:
            size = fallback - pinned
        elif self.mode == "margin":
            # Use only free candidates for the signal. K includes pinned tools.
            target = fallback
            if len(scores) >= max(30, self.position):
                gap = scores[0] - scores[self.position - 1]
                target = 30 if gap < self.threshold else 10 if gap >= self.upper else 20
            size = target - pinned
        elif self.mode == "drop":
            size = next((k for k in range(max(1, low), min(high, len(scores)))
                         if scores[k-1] - scores[k] >= self.threshold), high)
        else:
            cutoff = self.threshold if self.mode == "absolute" else scores[0] * self.threshold
            size = sum(x >= cutoff for x in scores[:high])
        return pinned + max(low, min(high, size))


class HybridShortlister:
    """Fuse embedding, BM25 and optional structured compatibility before top-K.

    alpha splits the retrieval weight between embedding and BM25.
    parser_weight reserves a share for Nello's score_tools_with_parsed_query.
    Example: alpha=5/7, parser_weight=0.3 gives weights 0.5, 0.2, 0.3.
    With no parse, retrieval retains its full weight. Pass the .score methods
    of EnrichedEmbeddingScorer and BM25ToolScorer as the first two arguments.
    """

    def __init__(
        self, embedding: Scorer, bm25: Scorer, *, alpha: float, top_k: int = 20,
        parser_scorer: ParserScorer | None = None, parser_weight: float = 0.0,
        enrich_retrieval: bool = False, adaptive: AdaptiveTopK | None = None,
    ):
        if not 0 <= parser_weight <= 1:
            raise ValueError("parser_weight must be in [0, 1]")
        if parser_weight and parser_scorer is None:
            raise ValueError("A positive parser_weight requires a parser_scorer")
        self.parser_scorer = parser_scorer
        self.parser_weight = parser_weight
        self.enrich_retrieval = enrich_retrieval
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        self.embedding = embedding
        self.bm25 = bm25
        self.alpha = alpha
        self.top_k = top_k
        self.adaptive = adaptive

    def score_all(self, query: str, tools: list, parsed_query: dict | None = None) -> dict[str, float]:
        """Keep all fused scores available for later adaptive selection."""
        if not tools:
            return {}
        names = {_name(tool) for tool in tools}
        if len(names) != len(tools):
            raise ValueError("Tool names must be unique")
        # Keep query enrichment independent from structured scoring for ablations.
        enrichment = parsed_query if self.enrich_retrieval else None
        weight = self.parser_weight if parsed_query is not None else 0.0

        def checked(scores: Scores) -> dict[str, float]:
            if scores.keys() != names:
                raise ValueError("Scores must cover the entire catalog")
            if not all(0 <= value <= 1 for value in scores.values()):
                raise ValueError("Expected normalized scores in [0, 1]")
            return dict(scores)

        if weight:
            structured = checked(self.parser_scorer(tools, parsed_query))
            if weight == 1:
                return structured
        if self.alpha > 0:
            semantic = checked(self.embedding(query, tools, enrichment))
        if self.alpha < 1:
            lexical = checked(self.bm25(query, tools, enrichment))
        if self.alpha == 1:
            retrieval = semantic
        elif self.alpha == 0:
            retrieval = lexical
        else:
            retrieval = fuse_scores(semantic, lexical, self.alpha)
        if weight:
            return fuse_scores(structured, retrieval, weight)
        return retrieval

    def shortlist(self, query: str, tools: list, parsed_query: dict | None = None) -> list:
        """Reserve query_* tools first, as in the original shortlister."""
        if self.adaptive is None and len(tools) <= self.top_k:
            return tools
        pinned = [tool for tool in tools if _name(tool).startswith("query_")]
        limit = self.adaptive.max_k if self.adaptive else self.top_k
        if len(pinned) >= limit or len(pinned) == len(tools):
            return pinned
        scores = self.score_all(query, tools, parsed_query)
        ranked, k = self.rank_and_cut(tools, scores)
        return ranked[:k]

    def rank_and_cut(self, tools: list, scores: Scores) -> tuple[list, int]:
        """Keep the full ranking for MRR and return the operational prefix length."""
        pinned, candidates = [], []
        for tool in tools:
            (pinned if _name(tool).startswith("query_") else candidates).append(tool)
        candidates.sort(key=lambda tool: scores[_name(tool)], reverse=True)
        k = min(len(tools), max(len(pinned), self.top_k))
        if self.adaptive:
            k = self.adaptive.select_k(
                [scores[_name(tool)] for tool in candidates],
                pinned=len(pinned), fallback=self.top_k,
            )
        return pinned + candidates, k
