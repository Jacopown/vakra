"""Task 2: weighted score fusion and fixed-K selection, independent of the models."""

from collections.abc import Callable, Mapping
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
        enrich_retrieval: bool = False,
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
        if len(tools) <= self.top_k:
            return tools
        pinned, candidates = [], []
        for tool in tools:
            if _name(tool).startswith("query_"):
                pinned.append(tool)
            else:
                candidates.append(tool)
        slots = self.top_k - len(pinned)
        if slots <= 0:
            return pinned
        scores = self.score_all(query, tools, parsed_query)
        ranked = sorted(candidates, key=lambda tool: scores[_name(tool)], reverse=True)
        return pinned + ranked[:slots]
