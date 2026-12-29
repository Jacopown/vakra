"""Enriched tool representations and [0, 1] normalized scorers (Embedding + BM25).

Shared contract (docs/execution_plan_task2.md):
    score(query, tools, parsed_query=None) -> dict[str, float]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Glue words removed in BM25 only; keep SQL/logic words (not, no, top, most,
# least, between, after, before, more, less, count, average, sum, etc.).
_BM25_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "had", "has", "have", "her", "his", "in", "is", "it",
        "its", "of", "on", "or", "please", "that", "the", "their", "there",
        "these", "they", "this", "those", "to", "was", "were", "what", "which",
        "who", "whose", "with",
    }
)


# ---------------------------------------------------------------------------
# Tool metadata & OpenAPI schema extraction
# ---------------------------------------------------------------------------

def get_tool_name(tool: Any) -> str:
    """Extract tool name from dict, MCP Tool, or LangChain StructuredTool."""
    if isinstance(tool, dict):
        return str(tool.get("name", ""))
    return str(getattr(tool, "name", ""))


def get_tool_description(tool: Any) -> str:
    """Extract tool description from dict, MCP Tool, or LangChain StructuredTool."""
    if isinstance(tool, dict):
        return str(tool.get("description") or "")
    return str(getattr(tool, "description", "") or "")


def _extract_param_type(prop_info: dict[str, Any]) -> str:
    """Extract a clean JSON Schema type name (handling Pydantic anyOf unions)."""
    ptype = prop_info.get("type")
    if isinstance(ptype, str) and ptype:
        return ptype
    for option in prop_info.get("anyOf", []):
        if isinstance(option, dict) and option.get("type") not in (None, "null"):
            return str(option["type"])
    return "string"


def _raw_schema_from_tool(tool: Any) -> dict[str, Any]:
    """Extract raw JSON Schema dict from MCP 1.x/2.x, dict, or StructuredTool."""
    if isinstance(tool, dict):
        schema = (
            tool.get("input_schema")
            or tool.get("inputSchema")
            or tool.get("parameters")
        )
        if isinstance(schema, dict):
            return schema
        args_schema = tool.get("args_schema")
    else:
        schema = getattr(tool, "inputSchema", None)
        if schema is None:
            schema = getattr(tool, "input_schema", None)
        if isinstance(schema, dict):
            return schema
        args_schema = getattr(tool, "args_schema", None)

    if isinstance(args_schema, dict):
        return args_schema
    if args_schema is not None:
        if hasattr(args_schema, "model_json_schema"):
            return args_schema.model_json_schema()
        if hasattr(args_schema, "schema"):
            return args_schema.schema()
    return {}


def extract_tool_schema(tool: Any) -> dict[str, Any]:
    """Return normalized OpenAPI parameter metadata for a tool.

    Compatible with:
    - MCP 1.x Tool (``inputSchema``)
    - MCP 2.x Tool (``input_schema``)
    - ``dict`` with ``input_schema`` / ``inputSchema`` / ``parameters`` / ``args_schema``
    - LangChain ``StructuredTool`` (Pydantic ``args_schema``)

    Returns
    -------
    dict
        ``{"properties": {name: {"type", "description", "required", ...}}, "required": [...]}``
    """
    raw = _raw_schema_from_tool(tool)
    raw_props = raw.get("properties", {}) if isinstance(raw, dict) else {}
    raw_required = raw.get("required", []) if isinstance(raw, dict) else []
    required_set = set(raw_required) if isinstance(raw_required, (list, set, tuple)) else set()

    properties: dict[str, dict[str, Any]] = {}
    for param_name, prop_info in raw_props.items():
        if not isinstance(prop_info, dict):
            prop_info = {}
        entry: dict[str, Any] = {
            "type": _extract_param_type(prop_info),
            "description": str(prop_info.get("description") or "").strip(),
            "required": param_name in required_set,
        }
        if "enum" in prop_info and isinstance(prop_info["enum"], list):
            entry["enum"] = prop_info["enum"]
        properties[param_name] = entry

    required_list = [p for p in properties if p in required_set]
    return {"properties": properties, "required": required_list}


# ---------------------------------------------------------------------------
# Text normalization & enriched representation
# ---------------------------------------------------------------------------

def humanize_identifier(identifier: str) -> str:
    """Convert snake_case / camelCase identifiers into space-separated words."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", identifier)
    text = re.sub(r"[_\-/]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_VOWELS = frozenset("aeiou")
_DOUBLE_CONSONANTS = frozenset("bdfgmnprt")


def light_stem(token: str) -> str:
    """Lightweight, deterministic English stemmer for lexical API matching.

    Normalizes common plurals and verb inflections (e.g. ``players`` -> ``player``,
    ``tagged`` -> ``tag``, ``releases``/``released`` -> ``releas``,
    ``countries``/``country`` -> ``countri``, ``movies``/``movie`` -> ``movi``)
    while leaving short identifiers and alphanumeric tokens (``1980s``, ``id``,
    ``act``, ``pos``) untouched.
    """
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token

    w = token
    # 1. Plurals
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "i"
    elif w.endswith(("ches", "shes", "xes", "zes")) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]

    # 2. Verb inflections (-ing / -ed) when remaining stem has >= 3 chars & vowel
    if w.endswith("ing") and len(w) > 5:
        stem = w[:-3]
        if any(ch in _VOWELS for ch in stem):
            if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] in _DOUBLE_CONSONANTS:
                stem = stem[:-1]
            w = stem
    elif w.endswith("ed") and len(w) > 4:
        stem = w[:-2]
        if any(ch in _VOWELS for ch in stem):
            if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] in _DOUBLE_CONSONANTS:
                stem = stem[:-1]
            w = stem

    # 3. Harmonize singular -ie / consonant-y with -ies -> -i
    if w.endswith("ie") and len(w) > 4:
        w = w[:-1]
    elif w.endswith("y") and len(w) > 4 and w[-2] not in _VOWELS:
        w = w[:-1] + "i"

    # 4. Drop silent trailing 'e' on longer words (release/released/releasing -> releas)
    if w.endswith("e") and len(w) > 4 and w[-2] not in _VOWELS:
        w = w[:-1]

    return w


def tokenize_text(
    text: str,
    remove_stopwords: bool = True,
    stem: bool = False,
) -> list[str]:
    """Tokenize text cleanly for BM25 (splitting snake_case and camelCase)."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    expanded = expanded.replace("_", " ")
    tokens = re.findall(r"[a-z0-9]+", expanded.lower())
    if remove_stopwords:
        filtered = [tok for tok in tokens if tok not in _BM25_STOPWORDS]
        tokens = filtered if filtered else tokens
    if stem:
        tokens = [light_stem(tok) for tok in tokens]
    return tokens


def build_enriched_tool_text(tool: Any) -> str:
    """Build enriched textual representation of an API including OpenAPI params."""
    name = get_tool_name(tool)
    human_name = humanize_identifier(name)
    description = get_tool_description(tool).strip()
    schema = extract_tool_schema(tool)
    properties = schema["properties"]

    header = f"{human_name} ({name})" if human_name.lower() != name.lower() else name
    parts = [f"{header}: {description}" if description else header]

    if properties:
        param_chunks: list[str] = []
        for pname, pinfo in properties.items():
            human_pname = humanize_identifier(pname)
            pname_label = (
                f"{human_pname} ({pname})"
                if human_pname.lower() != pname.lower()
                else pname
            )
            req_tag = "required" if pinfo["required"] else "optional"
            meta = f"{pinfo['type']}, {req_tag}"
            desc = pinfo["description"]
            enum_vals = pinfo.get("enum")
            chunk = f"{pname_label} [{meta}]"
            if desc:
                chunk += f": {desc}"
            if enum_vals:
                chunk += f" (values: {', '.join(str(v) for v in enum_vals)})"
            param_chunks.append(chunk)
        parts.append("Parameters: " + "; ".join(param_chunks))
    else:
        parts.append("Parameters: none")

    return " | ".join(parts)


def build_embedding_tool_text(tool: Any) -> str:
    """Build a compact, natural-language API representation for dense embeddings.

    Unlike ``build_enriched_tool_text`` (kept full for BM25/schema inspection),
    this omits repeated boilerplate (raw snake_case duplicates, ``[type, required]``,
    ``Parameters: none``) and deduplicates parameter names already covered by their
    description so small encoders (e.g. MiniLM 256-token window) preserve contrast.
    """
    name = get_tool_name(tool)
    human_name = humanize_identifier(name)
    description = get_tool_description(tool).strip()
    schema = extract_tool_schema(tool)
    properties = schema["properties"]

    text = f"{human_name}: {description}" if description else human_name

    if properties:
        param_chunks: list[str] = []
        for pname, pinfo in properties.items():
            human_pname = humanize_identifier(pname)
            desc = pinfo["description"]
            enum_vals = pinfo.get("enum")

            if desc:
                desc_words = set(re.findall(r"[a-z0-9]+", desc.lower()))
                name_words = [
                    w for w in re.findall(r"[a-z0-9]+", human_pname.lower())
                    if w not in _BM25_STOPWORDS
                ]
                if name_words and all(w in desc_words for w in name_words):
                    chunk = desc
                else:
                    chunk = f"{human_pname} ({desc})"
            else:
                chunk = human_pname

            if enum_vals:
                chunk += f" [{', '.join(str(v) for v in enum_vals)}]"
            param_chunks.append(chunk)

        sep = " " if text.endswith((".", "!", "?")) else ". "
        text = f"{text}{sep}Inputs: {', '.join(param_chunks)}."

    return text


def build_query_text(
    query: str,
    parsed_query: dict[str, Any] | None = None,
    use_parsed_only: bool = False,
) -> str:
    """Combine raw query with optional structured parsed_query (from Member 1)."""
    if not parsed_query:
        return query

    extra_parts: list[str] = []
    op = parsed_query.get("operation")
    if op and str(op).lower() != "other":
        extra_parts.append(f"operation {op}")

    target_output = parsed_query.get("target_output") or []
    if isinstance(target_output, list) and target_output:
        extra_parts.append("output " + " ".join(str(x) for x in target_output))
    elif isinstance(target_output, str) and target_output.strip():
        extra_parts.append(f"output {target_output}")

    params = parsed_query.get("params") or []
    param_bits: list[str] = []
    for p in params:
        if not isinstance(p, dict):
            continue
        hint = str(p.get("hint") or "").strip()
        ptype = str(p.get("type") or "").strip()
        bit = " ".join(x for x in (humanize_identifier(hint), ptype) if x)
        if bit:
            param_bits.append(bit)
    if param_bits:
        extra_parts.append("parameters " + ", ".join(param_bits))

    structured = " | ".join(extra_parts)
    if use_parsed_only and structured:
        return structured
    return f"{query} | {structured}" if structured else query


# ---------------------------------------------------------------------------
# Base & concrete scorers (all normalized in [0.0, 1.0])
# ---------------------------------------------------------------------------

class BaseToolScorer(ABC):
    """Common interface for tool relevance scorers returning [0.0, 1.0] scores."""

    @abstractmethod
    def fit(self, tools: list[Any]) -> None:
        """Pre-index a domain's tool catalog."""

    @abstractmethod
    def score(
        self,
        query: str,
        tools: list[Any],
        parsed_query: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """Return ``{tool_name: score}`` normalized in ``[0.0, 1.0]``."""

    def _tool_text(self, tool: Any) -> str:
        return build_enriched_tool_text(tool)

    def _catalog_key(self, tools: list[Any]) -> tuple[tuple[str, str], ...]:
        return tuple((get_tool_name(t), self._tool_text(t)) for t in tools)


def get_model_prefixes(model_name: str) -> tuple[str, str]:
    """Return ``(query_prefix, passage_prefix)`` for retrieval embedding models.

    - ``BAAI/bge-*-en*`` uses an asymmetric query instruction prefix.
    - ``intfloat/e5-*`` expects ``query: `` / ``passage: `` prefixes.
    - Symmetric / instruction-free models (MiniLM, Granite, MPNet) use empty prefixes.
    """
    lower = model_name.lower()
    if "bge-" in lower and "-en" in lower:
        return ("Represent this sentence for searching relevant passages: ", "")
    if "e5-" in lower:
        return ("query: ", "passage: ")
    return ("", "")


# Lexical synonyms for SQL-style operations extracted by Member 1's QueryParser.
# Used by BM25ToolScorer so e.g. "How many..." (operation="count") matches
# endpoint names like "get_count_..." even when "count" is absent from the raw query.
_OPERATION_BM25_SYNONYMS: dict[str, tuple[str, ...]] = {
    "count": ("count", "total", "number"),
    "avg": ("avg", "average", "mean"),
    "sum": ("sum", "total"),
    "max": ("max", "maximum", "top", "highest", "most", "largest", "longest"),
    "min": ("min", "minimum", "lowest", "least", "smallest", "shortest"),
    "list": ("list", "names", "details"),
}


class EnrichedEmbeddingScorer(BaseToolScorer):
    """Dense embedding scorer over enriched API representations."""

    def _tool_text(self, tool: Any) -> str:
        return build_embedding_tool_text(tool)

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        normalization: str = "cosine",
        use_parsed_query: bool = False,
        use_parsed_only: bool = False,
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
    ) -> None:
        if normalization not in ("cosine", "minmax"):
            raise ValueError("normalization must be 'cosine' or 'minmax'")
        self.model_name = model_name
        self.normalization = normalization
        self.use_parsed_query = use_parsed_query or use_parsed_only
        self.use_parsed_only = use_parsed_only
        default_q_prefix, default_p_prefix = get_model_prefixes(model_name)
        self.query_prefix = default_q_prefix if query_prefix is None else query_prefix
        self.passage_prefix = (
            default_p_prefix if passage_prefix is None else passage_prefix
        )
        self.model = SentenceTransformer(model_name)

        self._cache_key: tuple[tuple[str, str], ...] | None = None
        self._tool_names: list[str] = []
        self._tool_embs_normed: np.ndarray | None = None

    def fit(self, tools: list[Any]) -> None:
        if not tools:
            self._cache_key = ()
            self._tool_names = []
            self._tool_embs_normed = None
            return

        key = self._catalog_key(tools)
        if key == self._cache_key and self._tool_embs_normed is not None:
            return

        self._cache_key = key
        self._tool_names = [name for name, _ in key]
        texts = [f"{self.passage_prefix}{text}" for _, text in key]

        embs = self.model.encode(texts, convert_to_numpy=True)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        self._tool_embs_normed = embs / np.where(norms == 0, 1.0, norms)

    def score(
        self,
        query: str,
        tools: list[Any],
        parsed_query: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        if not tools:
            return {}

        self.fit(tools)
        assert self._tool_embs_normed is not None

        effective_parsed = parsed_query if self.use_parsed_query else None
        q_text = build_query_text(query, effective_parsed, self.use_parsed_only)
        q_input = f"{self.query_prefix}{q_text}"
        q_emb = self.model.encode([q_input], convert_to_numpy=True)
        q_norm = np.linalg.norm(q_emb, axis=1, keepdims=True)
        q_emb_normed = q_emb / np.where(q_norm == 0, 1.0, q_norm)

        sims = np.atleast_1d((self._tool_embs_normed @ q_emb_normed.T).squeeze())

        if self.normalization == "minmax":
            min_s = float(np.min(sims))
            max_s = float(np.max(sims))
            if max_s - min_s <= 1e-12:
                normed = np.zeros_like(sims, dtype=float)
            else:
                normed = (sims - min_s) / (max_s - min_s)
        else:
            # Cosine similarity in [-1, 1] -> [0, 1], preserving absolute signal
            normed = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)

        return {
            name: float(val)
            for name, val in zip(self._tool_names, normed)
        }


class BM25ToolScorer(BaseToolScorer):
    """Lexical BM25 scorer with light stemming & field-weighted parsed_query support."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
        use_stemming: bool = True,
        name_weight: int = 1,
        param_weight: int = 1,
        use_parsed_only: bool = False,
        w_query: float = 1.0,
        w_operation: float = 0.35,
        w_target_output: float = 0.35,
        w_param_hints: float = 0.45,
        w_param_values: float = 0.0,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.use_stemming = use_stemming
        self.name_weight = max(1, name_weight)
        self.param_weight = max(1, param_weight)
        self.use_parsed_only = use_parsed_only
        self.w_query = max(0.0, w_query)
        self.w_operation = max(0.0, w_operation)
        self.w_target_output = max(0.0, w_target_output)
        self.w_param_hints = max(0.0, w_param_hints)
        self.w_param_values = max(0.0, w_param_values)

        self._cache_key: tuple[tuple[str, str], ...] | None = None
        self._tool_names: list[str] = []
        self._bm25: BM25Okapi | None = None

    def _tokenize(self, text: str) -> list[str]:
        return tokenize_text(
            text,
            remove_stopwords=self.remove_stopwords,
            stem=self.use_stemming,
        )

    def _build_bm25_tokens(self, tool: Any) -> list[str]:
        """Build field-weighted BM25 document tokens without schema boilerplate."""
        tokens: list[str] = []

        name = get_tool_name(tool)
        if name:
            name_toks = self._tokenize(humanize_identifier(name))
            tokens.extend(name_toks * self.name_weight)

        schema = extract_tool_schema(tool)
        for pname, pinfo in schema["properties"].items():
            pname_toks = self._tokenize(humanize_identifier(pname))
            tokens.extend(pname_toks * self.param_weight)
            if pinfo["description"]:
                tokens.extend(self._tokenize(pinfo["description"]))
            for val in pinfo.get("enum", []):
                tokens.extend(self._tokenize(str(val)))

        description = get_tool_description(tool).strip()
        if description:
            tokens.extend(self._tokenize(description))

        return tokens

    def _normalized_bm25_vec(self, tokens: list[str]) -> np.ndarray:
        """Compute BM25 scores for a token list, clipped >= 0 and scaled to [0, 1]."""
        assert self._bm25 is not None
        n_tools = len(self._tool_names)
        if not tokens:
            return np.zeros(n_tools, dtype=float)
        raw = np.asarray(self._bm25.get_scores(tokens), dtype=float)
        clipped = np.maximum(raw, 0.0)
        max_s = float(np.max(clipped))
        return clipped / max_s if max_s > 0.0 else np.zeros(n_tools, dtype=float)

    def _operation_bm25_vec(self, operation: str) -> np.ndarray:
        """Score operation synonyms via elementwise max so verbose summaries don't double-count."""
        n_tools = len(self._tool_names)
        synonyms = _OPERATION_BM25_SYNONYMS.get(operation.lower())
        if not synonyms:
            return np.zeros(n_tools, dtype=float)
        best = np.zeros(n_tools, dtype=float)
        for word in synonyms:
            toks = self._tokenize(word)
            if toks:
                best = np.maximum(best, self._normalized_bm25_vec(toks))
        return best

    def fit(self, tools: list[Any]) -> None:
        if not tools:
            self._cache_key = ()
            self._tool_names = []
            self._bm25 = None
            return

        key = self._catalog_key(tools)
        if key == self._cache_key and self._bm25 is not None:
            return

        self._cache_key = key
        self._tool_names = [name for name, _ in key]
        corpus = [self._build_bm25_tokens(tool) for tool in tools]
        self._bm25 = BM25Okapi(corpus, k1=self.k1, b=self.b)

    def score(
        self,
        query: str,
        tools: list[Any],
        parsed_query: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        if not tools:
            return {}

        self.fit(tools)
        assert self._bm25 is not None

        n_tools = len(self._tool_names)

        # Fast path: no parsed_query -> pure BM25 over raw query
        if not parsed_query:
            normed = self._normalized_bm25_vec(self._tokenize(query))
            return {
                name: float(val)
                for name, val in zip(self._tool_names, normed)
            }

        combined = np.zeros(n_tools, dtype=float)

        # 1. Raw natural-language query
        if not self.use_parsed_only and self.w_query > 0.0:
            combined += self.w_query * self._normalized_bm25_vec(self._tokenize(query))

        # 2. Structured operation (with SQL lexical synonyms)
        op = parsed_query.get("operation")
        if self.w_operation > 0.0 and isinstance(op, str) and op.strip():
            combined += self.w_operation * self._operation_bm25_vec(op.strip())

        # 3. Structured target_output
        target_output = parsed_query.get("target_output") or []
        if self.w_target_output > 0.0 and target_output:
            target_text = (
                " ".join(str(x) for x in target_output)
                if isinstance(target_output, list)
                else str(target_output)
            )
            combined += self.w_target_output * self._normalized_bm25_vec(
                self._tokenize(target_text)
            )

        # 4. Structured params (hints weighted higher; values optional)
        params = parsed_query.get("params") or []
        if isinstance(params, list) and params:
            if self.w_param_hints > 0.0:
                hint_text = " ".join(
                    humanize_identifier(str(p.get("hint") or ""))
                    for p in params
                    if isinstance(p, dict) and p.get("hint")
                )
                combined += self.w_param_hints * self._normalized_bm25_vec(
                    self._tokenize(hint_text)
                )
            if self.w_param_values > 0.0:
                val_text = " ".join(
                    str(p.get("value"))
                    for p in params
                    if isinstance(p, dict) and p.get("value") is not None
                )
                combined += self.w_param_values * self._normalized_bm25_vec(
                    self._tokenize(val_text)
                )

        max_s = float(np.max(combined))
        if max_s <= 0.0:
            # Fallback to raw query if JSON fields had zero lexical matches
            normed = self._normalized_bm25_vec(self._tokenize(query))
        else:
            normed = combined / max_s

        return {
            name: float(val)
            for name, val in zip(self._tool_names, normed)
        }


# ---------------------------------------------------------------------------
# Module-level cached wrappers matching the team's functional contract
# ---------------------------------------------------------------------------

_EMBEDDING_SCORERS: dict[tuple[str, str, bool], EnrichedEmbeddingScorer] = {}
_BM25_SCORER: BM25ToolScorer | None = None


def score_embedding(
    query: str,
    tools: list[Any],
    parsed_query: dict[str, Any] | None = None,
    *,
    model_name: str = "all-MiniLM-L6-v2",
    normalization: str = "cosine",
    use_parsed_query: bool = False,
) -> dict[str, float]:
    """Score tools with EnrichedEmbeddingScorer (cached per model & catalog)."""
    key = (model_name, normalization, use_parsed_query)
    if key not in _EMBEDDING_SCORERS:
        _EMBEDDING_SCORERS[key] = EnrichedEmbeddingScorer(
            model_name=model_name,
            normalization=normalization,
            use_parsed_query=use_parsed_query,
        )
    return _EMBEDDING_SCORERS[key].score(query, tools, parsed_query=parsed_query)


def score_bm25(
    query: str,
    tools: list[Any],
    parsed_query: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Score tools with BM25ToolScorer (cached per catalog)."""
    global _BM25_SCORER
    if _BM25_SCORER is None:
        _BM25_SCORER = BM25ToolScorer()
    return _BM25_SCORER.score(query, tools, parsed_query=parsed_query)