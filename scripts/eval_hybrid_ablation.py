"""Offline dev retrieval ablations. No agent, judge, or holdout access."""
import argparse
import json
import math
import os
import runpy
import statistics
import sys
import time
from pathlib import Path

from eval_minilm_baseline import DATA, turns
from extract_tool_catalogs import ROOT, OUT, dev_split, catalog

sys.path.insert(0, str(ROOT / "agents/custom"))
from hybrid_shortlister import AdaptiveTopK, HybridShortlister

KS = (1, 5, 10, 20, 30, 50)


def metrics(rows):
    """Micro-average over turns. Zero denotes a missing gold tool."""
    n = len(rows)
    ranks = [r["rank"] for r in rows]
    valid = [r for r in ranks if r]
    sizes = [r["k"] for r in rows]
    wins = sum(r["hit"] and not r["base_hit"] for r in rows)
    losses = sum(r["base_hit"] and not r["hit"] for r in rows)
    return {
        "n": n, "missing": n - len(valid),
        "recall": {k: sum(0 < r <= k for r in ranks)/n for k in KS},
        "mrr": sum(1/r for r in valid)/n,
        "ndcg20": sum(1/math.log2(1+r) for r in valid if r <= 20)/n,
        "mean_rank_found": statistics.mean(valid) if valid else None,
        "median_rank_found": statistics.median(valid) if valid else None,
        "coverage": sum(r["hit"] for r in rows)/n,
        "mean_k": statistics.mean(sizes), "median_k": statistics.median(sizes),
        "std_k": statistics.pstdev(sizes), "p95_k": sorted(sizes)[math.ceil(.95*n)-1],
        "tool_reduction": 1 - sum(sizes)/sum(r["base_k"] for r in rows),
        "wins": wins, "losses": losses,
    }


def overlap(rows):
    pairs = [(0 < r["emb_rank"] <= 20, 0 < r["bm25_rank"] <= 20) for r in rows]
    return {"both": pairs.count((True, True)), "only_embedding": pairs.count((True, False)),
            "only_bm25": pairs.count((False, True)), "neither": pairs.count((False, False)),
            "union_coverage": 1 - pairs.count((False, False))/len(rows)}


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev_ablation", "dev"], default="dev_ablation")
    p.add_argument("--scorers", type=Path, default=ROOT/"agents/custom/scorers.py")
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--alpha", type=float, nargs="+", default=[0, .25, .5, .75, 1])
    p.add_argument("--parser-weight", type=float, nargs="+", default=[0])
    p.add_argument("--enrich-retrieval", action="store_true")
    p.add_argument("--absolute", type=float, nargs="+", default=[])
    p.add_argument("--relative", type=float, nargs="+", default=[])
    p.add_argument("--drop", type=float, nargs="+", default=[])
    p.add_argument("--margin", nargs=3, action="append", default=[],
                   metavar=("POSITION", "LOW", "HIGH"),
                   help="Repeatable margin rule with calibrated score cutoffs, not percentiles")
    p.add_argument("--min-k", type=int, default=5)
    p.add_argument("--max-k", type=int, default=30)
    p.add_argument("--output-dir", type=Path, default=OUT/"ablation")
    p.add_argument("--reuse", type=Path, help="Reuse a previous signals.json for the same split and model")
    p.add_argument("--smoke", action="store_true", help="Run only the fourth hockey question")
    return p.parse_args()


def build_signals(args, domains):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    from query_parser import RuleBasedQueryParser, score_tools_with_parsed_query

    scorers = runpy.run_path(str(args.scorers))
    emb = scorers["EnrichedEmbeddingScorer"](model_name=args.model,
                                             use_parsed_query=args.enrich_retrieval)
    emb.model.to("cpu")
    bm = scorers["BM25ToolScorer"]()
    parser = RuleBasedQueryParser()
    cls = runpy.run_path(str(ROOT/"agents/components/tool_shortlister.py"))["ToolShortlister"]
    base = cls()
    base.model.to("cpu")
    rows = []
    for d in domains:
        tools = catalog(d)
        names = [t["name"] for t in tools]
        if any(name.startswith("query_") for name in names):
            raise ValueError("This evaluation requires unpinned catalogs")
        base.encode_tools(tools)
        embs = base._tool_embeddings
        embs = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-30)
        emb.fit(tools)
        bm.fit(tools)
        for uid, tid, query, calls in turns(DATA/f"{d}.json", d):
            if args.smoke and uid != "308738b8195d-685483bbee95":
                continue
            if len(calls) != 1:
                raise ValueError("Expected one gold API")
            start = time.perf_counter()
            q = base.model.encode([query], convert_to_numpy=True)
            cos = (embs @ (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)).T).reshape(-1)
            original = [names[i] for i in np.argsort(cos)[::-1]]
            baseline_ms = (time.perf_counter()-start)*1000
            start = time.perf_counter()
            parsed = parser.parse(query)
            enriched = parsed if args.enrich_retrieval else None
            semantic = emb.score(query, tools, enriched)
            lexical = bm.score(query, tools, enriched)
            structured = score_tools_with_parsed_query(tools, parsed)
            signals_ms = (time.perf_counter()-start)*1000
            rows.append(dict(domain=d, uuid=uid, turn_id=tid, names=names, baseline=original,
                             embedding=semantic, bm25=lexical, parser=structured, parsed=parsed,
                             baseline_ms=baseline_ms, all_signals_ms=signals_ms,
                             gold=calls[0]["name"]))
        print(d, len(rows), flush=True)
    return rows


def rank(names, gold):
    return names.index(gold)+1 if gold in names else 0


def evaluate(rows, args):
    rules = [(f"k{k}", k, None) for k in (5, 10, 20, 30)]
    for mode in ("absolute", "relative", "drop"):
        for t in getattr(args, mode):
            rules.append((f"{mode}_{t}", 20, AdaptiveTopK(mode, t, args.min_k, args.max_k)))
    for position, low, high in args.margin:
        rule = AdaptiveTopK("margin", float(low), args.min_k, args.max_k,
                            position=int(position), upper=float(high))
        rules.append((f"margin_{position}_{low}_{high}", 20, rule))
    groups = {}
    for row in rows:
        names, gold = row["names"], row["gold"]
        base_k = min(20, len(names))
        base_rank = rank(row["baseline"], gold)
        info = {k: row[k] for k in ("domain", "uuid", "turn_id")}
        info.update(base_k=base_k, base_hit=0 < base_rank <= base_k)
        for key in ("embedding", "bm25"):
            info["emb_rank" if key == "embedding" else "bm25_rank"] = rank(
                sorted(names, key=row[key].__getitem__, reverse=True), gold)
        def record(label, pos, k):
            groups.setdefault(label, []).append(dict(info, rank=pos, k=k, hit=0 < pos <= k))
        for k in (5, 10, 20, 30):
            record(f"minilm_k{k}", base_rank, min(k, len(names)))
        tools = [{"name": n} for n in names]
        for a in args.alpha:
            for w in args.parser_weight:
                model = HybridShortlister(
                    lambda *_: row["embedding"], lambda *_: row["bm25"],
                    alpha=a, parser_scorer=lambda *_: row["parser"], parser_weight=w)
                scores = model.score_all("", tools, row["parsed"])
                ordered = sorted(names, key=scores.__getitem__, reverse=True)
                pos = rank(ordered, gold)
                values = [scores[n] for n in ordered]
                for label, k, rule in rules:
                    size = rule.select_k(values) if rule else min(k, len(names))
                    record(f"a{a}_p{w}_{label}", pos, size)
    return groups


def main():
    args = options()
    split = dev_split()
    domains = ["hockey"] if args.smoke else split[args.split]
    if not set(domains) <= set(split["dev"]):
        raise ValueError("Expected dev domains only")
    config = dict(domains=domains, model=args.model, enrich=args.enrich_retrieval, smoke=args.smoke)
    dest = args.output_dir
    if args.smoke:
        dest = dest/"smoke"
    if (dest/"metrics.json").exists():
        raise FileExistsError("Choose a fresh --output-dir to preserve earlier results")
    if args.reuse:
        cached = json.loads(args.reuse.read_text(encoding="utf-8"))
        if cached["config"] != config:
            raise ValueError("Cached signals do not match this run")
        rows = cached["rows"]
    else:
        rows = build_signals(args, domains)
    expected = 1 if args.smoke else split["summary"][args.split+"_queries"]
    ids = {(r["domain"], r["uuid"], r["turn_id"]) for r in rows}
    if len(rows) != expected or len(ids) != expected or {r[0] for r in ids} != set(domains):
        raise ValueError("Unexpected split coverage")
    dest.mkdir(parents=True, exist_ok=True)
    def save(filename, data):
        (dest/filename).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n",
                                   encoding="utf-8")
    if not args.reuse:
        save("signals.json", dict(config=config, rows=rows))
    groups = evaluate(rows, args)
    report = {"args": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
              "overlap20": overlap(groups["minilm_k20"]), "runs": {},
              "mean_ms": {key: statistics.mean(r[key] for r in rows)
                          for key in ("baseline_ms", "all_signals_ms")}}
    for label, results in groups.items():
        report["runs"][label] = dict(overall=metrics(results), by_domain={
            d: metrics([r for r in results if r["domain"] == d]) for d in domains})
    save("turns.json", groups)
    save("metrics.json", report)
    print(len(rows), "questions,", len(groups), "configurations in", dest)


if __name__ == "__main__":
    main()
