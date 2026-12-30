"""Reproduce the hybrid margin, RRF and optional Qwen tool-token studies from dev signals."""
import argparse
import csv
import json
from collections import Counter
from itertools import groupby
from math import ceil, fsum
from pathlib import Path
from statistics import mean

from eval_hybrid_ablation import AdaptiveTopK, HybridShortlister, catalog, dev_split, rank

ALPHA, BETA = 0.96, 0.06
POLICIES = {"A4": (5, 30, 80), "A5": (10, 15, 60), "A6": (20, 20, 85)}


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def split_rows(cache, split):
    """Require the full enriched dev cache before selecting the calibration domains."""
    expected = dict(domains=split["dev"], model="BAAI/bge-base-en-v1.5", enrich=True, smoke=False)
    if cache["config"] != expected:
        raise ValueError("Generate signals with --split dev --enrich-retrieval and BGE-base")
    rows = cache["rows"]
    ids = {(r["domain"], r["uuid"], r["turn_id"]) for r in rows}
    pilot = set(split["dev_ablation"])
    if (len(ids) != len(rows) or len(rows) != split["summary"]["dev_queries"]
            or {d for d, _, _ in ids} != set(split["dev"])):
        raise ValueError("Duplicate turns, incomplete dev data or unexpected domains")
    train = [r for r in rows if r["domain"] in pilot]
    if len(train) != split["summary"]["dev_ablation_queries"]:
        raise ValueError("Unexpected calibration split size")
    return {"pilot": train, "rest": [r for r in rows if r["domain"] not in pilot]}


def midranks(scores):
    """Use one-based mean ranks for exact ties, including zero scores."""
    result = {}
    start = 1
    for _, tied in groupby(sorted(scores, key=scores.get, reverse=True), key=scores.get):
        names = list(tied)
        for name in names:
            result[name] = start + (len(names) - 1) / 2
        start += len(names)
    return result


def prepare(row):
    names = row["names"]
    if (not names or any(n.startswith("query_") for n in names)
            or Counter(names) != Counter(row["baseline"]) or row["parsed"] is None):
        raise ValueError("Expected complete unpinned rankings and a parsed query")
    model = HybridShortlister(
        lambda *_: row["embedding"], lambda *_: row["bm25"], alpha=ALPHA,
        parser_scorer=lambda *_: row["parser"], parser_weight=BETA, enrich_retrieval=True,
    )
    scores = model.score_all("", [{"name": n} for n in names], row["parsed"])
    row["order"] = sorted(names, key=scores.get, reverse=True)
    row["scores"] = [scores[n] for n in row["order"]]
    row["rank"] = rank(row["order"], row["gold"])
    ranks = [midranks(row[k]) for k in ("embedding", "bm25", "parser")]
    row["ranks"] = [tuple(r[n] for r in ranks) for n in names]


def reciprocal_terms(rows, constant):
    return [[(1/(constant+x), 1/(constant+y), 1/(constant+z))
             for x, y, z in row["ranks"]] for row in rows]


def rrf_ranks(rows, terms, weights):
    a, b, p = weights
    result = []
    for row, vectors in zip(rows, terms, strict=True):
        scores = [fsum((a*x, b*y, p*z)) for x, y, z in vectors]
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        result.append(rank([row["names"][i] for i in order], row["gold"]))
    return result


def metrics(ranks):
    hits = sum(0 < i <= 20 for i in ranks)
    return dict(n=len(ranks), hits=hits, recall20=100*hits/len(ranks),
                recall5=100*sum(0 < i <= 5 for i in ranks)/len(ranks),
                mrr=mean(1/i if i else 0 for i in ranks))


def weights(alpha, beta):
    return (1-beta)*alpha, (1-beta)*(1-alpha), beta


def tune_rrf(train, dest):
    """Freeze choices on dev_ablation only. The RRF constant is independent of K."""
    terms = reciprocal_terms(train, 60)
    specs = {"RRF2": (60, (1, 1, 0)), "RRF3": (60, (1, 1, 1)),
             "RRF_weights": (60, weights(ALPHA, BETA))}
    for c in (10, 30, 100):
        specs[f"RRF3_c{c}"] = (c, (1, 1, 1))
    grids = {
        "same_grid": [weights(i/100, j/100) for i in range(85, 101) for j in range(21)],
        "broad": [(i/20, j/20, (20-i-j)/20) for i in range(21) for j in range(21-i)],
    }
    results = []
    for name, grid in grids.items():
        block = []
        for w in grid:
            block.append(dict(grid=name, bge=w[0], bm25=w[1], parser=w[2],
                              **metrics(rrf_ranks(train, terms, w))))
        results.extend(block)
        for label, criteria in (("MRR", ("mrr", "hits")), ("R20", ("hits", "mrr"))):
            best = max(block, key=lambda x: (x[criteria[0]], x[criteria[1]]))
            specs[f"{name}_{label}"] = (60, (best["bge"], best["bm25"], best["parser"]))
    write_csv(dest/"rrf_grid_pilot.csv", results)
    (dest/"rrf_choices.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    return specs


def evaluate_rrf(groups, specs, dest):
    summary, queries = [], []
    for group, rows in groups.items():
        base = [r["rank"] for r in rows]
        ranks = {"fusion": base, "BGE": [
            rank(sorted(r["names"], key=r["embedding"].get, reverse=True), r["gold"])
            for r in rows]}
        for c in sorted({c for c, _ in specs.values()}):
            terms = reciprocal_terms(rows, c)
            for label, (constant, w) in specs.items():
                if constant == c:
                    ranks[label] = rrf_ranks(rows, terms, w)
        for label, rr in ranks.items():
            wins = sum(0 < i <= 20 and not 0 < j <= 20 for i, j in zip(rr, base))
            losses = sum(0 < j <= 20 and not 0 < i <= 20 for i, j in zip(rr, base))
            summary.append(dict(group=group, method=label, **metrics(rr), wins=wins, losses=losses))
        for i, r in enumerate(rows):
            queries.append(dict(group=group, domain=r["domain"], uuid=r["uuid"], turn=r["turn_id"],
                                **{label: values[i] for label, values in ranks.items()}))
    write_csv(dest/"rrf.csv", summary)
    write_csv(dest/"rrf_queries.csv", queries)


def matched_sizes(rows, position):
    """Batch diagnostic only. Match A5's K distribution, keeping small catalogs fixed."""
    eligible = [i for i, r in enumerate(rows) if len(r["scores"]) >= 30]
    counts = Counter(rows[i]["sizes"]["A5"] for i in eligible)
    ordered = sorted(eligible, key=lambda i: rows[i]["scores"][0] - rows[i]["scores"][position-1])
    sizes = [r["sizes"]["K20"] for r in rows]
    for j, i in enumerate(ordered):
        sizes[i] = 30 if j < counts[30] else 10 if j >= len(ordered)-counts[10] else 20
    return sizes


def margins(groups, dest):
    train = [r["scores"] for r in groups["pilot"]]
    rules = {(p, lo, hi): AdaptiveTopK.from_percentiles(train, p, lo, hi)
             for p in (5, 10, 20) for lo, hi in ((15, 60), (30, 80), (20, 85))}
    results = []
    for group, rows in groups.items():
        for r in rows:
            n = len(r["names"])
            r["sizes"] = dict(K20=min(20, n), K17=min(17, n), MiniLM=min(20, n))
            for label, key in POLICIES.items():
                r["sizes"][label] = rules[key].select_k(r["scores"])
        methods = {c: [r["sizes"][c] for r in rows] for c in ("K20", "K17")}
        cuts = {}
        for (p, lo, hi), rule in rules.items():
            name = f"gap{p}_P{lo}_{hi}"
            methods[name] = [rule.select_k(r["scores"]) for r in rows]
            cuts[name] = rule.threshold, rule.upper
        for p in (5, 10, 20):
            methods[f"batch_gap{p}"] = matched_sizes(rows, p)
        for name, sizes in methods.items():
            pairs = [(r["rank"], k) for r, k in zip(rows, sizes)]
            hits = sum(0 < i <= k for i, k in pairs)
            low, high = cuts.get(name, ("", ""))
            results.append(dict(group=group, method=name, low=low, high=high, slots=sum(sizes),
                                avg_k=mean(sizes), hits=hits, coverage=100*hits/len(rows),
                                wins=sum(20 < i <= k for i, k in pairs),
                                losses=sum(k < i <= 20 for i, k in pairs)))
    write_csv(dest/"margins.csv", results)


def token_costs(groups, tokenizer_dir, dest):
    """Count the incremental cost of tool definitions in a fixed first prompt."""
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import render_jinja_template

    tokenizer = Tokenizer.from_file(str(tokenizer_dir/"tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    config = json.loads((tokenizer_dir/"tokenizer_config.json").read_text(encoding="utf-8"))
    messages = [[dict(role="system", content="You are a helpful assistant."),
                 dict(role="user", content="Which results match?")]]

    def render(tools):
        return render_jinja_template(messages, tools=tools, chat_template=config["chat_template"],
                                     add_generation_prompt=True)[0][0]

    base = len(tokenizer.encode(render(None), add_special_tokens=False).ids)
    details, summary = [], []
    for group, rows in groups.items():
        catalogs = {}
        for domain in {r["domain"] for r in rows}:
            catalogs[domain] = {
                t["name"]: dict(type="function", function=dict(
                    name=t["name"], description=t["description"], parameters=t["inputSchema"]))
                for t in catalog(domain)
            }
        values = {method: [] for method in rows[0]["sizes"]}
        for start in range(0, len(rows), 16):
            prompts, records = [], []
            for r in rows[start:start+16]:
                definitions = catalogs[r["domain"]]
                if set(r["names"]) != definitions.keys():
                    raise ValueError(f"Signal/catalog mismatch for {r['domain']}")
                for method, k in r["sizes"].items():
                    order = r["baseline"] if method == "MiniLM" else r["order"]
                    prompts.append(render([definitions[n] for n in order[:k]]))
                    records.append(dict(group=group, method=method, domain=r["domain"],
                                        uuid=r["uuid"], turn=r["turn_id"], k=k,
                                        hit=int(r["gold"] in order[:k])))
            encoded = tokenizer.encode_batch(prompts, add_special_tokens=False)
            for record, enc in zip(records, encoded, strict=True):
                record["tokens"] = len(enc.ids)-base
                values[record["method"]].append(record)
            details.extend(records)
        fixed = sum(r["tokens"] for r in values["K20"])
        for method, items in values.items():
            counts = sorted(r["tokens"] for r in items)
            total = sum(counts)
            summary.append(dict(group=group, method=method, n=len(items),
                                hits=sum(r["hit"] for r in items), mean_k=mean(r["k"] for r in items),
                                total=total, avg=mean(counts), p95=counts[ceil(.95*len(counts))-1],
                                maximum=max(counts), saved=fixed-total, reduction=100*(1-total/fixed)))
    write_csv(dest/"tokens.csv", summary)
    write_csv(dest/"token_queries.csv", details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path, required=True,
                        help="signals.json from eval_hybrid_ablation.py --split dev --enrich-retrieval")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for results")
    parser.add_argument("--tokenizer-dir", type=Path, help="Optional local Qwen tokenizer and template")
    args = parser.parse_args()
    groups = split_rows(json.loads(args.signals.read_text(encoding="utf-8")), dev_split())
    for rows in groups.values():
        for row in rows:
            prepare(row)
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=False)
    margins(groups, dest)
    specs = tune_rrf(groups["pilot"], dest)
    evaluate_rrf(groups, specs, dest)
    if args.tokenizer_dir:
        token_costs(groups, args.tokenizer_dir, dest)
    print("Results saved in", dest)


if __name__ == "__main__":
    main()
