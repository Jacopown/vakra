"""Run after extract_tool_catalogs.py. Requires cached all-MiniLM-L6-v2 and train JSONs."""
import argparse
import csv
import json
import mmap
import os
import re
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

from extract_tool_catalogs import ROOT, OUT, dev_split

KS = (5, 10, 20, 30, 50)
DATA = ROOT / "data/train/capability_2_dashboard_apis/output"


def field(data, key, start, end):
    """Read a small field without materializing multi-GB answer arrays."""
    match = re.compile(rb'"' + key.encode() + rb'"\s*:\s*').search(data, start, end)
    if not match:
        raise ValueError(f"Missing field {key} at offset {start}")
    pos = match.end()
    decoder = json.JSONDecoder()
    size = 4096
    while True:
        stop = min(pos + size, end)
        try:
            return decoder.raw_decode(data[pos:stop].decode("utf-8"))[0]
        except (UnicodeDecodeError, json.JSONDecodeError):
            if stop == end or size >= 1048576:
                raise
            size *= 2


def turns(path, domain):
    if path.stat().st_size < 10_000_000:
        for item in json.loads(path.read_text(encoding="utf-8")):
            if item["domain"] != domain:
                raise ValueError(f"Wrong domain in {path}")
            for turn in item["output"]:
                yield item["uuid"], turn["turn_id"], turn["query"], turn["sequence"]["tool_call"]
        return
    # Large IBM Task 2 files use UUID-first objects with a single turn each.
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        offsets = [m.start() for m in re.finditer(rb'\{\s*"uuid"\s*:', data)] + [len(data)]
        for a, b in zip(offsets, offsets[1:]):
            if field(data, "domain", a, b) != domain:
                raise ValueError(f"Wrong domain in {path}")
            yield tuple(field(data, key, a, b) for key in ("uuid", "turn_id", "query", "tool_call"))


def metrics(rows):
    return {
        "n": len(rows),
        "hits": {k: sum(0 < rank <= k for rank in rows) for k in KS},
        "mrr": sum(1 / rank for rank in rows if rank) / len(rows),
    }


def evaluate(split, dest, data_dir, out):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np

    # Load the original class without importing the optional MCP client stack.
    cls = runpy.run_path(str(ROOT / "agents/components/tool_shortlister.py"))["ToolShortlister"]
    model = cls(model_name="all-MiniLM-L6-v2")
    model.model.to("cpu")

    def norm(x):
        lengths = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(lengths == 0, 1, lengths)

    ranks, missing, seen = {}, [], set()
    count = 0
    out.writerow(["domain", "uuid", "turn_id", "tool", "rank", "cosine"])
    for domain in split["dev"]:
        tools = json.loads((dest / "catalogs" / f"{domain}.json").read_text(encoding="utf-8"))
        names = [t["name"] for t in tools]
        if len(set(names)) != len(names) or any(n.startswith("query_") for n in names):
            raise ValueError(f"Duplicate or pinned tools in {domain}, review ranking policy")
        model.encode_tools(tools)
        model.top_k = max((k for k in KS if k < len(names)), default=len(names))
        embs = norm(model._tool_embeddings)
        ranks[domain] = []
        for uid, tid, query, calls in turns(data_dir / f"{domain}.json", domain):
            if (domain, uid, tid) in seen or len(calls) != 1:
                raise ValueError(f"Expected unique single-gold turn: {domain} {uid}")
            seen.add((domain, uid, tid))
            v = norm(model.model.encode([query], convert_to_numpy=True))
            scores = (embs @ v.T).reshape(-1)
            idx = np.argsort(scores)[::-1]
            ordered = [names[j] for j in idx]
            original = [t["name"] for t in model.shortlist(query, tools)]
            if not np.isfinite(scores).all() or (model.top_k < len(names)
                                                 and ordered[:model.top_k] != original):
                raise ValueError(f"Invalid scores or baseline mismatch: {domain} {uid}")
            out.writerows((domain, uid, tid, names[j], i, float(scores[j]))
                          for i, j in enumerate(idx, 1))
            count += len(idx)
            gold = calls[0]["name"]
            if gold not in names:
                missing.append((domain, uid, gold))
            ranks[domain].append(ordered.index(gold) + 1 if gold in names else 0)
        print(domain, len(ranks[domain]), flush=True)

    results = {}
    for key in ("dev", "dev_ablation"):
        rows = [r for d in split[key] for r in ranks[d]]
        if len(rows) != split["summary"][key + "_queries"]:
            raise ValueError(f"Incomplete split: {key}")
        results[key] = metrics(rows)
        print(key, results[key])
    results.update(per_domain={d: metrics(r) for d, r in ranks.items()}, missing=missing, pairs=count)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    dest = args.output_dir
    split = dev_split()
    for domain in split["dev"]:
        for folder in (args.data_dir, dest / "catalogs"):
            path = folder / f"{domain}.json"
            if not path.is_file():
                parser.error(f"Missing {path}")
    with TemporaryDirectory(dir=dest) as tmp:
        csv_path = Path(tmp) / "scores_dev.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            results = evaluate(split, dest, args.data_dir, csv.writer(stream))
        report = Path(tmp) / "baseline_dev.json"
        report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        for path in (csv_path, report):
            path.replace(dest / path.name)


if __name__ == "__main__":
    main()
