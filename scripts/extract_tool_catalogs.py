"""Export Task 2 dev GET metadata without importing the API server or opening a DB."""
import argparse
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/member3"
TYPES = {"str": "string", "int": "integer", "float": "number"}


def dev_split():
    split = json.loads((ROOT / "configs/splits.json").read_text(encoding="utf-8"))
    dev, mini = split["dev"], split["dev_ablation"]
    if (len(dev) != len(set(dev)) or len(mini) != len(set(mini))
            or not set(mini) <= set(dev) or set(dev).intersection(split["holdout"])
            or not all(re.fullmatch(r"[a-z0-9_]+", d) for d in dev)):
        raise ValueError("Invalid or overlapping development splits")
    return split


def catalog(domain):
    source = ROOT / "environment/m3/rest/server" / f"{domain}.py"
    tools = {}
    for fn in ast.parse(source.read_text(encoding="utf-8")).body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in fn.decorator_list:
            if not isinstance(dec, ast.Call) or getattr(dec.func, "attr", "") != "get":
                continue
            path = ast.literal_eval(dec.args[0])
            if not path.startswith(f"/v1/{domain}/") or "{" in path or path in tools:
                raise ValueError(f"Unexpected or duplicate path: {path}")
            meta = {k.arg: ast.literal_eval(k.value) for k in dec.keywords
                    if k.arg in ("operation_id", "summary")}
            properties, required = {}, []
            for arg, default in zip(fn.args.args, fn.args.defaults, strict=True):
                if not isinstance(default, ast.Call) or getattr(default.func, "id", "") != "Query":
                    raise ValueError(f"Unsupported parameter: {path} {arg.arg}")
                if ast.literal_eval(default.args[0]) is Ellipsis:
                    required.append(arg.arg)
                attrs = {k.arg: ast.literal_eval(k.value) for k in default.keywords}
                if set(attrs) - {"description"}:
                    raise ValueError(f"Unsupported query attributes: {path} {arg.arg}")
                properties[arg.arg] = {
                    "type": TYPES[arg.annotation.id], "description": attrs.get("description", "")
                }
            tools[path] = {
                "name": meta["operation_id"], "description": meta["summary"],
                "inputSchema": {"type": "object", "properties": properties, "required": required},
            }
    if not tools or len({t["name"] for t in tools.values()}) != len(tools):
        raise ValueError(f"Empty catalog or duplicate names: {domain}")
    return list(tools.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    dest = parser.parse_args().output_dir / "catalogs"
    catalogs = {domain: catalog(domain) for domain in dev_split()["dev"]}
    dest.mkdir(parents=True, exist_ok=True)
    for domain, tools in catalogs.items():
        (dest / f"{domain}.json").write_text(
            json.dumps(tools, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"{len(catalogs)} domains, {sum(map(len, catalogs.values()))} tools in {dest}")


if __name__ == "__main__":
    main()
