"""Summarize data/tools.json: output-schema and annotation coverage (input for RQ2).

    uv run scripts/catalog_stats.py [--catalog data/tools.json]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--catalog", default=str(ROOT / "data/tools.json"))
tools = json.loads(Path(ap.parse_args().catalog).read_text())

by_server = defaultdict(list)
for t in tools:
    by_server[t["server"]].append(t)


def count(pred):
    n = sum(1 for t in tools if pred(t))
    return f"{n}/{len(tools)} ({100 * n / max(len(tools), 1):.0f}%)"


def ann(t, key):
    return (t.get("annotations") or {}).get(key)


print(f"{len(tools)} tools across {len(by_server)} servers\n")
print("declared outputSchema:  ", count(lambda t: t.get("output_schema")))
print("any annotations:        ", count(lambda t: t.get("annotations")))
print("readOnlyHint=true:      ", count(lambda t: ann(t, "readOnlyHint") is True))
print("destructiveHint=true:   ", count(lambda t: ann(t, "destructiveHint") is True))
print("title:                  ", count(lambda t: t.get("title")))

with_out = {s: sum(1 for t in ts if t.get("output_schema")) for s, ts in by_server.items()}
servers_out = {s: n for s, n in with_out.items() if n}
print(f"\nservers declaring outputSchema on >=1 tool: {len(servers_out)}/{len(by_server)}")
for s, n in sorted(servers_out.items(), key=lambda kv: -kv[1]):
    print(f"  {s:32s} {n}/{len(by_server[s])}")
