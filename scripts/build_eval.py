"""Build the unified eval set (LiveMCPBench tasks + ToolRet queries) over data/pool.json.

    uv run scripts/build_eval.py

Run after scripts/build_labels.py and scripts/build_pool.py. Writes data/eval/unified.json
(all split=test; training data stays in data/toolret/train.jsonl) and fails if any
scorable label points at a tool that is not in the pool.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from cmr.eval.unified import check_against_pool, from_livemcpbench, from_toolret, save

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    load_dotenv(ROOT / ".env")
    bench = ROOT / os.getenv("LIVEMCPBENCH_DIR", "third_party/LiveMCPBench")
    ap = argparse.ArgumentParser()
    ap.add_argument("--livemcpbench-labels", default=str(ROOT / "data/labels/livemcpbench_tool_labels.json"))
    ap.add_argument("--annotations", default=str(bench / "annotated_data/all_annotations.json"))
    ap.add_argument("--toolret-queries", default=str(ROOT / "data/toolret/queries_pool.json"))
    ap.add_argument("--pool", default=str(ROOT / "data/pool.json"))
    ap.add_argument("--out", default=str(ROOT / "data/eval/unified.json"))
    args = ap.parse_args()

    lmb = from_livemcpbench(json.loads(Path(args.livemcpbench_labels).read_text()),
                            json.loads(Path(args.annotations).read_text()))
    tr = from_toolret(json.loads(Path(args.toolret_queries).read_text()))
    queries = lmb + tr

    pool_ids = {t["id"] for t in json.loads(Path(args.pool).read_text())}
    if problems := check_against_pool(queries, pool_ids):
        print(f"{len(problems)} problems, not writing:", *problems[:20], sep="\n  ")
        sys.exit(1)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(queries, out)

    print(f"{len(queries)} test queries -> {out}  (pool: {len(pool_ids)} tools)")
    for src, qs in (("livemcpbench", lmb), ("toolret", tr)):
        slots = [s for q in qs for s in q.slots]
        scorable = [s for q in qs for s in q.scorable_slots]
        print(f"  {src:12s} {len(qs):5d} queries, {len(slots)} slots ({len(scorable)} scorable), "
              f"{len(scorable) / len(qs):.1f} scorable slots/query")
    print(f"  LiveMCPBench tasks with annotated steps: {sum(bool(q.steps) for q in lmb)}/{len(lmb)}")
    print(f"  ToolRet slots redirected to an MCP tool: {sum(1 for q in tr for s in q.slots if s.note)}")
    print("  ToolRet datasets:", len(Counter(q.dataset for q in tr)))


if __name__ == "__main__":
    main()
