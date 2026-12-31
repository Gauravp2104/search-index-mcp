"""BM25 baseline on the unified eval set.

    uv run scripts/run_bm25.py

Settings (each reported separately; never averaged across sources):
  livemcpbench  mcp-only   task question vs. the 598 MCP tools (no distractors)
  livemcpbench  pool       task question vs. the full pool (MCP + ToolRet distractors)
  livemcpbench  pool+steps one query per annotated step, rankings interleaved; an upper
                           bound for "split the task first", since the steps are human-written
  toolret       pool       ToolRet query vs. the pool, overall and per sub-dataset
  toolret       pool+instr ToolRet instruction + query

Writes data/results/bm25.json (metrics) and data/results/bm25_rankings.json (top-k ids).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from cmr.eval.metrics import evaluate
from cmr.eval.unified import load
from cmr.search.bm25 import ToolIndex, interleave

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 3, 5, 10, 20)
COLS = ["slot_recall@1", "slot_recall@5", "slot_recall@10", "slot_recall@20", "complete@10", "complete@20", "mrr"]


def rank_all(index: ToolIndex, queries, text, k: int) -> dict[str, list[str]]:
    return {q.task_id: index.search(text(q), k) for q in queries}


def row(name: str, m: dict) -> str:
    return f"  {name:34s} {int(m['tasks']):5d}  " + "  ".join(f"{m[c]:.3f}" for c in COLS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=str(ROOT / "data/eval/unified.json"))
    ap.add_argument("--pool", default=str(ROOT / "data/pool.json"))
    ap.add_argument("--k", type=int, default=100, help="ranking depth kept per query")
    ap.add_argument("--out", default=str(ROOT / "data/results"))
    args = ap.parse_args()

    queries = load(args.eval)
    lmb = [q for q in queries if q.source == "livemcpbench"]
    tr = [q for q in queries if q.source == "toolret"]
    pool = json.loads(Path(args.pool).read_text())
    mcp = [t for t in pool if t.get("origin") == "livemcpbench"]

    t0 = time.time()
    idx_pool, idx_mcp = ToolIndex(pool), ToolIndex(mcp)
    print(f"indexed {len(pool)} pool tools and {len(mcp)} MCP tools in {time.time() - t0:.1f}s")

    runs: dict[str, tuple[list, dict[str, list[str]]]] = {}
    runs["livemcpbench / mcp-only"] = (lmb, rank_all(idx_mcp, lmb, lambda q: q.query, args.k))
    runs["livemcpbench / pool"] = (lmb, rank_all(idx_pool, lmb, lambda q: q.query, args.k))
    runs["livemcpbench / pool+steps"] = (lmb, {
        q.task_id: interleave([idx_pool.search(s, args.k) for s in (q.steps or [q.query])], args.k)
        for q in lmb})
    t0 = time.time()
    runs["toolret / pool"] = (tr, rank_all(idx_pool, tr, lambda q: q.query, args.k))
    print(f"ranked {len(tr)} ToolRet queries in {time.time() - t0:.1f}s")
    runs["toolret / pool+instr"] = (tr, rank_all(idx_pool, tr, lambda q: f"{q.instruction} {q.query}", args.k))

    results = {name: evaluate(qs, rk, KS) for name, (qs, rk) in runs.items()}

    by_ds = defaultdict(list)
    for q in tr:
        by_ds[q.dataset].append(q)
    per_dataset = {ds: evaluate(qs, runs["toolret / pool"][1], KS) for ds, qs in sorted(by_ds.items())}
    macro = {c: sum(m[c] for m in per_dataset.values()) / len(per_dataset) for c in COLS}
    macro["tasks"] = len(per_dataset)
    results["toolret / pool (macro over datasets)"] = macro

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bm25.json").write_text(json.dumps(
        {"settings": results, "toolret_per_dataset": per_dataset}, indent=1))
    (out / "bm25_rankings.json").write_text(json.dumps({n: rk for n, (_, rk) in runs.items()}))

    print(f"\n  {'setting':34s} {'n':>5s}  " + "  ".join(c.replace("slot_", "") for c in COLS))
    for name, m in results.items():
        print(row(name, m))
    print("\n  ToolRet per dataset (pool, query only), sorted by recall@10:")
    for ds, m in sorted(per_dataset.items(), key=lambda kv: -kv[1]["slot_recall@10"]):
        print(row(ds, m))


if __name__ == "__main__":
    main()
