"""Confirm ToolRet/LiveMCPBench duplicates with embeddings and build the combined pool.

    uv run --group embed scripts/build_pool.py              # embed (cached), dedup, write pool
    uv run --group embed scripts/build_pool.py --inspect    # print sample pairs per similarity band

Every ToolRet tool is embedded and compared with its nearest LiveMCPBench tool; the
lexical candidates in overlap.json are only a cross-check, since paraphrased
duplicates score low lexically. Tools at or above --threshold are removed.

Outputs:
  data/embeddings/<model>/{mcp,toolret}.npy  normalized embeddings (+ ids.json), reused by
                                             later dense-retrieval baselines
  data/pool.json                             598 MCP tools + ToolRet tools minus duplicates
  data/pool_removed.json                     removed duplicates with their MCP match and scores
  data/toolret/queries_pool.json             ToolRet queries, labels redirected to the MCP tool
                                             that replaced a removed duplicate
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cmr.pool import build_pool, find_duplicates, remap_labels, tool_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"   # same model as the LiveMCPBench baseline
# Chosen by reading 12 random pairs per band (--inspect). Share that were true duplicates:
#   >=0.95: 12/12   0.92-0.95: ~7/12   0.90-0.92: ~4/12   0.88-0.90: ~3/12   0.86-0.88: ~2/12
# No clean cut exists; Qwen3 scores unrelated tools at 0.7-0.85. Going lower mostly removes
# hard-but-legitimate distractors (making the pool easier), so the precise call for
# 0.86-0.92 should come from an LLM judge, not a lower threshold.
DEFAULT_THRESHOLD = 0.90


def embed(model, tools: list[dict], cache: Path, batch_size: int) -> np.ndarray:
    """Normalized embeddings, cached by id list so reruns are free."""
    ids = [t["id"] for t in tools]
    ids_file = cache.with_suffix(".ids.json")
    if cache.exists() and ids_file.exists() and json.loads(ids_file.read_text()) == ids:
        return np.load(cache)
    # Sort by length so batches pad less; restore order afterwards.
    texts = [tool_text(t) for t in tools]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vecs = model.encode([texts[i] for i in order], batch_size=batch_size,
                        normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    out = np.empty_like(vecs)
    out[order] = vecs
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out.astype(np.float32))
    ids_file.write_text(json.dumps(ids))
    return out


def nearest(a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> list[tuple[int, float]]:
    res = []
    for s in range(0, len(a), chunk):
        sims = a[s:s + chunk] @ b.T
        j = sims.argmax(1)
        res += list(zip(j.tolist(), sims[np.arange(len(j)), j].tolist()))
    return res


def inspect(toolret, mcp, near, seed=0):
    rng = random.Random(seed)
    bands = [(0.95, 1.01), (0.92, 0.95), (0.90, 0.92), (0.88, 0.90), (0.86, 0.88)]
    for lo, hi in bands:
        idx = [i for i, (_, s) in enumerate(near) if lo <= s < hi]
        print(f"\n== {lo:.2f}-{min(hi, 1):.2f}: {len(idx)} tools ==")
        for i in rng.sample(idx, min(12, len(idx))):
            t, (j, s) = toolret[i], near[i]
            print(f"  {s:.3f}  {t['name'][:40]:40s} -> {mcp[j]['id'][:50]}")
            print(f"         {tool_text(t)[:110]}")
            print(f"         {tool_text(mcp[j])[:110]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcp", default=str(ROOT / "data/tools.json"))
    ap.add_argument("--toolret", default=str(ROOT / "data/toolret/tools.json"))
    ap.add_argument("--queries", default=str(ROOT / "data/toolret/queries.json"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--inspect", action="store_true", help="print sample pairs per band and exit")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    mcp = json.loads(Path(args.mcp).read_text())
    toolret = json.loads(Path(args.toolret).read_text())
    cache = ROOT / "data/embeddings" / args.model.replace("/", "__")
    model = SentenceTransformer(args.model, device="mps")
    e_mcp = embed(model, mcp, cache / "mcp.npy", args.batch_size)
    e_tr = embed(model, toolret, cache / "toolret.npy", args.batch_size)
    near = nearest(e_tr, e_mcp)

    if args.inspect:
        inspect(toolret, mcp, near)
        return

    dups = find_duplicates(toolret, mcp, near, args.threshold)
    replaced_by = {d.id: d.match for d in dups}
    pool = build_pool(mcp, toolret, set(replaced_by))
    queries = remap_labels(json.loads(Path(args.queries).read_text()), replaced_by)

    (ROOT / "data/pool.json").write_text(json.dumps(pool, ensure_ascii=False))
    (ROOT / "data/pool_removed.json").write_text(json.dumps(
        {"model": args.model, "threshold": args.threshold, "removed": [asdict(d) for d in dups]},
        indent=1, ensure_ascii=False))
    (ROOT / "data/toolret/queries_pool.json").write_text(json.dumps(queries, ensure_ascii=False))

    lex = {t["id"] for t in toolret if t.get("overlap_candidate")}
    emb = set(replaced_by)
    n_remapped = sum(1 for q in queries for l in q["labels"] if "original_id" in l)
    print(f"model {args.model}, threshold {args.threshold}")
    print(f"removed {len(dups)} ToolRet duplicates "
          f"(lexical candidates: {len(lex)}; both: {len(lex & emb)}; "
          f"embedding only: {len(emb - lex)}; lexical only, kept: {len(lex - emb)})")
    print(f"  MCP tools that have >=1 duplicate: {len(set(replaced_by.values()))}/{len(mcp)}")
    print(f"pool: {len(pool)} tools ({len(mcp)} MCP + {len(pool) - len(mcp)} ToolRet) -> data/pool.json")
    print(f"ToolRet query labels redirected to MCP tools: {n_remapped} -> data/toolret/queries_pool.json")


if __name__ == "__main__":
    main()
