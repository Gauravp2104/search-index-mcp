"""Remove ToolRet tools that duplicate LiveMCPBench tools and build the combined pool.

    uv run --group embed scripts/build_pool.py              # embed + judge (both cached), write pool
    uv run --group embed scripts/build_pool.py --no-judge   # skip the LLM; keep the judge band
    uv run --group embed scripts/build_pool.py --inspect    # print sample pairs per similarity band

Every ToolRet tool is embedded and compared with its nearest LiveMCPBench tool (see
cmr.pool for the rule): >= --auto-threshold is removed, [--judge-from, --auto-threshold)
is decided by a local Ollama model (cmr.judge), below is kept. Needs `ollama serve`
with the judge model pulled (`ollama pull qwen2.5:3b`).

Outputs:
  data/embeddings/<model>/{mcp,toolret}.npy  normalized embeddings (+ ids.json), reused by
                                             later dense-retrieval baselines
  data/pool.json                             598 MCP tools + ToolRet tools minus duplicates
  data/embeddings/<model>/judge__<llm>.json  cached judge verdicts, keyed "toolret_id|mcp_id"
  data/pool_removed.json                     every verdict at or above --judge-from (removed or
                                             kept by the judge), with its MCP match and score
  data/toolret/queries_pool.json             ToolRet queries, labels redirected to the MCP tool
                                             that replaced a removed duplicate
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cmr import judge as llm
from cmr.pool import build_pool, classify, remap_labels, tool_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"   # same model as the LiveMCPBench baseline
# From reading 12 random pairs per band (--inspect), share that were true duplicates:
#   >=0.95: 12/12   0.92-0.95: ~7/12   0.90-0.92: ~4/12   0.88-0.90: ~3/12   0.86-0.88: ~2/12
# No threshold separates them (Qwen3 scores unrelated tools at 0.7-0.85), so the middle
# band goes to an LLM judge. Below 0.86 duplicates are rare and removing more would mostly
# drop hard-but-legitimate distractors, making the pool easier.
AUTO_THRESHOLD = 0.92
JUDGE_FROM = 0.86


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


def make_judge(model: str, url: str, cache_path: Path, workers: int):
    """Batch judge for cmr.pool.classify: parallel Ollama calls, verdicts cached on disk."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    def run(pairs: list[tuple[dict, dict]]) -> list[bool]:
        keys = [f"{t['id']}|{m['id']}" for t, m in pairs]
        todo = [(k, t, m) for k, (t, m) in zip(keys, pairs) if k not in cache]
        print(f"judge {model}: {len(pairs)} pairs, {len(pairs) - len(todo)} cached, {len(todo)} to ask")
        failed = []
        try:
            with ThreadPoolExecutor(workers) as ex:
                futs = {k: ex.submit(llm.is_duplicate, t, m, model, url) for k, t, m in todo}
                for n, (k, f) in enumerate(futs.items(), 1):
                    try:
                        cache[k] = f.result()
                    except ValueError as e:      # unparseable answer: keep the tool, don't cache
                        failed.append(k)
                        print(f"  ! {e}")
                    if n % 200 == 0:
                        print(f"  {n}/{len(futs)}", flush=True)
                        cache_path.write_text(json.dumps(cache))
        finally:
            cache_path.write_text(json.dumps(cache))   # keep finished verdicts even on a crash
        if failed:
            print(f"  {len(failed)} pairs had no valid answer and were kept; rerun to retry them")
        return [cache.get(k, False) for k in keys]

    return run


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
    ap.add_argument("--auto-threshold", type=float, default=AUTO_THRESHOLD)
    ap.add_argument("--judge-from", type=float, default=JUDGE_FROM)
    ap.add_argument("--judge-model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--ollama-url", default=llm.DEFAULT_URL)
    ap.add_argument("--judge-workers", type=int, default=4)
    ap.add_argument("--no-judge", action="store_true", help="keep the judge band instead of asking the LLM")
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

    judge = None if args.no_judge else make_judge(
        args.judge_model, args.ollama_url,
        cache / f"judge__{args.judge_model.replace(':', '_').replace('/', '__')}.json", args.judge_workers)
    verdicts = classify(toolret, mcp, near, args.auto_threshold, args.judge_from, judge)
    replaced_by = {v.id: v.match for v in verdicts if v.duplicate}
    pool = build_pool(mcp, toolret, set(replaced_by))
    queries = remap_labels(json.loads(Path(args.queries).read_text()), replaced_by)

    (ROOT / "data/pool.json").write_text(json.dumps(pool, ensure_ascii=False))
    (ROOT / "data/pool_removed.json").write_text(json.dumps({
        "embedding_model": args.model, "auto_threshold": args.auto_threshold,
        "judge_from": args.judge_from, "judge_model": None if args.no_judge else args.judge_model,
        "verdicts": [asdict(v) for v in verdicts],
    }, indent=1, ensure_ascii=False))
    (ROOT / "data/toolret/queries_pool.json").write_text(json.dumps(queries, ensure_ascii=False))

    c = Counter((v.decided_by, v.duplicate) for v in verdicts)
    n_remapped = sum(1 for q in queries for l in q["labels"] if "original_id" in l)
    print(f"embedding {args.model}: >= {args.auto_threshold} removed: {c['embedding', True]}")
    print(f"judge band [{args.judge_from}, {args.auto_threshold}): {c['judge', True] + c['judge', False]} pairs, "
          f"removed {c['judge', True]}, kept {c['judge', False]}"
          + (" (judge skipped)" if args.no_judge else f" by {args.judge_model}"))
    print(f"removed {len(replaced_by)} ToolRet duplicates of {len(set(replaced_by.values()))}/{len(mcp)} MCP tools")
    print(f"pool: {len(pool)} tools ({len(mcp)} MCP + {len(pool) - len(mcp)} ToolRet) -> data/pool.json")
    print(f"ToolRet query labels redirected to MCP tools: {n_remapped} -> data/toolret/queries_pool.json")

if __name__ == "__main__":
    main()
