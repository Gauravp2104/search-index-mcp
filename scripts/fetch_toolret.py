"""Download ToolRet from Hugging Face and convert it to our catalog/eval formats.

    uv run scripts/fetch_toolret.py                  # tools + eval queries (~15 MB)
    uv run scripts/fetch_toolret.py --train          # + 209k training pairs (~920 MB)
    uv run scripts/fetch_toolret.py --train --train-shards 1   # one of 6 training shards

Outputs (data/toolret/):
  raw/                      untouched parquet downloads
  tools.json                44k tools in data/tools.json format (ids "toolret__<id>")
  queries.json              7.9k eval queries; labels use the same ids
  overlap.json              candidate LiveMCPBench look-alikes (lexical, recall-oriented;
                            confirm with embeddings / an LLM judge before excluding)
  train.jsonl               (--train) query, positives, negatives. Rows whose query is
                            also a ToolRet eval query are dropped; rows whose positives
                            are overlap candidates are flagged, not dropped
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from cmr.toolret import OverlapIndex, convert_query, convert_tool

ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "tools": "mangopy/ToolRet-Tools",
    "queries": "mangopy/ToolRet-Queries",
    "train": "mangopy/ToolRet-Training-20w",
}


def download(repo: str, raw: Path, patterns: list[str]) -> Path:
    dest = raw / repo.split("/")[1]
    snapshot_download(repo, repo_type="dataset", local_dir=dest, allow_patterns=patterns)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/toolret"))
    ap.add_argument("--livemcpbench-catalog", default=str(ROOT / "data/tools.json"))
    ap.add_argument("--overlap-threshold", type=float, default=0.5,
                    help="TF-IDF cosine above which a ToolRet tool is a *candidate* LiveMCPBench "
                         "look-alike. Lexical similarity is noisy both ways (generic names like "
                         "'search' score high; true duplicates can score ~0.55), so this is a "
                         "recall-oriented pre-filter for a later embedding/LLM check.")
    ap.add_argument("--train", action="store_true", help="also download and convert training pairs")
    ap.add_argument("--train-shards", type=int, default=6, help="how many of the 6 training shards")
    args = ap.parse_args()

    out = Path(args.out)
    raw = out / "raw"
    out.mkdir(parents=True, exist_ok=True)

    # --- tools ---------------------------------------------------------------
    tdir = download(REPOS["tools"], raw, ["*.parquet"])
    tools = []
    for f in sorted(tdir.glob("*/*.parquet")):
        subset = f.parent.name
        for row in pq.read_table(f).to_pylist():
            tools.append(convert_tool(row["id"], row["documentation"], subset))
    tool_ids = {t["id"] for t in tools}

    # --- overlap with LiveMCPBench --------------------------------------------
    ref_path = Path(args.livemcpbench_catalog)
    overlap = []
    if ref_path.exists():
        index = OverlapIndex(json.loads(ref_path.read_text()))
        for t in tools:
            match, score = index.best_match(t)
            t["livemcpbench_match"] = match
            t["livemcpbench_sim"] = score
            t["overlap_candidate"] = score >= args.overlap_threshold
            if t["overlap_candidate"]:
                overlap.append({"id": t["id"], "name": t["name"], "match": match, "sim": score,
                                "description": t["description"][:160]})
        overlap.sort(key=lambda o: -o["sim"])
    else:
        print(f"! {ref_path} missing; run scripts/connect_servers.py first to get overlap flags")

    (out / "tools.json").write_text(json.dumps(tools, ensure_ascii=False))
    (out / "overlap.json").write_text(json.dumps(overlap, indent=1, ensure_ascii=False))

    # --- eval queries ----------------------------------------------------------
    qdir = download(REPOS["queries"], raw, ["*.parquet"])
    queries = []
    for f in sorted(qdir.glob("*/*.parquet")):
        for row in pq.read_table(f).to_pylist():
            queries.append(convert_query(row, f.parent.name))
    missing = sum(1 for q in queries for l in q["labels"] if l["id"] not in tool_ids)
    (out / "queries.json").write_text(json.dumps(queries, ensure_ascii=False))

    # --- training pairs ----------------------------------------------------------
    n_train = n_flag = n_leak = 0
    eval_queries = {_norm_q(q["query"]) for q in queries}
    if args.train:
        shards = [f"ToolRet-Training-20w/train-0000{i}-of-00006.parquet" for i in range(args.train_shards)]
        trdir = download(REPOS["train"], raw, shards)
        index = OverlapIndex(json.loads(ref_path.read_text())) if ref_path.exists() else None
        with open(out / "train.jsonl", "w") as fh:
            for f in sorted(trdir.glob("*/*.parquet"))[: args.train_shards]:
                for batch in pq.ParquetFile(f).iter_batches(batch_size=2048):
                    for row in batch.to_pylist():
                        if _norm_q(row["query"]) in eval_queries:   # ToolRet train/eval leak
                            n_leak += 1
                            continue
                        pos = [_train_doc(f"{row['id']}_pos{i}", d) for i, d in enumerate(row["positive"])]
                        neg = [_train_doc(f"{row['id']}_neg{i}", d) for i, d in enumerate(row["negative"])]
                        flag = bool(index) and any(
                            index.best_match(p)[1] >= args.overlap_threshold for p in pos)
                        fh.write(json.dumps({
                            "id": row["id"], "query": row["query"], "instruction": row.get("prompt", ""),
                            "positives": pos, "negatives": neg, "overlap_candidate": flag,
                        }, ensure_ascii=False) + "\n")
                        n_train += 1
                        n_flag += flag

    # --- summary ---------------------------------------------------------------
    print(f"tools:   {len(tools)} -> {out / 'tools.json'}")
    print("  by subset:", dict(Counter(t["toolret_subset"] for t in tools)))
    print("  top sources:", Counter(t["server_name"] for t in tools).most_common(8))
    print(f"  low-info descriptions: {sum(t['low_info'] for t in tools)}")
    print(f"  with >=1 parameter:    {sum(bool(t['input_schema']['properties']) for t in tools)}")
    print(f"  LiveMCPBench overlap candidates (sim >= {args.overlap_threshold}): {len(overlap)} -> {out / 'overlap.json'}")
    print(f"queries: {len(queries)} -> {out / 'queries.json'}  (label ids missing from tools: {missing})")
    print("  labels per query:", dict(sorted(Counter(len(q['labels']) for q in queries).items())[:8]))
    if args.train:
        print(f"train:   {n_train} pairs -> {out / 'train.jsonl'}  ({n_flag} have an overlap-candidate positive; "
              f"{n_leak} dropped because the query is also a ToolRet eval query)")


def _norm_q(q: str) -> str:
    return " ".join(q.lower().split())


def _train_doc(tid: str, doc: str) -> dict:
    t = convert_tool(tid, doc, "train")
    return {k: t[k] for k in ("name", "description", "input_schema")}


if __name__ == "__main__":
    main()
